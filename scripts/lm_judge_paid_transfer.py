"""Compare human-only judge training with paid-preference pretraining.

Existing OpenRouter-graded replies supervise pairwise ranking, not factual truth.
Human messages, other known evaluation messages, and the gold IDs are excluded
from the paid data. Both/neither remain acceptability labels during adaptation.
"""
from collections import Counter
import json
import math
import random

import torch
from torch.nn import functional as F

import lm_dpo as dpo
import lm_judge_context_human as context
import lm_judge_human_trial as previous
import lm_preference_followup as followup
import lm_refine_pairs as human
import lm_reply_judge_v3 as v3
from lm_train import sha256_file


OUT = context.corpus.PRIVATE / "experiments/paid_transfer_judge_20261118"


def status(phase):
    tmp = OUT / "status.tmp"
    tmp.write_text(json.dumps({"phase": phase}), encoding="utf8")
    tmp.replace(OUT / "status.json")
    print(phase, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    status("Preparing paid comparisons and separating human evaluation prompts")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rows, missing = context.get_rows()
    for index, row in enumerate(rows):
        row["index"] = index
    splits = {name: [i for i,row in enumerate(rows) if row["split"] == name]
              for name in ("train", "validation", "test")}
    protected = {human.normalize(row["message"]) for row in rows}
    protected_ids = {row["prompt"] for row in rows}
    protected_ids.update(json.loads(followup.GOLD.read_text(encoding="utf8")))
    for path in (context.corpus.PRIVATE / "selftrain").glob("ab_judge_benchmark_*/prompts.jsonl"):
        for item in context.corpus.read_jsonl(path):
            protected_ids.add(item["id"])
            protected.add(followup.message(item))
    for path in (followup.PANEL, followup.OTHER_PANEL):
        for item in context.corpus.read_jsonl(path):
            protected_ids.add(item["id"])
            protected.add(followup.message(item))
    for item in context.corpus.read_jsonl(followup.HUMAN / "heldout.jsonl"):
        protected_ids.add(item["prompt"]["id"])
        protected.add(followup.message(item["prompt"]))
    raw = dpo.make_pairs(["round1", "round1b"], random.Random(181126))
    eligible = [p for p in raw if p["prompt"]["id"] not in protected_ids
                and followup.message(p["prompt"]) not in protected]
    paid = dpo.balance_lengths(eligible)
    if len(paid) < 100 or min(map(len, splits.values())) < 10:
        raise ValueError("Insufficient separated paid comparisons or human cards")
    info = {"paid_original": len(raw), "paid_after_exclusions": len(eligible),
            "paid_balanced": dpo.length_stats(paid), "human_cards": len(rows), "missing_sources": missing,
            "human_splits": {k:dict(Counter(rows[i]["choice"] for i in idx)) for k,idx in splits.items()}}
    print(json.dumps(info), flush=True)
    status("Encoding paid and human replies with the same judge backbone")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    quality = v3.ReplyQuality(v3.OUT, device)
    quality.backbone.eval()
    tok = quality.tokenizer
    h_examples = [v3.encode(tok, row["item"], row[side+"_tokens"], "coherence")
                  for row in rows for side in ("a", "b")]
    h_vectors = v3.representations(quality.backbone.lm, h_examples, tok.id["<pad>"], device)
    p_examples = [v3.encode(tok, row["prompt"], row[side], "coherence")
                  for row in paid for side in ("chosen", "rejected")]
    p_vectors = v3.representations(quality.backbone.lm, p_examples, tok.id["<pad>"], device)
    del quality, h_examples, p_examples
    torch.cuda.empty_cache()
    features = torch.zeros((len(h_vectors), 3))
    paid_features = torch.zeros((len(p_vectors), 3))
    labels = torch.tensor([{"a": 0, "b": 1, "both": 2, "neither": 3}[row["choice"]] for row in rows])
    pair_weights = torch.tensor([row["weight"] for row in paid])
    pair_weights /= pair_weights.mean()
    status("Comparing paid-pretrained and human-only judge heads")
    variants = []
    for pretrain in (False, True):
        for seed in (181141, 181142):
            torch.manual_seed(seed)
            rng = random.Random(seed)
            model = context.Head(h_vectors.shape[1], False)
            if pretrain:
                opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.04)
                model.train()
                for epoch in range(2):
                    order = rng.sample(range(len(paid)), len(paid))
                    for start in range(0, len(order), 128):
                        index = torch.tensor(order[start:start+128])
                        a = model(p_vectors[2*index], paid_features[2*index])
                        b = model(p_vectors[2*index+1], paid_features[2*index+1])
                        loss = (F.softplus(b-a)*pair_weights[index]).mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        opt.step()
            opt = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.04)
            best, best_loss, patience = None, math.inf, 0
            for epoch in range(1, 151):
                model.train()
                order = rng.sample(splits["train"], len(splits["train"]))
                for start in range(0, len(order), 32):
                    index = torch.tensor(order[start:start+32])
                    loss = context.label_loss(model(h_vectors[2*index], features[2*index]),
                                              model(h_vectors[2*index+1], features[2*index+1]), labels[index])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
                model.eval()
                with torch.no_grad():
                    index = torch.tensor(splits["validation"])
                    val = context.label_loss(model(h_vectors[2*index], features[2*index]),
                                             model(h_vectors[2*index+1], features[2*index+1]), labels[index]).item()
                if val < best_loss - .0001:
                    best_loss, patience = val, 0
                    best = {"state": {k:v.detach().clone() for k,v in model.state_dict().items()}, "epoch": epoch}
                else:
                    patience += 1
                if patience >= 18:
                    break
            variants.append({"pretrain": pretrain, "seed": seed, "loss": best_loss, **best})
            print(json.dumps({"paid_pretrain": pretrain, "seed": seed, "epoch": best["epoch"], "val_loss": best_loss}), flush=True)
    test = [rows[i] for i in splits["test"]]
    report = {"data": info, "variants": {},
              "limitations": ["Prompt/message exclusions do not establish a session-disjoint split.",
                              "The exploratory test has been examined in earlier experiments.",
                              "Paid rankings are imperfect teacher judgments, not verified facts.",
                              "These are local judges, not automatically deployed or used for self-training."]}
    for name, flag in (("human_only", False), ("paid_then_human", True)):
        best = min((x for x in variants if x["pretrain"] == flag), key=lambda x:x["loss"])
        model = context.Head(h_vectors.shape[1], False)
        model.load_state_dict(best["state"])
        model.eval()
        with torch.inference_mode():
            scores = model(h_vectors, features).tolist()
        report["variants"][name] = {"seed": best["seed"], "epoch": best["epoch"],
                                    "validation_loss": best["loss"], "test": context.score_slice(test, scores)}
        torch.save({"state": best["state"], "width": h_vectors.shape[1], "use_features": False,
                    "base_sha256": sha256_file(v3.BASE),
                    "tokenizer_sha256": sha256_file(context.corpus.CORPUS / "tokenizer_6000.json")}, OUT / f"{name}.pt")
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    status("Complete: paid-transfer judge comparison saved; not promoted")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if OUT.is_dir():
            status(f"Stopped: {type(exc).__name__}: {exc}")
        raise
