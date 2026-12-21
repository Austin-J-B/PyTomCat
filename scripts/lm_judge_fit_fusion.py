"""Test human feedback with a separately trained message/reply fit signal.

The fit teacher was trained on real replies versus same-length swaps. Such
swaps are noisy; the human ratings remain the only direct supervision here.
"""
from collections import Counter
import json
import math
import random

import torch

import lm_experiment_reply_fit as fit
import lm_judge_context_human as context
import lm_reply_judge_v3 as v3
from lm_tokenizer import Tokenizer
from lm_train import sha256_file

OUT = context.corpus.PRIVATE / "experiments/fit_fusion_judge_20261118"
FIT = context.corpus.PRIVATE / "experiments/reply_fit_20261118/fit_head.pt"


def status(phase):
    path = OUT / "status.tmp"
    path.write_text(json.dumps({"phase": phase}), encoding="utf8")
    path.replace(OUT / "status.json")
    print(phase, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    status("Preparing separate human ratings and reply-fit teacher")
    rows, missing = context.get_rows()
    for i, row in enumerate(rows):
        row["index"] = i
    splits = {s: [i for i,row in enumerate(rows) if row["split"] == s]
              for s in ("train", "validation", "test")}
    fit.TOKENIZER = Tokenizer.load(context.corpus.CORPUS / "tokenizer_6000.json")
    weak_train, _, _, gold, gold_pairs = fit.data(181128, 4000)
    protected = {fit.normalized(row["message"]) for row in rows if row["split"] != "train"}
    overlaps = {fit.normalized(fit.prompt_text(a["item"])) for a,b in weak_train} & protected
    if overlaps:
        raise ValueError(f"Weak fit training overlaps {len(overlaps)} validation/test messages")
    # The fit head was selected using the 43 swap comparisons; do not present
    # those as an independent evaluation. Claude's source prompts are separate.
    all_human = {fit.normalized(row["message"]) for row in rows}
    allowed_gold = {i for i, row in enumerate(gold) if fit.normalized(fit.prompt_text(row["item"])) not in all_human}
    gold_pairs = [(a,b) for a,b in gold_pairs if a in allowed_gold and b in allowed_gold]
    if not gold_pairs:
        raise ValueError("No Claude comparison pairs after human-message exclusions")
    saved_fit = torch.load(FIT, map_location="cpu", weights_only=True)
    if saved_fit["backbone_sha256"] != sha256_file(v3.BASE):
        raise ValueError("Fit head requires its original backbone")
    status("Encoding human and Claude-rated reply pairs")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    quality = v3.ReplyQuality(v3.OUT, device)
    tok = quality.tokenizer
    h_examples = [v3.encode(tok, row["item"], row[side+"_tokens"], "coherence")
                  for row in rows for side in ("a", "b")]
    h = v3.representations(quality.backbone.lm, h_examples, tok.id["<pad>"], device)
    g_examples = [v3.encode(tok, row["item"], row["tokens"], "coherence") for row in gold]
    g = v3.representations(quality.backbone.lm, g_examples, tok.id["<pad>"], device)
    del quality, h_examples, g_examples
    torch.cuda.empty_cache()
    weak = v3.make_head(h.shape[1])
    weak.load_state_dict(saved_fit["state"])
    weak.eval()
    with torch.inference_mode():
        hs = weak(h).flatten()
        gs = weak(g).flatten()
    train_indices = torch.tensor([2*i+j for i in splits["train"] for j in (0,1)])
    center, scale = hs[train_indices].mean(), hs[train_indices].std().clamp(min=.05)
    h_feat = torch.zeros((len(h),3)); h_feat[:,0] = (hs-center)/scale
    g_feat = torch.zeros((len(g),3)); g_feat[:,0] = (gs-center)/scale
    labels = torch.tensor([{"a":0,"b":1,"both":2,"neither":3}[row["choice"]] for row in rows])
    status("Training human-only and fit-assisted judges")
    trials = []
    for use_fit in (False, True):
        for seed in (181143,181144,181145):
            torch.manual_seed(seed)
            rng = random.Random(seed)
            model = context.Head(h.shape[1], use_fit)
            optim = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.04)
            best_loss, patience, best = math.inf, 0, None
            for epoch in range(1,151):
                model.train()
                order = rng.sample(splits["train"], len(splits["train"]))
                for start in range(0,len(order),32):
                    i = torch.tensor(order[start:start+32])
                    loss = context.label_loss(model(h[2*i],h_feat[2*i]),model(h[2*i+1],h_feat[2*i+1]),labels[i])
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optim.step()
                model.eval()
                with torch.no_grad():
                    i=torch.tensor(splits["validation"])
                    val=context.label_loss(model(h[2*i],h_feat[2*i]),model(h[2*i+1],h_feat[2*i+1]),labels[i]).item()
                if val < best_loss - .0001:
                    best_loss,patience=val,0
                    best={"state":{k:v.detach().clone() for k,v in model.state_dict().items()},"epoch":epoch}
                else:
                    patience+=1
                if patience>=18:
                    break
            trials.append({"use_fit":use_fit,"seed":seed,"loss":best_loss,**best})
            print(json.dumps({"use_fit":use_fit,"seed":seed,"epoch":best["epoch"],"validation_loss":best_loss}),flush=True)
    report={"human_cards":len(rows),"missing_sources":missing,"weak_train_pairs":len(weak_train),
            "weak_training_overlap_with_human_validation_test_messages":len(overlaps),
            "claude_pairs_after_human_message_exclusions":len(gold_pairs),"variants":{},
            "limitations":["The weak swap supervision can mark genuinely suitable alternative replies as negatives.",
                           "Human test prompts and results were examined previously; exploratory, not a fresh lockbox.",
                           "Claude pairs share prompts and are not independent; paid grades are imperfect.",
                           "Prompt-text exclusions do not guarantee session-disjoint data."]}
    test = [rows[i] for i in splits["test"]]
    lengths=[len(row["tokens"]) for row in gold]
    for name,flag in (("human_only",False),("human_plus_fit",True)):
        best=min((t for t in trials if t["use_fit"] == flag),key=lambda t:t["loss"])
        model=context.Head(h.shape[1],flag); model.load_state_dict(best["state"]); model.eval()
        with torch.inference_mode():
            h_score=model(h,h_feat).tolist(); g_score=model(g,g_feat).tolist()
        exact=[(a,b) for a,b in gold_pairs if lengths[a]==lengths[b]]
        report["variants"][name]={"seed":best["seed"],"epoch":best["epoch"],"validation_loss":best["loss"],
             "human_test":context.score_slice(test,h_score),
             "claude_length_matched":fit.pair_metric(g_score,gold_pairs,lengths),
             "claude_exact_length":fit.pair_metric(g_score,exact,lengths)}
        torch.save({"state":best["state"],"width":h.shape[1],"use_fit":flag,
                    "fit_center":center,"fit_scale":scale,"fit_sha256":sha256_file(FIT),
                    "base_sha256":sha256_file(v3.BASE)},OUT / f"{name}.pt")
    (OUT / "report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    status("Complete: fit-assisted judge evaluated; not promoted")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if OUT.is_dir():
            status(f"Stopped: {type(exc).__name__}: {exc}")
        raise
