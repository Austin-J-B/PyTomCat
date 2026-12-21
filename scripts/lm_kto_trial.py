"""Small isolated KTO trial on explicit Both/Neither human ratings.

The preference dataset contains model-generated replies, not synthetic teacher
text. A/B winners are deliberately not treated as absolute positive labels.
"""
import copy
from collections import Counter
import json
import math
from pathlib import Path
import random
import sqlite3

import torch
from torch.nn import functional as F

import lm_dpo as dpo
import lm_judge as corpus
import lm_refine_pairs as human
import lm_sample
import lm_selftrain as st
from lm_tokenizer import Tokenizer
from lm_train import save_checkpoint, sha256_file

ROOT = corpus.PRIVATE
OUT = ROOT / "experiments/kto_human_20261118"
INIT = ROOT / "experiments/preference_followup_candidate/model.pt"
ROUNDS = ("ab_deep10_preference_20261118", "ab_deep10_followup_20261118")


def status(phase, **extra):
    temp = OUT / "status.tmp"
    temp.write_text(json.dumps({"phase": phase, **extra}), encoding="utf8")
    temp.replace(OUT / "status.json")


def prepare():
    sources = {}
    for name in ROUNDS:
        path = st.round_dir(name)
        prompts = {row["id"]: row for row in corpus.read_jsonl(path / "prompts.jsonl")}
        for row in corpus.read_jsonl(path / "candidates.jsonl"):
            sources[row["id"]] = (prompts[row["id"]], {c["text"]: c["tokens"] for c in row["candidates"]})
    db_path = ROOT / "ab_review/votes.sqlite3"
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        votes = db.execute("SELECT prompt,message,a,b,choice FROM cards WHERE choice IN ('both','neither')").fetchall()
    groups = {"train": [], "heldout": []}
    for pid, message, a, b, choice in votes:
        if pid not in sources:
            continue
        item, options = sources[pid]
        if human.normalize(message) != human.normalize(item["context"][item["parent"]]["text"]):
            raise ValueError("Prompt text mismatch")
        split = "heldout" if human.hash_bucket(human.normalize(message)) == 0 else "train"
        for text in (a, b):
            if text not in options:
                raise ValueError("Rated reply does not match the generated source")
            groups[split].append({"prompt": item, "reply": options[text], "good": choice == "both"})
    if any(not any(row["good"] == label for row in groups[part])
           for part in groups for label in (True, False)):
        raise ValueError("Each split needs both positive and negative labels")
    for part, rows in groups.items():
        st.write_jsonl(OUT / f"{part}.jsonl", rows)
    def summary(rows):
        result = {}
        for label in (True, False):
            lengths = [len(row["reply"]) for row in rows if row["good"] == label]
            result["good" if label else "bad"] = {"replies": len(lengths),
                "mean_tokens": round(sum(lengths)/len(lengths), 2),
                "length_bins": dict(Counter(str(min(len(row["reply"]) // 5, 6) * 5)
                                            for row in rows if row["good"] == label))}
        return result
    info = {part: summary(rows) for part, rows in groups.items()}
    (OUT / "dataset.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return groups, info


def logps(model, rows, pad, device):
    ids, reply, context = dpo.batch_tensors(rows, pad, device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        lp = dpo.token_logps(model, ids)
    return (lp * reply).sum(1), -(lp * context).sum() / context.sum().clamp(min=1)


def train(groups, info):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(181133)
    rng = random.Random(181133)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    tok = Tokenizer.load(corpus.CORPUS / "tokenizer_6000.json")
    policy, _ = lm_sample.load_model(INIT, tok, device)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    policy.train().requires_grad_(True)
    pad, limit = tok.id["<pad>"], policy.cfg.max_length
    train_rows = groups["train"]
    bins = lambda row: min(len(row["reply"]) // 5, 6)
    counts = Counter((bins(row), row["good"]) for row in train_rows)
    weights = [min(counts[(bins(row), True)], counts[(bins(row), False)]) /
               counts[(bins(row), row["good"])] for row in train_rows]
    usable = [(row, w) for row, w in zip(train_rows, weights) if w > 0]
    if len(usable) < 16 or len({row["prompt"]["id"] for row, _ in usable}) < 8:
        raise ValueError("Too few examples remain after length balancing")
    encoded = [(dpo.row(tok, row["prompt"], row["reply"], limit), row, w) for row, w in usable]
    optim = torch.optim.AdamW(policy.parameters(), lr=2e-6, weight_decay=0.0, fused=True)
    epochs, size, step, total = 4, 8, 0, 4 * math.ceil(len(encoded) / 8)
    history = []
    for epoch in range(epochs):
        order = rng.sample(range(len(encoded)), len(encoded))
        for offset in range(0, len(order), size):
            batch = [encoded[i] for i in order[offset:offset + size]]
            if len(batch) < 2:
                continue
            # Mismatched replies estimate the reference divergence; the same
            # prompt/reply is never used for its own mismatch.
            shifted = []
            for i, (_, row, _) in enumerate(batch):
                other = next((batch[(i + k) % len(batch)][1] for k in range(1, len(batch))
                              if batch[(i + k) % len(batch)][1]["prompt"]["id"] != row["prompt"]["id"]), None)
                if other is None:
                    other = next((entry[1] for entry in encoded if entry[1]["prompt"]["id"] != row["prompt"]["id"]), None)
                if other is None:
                    raise ValueError("Batch has no different prompt for the KL estimate")
                shifted.append(dpo.row(tok, row["prompt"], other["reply"], limit))
            rows = [entry[0] for entry in batch]
            actual, anchor = logps(policy, rows, pad, device)
            with torch.no_grad():
                ref_actual, _ = logps(ref, rows, pad, device)
                pol_shift, _ = logps(policy, shifted, pad, device)
                ref_shift, _ = logps(ref, shifted, pad, device)
                kl = (pol_shift - ref_shift).mean().clamp(min=0)
            good = torch.tensor([row["good"] for _, row, _ in batch], device=device)
            weight = torch.tensor([w for _, _, w in batch], device=device)
            reward = .1 * (actual - ref_actual - kl)
            losses = torch.where(good, 1 - torch.sigmoid(reward), 1 - torch.sigmoid(-reward))
            loss = (losses * weight).sum() / weight.sum() + .1 * anchor
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.)
            optim.step()
            step += 1
            if step % 5 == 0 or epoch == epochs - 1 and offset + size >= len(order):
                entry = {"step": step, "of": total, "loss": round(loss.item(), 4), "epoch": epoch + 1}
                history.append(entry)
                status(f"KTO training: update {step}/{total}", **entry)
                print(json.dumps(entry), flush=True)
    saved = torch.load(INIT, map_location="cpu", weights_only=False)
    payload = {k: v for k, v in saved.items() if k not in ("state_dict", "run_settings", "optimizer")}
    payload["state_dict"] = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
    if "config" not in payload:
        payload["config"] = saved["run_settings"]["config"]
    payload["kto"] = {"base_sha256": sha256_file(INIT), "steps": step, "dataset": info,
                      "usable_train_replies": len(usable), "lr": 2e-6, "epochs": epochs}
    save_checkpoint(OUT / "model.pt", payload)
    (OUT / "training.json").write_text(json.dumps(history, indent=2), encoding="utf8")
    return len(usable)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    try:
        status("Preparing and separating your ratings")
        groups, info = prepare()
        print(json.dumps(info), flush=True)
        status("Training KTO candidate")
        used = train(groups, info)
        status("KTO candidate saved; evaluation pending", used_replies=used)
    except Exception as exc:
        status(f"Stopped: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
