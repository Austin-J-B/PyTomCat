"""A local best-of-N reviewer for MuonKahuna, trained on the panel's rubric-v2 grades (lm_rank_round.py).

Local research only (2026-11-23). Reuses lm_reply_judge's model (MuonKahuna backbone, top layers trainable, a small
head over the reply's states plus the base model's context-fit features) with 5 grade levels (0-4). Targets: the
panel passes' grades of every reply of the training round(s), plus the hidden real reply, as a soft distribution.

What matters for best-of-N is the reply it PICKS, so the report is: per moment, the panel grade of the reply the
judge ranks first, against a random pick, the dashboard's current pick (per-token conversation gain), and the
best reply the panel saw (oracle). Measured on held-back training-round moments and on a fully held-out round.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_rank_judge.py --train mk_gold --test mk_contrast
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from statistics import mean

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_rank_round as rr
import lm_reply_judge as rj
import lm_selftrain as st
from lm_train import save_checkpoint

OUT = j.PRIVATE / "reply_judge"


def examples_for(tokenizer, name, passes, limit, real=True):
    out = st.round_dir(name)
    full, cands = rr.load_graded(out, passes)
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    ex = []
    for pid, g in full.items():
        item = prompts[pid]
        opts = [(c["tokens"], [g[p]["candidates"][k] for p in passes], "model") for k, c in enumerate(cands[pid])]
        if real:
            opts.append((rj.reply_tokens(tokenizer, item, item["real"]), [g[p]["real"] for p in passes], "real"))
        for tokens, votes, source in opts:
            ids, start, end = rj.encode(tokenizer, item, tokens, limit)
            target = [0.0] * 5
            for v in votes:
                target[int(round(v))] += 1 / len(votes)
            ex.append({"prompt": pid, "ids": ids, "start": start, "end": end, "target": target,
                       "mean": mean(votes), "source": source, "item": item, "reply": tokens})
    return ex


def passes_for(name, default):
    """--train-passes, or per round as round:pass+pass,round:pass (e.g. mk_contrast:g38a+g38b+ds)."""
    if ":" not in default:
        return default.split(",")
    table = dict(part.split(":") for part in default.split(","))
    return table.get(name, table.get("*", "g38a+ds")).split("+")


def pick_report(examples, scores, label):
    """Mean panel grade of the reply each scorer ranks first, among the model's replies of each moment."""
    by = {}
    for e, s in zip(examples, scores):
        if e["source"] == "model":
            by.setdefault(e["prompt"], []).append((e, s))
    rows = [v for v in by.values() if len(v) >= 2]
    judge = mean(max(v, key=lambda t: t[1])[0]["mean"] for v in rows)
    gain = mean(max(v, key=lambda t: t[0]["feat"][2])[0]["mean"] for v in rows)
    rand = mean(mean(t[0]["mean"] for t in v) for v in rows)
    oracle = mean(max(t[0]["mean"] for t in v) for v in rows)
    flat = [(e["mean"], s) for e, s in zip(examples, scores) if e["source"] == "model"]
    r = rj.pearson([a for a, _ in flat], [b for _, b in flat])
    return {"set": label, "moments": len(rows), "random": round(rand, 3), "gain_pick": round(gain, 3),
            "judge_pick": round(judge, 3), "oracle": round(oracle, 3), "r_model_replies": round(r, 3)}


def main() -> None:
    from lm_tokenizer import Tokenizer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", default=["mk_gold"])
    ap.add_argument("--test", nargs="+", default=["mk_contrast"])
    ap.add_argument("--train-passes", default="g38a,ds")
    ap.add_argument("--test-passes", default="g38a,g38b,ds")
    ap.add_argument("--checkpoint", default=str(rr.MUON))
    ap.add_argument("--name", default="judge_mk_v2")
    ap.add_argument("--train-layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--val-share", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cuda-memory-fraction", type=float, default=0.85)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tokenizer = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, 0)
    judge = rj.build_judge(Path(args.checkpoint), tokenizer, device, args.train_layers, args.hidden, True, classes=5)
    pad, limit = tokenizer.id["<pad>"], judge.lm.cfg.max_length
    data = [e for name in args.train for e in examples_for(tokenizer, name, passes_for(name, args.train_passes), limit)]
    moments = sorted({e["prompt"] for e in data})
    random.Random(0).shuffle(moments)
    val_ids = set(moments[: int(len(moments) * args.val_share)])
    train_ex = [e for e in data if e["prompt"] not in val_ids]
    val_ex = [e for e in data if e["prompt"] in val_ids]
    if args.test == ["holdout"]:
        # every round trains; the held-back moments are split in half: one half picks the best step (val), the
        # other is only reported (test). Moments are grouped by prompt id (mk_eval / mk_eval2 share prompts).
        held = sorted(val_ids)
        random.Random(1).shuffle(held)
        report_ids = set(held[: len(held) // 2])
        test_ex = [e for e in val_ex if e["prompt"] in report_ids]
        val_ex = [e for e in val_ex if e["prompt"] not in report_ids]
    else:
        test_ex = [e for name in args.test for e in examples_for(tokenizer, name, args.test_passes.split(","), limit)]
    for label, part in (("train", train_ex), ("val", val_ex), ("test", test_ex)):
        rj.fit_features(judge.ref, tokenizer, part, device, limit, size=16, progress=label)
    print(f"train {len(train_ex)} replies, val {len(val_ex)} ({len(val_ids)} moments), test {len(test_ex)}", flush=True)

    body = [p for n, p in judge.named_parameters() if p.requires_grad and not n.startswith("head.")]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": judge.head.parameters(), "lr": args.head_lr}],
                            weight_decay=0.01, fused=device.type == "cuda")
    total = args.epochs * math.ceil(len(train_ex) / args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.head_lr], total_steps=total, pct_start=0.05)
    rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    best, step, history, t0 = None, 0, [], time.perf_counter()

    def evaluate():
        v = pick_report(val_ex, rj.predict(judge, val_ex, device, pad), "val")
        t = pick_report(test_ex, rj.predict(judge, test_ex, device, pad), "test")
        return v, t

    for epoch in range(args.epochs):
        for g, ids, start, end, feat in rj.batches(train_ex, args.batch_size, device, pad, rng):
            judge.train()
            target = torch.tensor([train_ex[k]["target"] for k in g], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = judge(ids, start, end, feat)
            loss = -(target * logits.float().log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % args.eval_every == 0 or step == total:
                v, t = evaluate()
                history.append({"step": step, "loss": round(loss.item(), 4), "val": v, "test": t})
                print(json.dumps(history[-1]), flush=True)
                if best is None or v["judge_pick"] > best:
                    best = v["judge_pick"]
                    save_checkpoint(OUT / f"{args.name}.pt", {
                        "head": judge.head.state_dict(), "lm": judge.lm.state_dict(), "checkpoint": args.checkpoint,
                        "hidden": args.hidden, "feats": True, "classes": 5, "step": step, "metrics": {"val": v, "test": t},
                        "train_rounds": args.train, "rubric": "lm_rank_round v2",
                        "test_prompts": sorted({e["prompt"] for e in test_ex}) if args.test == ["holdout"] else None})
    (OUT / f"{args.name}_history.json").write_text(json.dumps(history, indent=1) + "\n", encoding="utf-8")
    print(f"done in {time.perf_counter() - t0:.0f}s; best val judge pick {best}; saved {OUT / (args.name + '.pt')}")


if __name__ == "__main__":
    main()
