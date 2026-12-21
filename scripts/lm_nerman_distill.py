"""Best-of-16 distillation for Nerman with the 1.7B judge (local research, 2026-11-28; AJ: "Do best-of-n distill
too. Use your best judgement on design decisions").

The recipe that worked for MuonKahuna (judge_plan.md, "Recipe to carry to the large model"; bo16n is deployed):
  1. 16 tries per train-split moment from Nerman itself (lm_nerman_picker.py sample), scored by j17_final.
  2. Drop tries j17's why head flags as contradicts / repeats / nonsense, or that copy 70%+ of a chat message
     (narrow, high-precision flags only: "wrong" taught bo16n2 to say less). Pick the rest the dashboard way
     (j17 score in SDs + 0.5 ln(distinct words) - echo / self-repeat / new-cat terms); keep the top pick plus up to
     2 runners-up within 0.5 SD of it, above the average try, and not a near-copy of a kept one.
  3. Train from Nerman: plain loss on the kept picks + capped push-down on the flagged tries (each flagged try's
     nats/token raised until it is 0.5 above the starting model's, weight 0.5) + server-chat replay at full loss.
Only Nerman's own tries are trained on (on-policy, as RAFT / BOND); MuonKahuna's tries only teach the picker.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_nerman_distill.py --pool P --scores S --output DIR
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j  # noqa: E402
import lm_nerman_picker as npk  # noqa: E402
import lm_selftrain as st  # noqa: E402
import lm_train  # noqa: E402
from lm_grade_cond import Replay, batch, reply_nats, word_overlap  # noqa: E402


def choose_rows(pool, scores, rounds, tok, sessions, limit, keep, margin, holdout_share, seed):
    """(pick rows, held-out pick rows, flagged rows, held-out flagged rows, stats). A row: ids, reply start, moment."""
    items = {it["id"]: it for r in rounds for it in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")}
    sc = {r["id"]: r for r in j.read_jsonl(scores)}
    recs = [r for r in j.read_jsonl(pool) if r["id"] in sc and r["id"] in items and r.get("candidates")]
    allv = [v for r in recs for v in sc[r["id"]]["score"]]
    mu, sd = mean(allv), pstdev(allv)
    rng = random.Random(seed)
    picks, held, negs, nheld = [], [], [], []
    stats = {"moments": 0, "tries": 0, "flagged": 0, "all_flagged": 0, "kept": 0,
             "by_flag": {f: 0 for f in npk.FLAGS + ("copies_chat",)}}
    for rec in recs:
        s, cands, item = sc[rec["id"]], rec["candidates"], items[rec["id"]]
        if len(s["score"]) != len(cands):
            continue
        ctx = npk.nerman_context(item, sessions)
        chat = [m["text"] for m in ctx]
        prefix, _ = npk.moment_prefix(tok, item, sessions, limit)
        pre = [tok.id[t] for t in prefix]
        z = [(v - mu) / sd for v in s["score"]]
        flags = []
        for k, c in enumerate(cands):
            fl = [f for f in npk.FLAGS if s["why"][k][npk.WHY.index(f)] >= npk.J17_TH[f]]
            if npk.copies_chat(c["text"], chat):
                fl.append("copies_chat")
            flags.append(fl)
            for f in fl:
                stats["by_flag"][f] += 1
        bonus = [npk.pick_bonus(tok, ctx, c["text"].lower(), [t for t in c["tokens"] if t != "<eom>"]) for c in cands]
        clean = [k for k in range(len(cands)) if not flags[k]]
        stats["moments"] += 1
        stats["tries"] += len(cands)
        stats["flagged"] += len(cands) - len(clean)
        if not clean:
            stats["all_flagged"] += 1
        dest, ndest = (held, nheld) if rng.random() < holdout_share else (picks, negs)
        if clean:
            ranked = sorted(clean, key=lambda k: -(z[k] + bonus[k]))
            kept = [ranked[0]]
            for k in ranked[1:]:
                if len(kept) >= keep or dest is held:
                    break
                if z[k] >= 0 and z[ranked[0]] - z[k] <= margin and all(
                        word_overlap(cands[k]["text"], cands[q]["text"]) < 0.7 for q in kept):
                    kept.append(k)
            for k in kept:
                reply = list(cands[k]["tokens"])[:npk.MAX_TOKENS]
                dest.append({"ids": pre + [tok.id[t] for t in reply], "start": len(pre), "moment": rec["id"],
                             "j17": s["score"][k]})
            stats["kept"] += len(kept) if dest is picks else 0
        for k in range(len(cands)):
            if flags[k]:
                reply = list(cands[k]["tokens"])[:npk.MAX_TOKENS]
                ndest.append({"ids": pre + [tok.id[t] for t in reply], "start": len(pre), "moment": rec["id"],
                              "flags": flags[k]})
    return picks, held, negs, nheld, stats


def held_nats(model, rows, pad, device):
    return round(mean(reply_nats(model, [(r["ids"], r["start"]) for r in rows], pad, device)), 4) if rows else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--rounds", nargs="+", default=["mk_distill"])
    ap.add_argument("--init", type=Path, default=npk.NERMAN)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--margin", type=float, default=0.5, help="runner-up kept within this many j17 SDs of the top")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--rows", type=int, default=24, help="picks per step")
    ap.add_argument("--replay-rows", type=int, default=6)
    ap.add_argument("--neg-rows", type=int, default=8)
    ap.add_argument("--neg-weight", type=float, default=0.5)
    ap.add_argument("--neg-margin", type=float, default=0.5)
    ap.add_argument("--micro", type=int, default=8, help="rows per forward pass (gradient accumulation)")
    ap.add_argument("--holdout-share", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model, tok, step0 = npk.load_nerman(device, args.init)
    pad, limit = tok.id["<pad>"], model.cfg.max_length
    sessions = npk.load_sessions()
    picks, held, negs, nheld, stats = choose_rows(args.pool, args.scores, args.rounds, tok, sessions, limit,
                                                  args.keep, args.margin, args.holdout_share, args.seed)
    del sessions
    model.eval()
    ref = reply_nats(model, [(r["ids"], r["start"]) for r in negs], pad, device)
    for r, x in zip(negs, ref):
        r["ref"] = x
    before = {"held_pick_nats": held_nats(model, held, pad, device),
              "held_flagged_nats": held_nats(model, nheld, pad, device)}
    info = {"stage": "data", **stats, "pick_rows": len(picks), "held_out_picks": len(held), "flagged_rows": len(negs),
            "held_out_flagged": len(nheld), "mean_j17_of_picks": round(mean(r["j17"] for r in picks), 4), **before}
    print(json.dumps(info), flush=True)
    replay = Replay(npk.SESSIONS.parent, tok, limit, args.seed + 1, cache_name="token_cache_tokenizer_nerman.npz")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, fused=device.type == "cuda")
    steps = math.ceil(args.epochs * len(picks) / args.rows)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    rng, nrng = random.Random(args.seed), random.Random(args.seed + 3)
    order = [k for _ in range(math.ceil(args.epochs) + 1) for k in rng.sample(range(len(picks)), len(picks))]
    args.output.mkdir(parents=True, exist_ok=True)
    log, t0, acc = [], time.perf_counter(), np.zeros(4)

    def nll_of(rows):
        ids, mask = batch(rows, pad, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(ids[:, :-1])
        return F.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:], reduction="none"), mask

    for step in range(1, steps + 1):
        chosen = [picks[k] for k in order[(step - 1) * args.rows:step * args.rows]]
        windows = [replay.window() for _ in range(args.replay_rows)]
        nb = nrng.sample(negs, min(args.neg_rows, len(negs))) if args.neg_weight else []
        opt.zero_grad(set_to_none=True)
        p_tok = sum(len(r["ids"]) - r["start"] for r in chosen)
        r_tok = sum(len(w) - h for w, h in windows)
        gl = rl = nl = 0.0
        for k in range(0, len(chosen), args.micro):
            nll, mask = nll_of([(r["ids"], r["start"], len(r["ids"])) for r in chosen[k:k + args.micro]])
            loss = (nll * mask).sum() / p_tok
            loss.backward()
            gl += loss.item()
        for k in range(0, len(windows), max(1, args.micro // 4)):
            nll, mask = nll_of([(w, h, len(w)) for w, h in windows[k:k + max(1, args.micro // 4)]])
            loss = (nll * mask).sum() / r_tok
            loss.backward()
            rl += loss.item()
        for k in range(0, len(nb), args.micro):
            part = nb[k:k + args.micro]
            nll, mask = nll_of([(r["ids"], r["start"], len(r["ids"])) for r in part])
            per = (nll * mask).sum(1) / mask.sum(1)
            refs = torch.tensor([r["ref"] for r in part], device=device)
            loss = args.neg_weight * F.relu(refs + args.neg_margin - per).sum() / len(nb)
            loss.backward()
            nl += loss.item() / args.neg_weight
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        acc += [gl, rl, nl, 1]
        if step % args.log_every == 0 or step == steps:
            el = time.perf_counter() - t0
            log.append({"step": step, "of": steps, "pick_nats": round(acc[0] / acc[3], 4),
                        "replay_nats": round(acc[1] / acc[3], 4), "neg_gap_left": round(acc[2] / acc[3], 4),
                        "seconds": round(el), "eta_min": round(el / step * (steps - step) / 60, 1)})
            print(json.dumps(log[-1]), flush=True)
            acc[:] = 0
    model.eval()
    after = {"held_pick_nats": held_nats(model, held, pad, device),
             "held_flagged_nats": held_nats(model, nheld, pad, device)}
    print(json.dumps({"stage": "after", "before": before, "after": after}), flush=True)
    saved = torch.load(args.init, map_location="cpu", weights_only=False)
    payload = {k: v for k, v in saved.items() if k not in ("state_dict", "run_settings", "optimizer")}
    payload.update(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   bon_distill={"init": str(args.init), "init_step": step0, "steps": steps, "data": info,
                                "before": before, "after": after,
                                **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}})
    lm_train.save_checkpoint(args.output / "model.pt", payload)
    (args.output / "train_log.json").write_text(json.dumps({"data": info, "log": log, "before": before,
                                                             "after": after}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "saved", "model": str(args.output / "model.pt")}), flush=True)


if __name__ == "__main__":
    main()
