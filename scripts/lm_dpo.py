"""DPO on judged reply pairs: raise judged-good replies over judged-bad ones for the same conversation.

Local research only. Pairs come from the self-train rounds (lm_selftrain.py): chosen = a kept
reply (every LLM pass 3, or one 2), rejected = a reply every pass graded 0-1, from the SAME
prompt and of similar length (within max(2, 25%) tokens). Use --balance-lengths to match
the two length distributions exactly. Chosen weights come from train.jsonl (short
reactions already scaled down to the real members' share).

Loss = DPO (beta) on reply tokens only, measured against a frozen copy of the starting
model, plus two anchors that keep it a CCC chat model:
  anchor   next-token loss on the real conversation tokens of the same rows (real text)
  sft      next-token loss on the chosen reply (keeps the chosen reply's probability up)
Bottom layers and embeddings frozen as in the finishing runs.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_dpo.py --init cache/tomcat_lm/prototype_v2/model.pt --output cache/tomcat_lm/sweeps/stage_f/f_dpo
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_selftrain as st
from lm_train import save_checkpoint, sha256_file


def make_pairs(rounds, rng, max_uses=2) -> list[dict]:
    pairs = []
    for name in rounds:
        out = st.round_dir(name)
        kept = {}
        for r in j.read_jsonl(out / "train.jsonl"):
            kept.setdefault(r["id"], []).append(r)
        rejected = {}
        for r in j.read_jsonl(out / "rejected.jsonl"):
            rejected.setdefault(r["id"], []).append(r)
        prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
        for pid, good in kept.items():
            bad = [(b, 0) for b in rejected.get(pid, [])]
            for c in good:
                n = len(c["tokens"])
                close = [k for k, (b, used) in enumerate(bad)
                         if used < max_uses and abs(len(b["tokens"]) - n) <= max(2, 0.25 * n)]
                if not close:
                    continue
                k = min(close, key=lambda k: (abs(len(bad[k][0]["tokens"]) - n), rng.random()))
                b, used = bad[k]
                bad[k] = (b, used + 1)
                pairs.append({"prompt": prompts[pid], "chosen": c["tokens"], "rejected": b["tokens"],
                              "weight": c["weight"]})
    return pairs


def balance_lengths(pairs):
    """Keep exact-length pairs and equally weighted mirrors of each near-length pair."""
    exact = []
    groups = defaultdict(lambda: ([], []))
    for pair in pairs:
        chosen, rejected = len(pair["chosen"]), len(pair["rejected"])
        if chosen == rejected:
            exact.append(pair)
        else:
            groups[tuple(sorted((chosen, rejected)))][int(chosen > rejected)].append(pair)
    for shorter, longer in groups.values():
        for a, b in zip(sorted(shorter, key=lambda p: -p["weight"]), sorted(longer, key=lambda p: -p["weight"])):
            weight = min(a["weight"], b["weight"])
            exact.extend(({**a, "weight": weight}, {**b, "weight": weight}))
    return exact


def length_stats(pairs):
    delta = [len(p["chosen"]) - len(p["rejected"]) for p in pairs]
    weight = sum(p["weight"] for p in pairs)
    return {"pairs": len(pairs), "prompts": len({p["prompt"]["id"] for p in pairs}),
            "equal": sum(d == 0 for d in delta), "chosen_shorter": sum(d < 0 for d in delta),
            "chosen_longer": sum(d > 0 for d in delta), "max_abs_gap": max(map(abs, delta), default=0),
            "weighted_mean_chosen_minus_rejected_tokens": sum(d * p["weight"] for d, p in zip(delta, pairs)) / weight
            if weight else None}


def row(tokenizer, item, reply, limit):
    """(ids, reply start): conversation header + messages + opener + reply, oldest messages dropped to fit."""
    opener = st.opener_tokens(item)
    msgs = list(item["context"])
    while True:
        head = tokenizer.session_tokens({"year": item["year"], "channel": item["channel"], "msgs": msgs}, tags=True)[:-1]
        tokens = head + opener + reply
        if len(tokens) <= limit or len(msgs) <= 1:
            break
        msgs = msgs[1:]
    tokens = tokens[-limit:]
    return [tokenizer.id[t] for t in tokens], len(tokens) - len(reply)


def rows_for_pair(tokenizer, item, chosen, rejected, limit):
    """Fit the shared prompt against the longer reply first, then reuse it verbatim."""
    longest = max((chosen, rejected), key=len)
    ids, start = row(tokenizer, item, longest, limit)
    if start < 4:
        raise ValueError("Reply leaves no room for its conversation opener")
    prefix = ids[:start]
    return tuple((prefix + [tokenizer.id[t] for t in reply], start) for reply in (chosen, rejected))


def token_logps(model, ids):
    """Per-position log p(next token), [B, T-1]."""
    logits = model(ids[:, :-1]).float()
    return torch.gather(logits.log_softmax(-1), 2, ids[:, 1:, None])[..., 0]


def batch_tensors(rows, pad, device):
    width = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    reply = torch.zeros((len(rows), width - 1))
    context = torch.zeros((len(rows), width - 1))
    for i, (r, start) in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        reply[i, start - 1:len(r) - 1] = 1       # targets at positions start.. (the reply and its <eom>)
        context[i, :max(0, start - 4)] = 1       # real conversation targets, before the opener
    return ids.to(device), reply.to(device), context.to(device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", type=Path, default=st.PROTOTYPE)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rounds", nargs="+", default=["round1", "round1b"])
    ap.add_argument("--pairs-file", type=Path, help="Train from explicit weighted prompt/chosen/rejected rows")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--anchor", type=float, default=1.0)
    ap.add_argument("--sft", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32, help="pairs per step")
    ap.add_argument("--freeze-layers", type=int, default=4)
    ap.add_argument("--train-embeddings", action="store_true", help="Train the tied token embeddings as well")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--exclude-prompts", type=Path, help="JSON list of prompt IDs to hold out")
    ap.add_argument("--balance-lengths", action="store_true", help="Give both sides the same weighted token length distribution")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--cuda-memory-fraction", type=float)
    args = ap.parse_args()
    if args.log_every <= 0 or args.batch_size <= 0 or args.epochs <= 0:
        ap.error("log interval, batch size, and epochs must be positive")

    import lm_sample
    from lm_tokenizer import Tokenizer
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tokenizer = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    device = torch.device(args.device)
    if device.type == "cuda" and args.cuda_memory_fraction is not None:
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device_index)
    policy, _ = lm_sample.load_model(args.init, tokenizer, device)
    reference = copy.deepcopy(policy).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    frozen = (() if args.train_embeddings else ("token.",)) + tuple(
        f"blocks.{i}." for i in range(args.freeze_layers))
    for name, p in policy.named_parameters():
        p.requires_grad_(not name.startswith(frozen))
    pad, limit = tokenizer.id["<pad>"], policy.cfg.max_length
    pairs = j.read_jsonl(args.pairs_file) if args.pairs_file else make_pairs(args.rounds, rng)
    original_count = len(pairs)
    if args.exclude_prompts:
        excluded = set(json.loads(args.exclude_prompts.read_text(encoding="utf-8")))
        pairs = [p for p in pairs if p["prompt"]["id"] not in excluded]
    before_balance = length_stats(pairs)
    if args.balance_lengths:
        pairs = balance_lengths(pairs)
    if not pairs:
        raise SystemExit("no pairs")
    info = {"stage": "dataset", "original_pairs": original_count, "held_out_pairs": original_count - before_balance["pairs"],
            "before_balance": before_balance, **length_stats(pairs)}
    print(json.dumps(info), flush=True)
    mean_weight = sum(p["weight"] for p in pairs) / len(pairs)
    encoded = [(*rows_for_pair(tokenizer, p["prompt"], p["chosen"], p["rejected"], limit), p["weight"] / mean_weight)
               for p in pairs]
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr,
                                  weight_decay=0.0, fused=device.type == "cuda")
    samples = max(1, round(args.epochs * len(encoded)))
    steps = math.ceil(samples / args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps,
                                               pct_start=0.1 if steps > 10 else 0.3)
    args.output.mkdir(parents=True, exist_ok=True)
    log, started = [], time.perf_counter()
    order = [index for _ in range(math.ceil(samples / len(encoded))) for index in rng.sample(range(len(encoded)), len(encoded))][:samples]
    interval = torch.zeros(6, device=device)
    interval_pairs = 0
    print(json.dumps({"stage": "training", "step": 0, "of": steps, "samples": samples}), flush=True)
    for step in range(1, steps + 1):
        picked = order[(step - 1) * args.batch_size:step * args.batch_size]
        rows = [encoded[k][0] for k in picked] + [encoded[k][1] for k in picked]
        weight = torch.tensor([encoded[k][2] for k in picked], device=device)
        ids, reply, context = batch_tensors(rows, pad, device)
        n = len(picked)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lp = token_logps(policy, ids)
            with torch.no_grad():
                ref = token_logps(reference, ids)
        seq, ref_seq = (lp * reply).sum(1), (ref * reply).sum(1)
        margin = (seq[:n] - ref_seq[:n]) - (seq[n:] - ref_seq[n:])
        dpo = -(F.logsigmoid(args.beta * margin) * weight).mean()
        anchor = -(lp * context).sum() / context.sum().clamp(min=1)
        sft = -((lp[:n] * reply[:n]).sum(1) / reply[:n].sum(1)).mul(weight).mean()
        loss = dpo + args.anchor * anchor + args.sft * sft
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        sched.step()
        with torch.no_grad():
            interval += torch.stack((dpo, anchor, sft, (margin > 0).float().mean(),
                                     (seq[:n] - ref_seq[:n]).mean(), (seq[n:] - ref_seq[n:]).mean())) * n
        interval_pairs += n
        if step % args.log_every == 0 or step == steps:
            keys = ("dpo", "anchor_nats", "sft_nats", "pair_accuracy", "chosen_logp_change", "rejected_logp_change")
            seconds = time.perf_counter() - started
            entry = {"stage": "training", "step": step, "of": steps,
                     **dict(zip(keys, (round(x, 4) for x in (interval / interval_pairs).tolist()))),
                     "seconds": round(seconds, 2), "pairs_seen": min(step * args.batch_size, samples),
                     "pairs_per_second": round(min(step * args.batch_size, samples) / seconds, 1),
                     "eta_seconds": round(seconds * (steps - step) / step, 1)}
            log.append(entry)
            print(json.dumps(entry), flush=True)
            interval.zero_()
            interval_pairs = 0
    saved = torch.load(args.init, map_location="cpu", weights_only=False)
    payload = {k: v for k, v in saved.items() if k not in ("state_dict", "run_settings", "optimizer")}
    payload.update(state_dict={k: v.detach().cpu() for k, v in policy.state_dict().items()},
                   dpo={**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "pairs": len(pairs),
                        "steps": steps, "init_sha256": sha256_file(args.init), "dataset": info})
    if "config" not in payload:
        payload["config"] = saved["run_settings"]["config"]
    save_checkpoint(args.output / "model.pt", payload)
    (args.output / "dpo_log.json").write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "saved", "model": str(args.output / "model.pt"), "step": steps}), flush=True)


if __name__ == "__main__":
    main()
