"""How much conversation history does the model use?

Held-out (val) messages are scored with their history capped at several sizes,
always inside the model's 512-token window. The same target is scored at every
cap, so the difference between caps is the value of the extra history.

Aggregate numbers only: member text is never printed or written.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_eval_context_curve.py \
        --output cache/tomcat_lm/analysis/context_curve_32k.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

import lm_exact_replies as exact
import lm_sample
import lm_train as lm

CONTEXT = 512
CAPS = (0, 16, 32, 64, 128, 256, 440)
MIN_TARGET, MAX_TARGET = 2, 64
BOOTSTRAP = 2000
SUBSETS = (("all", 0), ("history_ge_440", 440), ("history_ge_128", 128))


def build_prefix(header, bodies, cap):
    """Header plus the most recent whole earlier messages that fit in `cap` tokens.

    `bodies` are the earlier messages of the session, oldest first. Walking back
    from the newest message, the walk stops at the first one that does not fit,
    so the history is always a contiguous run of the most recent messages. The
    header is not counted against the cap. Output is chronological.
    """
    if cap < 0:
        raise ValueError("cap must not be negative")
    chosen, used = [], 0
    for body in reversed(bodies):
        if used + len(body) > cap:
            break
        chosen.append(body)
        used += len(body)
    prefix = list(header)
    for body in reversed(chosen):
        prefix.extend(body)
    return prefix


def sample_targets(dataset, sessions, count, seed):
    """Up to `count` (session, message index) targets, spread over sessions.

    Eligible: the message has an earlier message in its session and 2-64 body
    tokens. Sessions are visited in a seeded random order, one target per
    session per round, so no session dominates the sample.
    """
    rng = random.Random(seed)
    queues = {}
    for n in range(sessions):
        size = dataset.cache.message_count(n)
        bodies = [dataset.body(n, i) for i in range(size)]
        eligible = [i for i in range(1, size) if MIN_TARGET <= len(bodies[i]) <= MAX_TARGET]
        if eligible:
            queues[n] = rng.sample(eligible, len(eligible))
    order = sorted(queues)
    rng.shuffle(order)
    chosen = []
    while len(chosen) < count and any(queues.values()):
        for n in order:
            if queues[n] and len(chosen) < count:
                chosen.append((n, queues[n].pop()))
    return chosen


@torch.inference_mode()
def nll_batch(model, items, pad, device, batch=32):
    """Summed negative log-likelihood (nats) of each (prefix, target) pair.

    Teacher forced. Rows are right-padded; with causal attention the padding
    cannot change the logits at earlier positions.
    """
    order = sorted(range(len(items)), key=lambda k: len(items[k][0]) + len(items[k][1]))
    out = [0.0] * len(items)
    for start in range(0, len(order), batch):
        group = order[start:start + batch]
        longest = max(len(items[k][0]) + len(items[k][1]) - 1 for k in group)
        x = torch.full((len(group), longest), pad, dtype=torch.long)
        for r, k in enumerate(group):
            prefix, target = items[k]
            seq = prefix + target[:-1]
            x[r, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        logits = model(x.to(device)).float()
        for r, k in enumerate(group):
            prefix, target = items[k]
            lg = logits[r, len(prefix) - 1:len(prefix) - 1 + len(target)]
            out[k] = float(F.cross_entropy(lg, torch.tensor(target, device=device), reduction="sum"))
    return out


def curve(rows, nll, caps, mask, seed, resamples=BOOTSTRAP):
    """Nats/token per cap, consecutive improvements and bootstrap intervals.

    `nll[cap]` is an array aligned with `rows`. Improvement from cap a to cap b
    is (nats/token at a) - (nats/token at b): positive means b is better.
    Intervals resample targets with replacement (ratio of totals per resample).
    """
    idx = np.flatnonzero(mask)
    result = {"targets": int(idx.size), "target_tokens": 0, "nats_per_token": {}, "improvements": []}
    if idx.size == 0:
        return result
    tokens = np.array([len(r["target"]) for r in rows], dtype=float)[idx]
    total = tokens.sum()
    result["target_tokens"] = int(total)
    sums = {c: nll[c][idx] for c in caps}
    for c in caps:
        result["nats_per_token"][str(c)] = float(sums[c].sum() / total)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, idx.size, size=(resamples, idx.size))
    draw_tokens = tokens[draws].sum(axis=1)
    for a, b in zip(caps, caps[1:]):
        diff = sums[a] - sums[b]
        boot = diff[draws].sum(axis=1) / draw_tokens
        lo, hi = np.percentile(boot, [2.5, 97.5]) if idx.size > 1 else (None, None)
        result["improvements"].append({
            "from": a, "to": b, "nats_per_token": float(diff.sum() / total),
            "interval_95": None if lo is None else [float(lo), float(hi)]})
    return result


def history_distribution(rows):
    available = np.array([r["available"] for r in rows], dtype=float)
    p25, p50, p75 = np.percentile(available, [25, 50, 75])
    return {"targets": int(available.size), "min": int(available.min()), "p25": float(p25),
            "median": float(p50), "p75": float(p75), "max": int(available.max()),
            "share_at_least": {str(t): float((available >= t).mean()) for t in (64, 128, 256, 440)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=lm.PRIVATE / "trials/exact_fullwindow_learning_curve/model.pt")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--targets", type=int, default=3000)
    ap.add_argument("--caps", type=lambda s: tuple(int(x) for x in s.split(",")), default=CAPS)
    ap.add_argument("--seed", type=int, default=1771)
    ap.add_argument("--source", type=Path, default=lm.PRIVATE / "corpus_with_reply_ids/sessions.jsonl")
    ap.add_argument("--pairs", type=Path, default=lm.PRIVATE / "reply_pairs_v1")
    ap.add_argument("--base-tokenizer", type=Path, default=lm.PRIVATE / "corpus/tokenizer_4000.json")
    ap.add_argument("--artifacts", type=Path, default=lm.PRIVATE / "exact_replies_v1")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = ap.parse_args()
    if not args.output.resolve().is_relative_to(lm.PRIVATE.resolve()) or args.output.exists():
        ap.error("output must be a new file under cache/tomcat_lm")
    caps = tuple(sorted(set(args.caps)))

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = saved.get("config") or saved["run_settings"]["config"]
    data = exact.prepare_data(args.source, args.pairs, args.base_tokenizer, args.artifacts,
                              config["max_length"], saved["reply_format"]["response_reserve"], 64)
    tokenizer, dataset = data["tokenizer"], data["datasets"]["val"]
    device = torch.device(args.device)
    model, step = lm_sample.load_model(args.checkpoint, tokenizer, device)
    pad = tokenizer.id["<pad>"]
    sessions = len(data["index"]["val"])

    chosen = sample_targets(dataset, sessions, args.targets, args.seed)
    rows = []
    for n, i in chosen:
        bodies = [dataset.body(n, j) for j in range(i)]
        rows.append({"session": n, "header": dataset.header(n), "bodies": bodies,
                     "target": dataset.body(n, i), "available": sum(len(b) for b in bodies)})

    nll = {}
    for cap in caps:
        items = []
        for r in rows:
            prefix = build_prefix(r["header"], r["bodies"], cap)
            if len(prefix) + len(r["target"]) > CONTEXT:
                raise ValueError("prefix plus target exceeds the context window")
            items.append((prefix, r["target"]))
        nll[cap] = np.array(nll_batch(model, items, pad, device))
        print(json.dumps({"scored_cap": cap, "targets": len(items)}), flush=True)

    subsets = {}
    for name, threshold in SUBSETS:
        mask = np.array([r["available"] >= threshold for r in rows])
        subsets[name] = {"threshold_available_tokens": threshold,
                         **curve(rows, nll, caps, mask, args.seed)}

    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_step": step, "context": CONTEXT,
        "caps": list(caps), "seed": args.seed, "targets_requested": args.targets,
        "targets_sampled": len(rows), "sessions_in_val": sessions,
        "bootstrap_resamples": BOOTSTRAP,
        "definitions": {
            "prefix": "session header + most recent whole earlier messages within cap, oldest first",
            "stop_rule": "walk back from newest; stop at first message that does not fit",
            "nats_per_token": "sum of target NLL / sum of target body tokens (body = speaker through end-of-message)",
            "improvement": "nats/token at the smaller cap minus nats/token at the larger cap; positive = more history helps",
            "interval": "95% percentile bootstrap over targets, 2000 resamples, numpy default_rng(seed)"},
        "history_tokens_available": history_distribution(rows),
        "subsets": subsets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
