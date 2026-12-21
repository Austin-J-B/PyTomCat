"""Does the model use the conversation? An automatic test on real held-out replies.

Each real reply is scored after its own conversation, after other replies'
conversations (swaps), with the replied-to message blanked, and with no
conversation at all. If the model reads the conversation, the reply is more
likely after its own. Aggregate numbers only; no member text is written.

    python scripts/lm_eval_context_swap.py --output cache/tomcat_lm/trials/context_swap.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

import lm_exact_replies as exact
import lm_sample
import lm_train as lm

BUCKETS = ((1, 4), (5, 12), (13, 32), (33, 10 ** 9))


@torch.inference_mode()
def nll(model, prefix, target, device):
    """Summed negative log-likelihood (nats) of target token ids after prefix ids."""
    x = torch.tensor([prefix + target[:-1]], dtype=torch.long, device=device)
    logits = model(x)[0, len(prefix) - 1:].float()
    return float(F.cross_entropy(logits, torch.tensor(target, device=device), reduction="sum"))


def choose_swaps(refs, swaps, seed, channel_of=None):
    """For each reply, the indices of `swaps` replies from other conversations.

    With `channel_of` (a function of a reference), swaps come from the same
    channel when it has at least `swaps` other conversations, else from any
    other conversation.
    """
    rng, chosen = random.Random(seed), []
    for ref in refs:
        others = [i for i, r in enumerate(refs) if r.session != ref.session]
        if channel_of is not None:
            same = [i for i in others if channel_of(refs[i]) == channel_of(ref)]
            if len(same) >= swaps:
                others = same
        chosen.append(rng.sample(others, min(swaps, len(others))))
    return chosen


def same_channel_fallbacks(refs, swaps, channel_of):
    """Replies whose channel has fewer than `swaps` other conversations."""
    channels = collections.Counter(channel_of(r) for r in refs)
    sessions = collections.Counter((channel_of(r), r.session) for r in refs)
    return sum(channels[channel_of(r)] - sessions[(channel_of(r), r.session)] < swaps for r in refs)


def score_events(model, dataset, refs, chosen, device):
    examples = [dataset.example(ref) for ref in refs]
    events = []
    for ref, ex, picks in zip(refs, examples, chosen):
        prefix, target = ex["prefix"], ex["target"]
        blank = dataset.example(ref, remove_parent_content=True)["prefix"]
        events.append({
            "targets": len(target),
            "true": nll(model, prefix, target, device),
            "swap": [nll(model, examples[i]["prefix"], target, device) for i in picks],
            "parent_removed": nll(model, blank, target, device),
            "no_context": nll(model, dataset.header(ref.session) + [prefix[-3]], target, device)})
    return events


def _lift(rows, key):
    tokens = sum(r["targets"] for r in rows)
    other = sum(sum(r[key]) / len(r[key]) if key == "swap" else r[key] for r in rows)
    return (other - sum(r["true"] for r in rows)) / tokens


def _wins(rows):
    pairs = [(r["true"], s) for r in rows for s in r["swap"]]
    return sum(1.0 if t < s else 0.5 if t == s else 0.0 for t, s in pairs) / len(pairs)


def summarise(events, seed=0, resamples=2000):
    tokens = sum(r["targets"] for r in events)
    rng = random.Random(seed)
    out = {"events": len(events), "target_tokens": tokens,
           "nats_per_token": {"true": sum(r["true"] for r in events) / tokens,
                              **{k: _lift(events, k) + sum(r["true"] for r in events) / tokens
                                 for k in ("swap", "parent_removed", "no_context")}}}
    draws = [[events[rng.randrange(len(events))] for _ in events] for _ in range(resamples)]
    for name, key in (("swap_lift", "swap"), ("parent_lift", "parent_removed"),
                      ("no_context_lift", "no_context")):
        values = sorted(_lift(d, key) for d in draws)
        out[name] = {"nats_per_token": _lift(events, key),
                     "interval_95": [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]]
                     if values else None}
    out["swap_win_rate"] = _wins(events)
    out["event_win_rate"] = sum(r["true"] < sum(r["swap"]) / len(r["swap"]) for r in events) / len(events)
    out["by_reply_length"] = {}
    for low, high in BUCKETS:
        rows = [r for r in events if low <= r["targets"] <= high]
        if rows:
            out["by_reply_length"][f"{low}-{high}" if high < 10 ** 9 else f"{low}+"] = {
                "events": len(rows), "swap_lift": _lift(rows, "swap"), "swap_win_rate": _wins(rows)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, action="append",
                    help="repeatable; default is the 32k exact-reply model")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=lm.PRIVATE / "corpus_with_reply_ids/sessions.jsonl")
    ap.add_argument("--pairs", type=Path, default=lm.PRIVATE / "reply_pairs_v1")
    ap.add_argument("--base-tokenizer", type=Path, default=lm.PRIVATE / "corpus/tokenizer_4000.json")
    ap.add_argument("--artifacts", type=Path, default=lm.PRIVATE / "exact_replies_v1")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N replies (0 = all)")
    ap.add_argument("--swaps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1771)
    ap.add_argument("--same-channel", action="store_true",
                    help="swap only with replies from another conversation in the same channel")
    args = ap.parse_args()
    checkpoints = args.checkpoint or [lm.PRIVATE / "trials/exact_fullwindow_learning_curve/model.pt"]
    if not args.output.resolve().is_relative_to(lm.PRIVATE.resolve()) or args.output.exists():
        ap.error("output must be a new file under cache/tomcat_lm")
    if args.swaps < 1:
        ap.error("need at least one swap")
    saved = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
    config = saved.get("config") or saved["run_settings"]["config"]
    data = exact.prepare_data(args.source, args.pairs, args.base_tokenizer, args.artifacts,
                              config["max_length"], saved["reply_format"]["response_reserve"], 64)
    dataset, device = data["datasets"]["val"], torch.device(args.device)
    refs = dataset.references[:args.limit] if args.limit else dataset.references
    channel_of = (lambda r: dataset.cache.channels[r.session]) if args.same_channel else None
    chosen = choose_swaps(refs, args.swaps, args.seed, channel_of)
    report = {"seed": args.seed, "swaps": args.swaps, "same_channel": args.same_channel,
              "same_channel_fallback_replies": same_channel_fallbacks(refs, args.swaps, channel_of)
              if args.same_channel else 0, "chance_win_rate": 0.5, "checkpoints": {}}
    for path in checkpoints:
        model, step = lm_sample.load_model(path, data["tokenizer"], device)
        summary = summarise(score_events(model, dataset, refs, chosen, device), args.seed)
        report["checkpoints"][str(path)] = {"step": step, "sha256": lm.sha256_file(path), **summary}
        del model
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
