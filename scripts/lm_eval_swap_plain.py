"""Does the model use the conversation? Plain corpus_v2 format, held-out validation.

Targets are chat messages from validation sessions that have at least 3 earlier
messages in their session and are scored (not bot commands or placeholder-only
messages, as lm_train.non_chat_positions masks them). For each target, the summed
NLL in nats of the message's tokens after its speaker slot, through the
end-of-message token, is computed under:

  true      its own conversation: session header plus the most recent whole
            earlier messages that fit in the model context
  swap      the conversations of 4 other targets from other sessions, fitted to
            this target's budget, under this target's own header and speaker slot
  none      header and speaker slot only
  parent    its own conversation with only the immediately preceding message removed

Lift is the nats/token saved by the real conversation: (alternative - true) summed
over targets, divided by target tokens. Positive means the conversation helps.
Pairwise win rate is how often the true conversation beats a swapped one (chance 0.5;
exact ties count half). Aggregate numbers only; no member text is printed or written.

Speaker slots are per session: <s1>..<s8> are numbered within one conversation, so
<s3> in one session is not the same person as <s3> in another. A swapped conversation
brings its own slot numbers and reply targets. The target keeps its own speaker
slot token in every condition, and its own header (year, channel). A swap can
change whether the target's slot already appears in the context, which the model
may use, so the report includes speaker_slot_overlap as a diagnostic.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_eval_swap_plain.py \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c01_w80_l3/model_best.pt \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c03_w192_l4/model_best.pt \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c05_w320_l6/model_best.pt \
        --output cache/tomcat_lm/analysis/swap_plain_stage_c.json
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

import lm_eval_context_curve as curve
import lm_eval_context_swap as swap
import lm_sample
import lm_train as lm
from lm_tokenizer import Tokenizer

MIN_EARLIER = 3
SWAPS = 4
SEED = 1771
RESAMPLES = 2000
CHANCE = 0.5
BUCKETS = ((1, 4), (5, 12), (13, 32), (33, 10 ** 9))


class Target(NamedTuple):
    session: int      # session number among the validation sessions (identity for swaps)
    index: int        # message position in its session, 0-based
    header: list      # ids of the year and channel header
    speaker: int      # the target's own speaker slot id
    tokens: list      # ids after the speaker slot, through the end-of-message token
    prior: list       # earlier messages, oldest first, each a list of ids (speaker slot first)


def message_ids(tokenizer, row, msg):
    """One message's ids, speaker slot first and end marker last, without header or end-of-session."""
    head = len(tokenizer.session_tokens({"year": row["year"], "channel": row["channel"], "msgs": []},
                                        tags=False)) - 1
    tokens = tokenizer.session_tokens({"year": row["year"], "channel": row["channel"], "msgs": [msg]},
                                      tags=False)
    return [tokenizer.id[t] for t in tokens[head:-1]]


def plan_session(row, tokenizer, slot_ids, context):
    """Header, per-message ids, and the indices of the scored target messages in one session."""
    header = lm.ids_for_session(tokenizer, {"year": row["year"], "channel": row["channel"], "msgs": []}, True)[:-1]
    msgs = [message_ids(tokenizer, row, m) for m in row["msgs"]]
    full = header + [t for m in msgs for t in m] + [tokenizer.id["<eos>"]]
    masked = lm.non_chat_positions(full, tokenizer, slot_ids, placeholders=True)
    eligible, position = [], len(header)
    for i, m in enumerate(msgs):
        # The target's tokens are m[1:]; the header and target must fit the context.
        if i >= MIN_EARLIER and len(m) > 1 and position + 1 not in masked and len(header) + len(m) - 1 <= context:
            eligible.append(i)
        position += len(m)
    return header, msgs, eligible


def build_target(session, header, msgs, i, context):
    """Target i with enough earlier messages to fill any budget (about two context lengths)."""
    low, total = i, 0
    while low > 0 and total <= 2 * (context + 2):
        low -= 1
        total += len(msgs[low])
    return Target(session, i, header, msgs[i][0], msgs[i][1:], msgs[low:i])


def prepare(corpus_dir, tokenizer, context, limit, seed):
    """Validation targets, sampled as lm_eval_context_curve.sample_targets does.

    One target per session per round, sessions in seeded order, so no session
    dominates. limit=0 takes every eligible target. Returns (targets, sessions, eligible).
    """
    sessions_path = corpus_dir / "sessions.jsonl"
    index, _ = lm.index_sessions(sessions_path)
    entries = index.get("val", [])
    slot_ids = [tokenizer.id[s] for s in lm.SPEAKERS if s in tokenizer.id]
    eligible = {}
    with sessions_path.open("rb") as fh:
        for n, (_, offset) in enumerate(entries):
            fh.seek(offset)
            found = plan_session(json.loads(fh.readline()), tokenizer, slot_ids, context)[2]
            if found:
                eligible[n] = found
    rng = random.Random(seed)
    queues = {n: rng.sample(v, len(v)) for n, v in sorted(eligible.items())}
    order = sorted(queues)
    rng.shuffle(order)
    picked = []
    while any(queues.values()) and not (limit and len(picked) >= limit):
        for n in order:
            if queues[n] and not (limit and len(picked) >= limit):
                picked.append((n, queues[n].pop()))
    wanted = collections.defaultdict(list)
    for n, i in picked:
        wanted[n].append(i)
    built = {}
    with sessions_path.open("rb") as fh:
        for n in sorted(wanted):
            fh.seek(entries[n][1])
            header, msgs, _ = plan_session(json.loads(fh.readline()), tokenizer, slot_ids, context)
            for i in wanted[n]:
                built[(n, i)] = build_target(n, header, msgs, i, context)
    return [built[p] for p in picked], len(eligible), sum(len(v) for v in eligible.values())


def fitted(bodies, budget):
    """The most recent whole messages within `budget` tokens, oldest first.

    Walks back from the newest message and stops at the first that does not fit,
    the same rule as lm_eval_context_curve.build_prefix.
    """
    chosen, used = [], 0
    for body in reversed(bodies):
        if used + len(body) > budget:
            break
        chosen.append(body)
        used += len(body)
    return list(reversed(chosen))


def conversation(header, bodies, budget, speaker):
    """Header, the fitted earlier messages, then the target's speaker slot."""
    chosen = fitted(bodies, budget)
    return header + [t for m in chosen for t in m] + [speaker], chosen


def score(model, targets, tokenizer, device, seed):
    """Per-target arrays of nats under each condition, and win/overlap diagnostics."""
    context = model.cfg.max_length
    pad = tokenizer.id["<pad>"]
    picks = swap.choose_swaps(targets, SWAPS, seed)
    items, seen_own, seen_swap = [], [], []
    for t, donors in zip(targets, picks):
        if len(donors) != SWAPS:
            raise ValueError("need at least SWAPS+1 sessions to swap conversations")
        budget = context - len(t.header) - len(t.tokens)
        own, chosen = conversation(t.header, t.prior, budget, t.speaker)
        parent, _ = conversation(t.header, t.prior[:-1], budget, t.speaker)
        none = t.header + [t.speaker]
        block, overlap = [own, parent, none], []
        seen_own.append(any(m[0] == t.speaker for m in chosen))
        for d in donors:
            prefix, chosen_d = conversation(t.header, targets[d].prior, budget, t.speaker)
            block.append(prefix)
            overlap.append(any(m[0] == t.speaker for m in chosen_d))
        seen_swap.append(sum(overlap) / SWAPS)
        items.extend((prefix, t.tokens) for prefix in block)
    values = np.array(curve.nll_batch(model, items, pad, device)).reshape(len(targets), 3 + SWAPS)
    swaps = values[:, 3:]
    tokens = np.array([len(t.tokens) for t in targets], dtype=float)
    true = values[:, 0]
    wins = ((true[:, None] < swaps) + 0.5 * (true[:, None] == swaps)).mean(axis=1)
    return {"tokens": tokens, "true": true, "parent": values[:, 1], "none": values[:, 2],
            "swap_mean": swaps.mean(axis=1), "wins": wins,
            "own_slot_seen": np.array(seen_own, dtype=float), "swap_slot_seen": np.array(seen_swap)}


def draws_for(n, seed):
    return np.random.default_rng(seed).integers(0, n, size=(RESAMPLES, n))


def _interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def lift_block(gap, tokens, draws):
    """Nats/token lift: sum of gaps over sum of tokens, with a bootstrap over targets."""
    point = float(gap.sum() / tokens.sum())
    boot = gap[draws].sum(axis=1) / tokens[draws].sum(axis=1)
    return {"nats_per_token": point, "interval_95": _interval(boot)}


def summarise(a, seed=SEED):
    """Aggregate block for all targets and for each target-length bucket."""
    gaps = {"swap": a["swap_mean"] - a["true"], "no_context": a["none"] - a["true"],
            "previous_removed": a["parent"] - a["true"]}

    def block(mask):
        tokens, draws = a["tokens"][mask], draws_for(int(mask.sum()), seed)
        wins = a["wins"][mask]
        return {"targets": int(mask.sum()), "target_tokens": int(tokens.sum()),
                "lift": {k: lift_block(g[mask], tokens, draws) for k, g in gaps.items()},
                "pairwise_win_rate": {"point": float(wins.mean()),
                                      "interval_95": _interval(wins[draws].mean(axis=1))}}

    everything = np.ones(len(a["tokens"]), dtype=bool)
    report = block(everything)
    tokens = a["tokens"]
    report["by_target_length"] = {}
    for name_low, name_high in BUCKETS:
        mask = (tokens >= name_low) & (tokens <= name_high)
        if mask.any():
            label = f"{name_low}-{name_high}" if name_high < 10 ** 9 else f"{name_low}+"
            report["by_target_length"][label] = block(mask)
    report["nats_per_token"] = {
        "true": float(a["true"].sum() / tokens.sum()), "swap": float(a["swap_mean"].sum() / tokens.sum()),
        "no_context": float(a["none"].sum() / tokens.sum()),
        "previous_removed": float(a["parent"].sum() / tokens.sum())}
    report["speaker_slot_overlap"] = {"own_context_has_target_speaker_slot": float(a["own_slot_seen"].mean()),
                                      "swapped_context_has_target_speaker_slot": float(a["swap_slot_seen"].mean())}
    return report


def verdict(interval, name_a, name_b):
    """A paired difference of swap lift: A if its 95% interval is above 0, B if below, else cannot tell."""
    lo, hi = interval
    if lo > 0:
        return f"{name_a} uses the conversation more"
    if hi < 0:
        return f"{name_b} uses the conversation more"
    return "cannot tell"


def compare(name_a, a, name_b, b, seed=SEED):
    """Paired difference of swap lift (A minus B) over the same targets, with a bootstrap."""
    diff = (a["swap_mean"] - a["true"]) - (b["swap_mean"] - b["true"])
    draws = draws_for(len(diff), seed)
    point = float(diff.sum() / a["tokens"].sum())
    interval = _interval(diff[draws].sum(axis=1) / a["tokens"][draws].sum(axis=1))
    return {"A": name_a, "B": name_b, "targets": int(len(diff)),
            "swap_lift_A_minus_B_nats_per_token": point, "interval_95": interval,
            "verdict": verdict(interval, name_a, name_b)}


def evaluate(model, tokenizer, corpus_dir, device, limit, seed):
    """Importable entry point: the swap summary for one model, plain numbers and lists only."""
    targets, _, _ = prepare(Path(corpus_dir), tokenizer, model.cfg.max_length, limit, seed)
    if not targets:
        raise ValueError("no eligible validation targets")
    return summarise(score(model, targets, tokenizer, device, seed), seed)


def checkpoint_name(path: Path) -> str:
    return path.parent.name if path.suffix == ".pt" else path.name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, action="append", required=True)
    ap.add_argument("--corpus-dir", type=Path, default=lm.PRIVATE / "corpus_v2")
    ap.add_argument("--tokenizer", type=Path, default=None, help="default: <corpus-dir>/tokenizer_6000.json")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--limit", type=int, default=1500, help="target messages (0 = every eligible one)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if not args.output.resolve().is_relative_to(lm.PRIVATE.resolve()) or args.output.exists():
        ap.error("output must be a new file under cache/tomcat_lm")
    names = [checkpoint_name(p) for p in args.checkpoint]
    if len(set(names)) != len(names):
        ap.error("checkpoint names must be distinct (parent directory names)")
    tokenizer = Tokenizer.load(args.tokenizer or args.corpus_dir / "tokenizer_6000.json")
    device = torch.device(args.device)

    targets = eligible_sessions = eligible_messages = None
    results, arrays = {}, {}
    for name, path in zip(names, args.checkpoint):
        model, step = lm_sample.load_model(path, tokenizer, device)
        if targets is None:
            targets, eligible_sessions, eligible_messages = prepare(
                args.corpus_dir, tokenizer, model.cfg.max_length, args.limit, args.seed)
            if not targets:
                raise SystemExit("no eligible validation targets")
        arrays[name] = score(model, targets, tokenizer, device, args.seed)
        results[name] = {"step": step, "sha256": lm.sha256_file(path), "context": model.cfg.max_length,
                         **summarise(arrays[name], args.seed)}
        print(f"{name}: swap lift {results[name]['lift']['swap']['nats_per_token']:.4f} nats/token, "
              f"win rate {results[name]['pairwise_win_rate']['point']:.3f} over {len(targets)} targets", flush=True)
        del model
    pairs = [compare(a, arrays[a], b, arrays[b], args.seed) for a in names for b in names if names.index(a) < names.index(b)]
    report = {
        "corpus_dir": str(args.corpus_dir), "tokenizer": str(args.tokenizer or args.corpus_dir / "tokenizer_6000.json"),
        "split": "val", "seed": args.seed, "limit": args.limit, "targets": len(targets),
        "eligible_sessions": eligible_sessions, "eligible_messages": eligible_messages,
        "swaps": SWAPS, "min_earlier_messages": MIN_EARLIER, "chance_win_rate": CHANCE,
        "bootstrap_resamples": RESAMPLES,
        "definitions": {
            "true": "own conversation: header plus most recent whole earlier messages that fit the context",
            "swap": "conversations of 4 other targets from other sessions, fitted to this target's budget, under its own header and speaker slot",
            "no_context": "header and speaker slot only",
            "previous_removed": "own conversation with only the immediately preceding message removed, then refitted",
            "scored tokens": "message tokens after the speaker slot, through the end-of-message token",
            "lift": "(alternative minus true) nats summed over targets / target tokens; positive = conversation helps",
            "pairwise_win_rate": "fraction of (target, swap) pairs where the true conversation scores lower; ties count 0.5",
            "interval_95": "percentile bootstrap over targets, 2000 resamples, numpy default_rng(seed)",
            "speaker_slots": "slots are numbered per session; swaps bring the donor's slot numbers, the target keeps its own speaker token and header"},
        "checkpoints": results, "pairs": pairs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for p in pairs:
        print(f"{p['A']} - {p['B']}: swap lift {p['swap_lift_A_minus_B_nats_per_token']:+.4f} "
              f"[{p['interval_95'][0]:+.4f}, {p['interval_95'][1]:+.4f}] -> {p['verdict']}")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
