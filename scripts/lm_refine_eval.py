"""Compare first replies on validation conversations and margins on reserved human votes."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import fmean

import torch

import lm_dpo as dpo
import lm_judge as j
import lm_reply_judge_v3 as v3
import lm_sample
import lm_selftrain as st
from lm_tokenizer import Tokenizer


def validation_prompts(count, seed, offset):
    folder = st.round_dir("finishing_eval_20261118")
    manifest = json.loads((folder / "prompt_manifest.json").read_text(encoding="utf-8"))
    if manifest["split"] != "val":
        raise ValueError("First-reply evaluation requires a validation split.")
    items = j.read_jsonl(folder / "prompts.jsonl")
    random.Random(seed).shuffle(items)
    distinct = {}
    for item in items:
        if any(m.get("img") or m.get("photo") for m in item["context"]):
            continue
        distinct.setdefault(item["id"].rsplit(":", 1)[0], item)
    selected = list(distinct.values())[offset:offset + count]
    if len(selected) != count or count < 2:
        raise ValueError(f"Requested {count} conversations at offset {offset} from {len(distinct)}.")
    return selected


@torch.inference_mode()
def measure(path, tokenizer, prompts, pairs, device, seed):
    model, _ = lm_sample.load_model(path, tokenizer, device)
    banned = lm_sample.banned_ids(tokenizer)
    replies = []
    for i, item in enumerate(prompts):
        session = {"year": item["year"], "channel": item["channel"], "msgs": item["context"]}
        opener = [f"<s{item['speaker']}>", "<re>", f"<s{item['re']}>"]
        prefix = tokenizer.session_tokens(session, tags=True)[:-1] + opener
        rng = torch.Generator(device=device).manual_seed(seed + i)
        tokens, = lm_sample.generate_replies(model, tokenizer, prefix, 1, 64, .8, .95, banned, rng)
        replies.append(st.reply_text(tokenizer, opener, tokens) if tokens else "")

    margins = []
    for start in range(0, len(pairs), 16):
        batch = pairs[start:start + 16]
        rows = [dpo.rows_for_pair(tokenizer, p["prompt"], p["chosen"], p["rejected"],
                                  model.cfg.max_length) for p in batch]
        chosen, rejected = zip(*rows)
        ids, mask, _ = dpo.batch_tensors(chosen + rejected, tokenizer.id["<pad>"], device)
        chosen_lp, rejected_lp = (dpo.token_logps(model, ids) * mask).sum(dim=1).chunk(2)
        margins.extend((chosen_lp - rejected_lp).tolist())
    return replies, margins


def score_replies(judge, prompts, replies):
    rows = [(p, r) for p, r in zip(prompts, replies, strict=True) if r]
    scored = iter(judge.score(rows) if rows else [])
    missing = {"voice": 0., "coherence": 0., "base_v2": 0., "grounding": {"status": "empty"}}
    return [next(scored) if reply else missing for reply in replies]


def paired_summary(before, after, seed):
    delta = [b - a for a, b in zip(before, after, strict=True)]
    rng = random.Random(seed)
    estimates = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(2000))
    return {"baseline": fmean(before), "candidate": fmean(after), "delta": fmean(delta),
            "paired_bootstrap_95": [estimates[49], estimates[1949]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline", "candidate", "pairs", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=193981)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.45, 0)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tokenizer = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    prompts = validation_prompts(args.count, args.seed, args.offset)
    pairs = j.read_jsonl(args.pairs)
    if not pairs or len({row["prompt"]["id"] for row in pairs}) != len(pairs):
        raise ValueError("Expected one held-out decisive human vote per distinct prompt.")
    output = {}
    for key, path in (("baseline", args.baseline), ("candidate", args.candidate)):
        output[key] = measure(path, tokenizer, prompts, pairs, device, args.seed + args.offset)
        print(f"Evaluated {key} on {len(prompts)} first replies and {len(pairs)} votes.", flush=True)
    judge = v3.Judge(v3.OUT, device)
    replies_a, margins_a = output["baseline"]
    replies_b, margins_b = output["candidate"]
    scores_a = score_replies(judge, prompts, replies_a)
    scores_b = score_replies(judge, prompts, replies_b)
    metrics = {}
    for axis in ("coherence", "voice", "base_v2"):
        metrics[axis] = paired_summary([s[axis] for s in scores_a], [s[axis] for s in scores_b], args.seed)
    metrics["human_margin"] = paired_summary(margins_a, margins_b, args.seed)
    metrics["human_preferred"] = paired_summary([x > 0 for x in margins_a], [x > 0 for x in margins_b], args.seed)
    labels_a = [s["grounding"]["status"] for s in scores_a]
    labels_b = [s["grounding"]["status"] for s in scores_b]
    metrics["contradicted"] = paired_summary([s == "contradicted" for s in labels_a],
                                              [s == "contradicted" for s in labels_b], args.seed)
    reasons = []
    if metrics["coherence"]["paired_bootstrap_95"][0] <= 0:
        reasons.append("First-reply coherence gain is inconclusive or negative.")
    for axis in ("voice", "base_v2", "human_margin"):
        if metrics[axis]["paired_bootstrap_95"][1] < 0:
            reasons.append(f"{axis} regressed on paired evaluation.")
    if sum(x > 0 for x in margins_b) < sum(x > 0 for x in margins_a):
        reasons.append("Candidate preferred fewer human-chosen replies.")
    if labels_b.count("contradicted") > labels_a.count("contradicted"):
        reasons.append("Candidate produced more evidence contradictions.")
    if replies_b.count("") > replies_a.count(""):
        reasons.append("Candidate produced fewer complete replies.")
    report = {"baseline": str(args.baseline), "candidate": str(args.candidate), "seed": args.seed,
              "first_attempts": len(prompts), "held_out_votes": len(pairs), "metrics": metrics,
              "human_preferred_counts": [sum(x > 0 for x in margins) for margins in (margins_a, margins_b)],
              "human_margins_improved": sum(b > a for a, b in zip(margins_a, margins_b)),
              "grounding_status": {"baseline": Counter(labels_a), "candidate": Counter(labels_b)},
              "may_progress": not reasons, "decision_reasons": reasons,
              "first_replies": [{"item": item, "baseline": a, "candidate": b, "baseline_scores": sa,
                                 "candidate_scores": sb} for item, a, b, sa, sb in
                                zip(prompts, replies_a, replies_b, scores_a, scores_b, strict=True)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temp.replace(args.output)
    print(json.dumps({"may_progress": report["may_progress"], "reasons": reasons}), flush=True)


if __name__ == "__main__":
    main()
