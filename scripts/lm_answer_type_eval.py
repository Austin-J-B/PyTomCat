"""Compare first replies to held-out questions, preserving a blind human review."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import torch

import lm_judge as corpus
from lm_refine_eval import measure, paired_summary
from lm_reply_grounding import GroundingChecker
from lm_tokenizer import Tokenizer
from lm_train import sha256_file
import lm_understanding_checks as understanding


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def answer_type_summary(rows, seed):
    before = [row["baseline"]["matches_type"] for row in rows]
    after = [row["candidate"]["matches_type"] for row in rows]
    return {
        "questions": len(rows),
        "baseline_matches": sum(before),
        "candidate_matches": sum(after),
        "gained": sum(b and not a for a, b in zip(before, after, strict=True)),
        "lost": sum(a and not b for a, b in zip(before, after, strict=True)),
        **paired_summary(before, after, seed),
    }


def save_blind_review(rows, output, seed):
    rng = random.Random(seed)
    order = list(rows)
    rng.shuffle(order)
    left = ["candidate"] * (len(rows) // 2) + ["baseline"] * (len(rows) - len(rows) // 2)
    rng.shuffle(left)
    cards, key = [], []
    for number, (row, side_a) in enumerate(zip(order, left, strict=True), 1):
        side_b = "candidate" if side_a == "baseline" else "baseline"
        cards.append({"card": number, "message": row["question"], "a": row[side_a]["text"],
                      "b": row[side_b]["text"]})
        key.append({"card": number, "id": row["id"], "a": side_a, "b": side_b})
    blind = output.with_name(output.stem + "_blind.json")
    write_json(blind, cards)
    write_json(output.with_name(output.stem + "_key.json"), key)
    return blind


def main():
    from lm_typed_questions import matches_answer_type

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline", "candidate", "panel", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=78392)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--human-pairs", type=Path,
                        default=corpus.SWEEPS / "stage_g/refine_20261118/data/heldout.jsonl")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.45, 0)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    prompts = corpus.read_jsonl(args.panel)
    if not prompts or len({row["id"] for row in prompts}) != len(prompts):
        raise ValueError("Evaluation requires a nonempty panel with distinct prompt IDs.")
    tokenizer = Tokenizer.load(corpus.CORPUS / "tokenizer_6000.json")
    rows = [{"id": p["id"], "question": p["context"][p["parent"]]["text"], "answer_type": p["answer_type"],
             "member": p["real"]} for p in prompts]
    checkpoints = {}
    for role, path in (("baseline", args.baseline), ("candidate", args.candidate)):
        checkpoints[role] = {"path": str(path), "sha256": sha256_file(path)}
        replies, _ = measure(path, tokenizer, prompts, [], device, args.seed)
        for row, text in zip(rows, replies, strict=True):
            row[role] = {"text": text, "matches_type": bool(text and matches_answer_type(
                row["answer_type"], row["question"], text))}
        print(f"Sampled {len(rows)} first answers from {role}.", flush=True)
    # Independent of the answer-type rule. Only the original context supplies evidence.
    checker = GroundingChecker(device)
    grounding = {}
    for role in checkpoints:
        assessments = checker.score([(item, row[role]["text"]) for item, row in zip(prompts, rows, strict=True)])
        for row, result in zip(rows, assessments, strict=True):
            row[role]["grounding"] = result["status"] if row[role]["text"] else "empty"
        grounding[role] = dict(Counter(row[role]["grounding"] for row in rows))
    del checker
    if device.type == "cuda":
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    blind = save_blind_review(rows, args.output, args.seed + 1)
    overall = answer_type_summary(rows, args.seed)
    human_pairs = corpus.read_jsonl(args.human_pairs)
    if not human_pairs or len({pair["prompt"]["id"] for pair in human_pairs}) != len(human_pairs):
        raise ValueError("Expected distinct held-out human preference pairs.")
    diagnostics = {}
    for role, path in (("baseline", args.baseline), ("candidate", args.candidate)):
        diagnostics[role] = understanding.evaluate(path, tokenizer, prompts, human_pairs, device, args.seed)
        diagnostics[role]["first_reply_lengths"] = understanding.reply_lengths([row[role]["text"] for row in rows])
        print(f"Checked message fit and {len(human_pairs)} human preferences for {role}.", flush=True)
    report = {"models": checkpoints, "panel": str(args.panel), "panel_sha256": sha256_file(args.panel),
              "human_preference_panel": str(args.human_pairs),
              "human_preference_panel_sha256": sha256_file(args.human_pairs),
              "sampling": {"seed": args.seed, "responses_per_model_per_question": 1, "max_tokens": 64,
                           "temperature": .8, "top_p": .95},
              "answer_type": overall, "by_type": {
                  kind: answer_type_summary([row for row in rows if row["answer_type"] == kind], args.seed)
                  for kind in sorted({r["answer_type"] for r in rows})},
              "identical_replies": sum(row["baseline"]["text"] == row["candidate"]["text"] for row in rows),
              "context_grounding": grounding, "understanding_diagnostics": diagnostics,
              "blind_cards": str(blind), "rows": rows}
    write_json(args.output, report)
    print(json.dumps(overall), flush=True)


if __name__ == "__main__":
    main()
