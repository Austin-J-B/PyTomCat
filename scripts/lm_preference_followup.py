"""Prepare and run preference training after the active deep retrain finishes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import lm_dpo as dpo
import lm_judge as corpus
import lm_refine_pairs as human
import lm_selftrain as selftrain


ROOT = corpus.SWEEPS / "stage_g"
DEEP = ROOT / "refine_deep10_20261118"
HUMAN = ROOT / "refine_20261118/data"
PANEL = ROOT / "refine_answer_type_20261118/data/eval.jsonl"
OTHER_PANEL = ROOT / "refine_question_lr_20261118/panel.jsonl"
GOLD = corpus.PRIVATE / "judge_gold/heldout_prompts.json"
SCRIPTS = Path(__file__).resolve().parent


def message(item):
    return human.normalize(item["context"][item["parent"]]["text"])


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def prepare(output):
    human_test = corpus.read_jsonl(HUMAN / "heldout.jsonl")
    reserved = corpus.read_jsonl(PANEL) + corpus.read_jsonl(OTHER_PANEL)
    blocked_messages = {message(item) for item in reserved}
    blocked_messages.update(message(row["prompt"]) for row in human_test)
    blocked_ids = set(json.loads(GOLD.read_text(encoding="utf-8")))
    blocked_ids.update(row["prompt"]["id"] for row in human_test)
    blocked_ids.update(item["id"] for item in reserved)
    for path in (corpus.PRIVATE / "selftrain").glob("ab_judge_benchmark_*/prompts.jsonl"):
        for item in corpus.read_jsonl(path):
            blocked_ids.add(item["id"])
            blocked_messages.add(message(item))

    def allowed(pair):
        return pair["prompt"]["id"] not in blocked_ids and message(pair["prompt"]) not in blocked_messages

    raw_paid = dpo.make_pairs(["round1", "round1b"], random.Random(181126))
    paid = dpo.balance_lengths([pair for pair in raw_paid if allowed(pair)])
    eligible_human = [pair for pair in corpus.read_jsonl(HUMAN / "train.jsonl") if allowed(pair)]
    human_pairs = human.balance_training(eligible_human)
    # Give the small set of personal preferences a visible influence without
    # changing the length balance within that set.
    for pair in human_pairs:
        pair["weight"] *= 4.0
    if not paid or not human_pairs:
        raise ValueError("Missing paid or human preference training data after exclusions")
    combined = paid + human_pairs
    random.Random(181126).shuffle(combined)
    output.mkdir(parents=True, exist_ok=True)
    selftrain.write_jsonl(output / "pairs.jsonl", combined)
    summary = {"paid_before_exclusions": len(raw_paid), "paid": dpo.length_stats(paid),
               "human": dpo.length_stats(human_pairs), "human_weight_multiplier": 4,
               "combined": dpo.length_stats(combined),
               "heldout_human_votes": len(human_test),
               "exclusion": "Reserved prompt IDs and normalized message text are excluded."}
    write_json(output / "dataset.json", summary)
    return summary


def set_status(output, phase):
    write_json(output / "status.json", {"phase": phase})
    print(phase, flush=True)


def run(output, base=None):
    explicit_base = base is not None
    if base is None:
        set_status(output, "Waiting for deep retrain and its evaluation")
        while True:
            phase = json.loads((DEEP / "status.json").read_text(encoding="utf-8"))["phase"]
            if phase.startswith("Failed:"):
                raise RuntimeError(f"Deep retrain did not complete: {phase}")
            if phase.startswith("Complete:"):
                break
            time.sleep(20)
        base = DEEP / "reply_curriculum/model_best.pt"
        if not (DEEP / "reply_curriculum/report.json").is_file():
            raise RuntimeError("Completed retrain is missing its phase-two report")
    if not base.is_file():
        raise RuntimeError(f"Preference starting checkpoint is missing: {base}")
    # Stage G's chat automatically loads its newest model.pt. Keep an
    # experimental candidate outside that tree until it has been reviewed.
    candidate = corpus.PRIVATE / "experiments" / f"{output.name}_candidate"
    if (candidate / "model.pt").exists():
        raise RuntimeError("Preference candidate already exists; choose a new output directory")
    if explicit_base:
        write_json(DEEP / "status.json", {"phase": "Training on human and paid preference pairs"})
    set_status(output, "Training preference candidate from the selected checkpoint")
    with (output / "worker.log").open("a", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-u", str(SCRIPTS / "lm_dpo.py"),
                        "--init", str(base), "--pairs-file", str(output / "pairs.jsonl"),
                        "--output", str(candidate), "--freeze-layers", "0", "--train-embeddings",
                        "--sft", "0", "--lr", "2e-5", "--epochs", "1",
                        "--batch-size", "16", "--seed", "181126", "--cuda-memory-fraction", ".45"],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
        set_status(output, "Comparing preference candidate against its starting checkpoint")
        if explicit_base:
            write_json(DEEP / "status.json", {"phase": "Comparing preference-trained model"})
        subprocess.run([sys.executable, "-u", str(SCRIPTS / "lm_answer_type_eval.py"),
                        "--baseline", str(base), "--candidate", str(candidate / "model.pt"),
                        "--panel", str(PANEL), "--human-pairs", str(HUMAN / "heldout.jsonl"),
                        "--output", str(output / "evaluation.json")],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    set_status(output, "Complete: preference candidate and blind comparison are ready")
    if explicit_base:
        write_json(DEEP / "status.json", {"phase": "Preference training complete; reviewing comparison"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--base", type=Path, help="Explicit checkpoint selected for preference training")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.prepare_only:
        if (output / "pairs.jsonl").exists():
            parser.error("Choose a new output directory")
        print(json.dumps(prepare(output)), flush=True)
    else:
        if not (output / "pairs.jsonl").is_file():
            parser.error("Prepare the dataset first")
        try:
            run(output, base=args.base.resolve() if args.base else None)
        except Exception as exc:
            set_status(output, f"Failed: {exc}")
            if args.base:
                write_json(DEEP / "status.json", {"phase": f"Preference training failed: {exc}"})
            raise
