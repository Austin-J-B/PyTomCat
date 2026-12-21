"""Run two local, evaluated preference-training experiments on a frozen vote snapshot."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

SCRIPTS = Path(__file__).resolve().parent


def run(folder, initial, fresh_count=256, source=None):
    folder.mkdir(parents=True, exist_ok=True)
    data = (source or folder) / "data"
    state = folder / "status.json"

    def status(phase, **fields):
        temp = state.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(phase=phase, updated=datetime.now().isoformat(), **fields)), encoding="utf8")
        temp.replace(state)

    def task(label, script, *arguments):
        status(label)
        with (folder / "worker.log").open("a", encoding="utf8") as log:
            print(label, file=log, flush=True)
            subprocess.run([sys.executable, "-u", str(SCRIPTS / script), *map(str, arguments)],
                           stdout=log, stderr=subprocess.STDOUT, check=True,
                           env={**os.environ, "PYTHONIOENCODING":"utf-8", "HF_HUB_OFFLINE":"1"})

    def experiment(name, initial_model, pairs, offset, sft, batch=4, count=56):
        output = folder / name
        task(f"Training {name}", "lm_dpo.py", "--pairs-file", pairs, "--output", output,
             "--init", initial_model, "--epochs", 2, "--batch-size", batch, "--lr", "2e-5",
             "--sft", sft, "--log-every", 5, "--seed", 73, "--cuda-memory-fraction", .45)
        evaluation = output / "evaluation.json"
        task(f"Evaluating {name}", "lm_refine_eval.py", "--baseline", initial_model,
             "--candidate", output / "model.pt", "--pairs", data / "heldout.jsonl",
             "--output", evaluation, "--count", count, "--offset", offset)
        return json.loads(evaluation.read_text(encoding="utf8"))["may_progress"]

    try:
        if not (data / "report.json").exists():
            task("Preparing human preferences", "lm_refine_pairs.py", "--output", data)
        human_pass = None if source else experiment("human", initial, data / "train.jsonl", 0, 0)
        parent = folder / "human/model.pt" if human_pass else initial
        fresh = folder / "fresh"
        task("Generating and grading fresh replies", "lm_refine_generate.py", "--model", parent,
             "--output", fresh, "--snapshot", data / "judgesnapshot.json", "--exclude", data / "exclusions.json",
             "--count", fresh_count, "--replies", 16, "--seed", 88647 if source else 181124,
             *(["--exclude", source / "fresh/prompts.json"] if source else []))
        report = json.loads((fresh / "report.json").read_text(encoding="utf8"))
        n = report["after_balance"]["pairs"]
        second_pass = None
        if n >= 12:
            second_pass = experiment("self_refined", parent, fresh / "train.jsonl",
                                     0 if source else 56, .2, 12 if source else 4, 112 if source else 56)
        status("Complete", human_pass=human_pass, fresh_pairs=n, self_refined_pass=second_pass)
    except Exception as exc:
        status("Failed", error=str(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--fresh-count", type=int, default=256)
    parser.add_argument("--source", type=Path, help="Reuse this completed runs vote split and exclude its fresh prompts")
    args = parser.parse_args()
    if (args.output / "status.json").exists():
        parser.error("Choose a new output directory for each experiment.")
    run(args.output.resolve(), args.init.resolve(), args.fresh_count, args.source)
