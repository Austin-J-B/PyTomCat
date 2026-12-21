"""Evaluate the isolated KTO checkpoint against its original model."""
from collections import defaultdict
import json
import subprocess
import sys

import torch

import lm_judge as corpus
import lm_kto_trial as trial
import lm_sample
from lm_tokenizer import Tokenizer


def main():
    trial.status("Evaluating held-out human ratings")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    tok = Tokenizer.load(corpus.CORPUS / "tokenizer_6000.json")
    baseline, _ = lm_sample.load_model(trial.INIT, tok, device)
    candidate, _ = lm_sample.load_model(trial.OUT / "model.pt", tok, device)
    baseline.eval()
    candidate.eval()
    groups = defaultdict(list)
    with torch.inference_mode():
        for row in corpus.read_jsonl(trial.OUT / "heldout.jsonl"):
            encoded = trial.dpo.row(tok, row["prompt"], row["reply"], baseline.cfg.max_length)
            before, _ = trial.logps(baseline, [encoded], tok.id["<pad>"], device)
            after, _ = trial.logps(candidate, [encoded], tok.id["<pad>"], device)
            groups["good" if row["good"] else "bad"].append(float((after - before).item()))
    results = {label: {"replies": len(vals), "mean_sequence_logprob_change": sum(vals)/len(vals),
                       "expected_direction": sum((x > 0) if label == "good" else (x < 0) for x in vals)}
               for label, vals in groups.items()}
    (trial.OUT / "heldout_result.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print(json.dumps(results), flush=True)
    del candidate, baseline
    torch.cuda.empty_cache()
    trial.status("Sampling first replies for a blind comparison")
    script = trial.Path(__file__).resolve().parent / "lm_answer_type_eval.py"
    panel = corpus.SWEEPS / "stage_g/refine_answer_type_20261118/data/eval.jsonl"
    pairs = corpus.SWEEPS / "stage_g/refine_20261118/data/heldout.jsonl"
    subprocess.run([sys.executable, "-u", str(script), "--baseline", str(trial.INIT),
                    "--candidate", str(trial.OUT / "model.pt"), "--panel", str(panel),
                    "--human-pairs", str(pairs), "--output", str(trial.OUT / "evaluation.json")], check=True)
    trial.status("Complete: KTO trial evaluated; blind review pending")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        trial.status(f"Evaluation stopped: {type(exc).__name__}: {exc}")
        raise
