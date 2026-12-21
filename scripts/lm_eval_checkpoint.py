"""Score a 4k-tokenizer trial checkpoint on the same held-out text as the trial.

Research only: this reads a checkpoint and corpus; it never trains or changes
them. Results go to a new JSON file inside the ignored TomCat cache.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import lm_sample
import lm_train
import pretrain_ccc_causal as pilot
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--validation-sessions", type=int, default=64)
    args = ap.parse_args()
    checkpoint, out = args.checkpoint.resolve(), args.output.resolve()
    if not checkpoint.is_relative_to(PRIVATE.resolve()) or not out.is_relative_to(PRIVATE.resolve()):
        ap.error("checkpoint and output must be inside cache/tomcat_lm")
    if out.exists() or args.validation_sessions < 1:
        ap.error("output must be new and validation-sessions must be positive")
    corpus = PRIVATE / "corpus"
    paths = {"sessions": corpus / "sessions.jsonl", "dense_lines": corpus / "cat_lines_train.jsonl",
             "quiz": corpus / "cat_quiz.jsonl", "tokenizer": corpus / "tokenizer_4000.json",
             "trainer_code": Path(lm_train.__file__), "tokenizer_code": ROOT / "scripts" / "lm_tokenizer.py",
             "model_code": Path(pilot.__file__), "comparison_tokenizer_0": corpus / "tokenizer_2000.json",
             "comparison_tokenizer_1": corpus / "tokenizer_6000.json"}
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    expected = saved["run_settings"]["input_sha256"]
    mismatches = [key for key, value in expected.items()
                  if key not in paths or lm_train.sha256_file(paths[key]) != value]
    if mismatches:
        raise SystemExit("Checkpoint inputs differ from current files: " + ", ".join(mismatches))
    tokenizer = Tokenizer.load(paths["tokenizer"])
    others = [Tokenizer.load(paths[f"comparison_tokenizer_{i}"]) for i in range(2)]
    torch.set_num_threads(2)
    model, step = lm_sample.load_model(checkpoint, tokenizer, torch.device("cpu"))
    index, _ = lm_train.index_sessions(paths["sessions"])
    selected = lm_train.validation_index(index, args.validation_sessions, "spread")
    result = lm_train.evaluate_text_bytes(model, paths["sessions"], selected, tokenizer, others,
                                         torch.device("cpu"), model.cfg.max_length, args.validation_sessions)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"checkpoint": str(checkpoint), "step": step,
                               "training_seconds": saved["elapsed"],
                               "validation_sessions": len(selected["val"]),
                               "byte_validation": result}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote held-out evaluation for step {step} to {out}")


if __name__ == "__main__":
    main()
