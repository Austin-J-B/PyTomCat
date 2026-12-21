"""Score finished TomCat LM trial models on the full cat quiz.

Early trials scored only 64 quiz items (about +-6 points of noise). This
re-scores saved model.pt files on every item so runs compare fairly, and
writes trials/<run>/quiz_full.json.

    python scripts/lm_rescore_quiz.py ctx64 ctx128 ctx256
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

import lm_sample
import lm_train
from lm_tokenizer import Tokenizer

TRIALS = Path("cache/tomcat_lm/trials")
CORPUS = Path("cache/tomcat_lm/corpus")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.load(CORPUS / "tokenizer_4000.json")
    for run in sys.argv[1:]:
        model, _ = lm_sample.load_model(TRIALS / run / "model.pt", tokenizer, device)
        quiz = lm_train.score_quiz(model, tokenizer, CORPUS / "cat_quiz.jsonl", device, model.cfg.max_length, 0)
        (TRIALS / run / "quiz_full.json").write_text(json.dumps(quiz, indent=1), encoding="utf-8")
        print(run, f"items {quiz['items']} overall {quiz['accuracy']:.3f} per-cat {quiz['macro_cat_accuracy']:.3f}")


if __name__ == "__main__":
    main()
