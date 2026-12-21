"""Check the impact of a mild generic-answer ranking adjustment.

Evaluation is exploratory: this split has already been used to study judges.
"""
from collections import Counter
import json
from pathlib import Path
import sys
from statistics import mean

import torch

import lm_judge_context_human as context
import lm_judge_human_trial as baseline
from lm_human_context_judge import HumanContextJudge, ranking_adjustment


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else context.OUT / "model.pt"
    judge = HumanContextJudge(path=model_path, device=device)
    rows, missing = context.get_rows()
    test = [row for row in rows if row["split"] == "test"]
    old = [row for row in test if not row["source_round"].startswith("ab_judge_generic_")]
    targeted = [row for row in test if row["source_round"].startswith("ab_judge_generic_")]
    candidates = [(row["item"], row[side]) for row in test for side in ("a", "b")]
    # Use the saved reply tokens to retain byte-for-byte training/eval encoding.
    token_candidates = [(row["item"], row[side+"_tokens"]) for row in test for side in ("a", "b")]
    values = judge.score(token_candidates)
    lookup = {id(row): i for i, row in enumerate(test)}
    def score(row, side, penalty):
        return values[2*lookup[id(row)] + (side == "b")] + ranking_adjustment(row[side], penalty)
    outputs = {}
    raw_acceptance = baseline.evaluate(old, lambda row, side: score(row, side, 0.))
    for penalty in (0., .1, .2, .4):
        get = lambda row, side, p=penalty: score(row, side, p)
        result = baseline.evaluate(old, get)
        for field in ("both_replies", "both_accepted", "neither_replies", "neither_rejected", "balanced_acceptance_accuracy"):
            result[field] = raw_acceptance[field]
        matched = [row for row in old if abs(len(row["a"].split())-len(row["b"].split())) <= 1]
        result["within_one_word"] = baseline.evaluate(matched, get)
        # Do not label a tie/both as an error; show which side the judge ranks higher.
        same_valid = [row for row in targeted if row["choice"] == "both" and
                      (ranking_adjustment(row["a"]) != ranking_adjustment(row["b"]))]
        generic_wins = 0
        for row in same_valid:
            generic = "a" if ranking_adjustment(row["a"]) else "b"
            other = "b" if generic == "a" else "a"
            generic_wins += get(row, generic) > get(row, other)
        result["targeted_both"] = {"cards": len(same_valid), "generic_ranked_higher": generic_wins}
        outputs[str(penalty)] = result
    report = {"test_cards_original": len(old), "test_cards_targeted": len(targeted),
              "targeted_choices": dict(Counter(row["choice"] for row in targeted)),
              "missing_sources": missing, "results": outputs,
              "limitations": ["The test split is exploratory and has been examined before.",
                              "The adjustment changes ranking only, not acceptance or truthfulness.",
                              "Both answers can be valid; the user did not express a preference on both cards.",
                              "Neither automatic ranking nor a generic penalty can verify factual claims."]}
    (model_path.parent / "utility_check.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
