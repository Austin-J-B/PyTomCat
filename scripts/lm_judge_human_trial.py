"""Evaluate a small judge trained on explicit human A/B and both/neither votes.

Uses the three precomputed judge features present when each card was rated.
This cannot learn distinctions that those features fail to represent.
"""
from collections import Counter
import json
import random
import sqlite3

import torch
from torch import nn
from torch.nn import functional as F

import lm_ab_review as ab
import lm_judge as corpus
import lm_refine_pairs as human


OUT = corpus.PRIVATE / "experiments/human_judge_20261118"


def evaluate(rows, score):
    pairs = correct = pos = pos_ok = neg = neg_ok = 0
    for row in rows:
        a, b = score(row, "a"), score(row, "b")
        choice = row["choice"]
        if choice in ("a", "b"):
            pairs += 1
            correct += .5 if a == b else float((a > b) == (choice == "a"))
        elif choice in ("both", "neither"):
            for value in (a, b):
                if choice == "both":
                    pos += 1
                    pos_ok += value > 0
                else:
                    neg += 1
                    neg_ok += value <= 0
    return {"preference_pairs": pairs, "preference_correct": correct,
            "preference_accuracy": correct / pairs if pairs else None,
            "both_replies": pos, "both_accepted": pos_ok,
            "neither_replies": neg, "neither_rejected": neg_ok,
            "balanced_acceptance_accuracy": ((pos_ok/pos)+(neg_ok/neg))/2 if pos and neg else None}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(181134)
    db_path = corpus.PRIVATE / "ab_review/votes.sqlite3"
    with sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute("SELECT * FROM cards WHERE choice IN ('a','b','both','neither') ORDER BY id")]
    reserved = ab.benchmark_ids(db_path.parent)
    rows = [row for row in rows if row["prompt"] not in reserved]
    splits = {"train": [], "validation": [], "test": []}
    for row in rows:
        bucket = human.hash_bucket(human.normalize(row["message"]))
        splits["test" if bucket == 0 else "validation" if bucket == 1 else "train"].append(row)
    if any(not rows for rows in splits.values()):
        raise ValueError("Missing a data split")
    weights, *_ = ab.replay_preferences(splits["train"])
    def feature(row, side):
        return torch.tensor(json.loads(row[side+"_features"])[:3], dtype=torch.float32)
    model = nn.Sequential(nn.Linear(3, 12), nn.Tanh(), nn.Linear(12, 1))
    optim = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.03)
    rng = random.Random(181134)
    best, best_value, history = None, float("inf"), []
    for epoch in range(1, 151):
        model.train()
        shuffled = rng.sample(splits["train"], len(splits["train"]))
        for start in range(0, len(shuffled), 32):
            batch = shuffled[start:start+32]
            a = model(torch.stack([feature(row, "a") for row in batch])).squeeze(-1)
            b = model(torch.stack([feature(row, "b") for row in batch])).squeeze(-1)
            losses = []
            for i, row in enumerate(batch):
                if row["choice"] in ("a", "b"):
                    direction = 1 if row["choice"] == "a" else -1
                    losses.append(F.softplus(-direction * (a[i] - b[i])))
                else:
                    direction = 1 if row["choice"] == "both" else -1
                    losses.append((F.softplus(-direction*a[i])+F.softplus(-direction*b[i]))/2)
            loss = torch.stack(losses).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        model.eval()
        with torch.no_grad():
            losses = []
            for row in splits["validation"]:
                a, b = model(feature(row,"a")).squeeze(), model(feature(row,"b")).squeeze()
                if row["choice"] in ("a", "b"):
                    losses.append(F.softplus((b-a) if row["choice"] == "a" else (a-b)))
                else:
                    sign = 1 if row["choice"] == "both" else -1
                    losses.append((F.softplus(-sign*a)+F.softplus(-sign*b))/2)
            val = torch.stack(losses).mean().item()
        history.append({"epoch": epoch, "validation_loss": val})
        if val < best_value:
            best_value = val
            best = {"epoch": epoch, "state": {k: v.detach().clone() for k,v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    model.eval()
    def model_score(row, side):
        with torch.no_grad():
            return model(feature(row, side)).item()
    def old_score(row, side, personalized):
        kind = ab.question_kind(row["message"])
        w = weights[kind] if personalized else ab.PRIOR
        return ab.score(w, json.loads(row[side+"_features"]))
    # Test whether a trivial length rule can explain the acceptance result.
    # Select its direction and threshold solely on validation cards.
    length_models = []
    for direction in (-1, 1):
        for threshold in range(0, 41):
            fn = lambda row, side, d=direction, t=threshold: d * (len(row[side].split()) - t)
            metrics = evaluate(splits["validation"], fn)
            if metrics["balanced_acceptance_accuracy"] is not None:
                length_models.append((metrics["balanced_acceptance_accuracy"], direction, threshold))
    _, length_direction, length_threshold = max(length_models)
    test = splits["test"]
    report = {"split_counts": {k: dict(Counter(r["choice"] for r in v)) for k,v in splits.items()},
              "selected_epoch": best["epoch"], "validation_loss": best_value,
              "test": {"feature_judge": evaluate(test, model_score),
                       "initial_ranker": evaluate(test, lambda row, side: old_score(row, side, False)),
                       "trained_live_ranker": evaluate(test, lambda row, side: old_score(row, side, True)),
                       "length_only": evaluate(test, lambda row, side: length_direction * (len(row[side].split()) - length_threshold))},
              "length_rule": {"direction": length_direction, "threshold_words": length_threshold},
              "limitations": ["Split is by normalized message, not by underlying conversation session.",
                              "All models use only three existing judge features; no text representations are retrained.",
                              "Thresholds and model selection use validation data; test is not used for training or selection.",
                              "Feedback is observational and may differ from future-generated replies."]}
    torch.save({"state": best["state"], "architecture": [3,12,1], "selected_epoch": best["epoch"]}, OUT / "model.pt")
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
