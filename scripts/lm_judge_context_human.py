"""Train an isolated context/reply judge head on human review cards.

The frozen v2 language backbone encodes each actual message and reply together.
Both/neither supply absolute labels; A/B supplies only relative labels.
"""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3
import sys

import torch
from torch import nn
from torch.nn import functional as F

import lm_ab_review as ab
import lm_judge as corpus
import lm_judge_human_trial as baseline
import lm_refine_pairs as human
import lm_reply_judge_v3 as v3
from lm_train import sha256_file

OUT = corpus.PRIVATE / "experiments/human_context_judge_20261118"


def status(phase):
    tmp = OUT / "status.tmp"
    tmp.write_text(json.dumps({"phase": phase}), encoding="utf8")
    tmp.replace(OUT / "status.json")
    print(phase, flush=True)


class Head(nn.Module):
    def __init__(self, width, use_features):
        super().__init__()
        self.use_features = use_features
        self.representation = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32),
                                            nn.GELU(), nn.Dropout(.2), nn.Linear(32, 1))
        self.features = nn.Linear(3, 1, bias=False) if use_features else None

    def forward(self, x, features):
        value = self.representation(x).squeeze(-1)
        return value + self.features(features).squeeze(-1) if self.features is not None else value


def label_loss(a, b, labels):
    relative = (labels == 0) | (labels == 1)
    sign = torch.where((labels == 0) | (labels == 2), 1., -1.)
    return torch.where(relative, F.softplus(-sign * (a-b)),
                       (F.softplus(-sign*a) + F.softplus(-sign*b)) / 2).mean()


def get_rows():
    with closing(sqlite3.connect((corpus.PRIVATE / "ab_review/votes.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        votes = [dict(row) for row in db.execute("SELECT * FROM cards WHERE choice IN ('a','b','both','neither') ORDER BY id")]
    sources = human.ab_sources()
    rows, missing = [], Counter()
    for row in votes:
        source = next((src for src in sources.get(row["prompt"], []) if row["a"] in src[1] and row["b"] in src[1]), None)
        if source is None:
            missing[row["choice"]] += 1
            continue
        item, tokens, name = source
        if item.get("benchmark_holdout"):
            # New evaluation cards are never used to fit or select judge heads.
            continue
        if human.normalize(item["context"][item["parent"]]["text"]) != human.normalize(row["message"]):
            raise ValueError("Vote message does not match its recorded generation prompt")
        row.update(item=item, a_tokens=tokens[row["a"]], b_tokens=tokens[row["b"]], source_round=name)
        bucket = human.hash_bucket(human.normalize(row["message"]))
        row["split"] = "test" if bucket == 0 else "validation" if bucket == 1 else "train"
        rows.append(row)
    return rows, dict(missing)


def score_slice(rows, model_scores):
    def predict(row, side):
        return model_scores[row["index"] * 2 + int(side == "b")]
    all_result = baseline.evaluate(rows, predict)
    for gap in (0, 1, 2):
        subset = [r for r in rows if abs(len(r["a"].split()) - len(r["b"].split())) <= gap]
        all_result[f"within_{gap}_words"] = baseline.evaluate(subset, predict)
    return all_result


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    status("Loading human votes and matching their original messages and replies")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rows, missing = get_rows()
    for i, row in enumerate(rows):
        row["index"] = i
    splits = {name: [i for i, row in enumerate(rows) if row["split"] == name]
              for name in ("train", "validation", "test")}
    if min(map(len, splits.values())) < 10:
        raise ValueError("Not enough sourced votes in each split")
    counts = {name: dict(Counter(rows[i]["choice"] for i in indexes)) for name, indexes in splits.items()}
    print(json.dumps({"cards": len(rows), "splits": counts, "missing_sources": missing}), flush=True)
    status("Encoding each message and reply together with the frozen judge backbone")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    quality = v3.ReplyQuality(v3.OUT, device)
    quality.backbone.eval()
    tok = quality.tokenizer
    examples = [v3.encode(tok, row["item"], row[side+"_tokens"], "coherence")
                for row in rows for side in ("a", "b")]
    vectors = v3.representations(quality.backbone.lm, examples, tok.id["<pad>"], device)
    features = torch.tensor([json.loads(row[side+"_features"])[:3] for row in rows for side in ("a", "b")])
    labels = torch.tensor([{"a": 0, "b": 1, "both": 2, "neither": 3}[row["choice"]] for row in rows])
    del quality
    torch.cuda.empty_cache()
    status("Training and selecting a human-guided context judge")
    trials = []
    for use_features in (False, True):
        for seed in (181135, 181136):
            torch.manual_seed(seed)
            rng = random.Random(seed)
            model = Head(vectors.shape[1], use_features)
            optim = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.04)
            best, best_loss, patience = None, float("inf"), 0
            for epoch in range(1, 151):
                model.train()
                order = rng.sample(splits["train"], len(splits["train"]))
                for start in range(0, len(order), 32):
                    index = torch.tensor(order[start:start+32])
                    a = model(vectors[2*index], features[2*index])
                    b = model(vectors[2*index+1], features[2*index+1])
                    loss = label_loss(a, b, labels[index])
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optim.step()
                model.eval()
                with torch.no_grad():
                    idx = torch.tensor(splits["validation"])
                    val = label_loss(model(vectors[2*idx], features[2*idx]),
                                     model(vectors[2*idx+1], features[2*idx+1]), labels[idx]).item()
                if val < best_loss - .0001:
                    best_loss, patience = val, 0
                    best = {"state": {k: v.detach().clone() for k,v in model.state_dict().items()}, "epoch": epoch}
                else:
                    patience += 1
                if patience >= 18:
                    break
            trials.append({"use_features": use_features, "seed": seed, "loss": best_loss, **best})
            print(json.dumps({"features": use_features, "seed": seed, "epoch": best["epoch"], "val_loss": best_loss}), flush=True)
    best = min(trials, key=lambda trial: trial["loss"])
    model = Head(vectors.shape[1], best["use_features"])
    model.load_state_dict(best["state"])
    model.eval()
    with torch.inference_mode():
        scores = model(vectors, features).tolist()
    test_rows = [rows[i] for i in splits["test"]]
    weights, *_ = ab.replay_preferences([rows[i] for i in splits["train"]])
    def ranker(row, side):
        return ab.score(weights[ab.question_kind(row["message"])], json.loads(row[side+"_features"]))
    old = baseline.evaluate(test_rows, ranker)
    old_short = baseline.evaluate([r for r in test_rows if abs(len(r["a"].split())-len(r["b"].split())) <= 1], ranker)
    length = baseline.evaluate(test_rows, lambda row, side: -len(row[side].split()))
    result = {"cards": len(rows), "missing_sources": missing, "split_counts": counts,
              "selection": {"uses_existing_features": best["use_features"], "seed": best["seed"],
                            "epoch": best["epoch"], "validation_loss": best["loss"]},
              "test": {"context_judge": score_slice(test_rows, scores),
                       "live_ranker": old, "live_ranker_within_1_word": old_short,
                       "shorter_reply": length},
              "limitations": ["The backbone was frozen, so this only trains a new head.",
                              "The test uses normalized-message groups, not verified session groups.",
                              "This exploratory test was used to assess a previous feature-only model; it is not a fresh lockbox.",
                              "Both/neither replies share a prompt; reply counts are not independent samples.",
                              "Short- and generic-answer behavior needs dedicated human-labeled counterfactuals."]}
    torch.save({"state": best["state"], "width": vectors.shape[1], "use_features": best["use_features"],
                "base_sha256": sha256_file(v3.BASE), "tokenizer_sha256": sha256_file(corpus.CORPUS / "tokenizer_6000.json")}, OUT / "model.pt")
    (OUT / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    status("Complete: context-judge comparison saved; not promoted")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "--output":
            requested = Path(sys.argv[2]).resolve()
            if not requested.is_relative_to((corpus.PRIVATE / "experiments").resolve()):
                raise ValueError("Output must remain under the experiments directory")
            OUT = requested
        elif len(sys.argv) != 1:
            raise ValueError("Use --output PATH to choose a new experiment directory")
        main()
    except Exception as exc:
        if OUT.is_dir():
            status(f"Stopped: {type(exc).__name__}: {exc}")
        raise
