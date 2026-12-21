"""Score checkpoints on a cat quiz, with uncertainty that respects correlated items.

Scoring is lm_train.score_quiz's rule, item by item: summed log likelihood of the
full text plus end marker under the year-steered prefix, the true line against its
three foils, fractional credit on exact ties. item_scores() repeats that loop so
per-item scores are available (score_quiz only returns totals); its accuracy is
checked against lm_train.score_quiz in test_lm_quiz_large.py.

Per checkpoint: accuracy, 95% bootstrap intervals (2000 resamples, seed 1771) that
resample items and that resample whole cats (items about one cat are correlated),
accuracy macro-averaged over cats, and the mean margin (true minus best foil,
nats). Per pair (A before B in --checkpoint order): paired accuracy difference
(A minus B) with the same two intervals. The verdict uses the whole-cat interval,
the more conservative one: "A better" if it lies above 0, "B better" if below 0,
otherwise "cannot tell". Counts: items only A gets strictly right, and vice versa.

Aggregate numbers only; quiz text is never printed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_eval_quiz.py \
        --quiz cache/tomcat_lm/corpus_v2/cat_quiz_large.jsonl \
        --tokenizer cache/tomcat_lm/corpus_v2/tokenizer_6000.json \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c04_w256_l5/model_best.pt \
        --output cache/tomcat_lm/analysis/quiz_large_stage_c.json
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
from lm_tokenizer import Tokenizer

PRIVATE = Path("cache/tomcat_lm")
BOOTSTRAP = 2000
SEED = 1771


def read_items(path: Path):
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


@torch.inference_mode()
def item_scores(model, tokenizer, item, device, length):
    """Summed log likelihood of [true, foil1, foil2, foil3]. Same loop as lm_train.score_quiz."""
    scores = []
    for text in [item["true"], *item["foils"]]:
        prefix = [tokenizer.id["<bos>"], tokenizer.id.get(f"<y{item['day'][:4]}>", tokenizer.id["<unk>"]),
                  tokenizer.id["<s1>"]]
        targets = tokenizer.encode(text) + [tokenizer.id["<eom>"]]
        sequence = prefix + targets
        score = 0.0
        for start in range(0, len(sequence) - 1, length):
            window = sequence[start:start + length + 1]
            x = torch.tensor([window[:-1]], dtype=torch.long, device=device)
            logp = F.log_softmax(model(x)[0], dim=-1)
            first = max(0, len(prefix) - 1 - start)
            if first < len(window) - 1:
                targets_tensor = torch.tensor(window[first + 1:], dtype=torch.long, device=device)
                score += logp[first:].gather(1, targets_tensor[:, None]).sum().item()
        scores.append(score)
    return scores


def score_checkpoint(path: Path, tokenizer, items, device):
    model, step = lm_sample.load_model(path, tokenizer, device)
    length = model.cfg.max_length
    credit, margin, strict, ties = [], [], [], 0
    for item in items:
        scores = item_scores(model, tokenizer, item, device, length)
        best = max(scores)
        winners = [i for i, v in enumerate(scores) if abs(v - best) < 1e-8]
        ties += len(winners) > 1
        credit.append(1 / len(winners) if 0 in winners else 0.0)
        strict.append(winners == [0])
        margin.append(scores[0] - max(scores[1:]))
    return {"checkpoint": str(path), "step": step, "length": length, "ties": ties,
            "credit": np.array(credit), "margin": np.array(margin), "strict": np.array(strict, dtype=bool)}


def interval(values, groups, by, resamples=BOOTSTRAP, seed=SEED):
    """95% percentile bootstrap of the mean of `values`.

    by="item": resample items. by="cat": resample whole cats, pooling their items.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if by == "item":
        draws = rng.integers(0, len(values), size=(resamples, len(values)))
        means = values[draws].mean(axis=1)
    else:
        _, inverse = np.unique(np.asarray(groups), return_inverse=True)
        k = inverse.max() + 1
        sums = np.bincount(inverse, weights=values, minlength=k)
        counts = np.bincount(inverse, minlength=k).astype(float)
        draws = rng.integers(0, k, size=(resamples, k))
        means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def verdict(diff_interval, name_a, name_b):
    lo, hi = diff_interval
    if lo > 0:
        return "A better", name_a
    if hi < 0:
        return "B better", name_b
    return "cannot tell", None


def summarize(res, groups):
    credit = res["credit"]
    per_cat = collections.defaultdict(list)
    for g, v in zip(groups, credit):
        per_cat[g].append(v)
    return {
        "checkpoint": res["checkpoint"], "step": res["step"], "items": int(len(credit)),
        "cats": len(per_cat), "accuracy": float(credit.mean()),
        "accuracy_95_items": interval(credit, groups, "item"),
        "accuracy_95_cats": interval(credit, groups, "cat"),
        "macro_cat_accuracy": float(np.mean([np.mean(v) for v in per_cat.values()])),
        "mean_margin_nats": float(res["margin"].mean()),
        "items_with_exact_tie": int(res["ties"]),
        "items_strictly_right": int(res["strict"].sum()),
    }


def compare(name_a, res_a, name_b, res_b, groups):
    diff = res_a["credit"] - res_b["credit"]
    ci_cats = interval(diff, groups, "cat")
    word, winner = verdict(ci_cats, name_a, name_b)
    return {"A": name_a, "B": name_b, "accuracy_A_minus_B": float(diff.mean()),
            "interval_95_items": interval(diff, groups, "item"), "interval_95_cats": ci_cats,
            "verdict": word, "better": winner,
            "only_A_right": int((res_a["strict"] & ~res_b["strict"]).sum()),
            "only_B_right": int((res_b["strict"] & ~res_a["strict"]).sum())}


def checkpoint_name(path: Path) -> str:
    return path.parent.name if path.suffix == ".pt" else path.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiz", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, action="append", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()
    if not args.output.resolve().is_relative_to((PRIVATE).resolve()):
        ap.error("output must be under cache/tomcat_lm")
    names = [checkpoint_name(p) for p in args.checkpoint]
    if len(set(names)) != len(names):
        ap.error("checkpoint names must be distinct (parent directory names)")

    items = read_items(args.quiz)
    groups = [it["cat"] for it in items]
    tokenizer = Tokenizer.load(args.tokenizer)
    device = torch.device(args.device)
    results = {}
    for name, path in zip(names, args.checkpoint):
        results[name] = score_checkpoint(path, tokenizer, items, device)
        print(f"{name}: accuracy {results[name]['credit'].mean():.4f} over {len(items)} items", flush=True)

    summary = {name: summarize(results[name], groups) for name in names}
    pairs = [compare(a, results[a], b, results[b], groups) for a, b in itertools.combinations(names, 2)]
    report = {
        "quiz": str(args.quiz), "tokenizer": str(args.tokenizer), "items": len(items),
        "cats": len(set(groups)), "items_by_split": dict(collections.Counter(it.get("split", "unlabeled") for it in items)),
        "bootstrap_resamples": BOOTSTRAP, "seed": SEED,
        "definitions": {
            "accuracy": "mean fractional credit (1/k on an exact tie of k best, 0 otherwise), as lm_train.score_quiz",
            "interval_95_items": "percentile bootstrap resampling items",
            "interval_95_cats": "percentile bootstrap resampling whole cats, pooling their items",
            "macro_cat_accuracy": "mean over cats of per-cat mean credit",
            "mean_margin_nats": "mean over items of (summed log likelihood of the true line minus the best foil's), in nats",
            "verdict": "from the whole-cat paired interval: A better if it is above 0, B better if below 0",
            "only_right": "items the model scores strictly first, with no tie, and the other does not"},
        "checkpoints": summary, "pairs": pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in names:
        s = summary[name]
        print(f"{name}: acc {s['accuracy']:.3f} items [{s['accuracy_95_items'][0]:.3f}, {s['accuracy_95_items'][1]:.3f}] "
              f"cats [{s['accuracy_95_cats'][0]:.3f}, {s['accuracy_95_cats'][1]:.3f}] "
              f"macro {s['macro_cat_accuracy']:.3f} margin {s['mean_margin_nats']:.3f}")
    for p in pairs:
        print(f"{p['A']} - {p['B']}: {p['accuracy_A_minus_B']:+.3f} cats [{p['interval_95_cats'][0]:+.3f}, "
              f"{p['interval_95_cats'][1]:+.3f}] -> {p['verdict']} only_A {p['only_A_right']} only_B {p['only_B_right']}")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
