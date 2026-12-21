"""Score checkpoints on the cat-facts cloze quiz: does the model know facts about a given cat?

Each item has one statement template with a slot, a true filler and three foil
fillers (cat_facts_quiz.jsonl, built by lm_build_cat_facts_quiz.py). Each of the
four filled statements is scored the way lm_eval_quiz.py scores a quiz line:
summed log likelihood of the statement and the end marker after the year tag,
with no channel token, as the existing quiz does.

Two accuracies per item:
  raw        the true filler has the highest summed log likelihood (fractional
             credit on exact ties, as lm_eval_quiz.py).
  corrected  each filled statement's log likelihood minus the same filler's log
             likelihood with the cat's name replaced by "that cat". This removes
             how generically likely a filler is, so the score measures knowledge
             of this cat.

Intervals are 95% percentile bootstraps (2000 resamples, seed 1771) over whole
cats (the conservative one, used for verdicts) and over items. Paired comparisons
between checkpoints use the same bootstraps; "A better" if the whole-cat interval
of A minus B lies above 0, "B better" if below 0, otherwise "cannot tell". Chance
is 25%.

Aggregate numbers only are printed; quiz text is never printed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_eval_cat_facts.py \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c01_w80_l3/model_best.pt \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c03_w192_l4/model_best.pt \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c05_w320_l6/model.pt \
        --output cache/tomcat_lm/analysis/cat_facts_stage_c.json
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_eval_quiz as evalq  # item_scores, interval, verdict: the same rules as the existing quiz
import lm_sample
from lm_tokenizer import Tokenizer

PRIVATE = Path("cache/tomcat_lm")
QUIZ = PRIVATE / "cat_facts_quiz" / "cat_facts_quiz.jsonl"
TOKENIZER = PRIVATE / "corpus_v2" / "tokenizer_6000.json"
OUTPUT = PRIVATE / "analysis" / "cat_facts_stage_c.json"
NEUTRAL = "that cat"
CHANCE = 0.25
SEED = 1771


def read_items(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def neutral(text: str, cat: str) -> str:
    """The statement with the cat's name replaced by a neutral reference."""
    return re.sub(r"(?<![a-z0-9])" + re.escape(cat) + r"(?![a-z0-9])", NEUTRAL, text, flags=re.I)


def neutral_item(item: dict) -> dict:
    return {"day": item["day"], "true": neutral(item["true"], item["cat"]),
            "foils": [neutral(f, item["cat"]) for f in item["foils"]]}


def credit_and_margin(scores: list[float]) -> dict:
    """Fractional credit for the true statement (index 0), as lm_eval_quiz.py."""
    best = max(scores)
    winners = [i for i, v in enumerate(scores) if abs(v - best) < 1e-8]
    return {"credit": 1 / len(winners) if 0 in winners else 0.0,
            "margin": scores[0] - max(scores[1:]),
            "strict": winners == [0], "tie": len(winners) > 1}


def evaluate(model, tokenizer, corpus_dir, device, limit=0, seed=SEED) -> dict:
    """Score one model on the cat-facts quiz.

    corpus_dir is the folder holding cat_facts_quiz.jsonl (a path to the file also works).
    limit 0 scores every item; otherwise a seeded sample of that many items.
    """
    path = Path(corpus_dir)
    items = read_items(path if path.suffix == ".jsonl" else path / "cat_facts_quiz.jsonl")
    if limit and len(items) > limit:
        items = random.Random(seed).sample(items, limit)
    model.eval()
    length = model.cfg.max_length
    per_item = []
    with torch.inference_mode():
        for item in items:
            raw = evalq.item_scores(model, tokenizer, item, device, length)
            base = evalq.item_scores(model, tokenizer, neutral_item(item), device, length)
            corrected = [r - b for r, b in zip(raw, base)]
            r, c = credit_and_margin(raw), credit_and_margin(corrected)
            per_item.append({"cat": item["cat"], "field": item["field"],
                             "raw": r["credit"], "corrected": c["credit"],
                             "raw_margin": r["margin"], "corrected_margin": c["margin"],
                             "raw_strict": r["strict"], "corrected_strict": c["strict"],
                             "raw_tie": r["tie"], "corrected_tie": c["tie"]})
    return {"items": len(per_item), "cats": len({p["cat"] for p in per_item}), "length": length,
            "chance": CHANCE, "per_item": per_item,
            "raw": block(per_item, "raw"), "corrected": block(per_item, "corrected"),
            "per_field": {f: {"items": len(sub), "raw": block(sub, "raw"), "corrected": block(sub, "corrected")}
                          for f in sorted({p["field"] for p in per_item})
                          for sub in [[p for p in per_item if p["field"] == f]]},
            "ties": sum(p["raw_tie"] for p in per_item),
            "corrected_ties": sum(p["corrected_tie"] for p in per_item)}


def block(rows: list[dict], key: str) -> dict:
    values = np.array([r[key] for r in rows], dtype=float)
    groups = [r["cat"] for r in rows]
    margins = np.array([r[f"{key}_margin"] for r in rows], dtype=float)
    per_cat = collections.defaultdict(list)
    for g, v in zip(groups, values):
        per_cat[g].append(v)
    if not len(values):
        return {"items": 0}
    return {"items": len(values), "cats": len(per_cat),
            "accuracy": float(values.mean()),
            "accuracy_95_cats": interval(values, groups, "cat"),
            "accuracy_95_items": interval(values, groups, "item"),
            "macro_cat_accuracy": float(np.mean([np.mean(v) for v in per_cat.values()])),
            "mean_margin_nats": float(margins.mean()),
            "strictly_right": int(sum(r[f"{key}_strict"] for r in rows))}


def interval(values, groups, by):
    return evalq.interval(values, groups, by)


def compare(name_a, rows_a, name_b, rows_b, key) -> dict:
    a = np.array([r[key] for r in rows_a], dtype=float)
    b = np.array([r[key] for r in rows_b], dtype=float)
    diff = a - b
    groups = [r["cat"] for r in rows_a]
    ci_cats = interval(diff, groups, "cat")
    word, winner = evalq.verdict(ci_cats, name_a, name_b)
    return {"metric": key, "A": name_a, "B": name_b, "accuracy_A_minus_B": float(diff.mean()),
            "interval_95_cats": ci_cats, "interval_95_items": interval(diff, groups, "item"),
            "verdict": word, "better": winner,
            "only_A_right": int(sum(ra[f"{key}_strict"] and not rb[f"{key}_strict"]
                                    for ra, rb in zip(rows_a, rows_b))),
            "only_B_right": int(sum(rb[f"{key}_strict"] and not ra[f"{key}_strict"]
                                    for ra, rb in zip(rows_a, rows_b)))}


def pairs_for(names: list[str], results: dict) -> list[dict]:
    out = []
    for key in ("raw", "corrected"):
        for a, b in itertools.combinations(names, 2):
            out.append(compare(a, results[a]["per_item"], b, results[b]["per_item"], key))
    return out


def per_field_pairs(names: list[str], results: dict) -> list[dict]:
    out = []
    fields = sorted({p["field"] for n in names for p in results[n]["per_item"]})
    for f in fields:
        for a, b in itertools.combinations(names, 2):
            rows_a = [p for p in results[a]["per_item"] if p["field"] == f]
            rows_b = [p for p in results[b]["per_item"] if p["field"] == f]
            if rows_a and len(rows_a) == len(rows_b):
                out.append({"field": f, **compare(a, rows_a, b, rows_b, "corrected")})
    return out


def checkpoint_name(path: Path) -> str:
    return path.parent.name if path.suffix == ".pt" else path.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiz", type=Path, default=QUIZ)
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    ap.add_argument("--checkpoint", type=Path, action="append", required=True)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if not args.output.resolve().is_relative_to(PRIVATE.resolve()):
        ap.error("output must be under cache/tomcat_lm")
    names = [checkpoint_name(p) for p in args.checkpoint]
    if len(set(names)) != len(names):
        ap.error("checkpoint names must be distinct (parent directory names)")

    tokenizer = Tokenizer.load(args.tokenizer)
    device = torch.device(args.device)
    results, steps = {}, {}
    for name, path in zip(names, args.checkpoint):
        model, step = lm_sample.load_model(path, tokenizer, device)
        results[name] = evaluate(model, tokenizer, args.quiz, device, args.limit, args.seed)
        steps[name] = step
        r = results[name]
        print(f"{name}: raw {r['raw']['accuracy']:.3f}  corrected {r['corrected']['accuracy']:.3f} "
              f"over {r['items']} items", flush=True)

    items = read_items(args.quiz)
    report = {
        "quiz": str(args.quiz), "tokenizer": str(args.tokenizer), "quiz_items": len(items),
        "cats_in_quiz": len({it["cat"] for it in items}), "scored_items": results[names[0]]["items"],
        "chance": CHANCE, "bootstrap_resamples": evalq.BOOTSTRAP, "seed": args.seed,
        "definitions": {
            "raw": "fractional credit (1/k on an exact tie of k best, 0 otherwise) on summed log likelihood",
            "corrected": "as raw, but each filled statement's score minus the score with the name replaced by 'that cat'",
            "interval_95_cats": "percentile bootstrap resampling whole cats (conservative; used for verdicts)",
            "interval_95_items": "percentile bootstrap resampling items",
            "verdict": "A better if the whole-cat interval of A minus B is above 0, B better if below 0"},
        "checkpoints": {name: {"step": steps[name], **{k: v for k, v in results[name].items() if k != "per_item"}}
                        for name in names},
        "pairs": pairs_for(names, results), "pairs_per_field_corrected": per_field_pairs(names, results),
        "per_item": {name: results[name]["per_item"] for name in names},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in names:
        r = results[name]
        for key in ("raw", "corrected"):
            s = r[key]
            print(f"{name} {key}: acc {s['accuracy']:.3f} cats [{s['accuracy_95_cats'][0]:.3f}, "
                  f"{s['accuracy_95_cats'][1]:.3f}] items [{s['accuracy_95_items'][0]:.3f}, "
                  f"{s['accuracy_95_items'][1]:.3f}] margin {s['mean_margin_nats']:.3f}")
    for p in report["pairs"]:
        print(f"{p['metric']} {p['A']} - {p['B']}: {p['accuracy_A_minus_B']:+.3f} cats "
              f"[{p['interval_95_cats'][0]:+.3f}, {p['interval_95_cats'][1]:+.3f}] -> {p['verdict']}")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
