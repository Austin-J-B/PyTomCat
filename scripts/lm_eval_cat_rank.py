"""Cat-knowledge rank on the large held-out quiz: a finer measure than the 4-way quiz.

Each item is a real held-out cat line that names exactly one roster cat (field "true",
cat in "cat"). For every roster cat, one candidate line is built: the true line with
the true cat's name replaced by the candidate name, using the quiz builder's own
substitution (lm_build_cat_quiz_large.match_case, the same whole-word, re.I pattern as
make_item). The candidate for the true cat is the true line itself. The roster is the
builder's: train-line count >= MIN_TRAIN_LINES (lm_build_cat_quiz.py). The builder
does not drop everyday-word names from foils, so neither does this script; its only
everyday-word rule is the mining-label rule on the true cat, already applied to the items.

Scoring is lm_train.score_quiz's rule: summed log likelihood of the full text plus the
end marker, after the year-steered prefix <bos> <y{year}> <s1>, over non-overlapping
context windows. Candidates are batched; the sums equal lm_eval_quiz.item_scores
(checked in test_lm_cat_rank.py).

Two rankings per item, ranking the candidates by score (higher is better):
  raw        the candidate line's log likelihood.
  corrected  that minus the log likelihood of a neutral carrier: the candidate name
             alone, cased like the true line's first mention of the cat, under the same
             prefix. This removes the cost of longer names.

Rank of the true cat = 1 + number of candidates scoring higher. Exact ties (within 1e-8,
as in score_quiz) use the expected rank under random tie-breaking, so MRR and top-k are
expected values. Median rank uses the midpoint of the tied positions.

Per ranking, macro and pooled over cats: MRR, top-1, top-5, median rank, and the mean
number of candidates. Intervals are 95% percentile bootstraps resampling whole cats
(2000 resamples, seed 1771), since items about one cat are correlated. Pooled averages
weight each item equally; macro averages take each cat's mean first, then average cats.
For each pair of checkpoints (in --checkpoint order), the paired difference in MRR
(A minus B) with the same intervals; verdict "A better" / "B better" / "cannot tell"
from the whole-cat pooled interval.

Aggregate numbers only; line text is never printed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_eval_cat_rank.py \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c01_w80_l3/model_best.pt \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c03_w192_l4/model_best.pt \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c05_w320_l6/model_best.pt \
        --output cache/tomcat_lm/analysis/cat_rank_stage_c.json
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
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
DEFAULT_CORPUS = PRIVATE / "corpus_v2"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_build_cat_quiz_large as large  # read_jsonl and match_case, unchanged builder helpers
import lm_eval_quiz as evalq  # read_items and checkpoint_name, unchanged
import lm_sample
from lm_build_cat_quiz import MIN_TRAIN_LINES
from lm_tokenizer import Tokenizer

BOOTSTRAP = 2000
SEED = 1771
TIE = 1e-8
BATCH = 32


def roster(corpus_dir: Path):
    """Known cats exactly as lm_build_cat_quiz.py defines them."""
    freq = collections.Counter(c for r in large.read_jsonl(corpus_dir / "cat_lines_train.jsonl") for c in r["cats"])
    return sorted(c for c, n in freq.items() if n >= MIN_TRAIN_LINES)


def swap_name(text: str, cat: str, new: str) -> str:
    """make_item's substitution: every whole-word match of `cat` becomes `new`, cased to match."""
    return re.sub(r"\b" + re.escape(cat) + r"\b", lambda m: large.match_case(m.group(), new), text, flags=re.I)


def candidate_lines(item, known):
    """(name, text) for every roster cat; the true cat keeps the true line."""
    cat = item["cat"]
    if cat not in known:
        raise ValueError("the item's cat is not in the roster")
    return [(name, item["true"] if name == cat else swap_name(item["true"], cat, name)) for name in known]


def carrier(item, name: str) -> str:
    """The candidate name alone, cased like the first mention of the true cat in the line."""
    first = re.search(r"\b" + re.escape(item["cat"]) + r"\b", item["true"], flags=re.I)
    return large.match_case(first.group(), name)


def prefix_for(tokenizer, year: str):
    return [tokenizer.id["<bos>"], tokenizer.id.get(f"<y{year}>", tokenizer.id["<unk>"]), tokenizer.id["<s1>"]]


@torch.inference_mode()
def batch_scores(model, tokenizer, texts, year, device, batch=BATCH):
    """Summed log likelihood of each text plus <eom>, lm_train.score_quiz's windows, batched.

    Right padding is safe: the model is causal, so padding after a real position does
    not change that position's logits.
    """
    prefix, length, pad = prefix_for(tokenizer, year), model.cfg.max_length, tokenizer.id["<pad>"]
    jobs = []  # (text index, window, first scored position)
    for s, text in enumerate(texts):
        sequence = prefix + tokenizer.encode(text) + [tokenizer.id["<eom>"]]
        for start in range(0, len(sequence) - 1, length):
            window = sequence[start:start + length + 1]
            first = max(0, len(prefix) - 1 - start)
            if first < len(window) - 1:
                jobs.append((s, window, first))
    totals = [0.0] * len(texts)
    for b in range(0, len(jobs), batch):
        chunk = jobs[b:b + batch]
        width = max(len(w) - 1 for _, w, _ in chunk)
        x = torch.full((len(chunk), width), pad, dtype=torch.long, device=device)
        for i, (_, w, _) in enumerate(chunk):
            x[i, :len(w) - 1] = torch.tensor(w[:-1], dtype=torch.long)
        logp = F.log_softmax(model(x), dim=-1)
        for i, (s, w, first) in enumerate(chunk):
            target = torch.tensor(w[first + 1:], dtype=torch.long, device=device)
            totals[s] += logp[i, first:len(w) - 1].gather(1, target[:, None]).sum().item()
    return totals


def rank_terms(scores, true_idx):
    """Expected reciprocal rank, top-1/top-5 credit, midpoint rank and candidate count for one item."""
    s = np.asarray(scores, dtype=float)
    t = s[true_idx]
    others = np.delete(s, true_idx)
    above = int(np.sum(others > t + TIE))
    tied = int(np.sum(np.abs(others - t) <= TIE))
    positions = np.arange(above + 1, above + tied + 2)  # possible ranks of the true cat
    top = {k: float(np.clip((k - above) / (tied + 1), 0.0, 1.0)) for k in (1, 5)}
    return {"rr": float(np.mean(1.0 / positions)), "top1": top[1], "top5": top[5],
            "rank": 1 + above + tied / 2, "candidates": int(len(s)), "tie": tied > 0}


def score_item(model, tokenizer, item, known, device, carrier_cache):
    names_texts = candidate_lines(item, known)
    year = item["day"][:4]
    raw = batch_scores(model, tokenizer, [t for _, t in names_texts], year, device)
    carriers = [carrier(item, name) for name, _ in names_texts]
    missing = sorted({c for c in carriers if (year, c) not in carrier_cache})
    for c, value in zip(missing, batch_scores(model, tokenizer, missing, year, device)):
        carrier_cache[(year, c)] = value
    corrected = [r - carrier_cache[(year, c)] for r, c in zip(raw, carriers)]
    true_idx = [name for name, _ in names_texts].index(item["cat"])
    return raw, corrected, true_idx


def score_items(model, tokenizer, corpus_dir: Path, device, limit: int = 0, seed: int = SEED):
    """Per-item arrays for one model: cat, split, and rank terms for each ranking."""
    items = evalq.read_items(corpus_dir / "cat_quiz_large.jsonl")
    if limit and len(items) > limit:
        items = random.Random(seed).sample(items, limit)
    known = roster(corpus_dir)
    cache = {}
    out = {"cats": [it["cat"] for it in items], "splits": [it.get("split", "unlabeled") for it in items],
           "ranking": {}}
    for mode in ("raw", "corrected"):
        out["ranking"][mode] = collections.defaultdict(list)
    for item in items:
        raw, corrected, true_idx = score_item(model, tokenizer, item, known, device, cache)
        for mode, scores in (("raw", raw), ("corrected", corrected)):
            terms = rank_terms(scores, true_idx)
            for key in ("rr", "top1", "top5", "rank", "candidates", "tie"):
                out["ranking"][mode][key].append(terms[key])
    for mode in out["ranking"]:
        out["ranking"][mode] = {k: np.asarray(v, dtype=float) for k, v in out["ranking"][mode].items()}
    out["roster_size"] = len(known)
    return out


class CatIndex:
    """Whole-cat bootstrap draws, fixed by SEED so paired comparisons use the same resamples."""

    def __init__(self, groups):
        self.cats = sorted(set(groups))
        where = {c: [] for c in self.cats}
        for i, g in enumerate(groups):
            where[g].append(i)
        self.members = [np.asarray(where[c]) for c in self.cats]
        rng = np.random.default_rng(SEED)
        self.draws = rng.integers(0, len(self.cats), size=(BOOTSTRAP, len(self.cats)))


def pooled(parts):
    return float(np.concatenate(parts).mean())


def macro(parts):
    return float(np.mean([p.mean() for p in parts]))


def pooled_median(parts):
    return float(np.median(np.concatenate(parts)))


def estimate(values, index, stat):
    """Point estimate of stat over per-cat arrays, with a 95% whole-cat bootstrap interval."""
    values = np.asarray(values, dtype=float)
    point = stat([values[m] for m in index.members])
    boots = np.array([stat([values[index.members[k]] for k in draw]) for draw in index.draws])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"value": float(point), "interval_95_cats": [float(lo), float(hi)]}


def summarize_ranking(data, index):
    """Plain-number summary of one ranking (raw or corrected)."""
    stats = {
        "mrr": (data["rr"], pooled), "mrr_macro": (data["rr"], macro),
        "top1": (data["top1"], pooled), "top1_macro": (data["top1"], macro),
        "top5": (data["top5"], pooled), "top5_macro": (data["top5"], macro),
        "median_rank": (data["rank"], pooled_median),
        "candidates_mean": (data["candidates"], pooled),
    }
    return {name: estimate(values, index, stat) for name, (values, stat) in stats.items()} | {
        "items": int(len(data["rr"])), "cats": int(len(index.cats)),
        "items_with_exact_tie": int(data["tie"].sum())}


def verdict(interval, name_a, name_b):
    lo, hi = interval
    if lo > 0:
        return "A better", name_a
    if hi < 0:
        return "B better", name_b
    return "cannot tell", None


def compare_ranking(name_a, data_a, name_b, data_b, index):
    """Paired MRR difference, A minus B. The verdict uses the pooled whole-cat interval."""
    diff = np.asarray(data_a["rr"]) - np.asarray(data_b["rr"])
    pooled_est = estimate(diff, index, pooled)
    macro_est = estimate(diff, index, macro)
    word, winner = verdict(pooled_est["interval_95_cats"], name_a, name_b)
    return {"A": name_a, "B": name_b, "mrr_diff_A_minus_B": pooled_est["value"],
            "interval_95_cats": pooled_est["interval_95_cats"],
            "macro_mrr_diff_A_minus_B": macro_est["value"],
            "macro_interval_95_cats": macro_est["interval_95_cats"],
            "verdict": word, "better": winner}


def evaluate(model, tokenizer, corpus_dir, device, limit=0, seed=SEED) -> dict:
    """Plain-number summary for one model, for importers: both rankings, no pairs."""
    data = score_items(model, tokenizer, Path(corpus_dir), device, limit, seed)
    index = CatIndex(data["cats"])
    return {"items": len(data["cats"]), "cats": len(index.cats), "roster_size": data["roster_size"],
            **{f"{mode}_{k}": v for mode in data["ranking"] for k, v in summarize_ranking(
                data["ranking"][mode], index).items()}}


def check_output(path: Path) -> Path:
    if not path.resolve().is_relative_to(PRIVATE.resolve()):
        raise SystemExit("output must be under cache/tomcat_lm")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, action="append", required=True)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_CORPUS / "tokenizer_6000.json")
    ap.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--limit", type=int, default=0, help="score a seeded sample of items (quick runs)")
    args = ap.parse_args()
    check_output(args.output)
    names = [evalq.checkpoint_name(p) for p in args.checkpoint]
    if len(set(names)) != len(names):
        ap.error("checkpoint names must be distinct (parent directory names)")

    tokenizer = Tokenizer.load(args.tokenizer)
    device = torch.device(args.device)
    datas, models = {}, {}
    for name, path in zip(names, args.checkpoint):
        model, step = lm_sample.load_model(path, tokenizer, device)
        datas[name] = score_items(model, tokenizer, args.corpus_dir, device, args.limit, SEED)
        models[name] = {"checkpoint": str(path), "step": step, "length": model.cfg.max_length}
        print(f"{name}: scored", flush=True)

    cats = datas[names[0]]["cats"]
    index = CatIndex(cats)
    checkpoints = {}
    for name in names:
        ranking = {mode: summarize_ranking(datas[name]["ranking"][mode], index) for mode in ("raw", "corrected")}
        checkpoints[name] = {**models[name], **ranking}
    pairs = []
    for a, b in itertools.combinations(names, 2):
        pairs.append({"A": a, "B": b, **{mode: compare_ranking(a, datas[a]["ranking"][mode], b,
                                                             datas[b]["ranking"][mode], index)
                                         for mode in ("raw", "corrected")}})

    report = {
        "corpus_dir": str(args.corpus_dir), "tokenizer": str(args.tokenizer),
        "items": len(cats), "cats": len(index.cats), "roster_size": datas[names[0]]["roster_size"],
        "items_by_split": dict(collections.Counter(datas[names[0]]["splits"])),
        "limit": args.limit, "bootstrap_resamples": BOOTSTRAP, "seed": SEED,
        "definitions": {
            "raw": "candidate line summed log likelihood under the year-steered prefix",
            "corrected": "raw minus the log likelihood of the candidate name alone (carrier) under the same prefix",
            "rank": "1 + number of candidates scoring higher; exact ties (1e-8) use expected rank",
            "mrr": "mean over items of expected reciprocal rank; pooled weights items equally",
            "mrr_macro": "mean over cats of per-cat mean reciprocal rank",
            "interval_95_cats": "percentile bootstrap resampling whole cats, pooling their items",
            "verdict": "A better if the pooled whole-cat interval of MRR(A) minus MRR(B) is above 0, B better if below 0"},
        "checkpoints": checkpoints, "pairs": pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for name in names:
        for mode in ("raw", "corrected"):
            s = checkpoints[name][mode]
            print(f"{name} {mode}: MRR {s['mrr']['value']:.3f} {s['mrr']['interval_95_cats']} "
                  f"macro {s['mrr_macro']['value']:.3f} top1 {s['top1']['value']:.3f} "
                  f"top5 {s['top5']['value']:.3f} median rank {s['median_rank']['value']:.1f} "
                  f"candidates {s['candidates_mean']['value']:.1f}")
    for p in pairs:
        for mode in ("raw", "corrected"):
            c = p[mode]
            print(f"{p['A']} - {p['B']} {mode}: MRR diff {c['mrr_diff_A_minus_B']:+.4f} "
                  f"cats {[round(x, 4) for x in c['interval_95_cats']]} -> {c['verdict']}")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
