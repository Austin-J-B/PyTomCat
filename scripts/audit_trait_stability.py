"""Bootstrap coordinate stability and audit trait-score variation across photos.

Labels apply only to inspected crops. Scores on other photos are descriptive
repeatability checks, not additional verified trait labels or accuracy tests.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from embedding_trait_poc import _final_cav, _load_gallery, _sha256


def bootstrap_axes(x, y, *, seed, replicates):
    rng = np.random.default_rng(seed)
    positive, negative = x[y == 1], x[y == 0]
    original, _, _ = _final_cav(x, y)
    correlations, cosines, top_counts = [], [], np.zeros(x.shape[1], dtype=int)
    fraction = len(positive)/len(x)
    for _ in range(replicates):
        pos = positive[rng.integers(len(positive), size=len(positive))]
        neg = negative[rng.integers(len(negative), size=len(negative))]
        diff = pos.mean(axis=0)-neg.mean(axis=0)
        norm = float(np.linalg.norm(diff))
        cosines.append(float(diff @ original / max(norm, 1e-12)))
        joined = np.concatenate([pos, neg])
        r = diff * np.sqrt(fraction*(1-fraction))/np.maximum(joined.std(axis=0), 1e-10)
        correlations.append(r)
        top_counts[np.argsort(-np.abs(r))[:5]] += 1
    correlation_samples = np.stack(correlations)
    return correlation_samples, np.array(cosines), top_counts


def run(args):
    with args.annotations.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["excluded"].casefold() != "true"]
    if len({r["cat"].casefold() for r in rows}) != len(rows):
        raise ValueError("Stability audit requires one inspected reference crop per cat")
    with np.load(args.review_embeddings, allow_pickle=False) as data:
        ids = data["review_ids"].tolist()
        exact = data["embeddings"].astype(np.float64)
    lookup = {int(key): exact[i]/np.linalg.norm(exact[i]) for i, key in enumerate(ids)}
    x = np.stack([lookup[int(r["review_id"])] for r in rows])
    gallery, _, names, _ = _load_gallery(args.gallery)
    gallery = gallery.astype(np.float64)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-12)
    name_keys = np.array([n.casefold() for n in names])
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report["metadata"].get("review_embeddings_sha256") != _sha256(args.review_embeddings):
        raise ValueError("Trait report does not match inspected-crop embeddings")
    if report["metadata"]["gallery_sha256"] != _sha256(args.gallery):
        raise ValueError("Trait report does not match gallery")
    results, coordinate_rows, repeatability_rows = {}, [], []
    for k, (trait, prior) in enumerate(report["traits"].items()):
        if prior.get("status") != "mapped":
            continue
        indices = np.array([i for i, r in enumerate(rows) if r.get(trait) in ("0", "1")])
        y = np.array([int(rows[i][trait]) for i in indices], dtype=np.int8)
        known = x[indices]
        correlations, cosines, counts = bootstrap_axes(known, y, seed=args.seed+k, replicates=args.replicates)
        axes = []
        for a in prior["top_axes"]:
            d = int(a["dimension_1_based"])-1
            samples = correlations[:, d]
            item = {"dimension_1_based": d+1, "observed_r": a["r"],
                    "bootstrap_r95": np.quantile(samples, [.025, .975]).tolist(),
                    "same_sign_fraction": float(np.mean(samples * a["r"] > 0)),
                    "top5_selection_fraction": float(counts[d]/args.replicates)}
            axes.append(item)
            coordinate_rows.append({"trait": trait, **item,
                                    "bootstrap_r95": json.dumps(item["bootstrap_r95"])})
        # Pose and view are expected to change; repeatability has no trait-accuracy meaning.
        per_cat = []
        for local_i, row_i in enumerate(indices):
            row = rows[row_i]
            mask = name_keys == row["cat"].casefold()
            selected = int(row["gallery_row"])
            mask[selected] = False
            if int(mask.sum()) < 3:
                continue
            train = np.arange(len(y)) != local_i
            direction, threshold, scale = _final_cav(known[train], y[train])
            scores = (gallery[mask] @ direction - threshold)/scale
            reference = float((known[local_i] @ direction - threshold)/scale)
            p10, median, p90 = [float(v) for v in np.quantile(scores, [.1, .5, .9])]
            item = {"trait": trait, "cat": row["cat"], "reference_label": int(y[local_i]),
                    "other_gallery_crops": int(mask.sum()), "reference_crop_margin": reference,
                    "other_crop_p10": p10, "other_crop_median": median, "other_crop_p90": p90,
                    "same_margin_sign_as_reference": (median > 0) == (reference > 0)}
            per_cat.append(item)
            repeatability_rows.append(item)
        results[trait] = {
            "positive": int((y == 1).sum()), "negative": int((y == 0).sum()),
            "bootstrap_direction_cosine_median": float(np.median(cosines)),
            "bootstrap_direction_cosine_p10": float(np.quantile(cosines, .1)),
            "candidate_axes": axes, "repeatability_cats": len(per_cat),
            "other_crops_scored": sum(r["other_gallery_crops"] for r in per_cat),
            "reference_other_median_sign_agreement": float(np.mean([r["same_margin_sign_as_reference"] for r in per_cat])) if per_cat else None,
            "median_within_cat_p90_minus_p10": float(np.median([r["other_crop_p90"]-r["other_crop_p10"] for r in per_cat])) if per_cat else None,
        }
    metadata = {"replicates": args.replicates, "seed": args.seed,
                "report_sha256": _sha256(args.report), "annotations_sha256": _sha256(args.annotations),
                "review_embeddings_sha256": _sha256(args.review_embeddings),
                "gallery_sha256": _sha256(args.gallery),
                "selection_note": "axes were selected on the original sample; bootstrap ranges are descriptive, not post-selection-corrected intervals",
                "semantics": "bootstrap stability conditions on automated labels; repeated-photo scores are not verified accuracy"}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"stability.json").write_text(json.dumps({"metadata": metadata, "traits": results}, indent=2), encoding="utf-8")
    for name, records in (("axis_stability.csv", coordinate_rows), ("photo_repeatability.csv", repeatability_rows)):
        if records:
            with (args.output_dir/name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    lines = ["# Stability of the photo-derived trait map", "",
             "Each direction is resampled within its positive and negative cat groups. "
             "Coordinate intervals condition on the existing automated labels and do not include label uncertainty. "
             "Axes were selected on the original sample; these ranges are not post-selection-corrected intervals. "
             "Other-photo scores fit without the target cat and exclude its selected gallery crop; "
             "they measure score variation, not verified accuracy, because visibility can change.", "",
             "| Trait | Direction cosine, median / p10 | Top axis | Top-5 bootstrap frequency | Other-photo sign agreement | Cats with ≥3 other crops |",
             "|---|---:|---|---:|---:|---:|"]
    for trait, r in results.items():
        a = r["candidate_axes"][0]
        agreement = r["reference_other_median_sign_agreement"]
        lines.append(f"| {trait} | {r['bootstrap_direction_cosine_median']:.3f} / {r['bootstrap_direction_cosine_p10']:.3f} | "
                     f"d{a['dimension_1_based']} | {a['top5_selection_fraction']:.1%} | "
                     f"{f'{agreement:.1%}' if agreement is not None else '—'} | {r['repeatability_cats']} |")
    lines.extend(["", "High bootstrap stability does not establish semantic correctness. High agreement across photos "
                  "can also reflect stable identity or background shortcuts. A different score on a hidden body part "
                  "can be appropriate. Sampled negatives/positives remain photo-level labels.", ""])
    (args.output_dir/"stability.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"traits": len(results), "cat_trait_repeatability_rows": len(repeatability_rows)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("annotations", "review-embeddings", "gallery", "report", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    if args.replicates < 10:
        parser.error("Require at least 10 bootstrap samples")
    run(args)
