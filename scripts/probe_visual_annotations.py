"""Map photo-visible appearance labels supplied by automated visual reviewers.

One selected crop per cat; leave-one-cat-out CAV evaluation. Unknown labels
stay unknown. These model-produced annotations are exploratory, not human
ground truth, and apply only to the inspected crop, never all photos of a cat.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from embedding_trait_poc import (
    _auc, _axis_correlations, _bootstrap_intervals, _final_cav,
    _load_gallery, _loo_cav_scores, _sha256,
)


def read_reviewer(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    traits = lines[0].split(":", 1)[1].split()
    result = {}
    for line in lines[1:]:
        if not line.strip() or line.startswith("#"):
            continue
        values = line.split()
        if len(values) != len(traits) + 1 or any(v not in ("0", "1", "?") for v in values[1:]):
            raise ValueError(f"Invalid reviewer row: {line}")
        key = int(values[0])
        if key in result:
            raise ValueError(f"Duplicate reviewer ID {key}")
        result[key] = {t: None if v == "?" else int(v) for t, v in zip(traits, values[1:])}
    return result, traits


def merge_annotations(paths):
    merged = {}
    for path in paths:
        for row in json.loads(path.read_text(encoding="utf-8")):
            key = int(row["review_id"])
            labels = row["labels"]
            if any(v is not None and (type(v) is not int or v not in (0, 1)) for v in labels.values()):
                raise ValueError(f"Invalid label value for ID {key}")
            target = merged.setdefault(key, {"labels": {}, "description": "", "notes": []})
            overlap = set(target["labels"]) & set(labels)
            if overlap:
                raise ValueError(f"Duplicate annotation fields for ID {key}: {overlap}")
            target["labels"].update(labels)
            if row.get("description"):
                target["description"] = row["description"]
            target["notes"].append(row.get("notes", ""))
    return merged


def bh_adjust(values):
    names = sorted(values, key=values.get)
    adjusted, bound = {}, 1.0
    for i in range(len(names)-1, -1, -1):
        name = names[i]
        bound = min(bound, values[name] * len(names) / (i+1))
        adjusted[name] = bound
    return adjusted


def fit_ridge_direction(x, y):
    """Choose shrinkage by exact training-only LOO regression error."""
    centered = x - x.mean(axis=0)
    target = y.astype(float) * 2 - 1
    target_centered = target - target.mean()
    eigen, vectors = np.linalg.eigh(centered @ centered.T)
    eigen = np.maximum(eigen, 0)
    target_rotated = vectors.T @ target_centered
    best = None
    for alpha in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        shrink = eigen / (eigen + alpha)
        fitted = target.mean() + vectors @ (shrink * target_rotated)
        hat_diagonal = 1 / len(y) + np.square(vectors) @ shrink
        errors = (target - fitted) / np.maximum(1 - hat_diagonal, 1e-8)
        error = float(np.mean(np.square(errors)))
        if best is None or error < best[0]:
            best = (error, alpha)
    alpha = best[1]
    weight = centered.T @ (vectors @ (target_rotated / (eigen + alpha)))
    weight /= max(float(np.linalg.norm(weight)), 1e-12)
    raw = x @ weight
    pos, neg = raw[y == 1], raw[y == 0]
    threshold = float((pos.mean() + neg.mean()) / 2)
    scale = max(float(np.sqrt((pos.var() + neg.var()) / 2)), 1e-6)
    return weight, threshold, scale, alpha


def nested_ridge_scores(x, y):
    scores = np.empty(len(y))
    alphas = []
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        weight, threshold, scale, alpha = fit_ridge_direction(x[train], y[train])
        scores[i] = (x[i] @ weight - threshold) / scale
        alphas.append(alpha)
    return scores, alphas


def run(args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_id = {int(r["review_id"]): r for r in manifest}
    if len(by_id) != len(manifest):
        raise ValueError("Duplicate manifest IDs")
    annotations = merge_annotations(args.annotations)
    if args.corrections:
        for correction in json.loads(args.corrections.read_text(encoding="utf-8")):
            key, trait = int(correction["review_id"]), correction["trait"]
            value = correction["value"]
            if key not in annotations or trait not in annotations[key]["labels"]:
                raise ValueError("Correction references an unknown annotation")
            if value is not None and (type(value) is not int or value not in (0, 1)):
                raise ValueError("Invalid corrected label")
            annotations[key]["labels"][trait] = value
    reviewer, review_traits = read_reviewer(args.reviewer)
    if set(annotations) != set(by_id) or not set(reviewer).issubset(by_id):
        raise ValueError("Annotations must cover manifest IDs and reviewer IDs must be a subset")
    emb, _, names, _ = _load_gallery(args.gallery)
    if not np.isfinite(emb).all():
        raise ValueError("Nonfinite gallery")
    traits = sorted(set(t for row in annotations.values() for t in row["labels"]))
    excluded_ids = set(args.exclude_id)
    records = [r for r in manifest if int(r["review_id"]) not in excluded_ids]
    if len(set(r["cat"].casefold() for r in records)) != len(records):
        raise ValueError("This analysis requires one crop per cat")
    for r in records:
        if names[int(r["gallery_row"])].casefold() != r["cat"].casefold():
            raise ValueError("Manifest identity does not match gallery row")
    indices = [int(r["gallery_row"]) for r in records]
    x = emb[indices].astype(np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero gallery embedding")
    x /= norms
    review_metadata = None
    original_comparison = None
    if args.review_embeddings:
        with np.load(args.review_embeddings, allow_pickle=False) as data:
            review_metadata = json.loads(str(data["metadata_json"].item()))
            if review_metadata["manifest_sha256"] != _sha256(args.manifest):
                raise ValueError("Exact-crop embeddings do not match manifest")
            review_ids = [int(i) for i in data["review_ids"]]
            exact = np.asarray(data["embeddings"], dtype=np.float64)
        if (len(set(review_ids)) != len(review_ids) or exact.shape != (len(review_ids), x.shape[1])
                or not np.isfinite(exact).all()):
            raise ValueError("Invalid exact-crop embeddings")
        by_review_id = {key: exact[i] for i, key in enumerate(review_ids)}
        fresh = np.stack([by_review_id[int(r["review_id"])] for r in records])
        norms = np.linalg.norm(fresh, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("Zero exact-crop embedding")
        fresh /= norms
        original_comparison = {"median_cosine_to_gallery_crop": float(np.median((fresh*x).sum(axis=1))),
                               "min_cosine_to_gallery_crop": float(np.min((fresh*x).sum(axis=1)))}
        x = fresh
    with np.load(args.color_probes, allow_pickle=False) as p:
        prior_meta = json.loads(str(p["metadata_json"].item()))
        if prior_meta["gallery_sha256"] != _sha256(args.gallery):
            raise ValueError("Color probes and gallery must match")
        if review_metadata and review_metadata["encoder_revision"] != prior_meta["encoder_revision"]:
            raise ValueError("Exact-crop encoder and color probes must match")
        pnames = p["trait_names"].tolist()
        color_dirs = p["directions"][[pnames.index(t) for t in ("gray", "white", "black", "brown", "orange")]]
    _, s, vt = np.linalg.svd(color_dirs.astype(np.float64), full_matrices=False)
    basis = vt[s > s[0] * 1e-8]
    color_removed = x - (x @ basis.T) @ basis
    # Keep residual norms: normalizing again could reintroduce a magnitude cue.
    results, coordinates, probe_rows, ridge_rows, score_rows = {}, [], [], [], []
    for k, trait in enumerate(traits):
        values = [annotations[int(r["review_id"])]["labels"].get(trait) for r in records]
        known = np.array([v is not None for v in values])
        y = np.array([v for v in values if v is not None], dtype=np.int8)
        pos, neg = int((y == 1).sum()), int((y == 0).sum())
        overlap = [(i, values[i], reviewer.get(int(r["review_id"]), {}).get(trait))
                   for i, r in enumerate(records)
                   if trait in review_traits and values[i] is not None
                   and reviewer.get(int(r["review_id"]), {}).get(trait) is not None]
        agree = [(i, a) for i, a, b in overlap if a == b]
        result = {"positive": pos, "negative": neg, "unknown": len(values)-len(y),
                  "reviewer_overlap": len(overlap), "reviewer_agreements": len(agree),
                  "agreement_fraction": len(agree)/len(overlap) if overlap else None}
        results[trait] = result
        if min(pos, neg) < args.min_cats_per_label:
            result["status"] = "insufficient labels"
            continue
        a = x[known]
        scores = _loo_cav_scores(a, y)
        reduced_scores = _loo_cav_scores(color_removed[known], y)
        ridge_scores, ridge_alphas = nested_ridge_scores(a, y)
        reduced_ridge_scores, _ = nested_ridge_scores(color_removed[known], y)
        axis = _axis_correlations(a, y, seed=args.seed+k, permutations=args.permutations)
        result.update({"status": "mapped", "loo_auc": _auc(y, scores),
                       "loo_auc_ci": _bootstrap_intervals(y, scores, seed=args.seed+k)["auc95"],
                       "color_span_removed_loo_auc": _auc(y, reduced_scores),
                       "nested_ridge_loo_auc": _auc(y, ridge_scores),
                       "nested_ridge_loo_ci": _bootstrap_intervals(y, ridge_scores, seed=args.seed+k)["auc95"],
                       "color_span_removed_nested_ridge_auc": _auc(y, reduced_ridge_scores),
                       "outer_fold_ridge_alphas": ridge_alphas,
                       "top_axes": axis["top_axes"],
                       "max_axis_permutation_p": axis["max_stat_permutation_p"]})
        if agree:
            ay = np.array([v for _, v in agree], dtype=np.int8)
            if min(int((ay == 1).sum()), int((ay == 0).sum())) >= args.min_cats_per_label:
                ai = np.array([i for i, _ in agree])
                result["agreement_subset_loo_auc"] = _auc(ay, _loo_cav_scores(x[ai], ay))
                result["agreement_subset_counts"] = [int((ay == 1).sum()), int((ay == 0).sum())]
        for d, r in enumerate(axis["all_correlations"]):
            coordinates.append({"trait": trait, "dimension_1_based": d+1, "r": r})
        direction, threshold, scale = _final_cav(a, y)
        probe_rows.append((trait, direction, threshold, scale))
        rd, rt, rs, ra = fit_ridge_direction(a, y)
        ridge_rows.append((trait, rd, rt, rs))
        result["final_ridge_alpha"] = ra
        for i, actual, score, ridge_score in zip(np.flatnonzero(known), y, scores, ridge_scores):
            row = records[i]
            score_rows.append({"trait": trait, "cat": row["cat"], "review_id": row["review_id"],
                               "gallery_row": row["gallery_row"], "label": int(actual),
                               "held_out_margin": float(score), "nested_ridge_held_out_margin": float(ridge_score)})
    qvalues = bh_adjust({t: r["max_axis_permutation_p"] for t, r in results.items() if r["status"] == "mapped"})
    for t, q in qvalues.items():
        results[t]["axis_scan_bh_q"] = q
    metadata = {"format": "tomcat_embedding_trait_cavs_v1", "embedding_dim": int(x.shape[1]),
                "encoder_revision": prior_meta["encoder_revision"],
                "gallery_version": prior_meta["gallery_version"],
                "gallery_sha256": _sha256(args.gallery), "source_as_of": prior_meta["source_as_of"],
                "annotation_sha256": {str(p): _sha256(p) for p in args.annotations},
                "manifest_sha256": _sha256(args.manifest), "reviewer_sha256": _sha256(args.reviewer),
                "corrections_sha256": _sha256(args.corrections) if args.corrections else None,
                "label_source": "Luna agents inspecting numbered crops; second automated reviewer for 12 traits",
                "n_second_reviewed_crops": len(reviewer),
                "excluded_ids": sorted(excluded_ids), "n_cats": len(records),
                "min_cats_per_label": args.min_cats_per_label,
                "score_semantics": "signed standardized margin, not probability",
                "color_projection": "fixed color CAV span learned on existing gallery, not proof of semantic independence",
                "warning": "automated labels, selected crops, exploratory evaluation; no human ground truth"}
    if review_metadata:
        metadata.update({"review_embeddings_sha256": _sha256(args.review_embeddings),
                         "review_embedding_metadata": review_metadata,
                         "original_gallery_comparison": original_comparison})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"visual_trait_report.json").write_text(json.dumps({"metadata": metadata, "traits": results}, indent=2), encoding="utf-8")
    if probe_rows:
        np.savez_compressed(args.output_dir/"visual_trait_probes.npz",
                            trait_names=np.array([r[0] for r in probe_rows]),
                            directions=np.stack([r[1] for r in probe_rows]),
                            thresholds=np.array([r[2] for r in probe_rows]),
                            scales=np.array([r[3] for r in probe_rows]),
                            metadata_json=np.array(json.dumps(metadata)))
        np.savez_compressed(args.output_dir/"visual_trait_ridge_probes.npz",
                            trait_names=np.array([r[0] for r in ridge_rows]),
                            directions=np.stack([r[1] for r in ridge_rows]),
                            thresholds=np.array([r[2] for r in ridge_rows]),
                            scales=np.array([r[3] for r in ridge_rows]),
                            metadata_json=np.array(json.dumps({**metadata, "probe_method": "nested-training-LOO-selected ridge"})))
    def write_csv(filename, rows):
        if not rows:
            return
        with (args.output_dir/filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_csv("visual_dimension_map.csv", coordinates)
    write_csv("visual_held_out_scores.csv", score_rows)
    label_rows = []
    for r in manifest:
        key = int(r["review_id"])
        row = {**r, "excluded": key in excluded_ids, "description": annotations[key]["description"]}
        row.update({t: annotations[key]["labels"].get(t) for t in traits})
        row.update({"reviewer_"+t: reviewer.get(key, {}).get(t) for t in review_traits})
        label_rows.append(row)
    write_csv("visual_annotations.csv", label_rows)
    lines = ["# Photo-visible appearance dimensions", "",
             f"{len(records)} cats, one inspected crop each; {len(qvalues)} traits mapped from {len(traits)} attempted.", "",
             f"Labels come from Luna agents viewing numbered crops, with a second automated reviewer for 12 traits on {len(reviewer)} crops. "
             "Unknown/hidden regions are excluded. Identity names and catabase descriptions were hidden during labeling. "
             "These are model-generated labels, not independent human ground truth.", "",
             "| Trait | Positive / negative | CAV AUC [95% CI] | Ridge AUC | Color-span-removed ridge AUC | Agreement | Agreement-subset CAV AUC | Top dimension (r) | Axis scan q |",
             "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for t, r in results.items():
        if r["status"] != "mapped":
            continue
        ci = r["loo_auc_ci"]
        axis = r["top_axes"][0]
        agreement = f"{r['reviewer_agreements']}/{r['reviewer_overlap']}" if r["reviewer_overlap"] else "—"
        subset = f"{r['agreement_subset_loo_auc']:.3f}" if "agreement_subset_loo_auc" in r else "—"
        lines.append(f"| {t} | {r['positive']} / {r['negative']} | {r['loo_auc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
                     f"{r['nested_ridge_loo_auc']:.3f} | {r['color_span_removed_nested_ridge_auc']:.3f} | {agreement} | {subset} | "
                     f"d{axis['dimension_1_based']} ({axis['r']:+.3f}) | {r['axis_scan_bh_q']:.3f} |")
    lines.extend(["", "The color-span check projects out five existing coarse-color CAV directions before fitting each new trait. "
                  "It does not establish independence from all color information. Cat-held-out AUC evaluates traits on different cats; "
                  "it does not validate new camera conditions, all photos of a cat, or the truth of the automated labels. "
                  "The agreement subset reruns training/evaluation only on examples where both automated reviewers supplied the same label; "
                  "a smaller and easier sample can inflate this score. Different traits use different visible subsets.", "",
                  "Ridge uses a regularized linear direction. Each outer fold selects its shrinkage using only training cats "
                  "via exact inner leave-one-out regression error. The held-out cat never selects the hyperparameter. Both "
                  "CAV and ridge are reported to expose method sensitivity; selecting the larger observed AUC is not a new validation.", "",
                  f"Axis scans use {args.permutations} max-stat permutations over 512 dimensions, then BH correction across {len(qvalues)} evaluated traits. "
                  "Coordinates are correlations, not pure feature neurons. Confidence intervals resample cats and do not include label uncertainty. "
                  "Traits with fewer than eight examples on either side are especially tentative.", "", "## Insufficient labels", ""])
    for t, r in results.items():
        if r["status"] != "mapped":
            lines.append(f"- {t}: {r['positive']} positive / {r['negative']} negative / {r['unknown']} unknown.")
    lines.extend(["", "Source provenance, every coordinate, labels, descriptions, and held-out margins are saved alongside this report. "
                  "Final probe directions are fitted to all known labeled crops and are only for exploratory previews.", ""])
    (args.output_dir/"visual_trait_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"cats": len(records), "attempted": len(traits), "mapped": len(qvalues), "output": str(args.output_dir)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gallery", "manifest", "reviewer", "color-probes", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--annotations", nargs="+", type=Path, required=True)
    parser.add_argument("--corrections", type=Path)
    parser.add_argument("--review-embeddings", type=Path, help="Fresh embeddings of the exact inspected crops")
    parser.add_argument("--exclude-id", nargs="*", type=int, default=[])
    parser.add_argument("--min-cats-per-label", type=int, default=4)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    if args.min_cats_per_label < 2 or args.permutations < 1:
        parser.error("Require at least two cats per class and positive permutations")
    run(args)
