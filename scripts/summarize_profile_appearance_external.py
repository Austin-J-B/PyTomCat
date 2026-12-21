"""Refresh combined photo-level external metrics from saved frozen-head scores."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path("cache/trait_poc/profile_appearance")


def weighted_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float | None:
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    if not len(pos) or not len(neg):
        return None
    pair_mass = weights[pos, None] * weights[None, neg]
    wins = (scores[pos, None] > scores[None, neg]).astype(float)
    ties = (scores[pos, None] == scores[None, neg]).astype(float) * 0.5
    return float(np.sum(pair_mass * (wins + ties)) / np.sum(pair_mass))


def main() -> None:
    rows = []
    with (ROOT / "external_photo_scores.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            rows.append({**row, "review_id": int(row["review_id"]), "serial": int(row["serial"]),
                         "crop": int(row["crop"]), "label": int(row["label"]),
                         "head_logit": float(row["head_logit"])})

    by_source: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
    for row in rows:
        by_source[(row["trait"], row["serial"], row["crop"])].append(row)

    # Conflicting duplicate labels are excluded as unresolved. Repeated
    # equivalent views share one score averaged without using label preference.
    unique_rows: list[dict] = []
    source_keys_seen = defaultdict(int)
    source_conflicts = defaultdict(int)
    repeat_keys = defaultdict(int)
    for (trait, serial, crop), grouped in by_source.items():
        source_keys_seen[trait] += 1
        if len(grouped) > 1:
            repeat_keys[trait] += 1
        if len({r["label"] for r in grouped}) != 1:
            source_conflicts[trait] += 1
            continue
        cats = {r["cat"].strip().casefold() for r in grouped}
        if len(cats) != 1:
            raise ValueError(f"Source crop {serial}/{crop} maps to multiple cats")
        unique_rows.append({"trait": trait, "cat": next(iter(cats)), "serial": serial, "crop": crop,
                            "label": grouped[0]["label"],
                            "head_logit": float(np.mean([r["head_logit"] for r in grouped])),
                            "source_review_rows": len(grouped)})

    by_trait: dict[str, list[dict]] = defaultdict(list)
    for row in unique_rows:
        by_trait[row["trait"]].append(row)

    primary = {}
    photo_csv = []
    for trait, trait_rows in sorted(by_trait.items()):
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for row in trait_rows:
            by_cat[row["cat"]].append(row)
        labels = np.asarray([r["label"] for r in trait_rows], dtype=int)
        scores = np.asarray([r["head_logit"] for r in trait_rows], dtype=float)
        weights = np.asarray([1.0 / len(by_cat[r["cat"]]) for r in trait_rows], dtype=float)
        pos_cats = {r["cat"] for r in trait_rows if r["label"] == 1}
        neg_cats = {r["cat"] for r in trait_rows if r["label"] == 0}
        mixed_cats = []
        within_auc = []
        for cat, cat_rows in by_cat.items():
            cat_labels = np.asarray([r["label"] for r in cat_rows], dtype=int)
            if len(set(cat_labels.tolist())) > 1:
                mixed_cats.append(cat)
                cat_auc = weighted_auc(cat_labels, np.asarray([r["head_logit"] for r in cat_rows]),
                                       np.ones(len(cat_rows), dtype=float))
                if cat_auc is not None:
                    within_auc.append(cat_auc)
        primary[trait] = {
            "deduplicated_known_photos": len(trait_rows),
            "cats_with_known_photos": len(by_cat),
            "positive_photos": int(labels.sum()), "negative_photos": int(len(labels) - labels.sum()),
            "cats_with_any_positive": len(pos_cats), "cats_with_any_negative": len(neg_cats),
            "mixed_label_cats_included": len(mixed_cats),
            "equal_cat_weighted_auc": weighted_auc(labels, scores, weights),
            "within_cat_auc_cats": len(within_auc),
            "within_cat_mean_auc": float(np.mean(within_auc)) if within_auc else None,
            "duplicate_source_keys_repeated": repeat_keys.get(trait, 0),
            "conflicting_duplicate_source_keys_excluded": source_conflicts.get(trait, 0),
        }
        for row in trait_rows:
            photo_csv.append({k: row[k] for k in ("cat", "trait", "serial", "crop", "label",
                                                   "head_logit", "source_review_rows")})

    with (ROOT / "external_photo_scores_combined_deduplicated.csv").open(
            "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(photo_csv[0]))
        writer.writeheader()
        writer.writerows(photo_csv)

    report_path = ROOT / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    old_stable = report.get("external_transfer_combined_deduplicated", {})
    for trait, summary in old_stable.items():
        summary["mixed_label_cats_excluded_from_stable_view"] = primary.get(trait, {}).get(
            "mixed_label_cats_included", 0
        )
    report["external_transfer_combined_photo_level_primary"] = primary
    report["external_transfer_combined_stable_cat_secondary"] = old_stable
    report["external_deduplication"] = {
        "source_identity": "(serial, crop) from each cohort evaluation manifest",
        "unique_source_keys_processed_by_trait": dict(source_keys_seen),
        "repeated_source_keys_by_trait": dict(repeat_keys),
        "conflicting_duplicate_source_keys_excluded_by_trait": dict(source_conflicts),
        "conflicts_excluded_without_using_model_predictions": True,
        "photo_level_primary_metric": "Equal-cat-weighted AUC: each known photo gets weight 1 / known photos for its cat, so each cat contributes equal total weight; mixed-label cats are retained.",
        "stable_cat_secondary_metric": "Cat labels are retained only when all deduplicated known photos for that cat agree; mixed-label cats are excluded from this secondary stable-phenotype view.",
    }
    report.setdefault("limitations", []).append(
        "Profile appearance targets are photo-visible traits; a cat can legitimately have mixed labels across views. Primary external metrics retain mixed-label cats with equal total weight per cat; stable-cat metrics are secondary."
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(primary, indent=2))


if __name__ == "__main__":
    main()
