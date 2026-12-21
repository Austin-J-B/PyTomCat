"""Outer cat-group comparison of profile-label and photo-label frozen heads."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from train_profile_appearance_head import NEW_TRAITS, load_features, sha


ROOT = Path("cache/trait_poc")
OUT = ROOT / "photo_refinement"
COHORTS = [
    ("distinctive_review", ROOT / "anatomical_review/multiview_backbone.npz",
     ROOT / "distinctive_review/manifest.json",
     ROOT / "profile_appearance/visual_labels_distinctive.json"),
    ("coat_review_corrected", ROOT / "coat_review_corrected/backbone_features.npz",
     ROOT / "coat_review_corrected/evaluation_manifest.json",
     ROOT / "profile_appearance/visual_labels_coat.json"),
]
TRAIN_FEATURES = ROOT / "anatomical_review/all_reference_backbone.npz"
TRAIN_MANIFEST = ROOT / "visual_review/manifest_all.json"
TRAIN_ANNOTATIONS = ROOT / "visual_review/results_exact/visual_annotations.csv"
PROFILE_EVIDENCE = ROOT / "profile_appearance/profile_label_evidence.json"
SEED = 20261023
FOLDS = 5
STEPS = 800
PENALTY = 0.01
MIN_CLASS_CATS = 4
FALLBACK_RELIABILITY = 0.1
ARMS = ("profile_only_context", "profile_labels_on_photo_features", "photo_labels_with_profile_fallback")


def canonical(value: Any) -> str:
    return str(value).strip().casefold()


def weighted_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> float | None:
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    if not len(pos) or not len(neg):
        return None
    pair = weights[pos, None] * weights[None, neg]
    result = (scores[pos, None] > scores[None, neg]).astype(np.float64)
    result += 0.5 * (scores[pos, None] == scores[None, neg])
    return float(np.sum(pair * result) / np.sum(pair))


def load_external() -> tuple[list[dict[str, Any]], set[str], dict[str, str]]:
    source_views: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    external_cats: set[str] = set()
    label_hashes = {}
    encoder_contract = None
    for cohort_name, feat_path, manifest_path, label_path in COHORTS:
        ids, vectors, manifest, metadata = load_features(feat_path, manifest_path)
        contract = (metadata.get("encoder_revision"), metadata.get("weight_sha256"))
        if encoder_contract is None:
            encoder_contract = contract
        elif contract != encoder_contract:
            raise ValueError("External feature archives use different encoders")
        payload = json.loads(label_path.read_text(encoding="utf-8"))
        label_hashes[cohort_name] = sha(label_path)
        by_id = {int(row["review_id"]): row for row in payload.get("records", [])}
        image_hashes = payload.get("image_sha256_by_review_id", {})
        row_for_id = {int(row["review_id"]): row for row in manifest.values()}
        for index, rid in enumerate(ids):
            row = row_for_id[rid]
            source_key = (int(row["serial"]), int(row["crop"]))
            cat = canonical(row["cat"])
            external_cats.add(cat)
            label_row = by_id.get(rid)
            if label_row is None or label_row.get("quality") != "good":
                continue
            expected_hash = image_hashes.get(str(rid))
            feature_hash = metadata.get("crop_sha256", {}).get(str(rid))
            if expected_hash and feature_hash and expected_hash != feature_hash:
                raise ValueError(f"Reviewed pixels differ from features at {cohort_name}:{rid}")
            source_views[source_key].append({
                "cat": cat, "feature": vectors[index], "labels": label_row["labels"],
                "cohort": cohort_name, "review_id": rid,
            })
    views = []
    for (serial, crop), items in sorted(source_views.items()):
        cats = {item["cat"] for item in items}
        if len(cats) != 1:
            raise ValueError(f"Source crop {serial}/{crop} maps to multiple cats")
        vectors = np.stack([item["feature"] for item in items])
        if float(np.min(vectors @ vectors[0])) < 0.9999:
            raise ValueError(f"Duplicate source crop has inconsistent features: {serial}/{crop}")
        labels: dict[str, int | None] = {}
        conflicts = {}
        for trait in NEW_TRAITS:
            vals = {item["labels"].get(trait) for item in items
                    if type(item["labels"].get(trait)) is int and item["labels"].get(trait) in (0, 1)}
            if len(vals) > 1:
                labels[trait] = None
                conflicts[trait] = True
            else:
                labels[trait] = next(iter(vals)) if vals else None
        views.append({"serial": serial, "crop": crop, "cat": next(iter(cats)),
                      "feature": vectors.mean(axis=0) / np.linalg.norm(vectors.mean(axis=0)),
                      "labels": labels, "duplicate_rows": len(items),
                      "duplicate_conflicts": conflicts,
                      "review_ids": [int(item["review_id"]) for item in items]})
    return views, external_cats, label_hashes


def fit_multi(x: np.ndarray, y: np.ndarray, weights: np.ndarray,
              eligible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fixed Adam logistic fit; weights encode cat balance and source reliability."""
    torch.set_num_threads(1)
    xx = torch.tensor(x, dtype=torch.float32)
    yy = torch.tensor(np.nan_to_num(y), dtype=torch.float32)
    ww = torch.tensor(weights, dtype=torch.float32)
    columns = np.flatnonzero(eligible)
    out_w = np.zeros((x.shape[1], y.shape[1]), dtype=np.float32)
    out_b = np.zeros(y.shape[1], dtype=np.float32)
    if not len(columns):
        return out_w, out_b
    w = torch.zeros((x.shape[1], len(columns)), requires_grad=True)
    b = torch.zeros(len(columns), requires_grad=True)
    optimizer = torch.optim.Adam([w, b], lr=.05)
    for _ in range(STEPS):
        optimizer.zero_grad()
        logits = xx @ w + b
        losses = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, yy[:, columns], reduction="none")
        loss = (losses * ww[:, columns]).sum(0).mean()
        loss = loss + PENALTY * w.square().sum(0).mean()
        loss.backward()
        optimizer.step()
    out_w[:, columns] = w.detach().numpy()
    out_b[columns] = b.detach().numpy()
    return out_w, out_b


def training_rows(base_x: np.ndarray, base_cats: list[str], profile: dict[str, dict[str, Any]],
                  views: list[dict[str, Any]], train_cats: set[str]):
    selected_views = [v for v in views if v["cat"] in train_cats]
    rows_x = list(base_x)
    row_cat = list(base_cats)
    row_kind = ["base_profile"] * len(base_cats)
    profile_y = []
    photo_y = []
    fallback_mask = []
    for cat in base_cats:
        values = profile.get(cat, {})
        profile_y.append([values.get(t) for t in NEW_TRAITS])
        photo_y.append([values.get(t) for t in NEW_TRAITS])
        fallback_mask.append([False] * len(NEW_TRAITS))
    for view in selected_views:
        rows_x.append(view["feature"])
        row_cat.append(view["cat"])
        row_kind.append("external_photo")
        p = profile.get(view["cat"], {})
        profile_y.append([p.get(t) for t in NEW_TRAITS])
        vals, falls = [], []
        for trait in NEW_TRAITS:
            value = view["labels"].get(trait)
            conflict = trait in view["duplicate_conflicts"]
            if type(value) is int and value in (0, 1):
                vals.append(value); falls.append(False)
            elif not conflict and p.get(trait) in (0, 1):
                vals.append(p[trait]); falls.append(True)
            else:
                vals.append(None); falls.append(False)
        photo_y.append(vals)
        fallback_mask.append(falls)
    return (np.asarray(rows_x, dtype=np.float32), np.asarray(profile_y, dtype=np.float64),
            np.asarray(photo_y, dtype=np.float64), row_cat, row_kind,
            np.asarray(fallback_mask, dtype=bool), selected_views)


def arm_weights(y_profile: np.ndarray, y_photo: np.ndarray, row_cats: list[str],
                row_kind: list[str], fallback: np.ndarray, external_views: list[dict[str, Any]],
                arm: str):
    nrows, ntraits = y_profile.shape
    y = y_profile.copy() if arm != "photo_labels_with_profile_fallback" else y_photo.copy()
    reliability = np.ones((nrows, ntraits), dtype=np.float64)
    if arm == "photo_labels_with_profile_fallback":
        reliability[fallback] = FALLBACK_RELIABILITY
    # For the two photo-feature arms, each cat's eligible photos first share
    # one view-normalized contribution per target. Fallback reliability is
    # applied afterward and is never renormalized away.
    weights = np.zeros_like(y, dtype=np.float64)
    for j in range(ntraits):
        eligible_count_by_cat = defaultdict(int)
        for i, cat in enumerate(row_cats):
            if np.isfinite(y[i, j]) and row_kind[i] == "external_photo":
                eligible_count_by_cat[cat] += 1
        for i, (cat, kind) in enumerate(zip(row_cats, row_kind)):
            if not np.isfinite(y[i, j]):
                continue
            weights[i, j] = 1.0 if kind == "base_profile" else 1.0 / eligible_count_by_cat[cat]
        # Use class multipliers from the profile-projection baseline for both
        # matched arms so B/C retain identical weights on their 130 base rows.
        baseline_y = y_profile
        baseline_cats, baseline_kinds = row_cats, row_kind
        baseline_raw = np.zeros(nrows, dtype=np.float64)
        baseline_eligible_count = defaultdict(int)
        for i, c in enumerate(baseline_cats):
            if np.isfinite(baseline_y[i, j]) and baseline_kinds[i] == "external_photo":
                baseline_eligible_count[c] += 1
        for i, (c, k) in enumerate(zip(baseline_cats, baseline_kinds)):
            if np.isfinite(baseline_y[i, j]):
                if arm == "profile_only_context" and k == "external_photo":
                    continue
                baseline_raw[i] = 1.0 if k == "base_profile" else 1.0 / baseline_eligible_count[c]
        class_mass = {label: float(baseline_raw[baseline_y[:, j] == label].sum()) for label in (0, 1)}
        multipliers = {label: (0.5 / mass if mass > 0 else 0.0) for label, mass in class_mass.items()}
        for label in (0, 1):
            weights[y[:, j] == label, j] *= multipliers[label]
        weights[:, j] *= reliability[:, j]
    # Eligibility counts cats per class; within-cat mixed labels can count in
    # both classes, matching photo-visible semantics.
    eligible = np.zeros(ntraits, dtype=bool)
    support = []
    for j, trait in enumerate(NEW_TRAITS):
        pos_cats = {c for c, value in zip(row_cats, y[:, j]) if value == 1}
        neg_cats = {c for c, value in zip(row_cats, y[:, j]) if value == 0}
        eligible[j] = min(len(pos_cats), len(neg_cats)) >= MIN_CLASS_CATS
        support.append({"positive_cats": len(pos_cats), "negative_cats": len(neg_cats),
                        "known_rows": int(np.isfinite(y[:, j]).sum()), "trained": bool(eligible[j])})
    return y, weights, eligible, support


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base_ids, base_features, base_manifest, base_meta = load_features(TRAIN_FEATURES, TRAIN_MANIFEST)
    with TRAIN_ANNOTATIONS.open(encoding="utf-8-sig", newline="") as stream:
        ann = {int(row["review_id"]): row for row in csv.DictReader(stream)}
    evidence = json.loads(PROFILE_EVIDENCE.read_text(encoding="utf-8"))
    profile = {canonical(row["cat"]): {trait: evidence_value.get("label")
                 for trait, evidence_value in row["traits"].items()}
               for row in evidence["rows"]}
    views, external_cats, label_hashes = load_external()
    # Preserve the whole 29-cat manifest exclusion union; external visual
    # rows are only the deduplicated good-labeled 75-photo subset.
    active_rows = [i for i, rid in enumerate(base_ids) if ann[rid].get("excluded") != "True"]
    all_base_cats = [canonical(base_manifest[base_ids[i]]["cat"]) for i in active_rows]
    if len(set(all_base_cats)) != len(all_base_cats):
        raise ValueError("Expected one active reference feature row per cat")
    external_cats |= {canonical(row["cat"]) for row in base_manifest.values()
                      if canonical(row["cat"]) in {canonical(c) for c in external_cats}}
    base_keep = [j for j, cat in enumerate(all_base_cats) if cat not in external_cats]
    base_cats = [all_base_cats[j] for j in base_keep]
    base_x = base_features[np.asarray(active_rows)[base_keep]]
    if len(base_cats) != 130:
        raise ValueError(f"Expected 130 nonexternal base profile cats, got {len(base_cats)}")
    external_group_cats = sorted(external_cats)
    rng = np.random.default_rng(SEED)
    shuffled = list(np.asarray(external_group_cats)[rng.permutation(len(external_group_cats))])
    fold_for_cat = {cat: fold for fold, group in enumerate(np.array_split(shuffled, FOLDS)) for cat in group}
    folds_doc = {"seed": SEED, "method": "deterministic shuffled cat groups; no label stratification",
                 "fold_count": FOLDS, "external_manifest_cats": external_group_cats,
                 "fold_by_cat": fold_for_cat,
                 "evaluation_labeled_cats": sorted({v["cat"] for v in views}),
                 "evaluation_labeled_source_photos": len(views)}
    (OUT / "folds.json").write_text(json.dumps(folds_doc, indent=2), encoding="utf-8")

    truth_rows = []
    for view in views:
        for trait in NEW_TRAITS:
            value = view["labels"].get(trait)
            if value in (0, 1):
                truth_rows.append({"cat": view["cat"], "serial": view["serial"], "crop": view["crop"],
                                   "trait": trait, "label": int(value), "fold": fold_for_cat[view["cat"]],
                                   "duplicate_rows": view["duplicate_rows"]})

    scored: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    head_w = np.zeros((FOLDS, len(ARMS), 1024, len(NEW_TRAITS)), dtype=np.float32)
    head_b = np.zeros((FOLDS, len(ARMS), len(NEW_TRAITS)), dtype=np.float32)
    head_active = np.zeros((FOLDS, len(ARMS), len(NEW_TRAITS)), dtype=bool)
    fold_support = {}
    for fold in range(FOLDS):
        heldout = {cat for cat, assigned in fold_for_cat.items() if assigned == fold}
        train_external_cats = external_cats - heldout
        x, y_profile, y_photo, row_cats, row_kind, fallback, train_views = training_rows(
            base_x, base_cats, profile, views, train_external_cats
        )
        test_views = [v for v in views if v["cat"] in heldout]
        test_x = np.stack([v["feature"] for v in test_views]) if test_views else np.empty((0, 1024))
        fold_support[str(fold)] = {"heldout_cats": sorted(heldout), "train_external_cats": sorted(train_external_cats),
                                   "train_photo_rows": len(train_views), "test_labeled_photos": len(test_views),
                                   "arms": {}}
        for arm_index, arm in enumerate(ARMS):
            y, weights, eligible, support = arm_weights(
                y_profile, y_photo, row_cats, row_kind, fallback, train_views, arm
            )
            if arm == "profile_only_context":
                keep = np.asarray([kind == "base_profile" for kind in row_kind])
                fit_x, fit_y, fit_weights = x[keep], y[keep], weights[keep]
                fit_cats = [c for c, k in zip(row_cats, row_kind) if k == "base_profile"]
                fit_eligible = np.zeros(len(NEW_TRAITS), dtype=bool)
                fit_support = []
                for j in range(len(NEW_TRAITS)):
                    pos = {c for c, value in zip(fit_cats, fit_y[:, j]) if value == 1}
                    neg = {c for c, value in zip(fit_cats, fit_y[:, j]) if value == 0}
                    fit_eligible[j] = min(len(pos), len(neg)) >= MIN_CLASS_CATS
                    fit_support.append({"positive_cats": len(pos), "negative_cats": len(neg),
                                        "known_rows": int(np.isfinite(fit_y[:, j]).sum()),
                                        "trained": bool(fit_eligible[j])})
            else:
                fit_x, fit_y, fit_weights = x, y, weights
                fit_eligible = eligible.copy()
                fit_support = support
            w, b = fit_multi(fit_x, fit_y, fit_weights, fit_eligible)
            head_w[fold, arm_index] = w; head_b[fold, arm_index] = b
            head_active[fold, arm_index] = fit_eligible
            fold_support[str(fold)]["arms"][arm] = {
                "training_rows": int(len(fit_x)), "training_cats": len(set(np.asarray(row_cats)[
                    np.asarray([kind == "base_profile" for kind in row_kind]) if arm == "profile_only_context"
                    else np.ones(len(row_kind), dtype=bool)])),
                "target_support": {trait: item for trait, item in zip(NEW_TRAITS, fit_support)},
                "profile_fallback_target_cells": int(fallback.sum())
                    if arm == "photo_labels_with_profile_fallback" else 0,
            }
            if arm != "profile_only_context":
                source_coverage = {}
                for trait in NEW_TRAITS:
                    profile_known = sum(profile.get(view["cat"], {}).get(trait) in (0, 1)
                                        for view in train_views)
                    visual_known = sum(view["labels"].get(trait) in (0, 1)
                                       and trait not in view["duplicate_conflicts"] for view in train_views)
                    fallback_known = sum(view["labels"].get(trait) is None
                                         and trait not in view["duplicate_conflicts"]
                                         and profile.get(view["cat"], {}).get(trait) in (0, 1)
                                         for view in train_views)
                    source_coverage[trait] = {
                        "external_train_photos": len(train_views),
                        "profile_projected_rows": profile_known if arm == "profile_labels_on_photo_features" else None,
                        "photo_labeled_rows": visual_known if arm == "photo_labels_with_profile_fallback" else None,
                        "profile_fallback_rows": fallback_known if arm == "photo_labels_with_profile_fallback" else None,
                        "unlabeled_rows_after_fallback": len(train_views) - visual_known - fallback_known
                            if arm == "photo_labels_with_profile_fallback" else None,
                    }
                fold_support[str(fold)]["arms"][arm]["external_training_label_sources"] = source_coverage
            if len(test_views):
                logits = test_x @ w + b
                for i, view in enumerate(test_views):
                    for j, trait in enumerate(NEW_TRAITS):
                        if view["labels"].get(trait) in (0, 1):
                            scored[arm].append({"arm": arm, "fold": fold, "cat": view["cat"],
                                "serial": view["serial"], "crop": view["crop"], "trait": trait,
                                "label": int(view["labels"][trait]), "score_logit": float(logits[i, j]),
                                "trained_output": bool(fit_eligible[j]),
                                "source_review_rows": view["duplicate_rows"]})

    np.savez_compressed(OUT / "fold_heads.npz", trait_names=np.asarray(NEW_TRAITS),
                        arm_names=np.asarray(ARMS), weights=head_w, bias=head_b,
                        trained=head_active,
                        metadata_json=json.dumps({"research_only": True, "encoder_revision": base_meta.get("encoder_revision"),
                          "weight_sha256": base_meta.get("weight_sha256"), "feature_space": "backbone_output",
                          "profile_fallback_reliability": FALLBACK_RELIABILITY, "steps": STEPS,
                          "penalty": PENALTY, "folds": FOLDS, "seed": SEED}))

    score_csv = OUT / "outer_photo_scores.csv"
    flat_scores = [row for arm in ARMS for row in scored[arm]]
    with score_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat_scores[0]))
        writer.writeheader(); writer.writerows(flat_scores)

    metrics = {}
    for arm in ARMS:
        arm_metrics = {}
        for trait in NEW_TRAITS:
            rows = [r for r in scored[arm] if r["trait"] == trait and r["trained_output"]]
            if not rows:
                arm_metrics[trait] = {"known_photos_scored": 0, "cats_scored": 0,
                                      "positive_photos": 0, "negative_photos": 0,
                                      "equal_cat_weighted_photo_auc": None,
                                      "within_cat_mixed_view_cats": 0, "within_cat_mean_auc": None}
                continue
            by_cat = defaultdict(list)
            for row in rows:
                by_cat[row["cat"]].append(row)
            labels = np.asarray([r["label"] for r in rows], dtype=int)
            scores = np.asarray([r["score_logit"] for r in rows], dtype=float)
            weights = np.asarray([1.0 / len(by_cat[r["cat"]]) for r in rows], dtype=float)
            mixed_aucs = []
            for cat_rows in by_cat.values():
                cat_y = np.asarray([r["label"] for r in cat_rows], dtype=int)
                if len(set(cat_y.tolist())) > 1:
                    cat_s = np.asarray([r["score_logit"] for r in cat_rows])
                    auc = weighted_auc(cat_y, cat_s, np.ones(len(cat_y)))
                    if auc is not None:
                        mixed_aucs.append(auc)
            arm_metrics[trait] = {
                "known_photos_scored": len(rows), "cats_scored": len(by_cat),
                "positive_photos": int(labels.sum()), "negative_photos": int(len(labels) - labels.sum()),
                "cats_with_positive": len({r["cat"] for r in rows if r["label"] == 1}),
                "cats_with_negative": len({r["cat"] for r in rows if r["label"] == 0}),
                "mixed_label_cats_retained": sum(len({r["label"] for r in v}) > 1 for v in by_cat.values()),
                "equal_cat_weighted_photo_auc": weighted_auc(labels, scores, weights),
                "within_cat_mixed_view_cats": len(mixed_aucs),
                "within_cat_mean_auc": float(np.mean(mixed_aucs)) if mixed_aucs else None,
            }
        metrics[arm] = arm_metrics

    # Explicit matched-pair metric uses only heldout rows with scores from both
    # matched arms. It reports unchanged known-label denominator separately.
    pair_metrics = {}
    arm_b, arm_c = ARMS[1], ARMS[2]
    score_lookup = {arm: {(r["fold"], r["serial"], r["crop"], r["trait"]): r for r in scored[arm]}
                    for arm in (arm_b, arm_c)}
    for trait in NEW_TRAITS:
        common = []
        for key, row_b in score_lookup[arm_b].items():
            if key[3] == trait and key in score_lookup[arm_c] and row_b["trained_output"] and score_lookup[arm_c][key]["trained_output"]:
                common.append((row_b, score_lookup[arm_c][key]))
        pair_metrics[trait] = {"common_known_photos_scored": len(common),
                               "common_cats_scored": len({a["cat"] for a, _ in common}),
                               "profile_label_baseline_auc": None, "photo_label_fallback_auc": None,
                               "delta_equal_cat_weighted_auc": None}
        if common:
            labels = np.asarray([a["label"] for a, _ in common], dtype=int)
            cats = [a["cat"] for a, _ in common]
            wts = np.asarray([1.0 / sum(c == cat for c in cats) for cat in cats])
            s_b = np.asarray([a["score_logit"] for a, _ in common])
            s_c = np.asarray([b["score_logit"] for _, b in common])
            auc_b, auc_c = weighted_auc(labels, s_b, wts), weighted_auc(labels, s_c, wts)
            pair_metrics[trait].update({"profile_label_baseline_auc": auc_b,
                                        "photo_label_fallback_auc": auc_c,
                                        "delta_equal_cat_weighted_auc": auc_c - auc_b
                                          if auc_b is not None and auc_c is not None else None})

    target_coverage = {}
    for trait in NEW_TRAITS:
        rows = [r for r in truth_rows if r["trait"] == trait]
        by_cat = defaultdict(list)
        for row in rows:
            by_cat[row["cat"]].append(row["label"])
        target_coverage[trait] = {
            "known_source_photos": len(rows), "known_cats": len(by_cat),
            "positive_photos": sum(r["label"] == 1 for r in rows),
            "negative_photos": sum(r["label"] == 0 for r in rows),
            "cats_with_both_labels": sum(len(set(values)) > 1 for values in by_cat.values()),
        }
    report = {
        "metadata": {"research_only": True, "calibrated": False,
            "encoder_revision": base_meta.get("encoder_revision"), "weight_sha256": base_meta.get("weight_sha256"),
            "feature_space": "1024-D final backbone output before identity projection",
            "source_features_sha256": sha(TRAIN_FEATURES), "source_manifest_sha256": sha(TRAIN_MANIFEST),
            "source_annotations_sha256": sha(TRAIN_ANNOTATIONS), "profile_evidence_sha256": sha(PROFILE_EVIDENCE),
            "external_label_hashes": label_hashes,
            "external_inputs": [{"name": name, "features_sha256": sha(features),
                                 "manifest_sha256": sha(manifest), "labels_sha256": sha(labels)}
                                for name, features, manifest, labels in COHORTS],
            "external_union_manifest_cats_excluded_from_base": len(external_cats),
            "base_profile_training_cats": len(base_cats), "outer_fold_external_group_cats": len(external_cats),
            "deduplicated_good_photo_source_rows": len(views),
            "deduplicated_good_photo_source_keys_sha256": hashlib.sha256(
                "\n".join(f"{v['serial']}:{v['crop']}" for v in views).encode("utf-8")).hexdigest(),
            "good_photo_cats": len({v["cat"] for v in views}),
            "one_manifest_cat_without_good_photo_label": sorted(external_cats - {v["cat"] for v in views}),
            "source_identity": "(serial,crop)", "fallback_reliability": FALLBACK_RELIABILITY,
            "fallback_weighting": "1 / eligible photo views per cat and target, then multiply profile fallback by 0.1; no post-reliability per-cat renormalization",
            "class_weighting": "For matched B/C arms, per-target positive/negative multipliers are derived from the profile-projection arm and shared, preserving identical base-row weights and fallback reliability ratios. The profile-only context arm derives its multipliers from the 130 base rows alone.",
            "steps": STEPS, "penalty": PENALTY, "min_class_cats": MIN_CLASS_CATS,
            "outer_folds": FOLDS, "fold_seed": SEED,
            "no_threshold_selection": True, "no_encoder_finetuning": True,
            "all_photo_rows_used_for_training_are_good_quality": True},
        "arms": {
            "profile_only_context": "130 nonexternal original profile-labeled cats only; contextual, not matched on external photo inputs",
            "profile_labels_on_photo_features": "Same 130 base profile rows plus nonheldout external photo features labeled by their cat's profile targets",
            "photo_labels_with_profile_fallback": "Same 130 base rows and external photo features; reviewed label where known, otherwise known profile label at fixed 0.1 reliability; duplicate-label conflicts stay excluded",
        },
        "fold_support": fold_support, "photo_label_coverage": target_coverage,
        "outer_metrics": metrics, "matched_pair_metrics": pair_metrics,
        "limitations": [
            "Post hoc exploratory evaluation on previously studied cats/photos; not a pristine prospective holdout.",
            "Visual annotations are partially blind exploratory judgments and are not certified ground truth.",
            "The matched arms share training cats and photo features, but their known-label masks differ; score changes are not a pure label-only causal estimate.",
            "Photo-visible traits can vary across views. Primary metrics retain mixed-label cats and weight each cat equally; within-cat AUC is descriptive.",
            "Profile descriptions are weak targets; fallback weight is fixed at 0.1 and was not tuned on outer-fold scores.",
            "Scores are uncalibrated logits, not probabilities or visibility guarantees. No identity explanations, encoder training, threshold activation, or deployment.",
        ],
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(OUT / "report.json"), "metrics": metrics,
                      "matched_pair_metrics": pair_metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
