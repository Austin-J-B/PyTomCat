"""Fixed-gallery retrieval check for research-only folded identity adapters.

The gallery always uses the unchanged cached R6 512-D references. The optional
adapted-query archive contains raw 1024-D vectors and is projected with the
checkpoint-verified R6 identity head.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("cache/trait_poc")
OUT = ROOT / "photo_refinement"
CHECKPOINT = Path("weights/R6_cat_DINOv3_encoder.pth")
BASE_FEATURES = ROOT / "anatomical_review/all_reference_backbone.npz"
BASE_MANIFEST = ROOT / "visual_review/manifest_all.json"
BASE_ANNOTATIONS = ROOT / "visual_review/results_exact/visual_annotations.csv"
EXTERNAL = [
    ("distinctive_review", ROOT / "anatomical_review/multiview_backbone.npz",
     ROOT / "distinctive_review/manifest.json", ROOT / "profile_appearance/visual_labels_distinctive.json"),
    ("coat_review_corrected", ROOT / "coat_review_corrected/backbone_features.npz",
     ROOT / "coat_review_corrected/evaluation_manifest.json", ROOT / "profile_appearance/visual_labels_coat.json"),
]
MIN_SEPARATION = timedelta(days=14)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value: Any) -> str:
    return str(value).strip().casefold()


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def load_sources():
    external_rows: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    external_cats: set[str] = set()
    cohort_meta = []
    for cohort, feature_path, manifest_path, label_path in EXTERNAL:
        feat = np.load(feature_path, allow_pickle=True)
        ids = feat["review_ids"].astype(int)
        raw = feat["backbone_features"].astype(np.float32)
        old = feat["embeddings"].astype(np.float32)
        meta = json.loads(str(feat["metadata_json"].item()))
        manifests = {int(x["review_id"]): x for x in json.loads(manifest_path.read_text(encoding="utf-8"))}
        labels_payload = json.loads(label_path.read_text(encoding="utf-8"))
        labels = {int(x["review_id"]): x for x in labels_payload.get("records", [])}
        image_sha = labels_payload.get("image_sha256_by_review_id", {})
        for rid, raw_vec, old_vec in zip(ids, raw, old):
            rid = int(rid)
            row = manifests[rid]
            label = labels.get(rid)
            if label and label.get("quality") == "good":
                expected = image_sha.get(str(rid))
                actual = meta.get("crop_sha256", {}).get(str(rid))
                if expected and actual and expected != actual:
                    raise ValueError(f"Photo-label/features hash mismatch at {cohort}:{rid}")
            cat = canonical(row["cat"])
            external_cats.add(cat)
            external_rows[(int(row["serial"]), int(row["crop"]))].append({
                "cat": cat, "timestamp": row["timestamp"], "serial": int(row["serial"]),
                "crop": int(row["crop"]), "review_id": rid, "cohort": cohort,
                "quality": label.get("quality") if label else None,
                "raw": raw_vec, "old": old_vec,
            })
        cohort_meta.append({"name": cohort, "features_sha256": sha(feature_path),
                            "manifest_sha256": sha(manifest_path), "labels_sha256": sha(label_path)})

    unique_external = {}
    for key, rows in external_rows.items():
        if len({r["cat"] for r in rows}) != 1:
            raise ValueError(f"A source key maps to multiple cats: {key}")
        ref = min(rows, key=lambda r: (r["timestamp"], r["cohort"], r["review_id"]))
        if any(not np.allclose(r["old"], ref["old"], atol=2e-6, rtol=0) for r in rows):
            raise ValueError(f"Duplicate source key has inconsistent cached embeddings: {key}")
        unique_external[key] = ref

    # Keep all cached original references except excluded and external cats.
    base = np.load(BASE_FEATURES, allow_pickle=True)
    base_ids = base["review_ids"].astype(int)
    base_old = base["embeddings"].astype(np.float32)
    manifest_rows = {int(x["review_id"]): x for x in json.loads(BASE_MANIFEST.read_text(encoding="utf-8"))}
    with BASE_ANNOTATIONS.open(encoding="utf-8-sig", newline="") as stream:
        annotation_rows = {int(x["review_id"]): x for x in csv.DictReader(stream)}
    original_refs = []
    for rid, emb in zip(base_ids, base_old):
        rid = int(rid)
        row, ann = manifest_rows[rid], annotation_rows[rid]
        cat = canonical(row["cat"])
        if ann.get("excluded") == "True" or cat in external_cats:
            continue
        original_refs.append({"cat": cat, "timestamp": row["timestamp"], "serial": int(row["serial"]),
                              "crop": int(row["crop"]), "review_id": rid, "cohort": "original_unchanged",
                              "old": emb})
    if len(original_refs) != 130 or len({r["cat"] for r in original_refs}) != 130:
        raise ValueError(f"Expected 130 unchanged nonexternal references, got {len(original_refs)}")
    external_refs = {}
    for cat in sorted(external_cats):
        matches = [row for row in unique_external.values() if row["cat"] == cat]
        if not matches:
            raise ValueError(f"No external reference photo for cat {cat}")
        external_refs[cat] = min(matches, key=lambda r: (r["timestamp"], r["serial"], r["crop"]))
    gallery = original_refs + list(external_refs.values())
    if len(gallery) != 159 or len({r["cat"] for r in gallery}) != 159:
        raise ValueError("Fixed gallery must have 130 original plus 29 external cat references")

    queries = []
    excluded = {"same_reference_source": 0, "less_than_14_days": 0}
    for key, rows in sorted(external_rows.items()):
        good = [r for r in rows if r["quality"] == "good"]
        if not good:
            continue
        query = min(good, key=lambda r: (r["timestamp"], r["cohort"], r["review_id"]))
        ref = external_refs[query["cat"]]
        if key == (ref["serial"], ref["crop"]):
            excluded["same_reference_source"] += 1
            continue
        if parse_time(query["timestamp"]) - parse_time(ref["timestamp"]) < MIN_SEPARATION:
            excluded["less_than_14_days"] += 1
            continue
        queries.append(query)
    return gallery, queries, external_refs, external_cats, excluded, cohort_meta


def retrieval_metrics(gallery: list[dict[str, Any]], queries: list[dict[str, Any]], embeddings: np.ndarray,
                      *, method: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    gallery_x = np.stack([row["old"] for row in gallery]).astype(np.float64)
    if not np.allclose(np.linalg.norm(gallery_x, axis=1), 1.0, atol=2e-5):
        raise ValueError("Cached reference embeddings are expected to be unit-normalized")
    gallery_cats = [row["cat"] for row in gallery]
    details = []
    for query, query_vec in zip(queries, embeddings):
        if not np.isclose(np.linalg.norm(query_vec), 1.0, atol=2e-5):
            raise ValueError("Query identity embeddings must be unit-normalized")
        sims = gallery_x @ query_vec.astype(np.float64)
        same_source = np.array([(r["serial"], r["crop"]) == (query["serial"], query["crop"]) for r in gallery])
        if np.any(same_source):
            sims[same_source] = -np.inf
        correct_idx = [i for i, cat in enumerate(gallery_cats) if cat == query["cat"]]
        if len(correct_idx) != 1:
            raise ValueError(f"Expected one same-cat gallery reference for query {query['cat']}")
        ci = correct_idx[0]
        correct_score = float(sims[ci])
        rank = 1 + int(np.sum(sims > correct_score))
        impostor = float(np.max(np.delete(sims, ci)))
        order = np.argsort(-sims, kind="stable")
        details.append({"method": method, "cat": query["cat"], "serial": query["serial"],
                        "crop": query["crop"], "timestamp": query["timestamp"],
                        "review_id": query["review_id"], "cohort": query["cohort"],
                        "reference_serial": gallery[ci]["serial"], "reference_crop": gallery[ci]["crop"],
                        "days_after_reference": (parse_time(query["timestamp"]) - parse_time(gallery[ci]["timestamp"])).total_seconds()/86400,
                        "correct_similarity": correct_score, "best_impostor_similarity": impostor,
                        "correct_margin": correct_score-impostor, "rank": rank,
                        "top1_correct": int(rank == 1), "top5_correct": int(rank <= 5),
                        "rank1_cat": gallery_cats[int(order[0])],
                        "rank2_cat": gallery_cats[int(order[1])],
                        "identical_source_removed": bool(np.any(same_source))})
    if not details:
        return {"queries": 0, "cats": 0, "top1": None, "top5": None, "mean_rank": None,
                "mean_reciprocal_rank": None, "mean_margin": None, "cat_macro_top1": None}, details
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in details:
        by_cat[row["cat"]].append(row)
    return {
        "queries": len(details), "cats": len(by_cat),
        "top1": float(np.mean([r["top1_correct"] for r in details])),
        "top5": float(np.mean([r["top5_correct"] for r in details])),
        "mean_rank": float(np.mean([r["rank"] for r in details])),
        "mean_reciprocal_rank": float(np.mean([1/r["rank"] for r in details])),
        "mean_margin": float(np.mean([r["correct_margin"] for r in details])),
        "cat_macro_top1": float(np.mean([np.mean([r["top1_correct"] for r in rows]) for rows in by_cat.values()])),
    }, details


def save_catalog_and_baseline() -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    gallery, queries, external_refs, external_cats, excluded, cohort_meta = load_sources()
    fold_doc = json.loads((OUT / "folds.json").read_text(encoding="utf-8"))
    fold_by_cat = {canonical(k): int(v) for k, v in fold_doc["fold_by_cat"].items()}
    for q in queries:
        if q["cat"] not in fold_by_cat:
            raise ValueError(f"Query cat is absent from held-out folds: {q['cat']}")
        q["fold"] = fold_by_cat[q["cat"]]
    old_embeddings = np.stack([q["old"] for q in queries]).astype(np.float32)
    metrics, details = retrieval_metrics(gallery, queries, old_embeddings, method="cached_old512")
    gallery_metadata = [{k: row[k] for k in ("cat", "timestamp", "serial", "crop", "review_id", "cohort")} for row in gallery]
    np.savez_compressed(OUT / "identity_retrieval_catalog.npz",
                        embeddings=np.stack([r["old"] for r in gallery]).astype(np.float32),
                        cats=np.asarray([r["cat"] for r in gallery]),
                        serials=np.asarray([r["serial"] for r in gallery], dtype=np.int64),
                        crops=np.asarray([r["crop"] for r in gallery], dtype=np.int64),
                        metadata_json=json.dumps({"source": "unchanged cached R6 512-D embeddings",
                            "gallery_rows": gallery_metadata, "cohort_inputs": cohort_meta,
                            "gallery_size": len(gallery), "source_identity": "(serial,crop)"}))
    np.savez_compressed(OUT / "identity_retrieval_queries.npz",
                        old_embeddings=old_embeddings,
                        raw_backbone_features=np.stack([q["raw"] for q in queries]).astype(np.float32),
                        cats=np.asarray([q["cat"] for q in queries]),
                        serials=np.asarray([q["serial"] for q in queries], dtype=np.int64),
                        crops=np.asarray([q["crop"] for q in queries], dtype=np.int64),
                        review_ids=np.asarray([q["review_id"] for q in queries], dtype=np.int64),
                        folds=np.asarray([q["fold"] for q in queries], dtype=np.int64),
                        timestamps=np.asarray([q["timestamp"] for q in queries]),
                        cohorts=np.asarray([q["cohort"] for q in queries]),
                        metadata_json=json.dumps({"query_source": "75 deduplicated good reviewed photo crops",
                            "eligible_queries": len(queries), "excluded": excluded,
                            "minimum_reference_separation_days": 14,
                            "folds_sha256": sha(OUT / "folds.json")}))
    with (OUT / "identity_retrieval_baseline.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader(); writer.writerows(details)
    report = {
        "research_only": True,
        "purpose": "Fixed-gallery identity retrieval baseline for held-out photo queries; reference vectors are unchanged cached production R6 embeddings.",
        "checkpoint_sha256": sha(CHECKPOINT),
        "identity_projection_verification": "identity_projection_verification.json",
        "catalog": {"original_unchanged_references": 130, "earliest_external_cat_references": len(external_refs),
                    "total_references": len(gallery), "unique_cats": len({r['cat'] for r in gallery}),
                    "source_identity": "(serial,crop)", "gallery_vectors_refreshed": False,
                    "external_reference_rule": "Earliest timestamp source-deduplicated photo per external cat"},
        "queries": {"good_unique_source_photos": 75, "eligible_queries": len(queries),
                    "eligible_cats": len({q['cat'] for q in queries}), "excluded": excluded,
                    "query_rule": "Distinct source from selected same-cat external gallery reference and at least 14 elapsed days later"},
        "folds_sha256": sha(OUT / "folds.json"),
        "cohort_inputs": cohort_meta,
        "baseline": metrics,
        "limitations": ["Gallery vectors are the original cached 512-D embeddings and are not recomputed or adapted.",
                        "Queries are an exploratory subset of previously studied photos; this is not a prospective accuracy estimate.",
                        "Only queries separated from the chosen same-cat reference by at least 14 days are included."]
    }
    (OUT / "identity_retrieval_baseline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def evaluate_adapted_queries() -> dict[str, Any]:
    """Score saved fold-adapted raw queries against the unchanged saved gallery."""
    import sys
    import torch

    sys.path.insert(0, "scripts")
    from trait_adapter_identity import (
        FEATURE_SPACE, FEATURE_STAGE, R6_CHECKPOINT_SHA256,
        load_identity_projection_head, project_raw_backbone,
    )

    gallery_npz = np.load(OUT / "identity_retrieval_catalog.npz", allow_pickle=True)
    query_npz = np.load(OUT / "identity_retrieval_queries.npz", allow_pickle=True)
    adapted_path = OUT / "adapter/adapted_query_features.npz"
    adapter_path = OUT / "adapter/adapter_folds.npz"
    if not adapted_path.exists() or not adapter_path.exists():
        raise FileNotFoundError("Fold-adapted query or adapter archive is not ready")
    adapted = np.load(adapted_path, allow_pickle=True)
    adapter_sha = sha(adapter_path)
    metadata = json.loads(str(adapted["metadata_json"].item()))
    if metadata.get("checkpoint_sha256") != R6_CHECKPOINT_SHA256 or sha(CHECKPOINT) != R6_CHECKPOINT_SHA256:
        raise ValueError("Adapted-query metadata/checkpoint does not match the guarded R6 checkpoint")
    if metadata.get("feature_space") != FEATURE_SPACE or metadata.get("feature_stage") != FEATURE_STAGE:
        raise ValueError("Adapted-query feature contract mismatch")
    if metadata.get("adapter_folds_sha256") != adapter_sha:
        raise ValueError("Adapted-query archive does not reference the current fold adapter archive")
    if metadata.get("norm_restoration") is not True:
        raise ValueError("Adapter metadata must attest restoration of raw input norms")

    adapter_rows = {}
    for i, (serial, crop) in enumerate(zip(adapted["serials"], adapted["crops"])):
        key = (int(serial), int(crop))
        if key in adapter_rows:
            raise ValueError(f"Duplicate adapted-query source key: {key}")
        adapter_rows[key] = i
    expected_keys = {(int(s), int(c)) for s, c in zip(query_npz["serials"], query_npz["crops"])}
    if len(adapter_rows) != len(adapted["serials"]):
        raise ValueError("Adapted query keys are not unique")
    if not expected_keys <= set(adapter_rows):
        raise ValueError(f"Missing adapted vectors for {len(expected_keys-set(adapter_rows))} eligible queries")

    fold_doc = json.loads((OUT / "folds.json").read_text(encoding="utf-8"))
    fold_by_cat = {canonical(k): int(v) for k, v in fold_doc["fold_by_cat"].items()}
    adapted_cats = [canonical(x) for x in adapted["cats"].tolist()]
    adapted_folds = adapted["folds"].astype(int).tolist()
    for i, cat in enumerate(adapted_cats):
        if cat not in fold_by_cat or adapted_folds[i] != fold_by_cat[cat]:
            raise ValueError(f"Adapted vector has incorrect held-out fold assignment at row {i}")
    source_rows = metadata.get("source_feature_hashes", [])
    observed_sources = {row.get("cohort"): row for row in source_rows if isinstance(row, dict)}
    expected_sources = {
        "distinctive_review": {
            "features_sha256": sha(ROOT / "anatomical_review/multiview_backbone.npz"),
            "manifest_sha256": sha(ROOT / "distinctive_review/manifest.json"),
            "rows": 51, "cats": 17,
        },
        "coat_review_corrected": {
            "features_sha256": sha(ROOT / "coat_review_corrected/backbone_features.npz"),
            "manifest_sha256": sha(ROOT / "coat_review_corrected/evaluation_manifest.json"),
            "rows": 48, "cats": 16,
        },
    }
    if set(observed_sources) != set(expected_sources) or any(
        any(observed_sources[name].get(key) != value for key, value in expected.items())
        for name, expected in expected_sources.items()
    ):
        raise ValueError("Adapter feature/manifest hashes or cohort sizes do not match the reviewed archives")
    if metadata.get("source_photo_refinement_folds_sha256") != sha(OUT / "folds.json"):
        raise ValueError("Adapted-query fold provenance does not match the fixed outer folds")

    q_cats = [canonical(x) for x in query_npz["cats"].tolist()]
    q_folds = query_npz["folds"].astype(int)
    q_keys = list(zip(query_npz["serials"].astype(int), query_npz["crops"].astype(int)))
    for cat, fold, key in zip(q_cats, q_folds, q_keys):
        idx = adapter_rows[key]
        if adapted_cats[idx] != cat or adapted_folds[idx] != int(fold):
            raise ValueError(f"Adapted vector identity/fold mismatch for source {key}")

    # Norm preservation is reported and asserted only to catch a broken export,
    # not to tune the adapter. The adaptation design specifies exact norm restore.
    adapted_raw = adapted["adapted_raw_backbone_features"].astype(np.float32)
    if adapted_raw.shape != (len(adapted_rows := adapter_rows), 1024):
        raise ValueError(f"Unexpected adapted feature shape {adapted_raw.shape}")
    original_raw = query_npz["raw_backbone_features"].astype(np.float64)
    selected_adapted = np.stack([adapted_raw[adapter_rows[key]] for key in q_keys]).astype(np.float64)
    norm_rel = np.abs(np.linalg.norm(selected_adapted, axis=1)-np.linalg.norm(original_raw, axis=1)) / np.linalg.norm(original_raw, axis=1)

    head = load_identity_projection_head(CHECKPOINT, expected_sha256=R6_CHECKPOINT_SHA256, device="cpu")
    adapted_embeddings = project_raw_backbone(torch.as_tensor(selected_adapted, dtype=torch.float32), head).cpu().numpy()
    gallery_rows = json.loads(str(gallery_npz["metadata_json"].item()))["gallery_rows"]
    gallery = []
    for i, row in enumerate(gallery_rows):
        gallery.append({**row, "old": gallery_npz["embeddings"][i]})
    queries = []
    for i in range(len(q_keys)):
        queries.append({"cat": q_cats[i], "serial": q_keys[i][0], "crop": q_keys[i][1],
                        "timestamp": str(query_npz["timestamps"][i]),
                        "review_id": int(query_npz["review_ids"][i]),
                        "cohort": str(query_npz["cohorts"][i])})
    adapted_metrics, adapted_details = retrieval_metrics(gallery, queries, adapted_embeddings, method="fold_adapted")
    baseline_metrics = json.loads((OUT / "identity_retrieval_baseline.json").read_text(encoding="utf-8"))["baseline"]
    baseline_rows = list(csv.DictReader((OUT / "identity_retrieval_baseline.csv").open(encoding="utf-8", newline="")))
    baseline_by_key = {(int(r["serial"]), int(r["crop"])): r for r in baseline_rows}
    paired = []
    for row in adapted_details:
        key = (row["serial"], row["crop"])
        old = baseline_by_key[key]
        if old["cat"] != row["cat"]:
            raise ValueError(f"Baseline/adapted query cat mismatch for source {key}")
        paired.append({"serial": row["serial"], "crop": row["crop"], "cat": row["cat"],
                       "fold": int(q_folds[len(paired)]),
                       "baseline_predicted_cat": old["rank1_cat"],
                       "adapted_predicted_cat": row["rank1_cat"],
                       "top1_prediction_agreement": int(old["rank1_cat"] == row["rank1_cat"]),
                       "baseline_rank": int(old["rank"]), "adapted_rank": row["rank"],
                       "baseline_top1": int(old["top1_correct"]), "adapted_top1": row["top1_correct"],
                       "baseline_top5": int(old["top5_correct"]), "adapted_top5": row["top5_correct"],
                       "baseline_margin": float(old["correct_margin"]), "adapted_margin": row["correct_margin"],
                       "rank_delta_adapted_minus_baseline": row["rank"]-int(old["rank"]),
                       "margin_delta_adapted_minus_baseline": row["correct_margin"]-float(old["correct_margin"])})
    deltas = {
        "top1_delta": adapted_metrics["top1"]-baseline_metrics["top1"],
        "top5_delta": adapted_metrics["top5"]-baseline_metrics["top5"],
        "mean_rank_delta": adapted_metrics["mean_rank"]-baseline_metrics["mean_rank"],
        "mean_reciprocal_rank_delta": adapted_metrics["mean_reciprocal_rank"]-baseline_metrics["mean_reciprocal_rank"],
        "mean_margin_delta": adapted_metrics["mean_margin"]-baseline_metrics["mean_margin"],
        "queries_top1_improved": sum(r["adapted_rank"] < r["baseline_rank"] for r in paired),
        "queries_top1_worsened": sum(r["adapted_rank"] > r["baseline_rank"] for r in paired),
        "queries_rank_unchanged": sum(r["adapted_rank"] == r["baseline_rank"] for r in paired),
        "queries_margin_improved": sum(r["margin_delta_adapted_minus_baseline"] > 0 for r in paired),
        "queries_margin_worsened": sum(r["margin_delta_adapted_minus_baseline"] < 0 for r in paired),
        "queries_margin_unchanged": sum(r["margin_delta_adapted_minus_baseline"] == 0 for r in paired),
        "top1_prediction_agreement_count": sum(r["top1_prediction_agreement"] for r in paired),
        "top1_prediction_agreement_rate": float(np.mean([r["top1_prediction_agreement"] for r in paired])),
        "top1_predicted_cat_changed_count": sum(not r["top1_prediction_agreement"] for r in paired),
    }
    changed_predictions = [
        {"serial": r["serial"], "crop": r["crop"], "true_cat": r["cat"],
         "baseline_predicted_cat": r["baseline_predicted_cat"],
         "adapted_predicted_cat": r["adapted_predicted_cat"],
         "baseline_correct": bool(r["baseline_top1"]), "adapted_correct": bool(r["adapted_top1"])}
        for r in paired if not r["top1_prediction_agreement"]
    ]
    report = {
        "research_only": True,
        "catalog_scope": "159 fixed references (130 unchanged original + earliest external reference per 29 cats); not the full production gallery",
        "gallery_vectors_refreshed": False,
        "checkpoint_sha256": R6_CHECKPOINT_SHA256,
        "adapter_archive_sha256": adapter_sha,
        "adapted_query_archive_sha256": sha(adapted_path),
        "eligible_queries": len(queries), "eligible_cats": len({q["cat"] for q in queries}),
        "norm_restoration": {"declared": True, "max_relative_error": float(norm_rel.max()),
                             "mean_relative_error": float(norm_rel.mean())},
        "baseline_old512": baseline_metrics, "adapted_fold_queries": adapted_metrics,
        "paired_deltas": deltas,
        "top1_prediction_agreement": {"queries_agree": deltas["top1_prediction_agreement_count"],
                                       "queries_total": len(paired),
                                       "rate": deltas["top1_prediction_agreement_rate"],
                                       "changed_query_predictions": changed_predictions},
        "limitations": ["Small, post hoc research cohort; the 159-reference gallery is a fixed curated comparison, not the production 11,741-reference gallery.",
                        "Each query uses its held-out cat fold adapter; gallery reference vectors remain the original cached 512-D embeddings.",
                        "No claim of production retrieval improvement or generalization is supported by this cohort."],
    }
    (OUT / "identity_retrieval_adapter_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (OUT / "identity_retrieval_adapted.csv").open("w", encoding="utf-8", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(adapted_details[0])); writer.writeheader(); writer.writerows(adapted_details)
    with (OUT / "identity_retrieval_paired.csv").open("w", encoding="utf-8", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=list(paired[0])); writer.writeheader(); writer.writerows(paired)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapted", action="store_true", help="Score fold-adapted query vectors against the fixed gallery")
    args = parser.parse_args()
    result = evaluate_adapted_queries() if args.adapted else save_catalog_and_baseline()
    print(json.dumps(result, indent=2))
