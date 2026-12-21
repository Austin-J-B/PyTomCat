"""Compare record-derived ear-tip expectations with independent visual review.

Whole-cat and head embeddings use the same active encoder. A record-prediction
score is not proof that an embedding detected an ear tip. Preserve that
distinction in output artifacts and keep crop regions separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from embedding_trait_poc import _auc, _bootstrap_intervals, _final_cav, _loo_cav_scores, _sha256
from embedding_trait_discovery import colony_audit
from probe_visual_annotations import nested_ridge_scores


def load_embeddings(path):
    with np.load(path, allow_pickle=False) as data:
        ids = [int(v) for v in data["review_ids"]]
        embeddings = np.asarray(data["embeddings"], dtype=np.float64)
        meta = json.loads(str(data["metadata_json"].item()))
    if len(ids) != len(set(ids)) or embeddings.shape != (len(ids), 512) or not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding rows")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero embedding")
    embeddings /= norms
    return {key: embeddings[i] for i, key in enumerate(ids)}, meta


def evaluate(x, y, groups, seed):
    if min(int((y == 1).sum()), int((y == 0).sum())) < 4:
        return {"status": "insufficient labels", "positive": int((y == 1).sum()), "negative": int((y == 0).sum())}
    cav = _loo_cav_scores(x, y)
    ridge, _ = nested_ridge_scores(x, y)
    direction, threshold, scale = _final_cav(x, y)
    centered = x-x.mean(axis=0)
    cy = y-y.mean()
    r = centered.T@cy/np.maximum(np.sqrt(np.square(centered).sum(axis=0)*np.square(cy).sum()), 1e-12)
    order = np.argsort(-np.abs(r))[:5]
    return {"status": "evaluated proxy", "positive": int((y == 1).sum()), "negative": int((y == 0).sum()),
            "cav_auc": _auc(y, cav), "cav_auc95": _bootstrap_intervals(y, cav, seed=seed)["auc95"],
            "nested_ridge_auc": _auc(y, ridge), "ridge_auc95": _bootstrap_intervals(y, ridge, seed=seed)["auc95"],
            "colony_holdout": colony_audit(x, groups, y.tolist()),
            "top_candidate_axes": [{"dimension_1_based": int(i+1), "r": float(r[i])} for i in order],
            "direction": direction, "threshold": threshold, "scale": scale, "all_r": r}


def run(args):
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = data["records"]
    profiles = {}
    with args.descriptions.open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.reader(stream))
    header = table.pop(0)
    from embedding_trait_poc import _NAME_PREFIX
    for row in table:
        if row and row[0].strip():
            profiles[_NAME_PREFIX.sub("", row[0]).strip().casefold()] = row[header.index("Location")]
    if data["metadata"]["description_sha256"] != _sha256(args.descriptions):
        raise ValueError("Description snapshot changed after candidate selection")
    whole, whole_meta = load_embeddings(args.whole_embeddings)
    head, head_meta = load_embeddings(args.head_embeddings)
    if whole_meta["manifest_sha256"] != data["metadata"]["source_manifest_sha256"]:
        raise ValueError("Whole-cat embeddings do not match source selection manifest")
    if head_meta["manifest_sha256"] != _sha256(args.head_manifest):
        raise ValueError("Head embeddings do not match head crop manifest")
    head_rows = json.loads(args.head_manifest.read_text(encoding="utf-8"))
    source_rows = {r["review_id"]:r for r in records}
    if {r["review_id"] for r in head_rows} != set(head):
        raise ValueError("Head manifest IDs do not match embeddings")
    for row in head_rows:
        if row["review_id"] not in source_rows or any(row[k] != source_rows[row["review_id"]][k] for k in ("cat", "serial", "crop")):
            raise ValueError("Head and whole-cat crop identity differ")
    if whole_meta["encoder_revision"] != head_meta["encoder_revision"]:
        raise ValueError("Both crop regions must use the same encoder revision")
    if head_meta.get("input_region") != "head":
        raise ValueError("Expected head-region embeddings")
    visual = {}
    for path in args.visual_reviews:
        for row in json.loads(path.read_text(encoding="utf-8")):
            key = int(row["review_id"])
            if key in visual or row["visible_tip"] not in (0, 1, None):
                raise ValueError("Invalid visual review")
            if row["visible_tip"] == 0 and not row["both_tips_fully_visible"]:
                raise ValueError("Intact-tip negative requires both tips visible")
            visual[key] = row
    if set(visual) != {int(r["review_id"]) for r in records}:
        raise ValueError("Visual reviews must cover every selected cat")
    agreed, conflicts, observations = [], [], []
    for row in records:
        key = int(row["review_id"])
        expected, observed = row["expected_tip_at_photo"], visual[key]["visible_tip"]
        item = {"review_id": key, "cat": row["cat"], "expected_tip_at_photo": expected,
                "observed_tip": observed, "head_crop_usable": visual[key]["head_crop_usable"],
                "record_reason": row["record_label_reason"], "review_notes": visual[key]["notes"]}
        observations.append(item)
        if expected is not None and observed is not None:
            (agreed if expected == observed else conflicts).append(item)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, coordinate_rows = {}, []
    cohorts = {
        "date_known_common_crops": [r for r in records if r["expected_tip_at_photo"] is not None and r["review_id"] in head and r["review_id"] in whole],
        "date_known_usable_heads": [r for r in records if r["expected_tip_at_photo"] is not None and r["review_id"] in head and r["review_id"] in whole and visual[r["review_id"]]["head_crop_usable"]],
        "visual_labels": [r for r in records if visual[r["review_id"]]["visible_tip"] is not None and r["review_id"] in head and r["review_id"] in whole and visual[r["review_id"]]["head_crop_usable"]],
    }
    for cohort_name, rows in cohorts.items():
        y = np.array([visual[r["review_id"]]["visible_tip"] if cohort_name == "visual_labels" else r["expected_tip_at_photo"] for r in rows], dtype=np.int8)
        groups = [profiles.get(r["cat"].casefold(), "") for r in rows]
        results[cohort_name] = {}
        for region, embeddings in (("whole_cat", whole), ("head", head)):
            x = np.stack([embeddings[r["review_id"]] for r in rows]) if rows else np.empty((0, 512))
            result = evaluate(x, y, groups, args.seed)
            direction = result.pop("direction", None)
            all_r = result.pop("all_r", None)
            if direction is not None:
                metadata = {"format": "tomcat_embedding_trait_cavs_v1", "encoder_revision": head_meta["encoder_revision"],
                            "embedding_dim": 512, "input_region": region,
                            "target": "observed_ear_tip" if cohort_name == "visual_labels" else "record_expected_tip_at_photo",
                            "cohort": cohort_name, "deployment_status": "research_only",
                            "validated_visual_ear_tip": False,
                            "label_source": "visual observations" if cohort_name == "visual_labels" else "dated TNR record proxy",
                            "source_manifest_sha256": _sha256(args.manifest),
                            "score_semantics": "standardized margin, not probability"}
                np.savez_compressed(args.output_dir/f"{cohort_name}_{region}_probe.npz",
                                    trait_names=np.array([metadata["target"]]), directions=direction[None, :],
                                    thresholds=np.array([result["threshold"]]), scales=np.array([result["scale"]]),
                                    metadata_json=np.array(json.dumps(metadata)))
                coordinate_rows.extend({"cohort": cohort_name, "input_region": region,
                                        "dimension_1_based": i+1, "correlation_r": float(value)} for i, value in enumerate(all_r))
            results[cohort_name][region] = result
    report = {"metadata": {**data["metadata"], "whole_embeddings_sha256": _sha256(args.whole_embeddings),
                            "head_embeddings_sha256": _sha256(args.head_embeddings),
                            "head_manifest_sha256": _sha256(args.head_manifest),
                            "visual_review_sha256": {str(p):_sha256(p) for p in args.visual_reviews},
                            "scope": "record proxies and visual observations kept separate; candidate axes have no multiplicity-adjusted test"},
              "visual_counts": {str(k):v for k,v in Counter(row['visible_tip'] for row in visual.values()).items()},
              "record_observation_agreements": len(agreed), "record_observation_conflicts": conflicts,
              "experiments": results}
    (args.output_dir/"tnr_refinement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for filename, rows in (("ear_observations.csv", observations), ("ear_candidate_coordinates.csv", coordinate_rows)):
        if rows:
            with (args.output_dir/filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    lines = ["# Ear-tip refinement using dated TNR records", "",
             "TNR status selects candidates; date-aware expectations remain weak labels. Missing procedure dates stay unknown. "
             "Same-day and year-only uncertainty are handled conservatively. Visual reviewers did not see status or identity names.", "",
             f"Visual review counts: {report['visual_counts']}. Record/automated-observation agreements: {len(agreed)}; conflicts: {len(conflicts)}. "
             "Conflicts do not establish incorrect TNR records: reviewers can miss a subtle tip, an image can obscure an ear, and localization can be wrong.", "",
             "| Cohort | Input region | Positive / negative | CAV AUC | Ridge AUC | Colony-held-out CAV AUC |",
             "|---|---|---:|---:|---:|---:|"]
    for cohort, regions in results.items():
        for region, r in regions.items():
            if r["status"] != "evaluated proxy":
                lines.append(f"| {cohort} | {region} | {r['positive']} / {r['negative']} | insufficient data | — | — |")
                continue
            colony = r["colony_holdout"]["pair_weighted_within_colony_auc"]
            lines.append(f"| {cohort} | {region} | {r['positive']} / {r['negative']} | {r['cav_auc']:.3f} | {r['nested_ridge_auc']:.3f} | {f'{colony:.3f}' if colony is not None else 'insufficient data'} |")
    lines.extend(["", "These cohorts are targeted by TNR records and are not a population prevalence sample. "
                  "Each input-region comparison uses the same cats within a cohort. Head embeddings use the same R6 encoder "
                  "on a different crop distribution and require separate probe artifacts. Record-target accuracy does not "
                  "validate an ear-tip detector. Whole-cat and head coordinate associations must not be merged.", "",
                  "Candidate coordinate correlations are exploratory, without a permutation/multiplicity correction. "
                  "Bootstrapped AUC intervals and full colony folds are in JSON. No production behavior was changed.", ""])
    (args.output_dir/"tnr_refinement.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"visual_counts": report['visual_counts'], "record_conflicts": len(conflicts)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "descriptions", "whole-embeddings", "head-embeddings", "head-manifest", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--visual-reviews", nargs="+", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261022)
    run(parser.parse_args())
