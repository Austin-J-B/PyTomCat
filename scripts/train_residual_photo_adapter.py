"""Train one frozen-R6 feature-neck residual adapter on cached features."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from refine_photo_appearance_head import (
    COHORTS, FALLBACK_RELIABILITY, NEW_TRAITS, OUT as PHOTO_ROOT, SEED,
    TRAIN_ANNOTATIONS, TRAIN_FEATURES, TRAIN_MANIFEST, PROFILE_EVIDENCE,
    arm_weights, canonical, load_external, sha, training_rows, weighted_auc,
)
from train_profile_appearance_head import load_features
from trait_adapter_identity import (
    R6_CHECKPOINT_SHA256, load_identity_projection_head,
)


OUT = Path("cache/trait_poc/photo_refinement/adapter")
CHECKPOINT = Path("weights/R6_cat_DINOv3_encoder.pth")
PHOTO_FOLDS = PHOTO_ROOT / "folds.json"
PHOTO_HEADS = PHOTO_ROOT / "fold_heads.npz"
RANK = 16
RESIDUAL_CAP = 0.02
TRAIT_WEIGHT = 1.0
IDENTITY_WEIGHT = 10.0
FEATURE_PENALTY = 0.01
ADAM_LR = 1e-3
STEPS = 800
LOSS_TARGETS = ("pattern_tabby", "coat_color_black")
ARM_INDEX = 2  # photo_labels_with_profile_fallback


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ResidualAdapter(nn.Module):
    def __init__(self, rank: int, cap: float):
        super().__init__()
        self.down = nn.Linear(1024, rank, bias=True)
        self.up = nn.Linear(rank, 1024, bias=True)
        self.cap = cap
        nn.init.kaiming_uniform_(self.down.weight, a=np.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, raw: torch.Tensor):
        norms = torch.linalg.vector_norm(raw, ord=2, dim=1, keepdim=True)
        unit = raw / norms.clamp_min(1e-12)
        proposed = self.up(torch.tanh(self.down(unit)))
        proposed_norm = torch.linalg.vector_norm(proposed, ord=2, dim=1, keepdim=True)
        scale = torch.clamp(self.cap / proposed_norm.clamp_min(1e-12), max=1.0)
        delta = proposed * scale
        adapted_unit = F.normalize(unit + delta, p=2, dim=1)
        adapted_raw = adapted_unit * norms
        return adapted_raw, adapted_unit, delta, unit


def raw_source_features() -> tuple[dict[tuple[int, int], np.ndarray], dict[str, Any]]:
    mapping: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    input_metadata = []
    for cohort_name, feature_path, manifest_path, _labels_path in COHORTS:
        with np.load(feature_path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            ids = data["review_ids"].astype(int).tolist()
            raw = data["backbone_features"].astype(np.float32)
        manifest = {int(r["review_id"]): r for r in json.loads(manifest_path.read_text(encoding="utf-8"))}
        if (set(ids) != set(manifest) or metadata.get("manifest_sha256") != file_sha256(manifest_path)
                or raw.shape != (len(ids), 1024) or not np.isfinite(raw).all()
                or np.any(np.linalg.norm(raw, axis=1) <= 1e-12)
                or metadata.get("encoder_revision") != "R6"
                or metadata.get("weight_sha256") != R6_CHECKPOINT_SHA256
                or metadata.get("feature_spaces", {}).get("backbone_features")
                   != "1024-D final backbone output before R6 identity projection"):
            raise ValueError(f"Invalid raw R6 feature source: {feature_path}")
        for rid, vector in zip(ids, raw):
            row = manifest[rid]
            mapping[(int(row["serial"]), int(row["crop"]))].append(vector)
        input_metadata.append({"cohort": cohort_name, "features_sha256": file_sha256(feature_path),
                               "manifest_sha256": file_sha256(manifest_path),
                               "rows": len(ids), "cats": len({canonical(r["cat"]) for r in manifest.values()})})
    output = {}
    duplicate_min_cosine = 1.0
    duplicate_count = 0
    for key, vectors in mapping.items():
        if len(vectors) > 1:
            duplicate_count += 1
            unit = np.stack(vectors) / np.linalg.norm(np.stack(vectors), axis=1, keepdims=True)
            duplicate_min_cosine = min(duplicate_min_cosine, float(np.min(unit @ unit[0])))
            if duplicate_min_cosine < 0.9999:
                raise ValueError(f"Repeated source crop has inconsistent raw features: {key}")
        output[key] = np.mean(np.stack(vectors), axis=0).astype(np.float32)
    return output, {"inputs": input_metadata, "unique_manifest_source_photos": len(output),
                    "repeated_source_keys": duplicate_count,
                    "duplicate_min_cosine": duplicate_min_cosine}


def load_base_raw() -> tuple[list[int], np.ndarray, dict[int, dict[str, Any]], dict[str, Any]]:
    with np.load(TRAIN_FEATURES, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        ids = data["review_ids"].astype(int).tolist()
        raw = data["backbone_features"].astype(np.float32)
        cached = data["embeddings"].astype(np.float32)
    manifest = {int(row["review_id"]): row for row in json.loads(TRAIN_MANIFEST.read_text(encoding="utf-8"))}
    if (set(ids) != set(manifest) or metadata.get("manifest_sha256") != file_sha256(TRAIN_MANIFEST)
            or raw.shape != (len(ids), 1024) or not np.isfinite(raw).all()
            or np.any(np.linalg.norm(raw, axis=1) <= 1e-12)
            or metadata.get("encoder_revision") != "R6"
            or metadata.get("weight_sha256") != R6_CHECKPOINT_SHA256
            or metadata.get("feature_spaces", {}).get("backbone_features")
               != "1024-D final backbone output before R6 identity projection"):
        raise ValueError("Invalid original raw R6 feature archive")
    return ids, raw, manifest, {**metadata, "cached_embeddings": cached}


def fit_adapter(raw_x: np.ndarray, labels: np.ndarray, trait_weights: np.ndarray,
                trait_cols: list[int], projector: nn.Module, *, steps: int = STEPS):
    device = torch.device("cpu")
    adapter = ResidualAdapter(RANK, RESIDUAL_CAP).to(device)
    adapter.train()
    raw = torch.as_tensor(raw_x, dtype=torch.float32, device=device)
    label_tensor = torch.as_tensor(np.nan_to_num(labels[:, trait_cols]), dtype=torch.float32, device=device)
    weight_tensor = torch.as_tensor(trait_weights[:, trait_cols], dtype=torch.float32, device=device)
    # Every training cat has total identity-distillation mass 1 before global
    # normalization; multiple external views therefore do not dominate.
    cats = np.asarray(row_cats_current)
    unique, counts = np.unique(cats, return_counts=True)
    count_map = dict(zip(unique.tolist(), counts.tolist()))
    identity_weights = torch.tensor([1.0 / count_map[c] for c in cats], dtype=torch.float32, device=device)
    identity_weights /= identity_weights.sum()
    with torch.no_grad():
        teacher = F.normalize(projector(raw), p=2, dim=1).detach()
    optimizer = torch.optim.Adam(adapter.parameters(), lr=ADAM_LR)
    history = {"trait_loss": [], "identity_cosine_loss": [], "residual_penalty": [], "total_loss": []}
    trait_w = torch.as_tensor(photo_head_w[:, trait_cols], dtype=torch.float32, device=device)
    trait_b = torch.as_tensor(photo_head_b[trait_cols], dtype=torch.float32, device=device)
    projector.eval()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        adapted_raw, adapted_unit, delta, _unit = adapter(raw)
        # Direct forward through frozen eval-mode projection preserves gradients
        # with respect to adapted_raw while projector parameters stay frozen.
        student = F.normalize(projector(adapted_raw), p=2, dim=1)
        identity_per_row = 1.0 - (student * teacher).sum(dim=1)
        identity_loss = (identity_per_row * identity_weights).sum()
        logits = adapted_unit @ trait_w + trait_b
        bce = F.binary_cross_entropy_with_logits(logits, label_tensor, reduction="none")
        trait_loss = (bce * weight_tensor).sum(dim=0).mean()
        residual_ratio_sq = (torch.linalg.vector_norm(delta, ord=2, dim=1) / RESIDUAL_CAP).square()
        residual_penalty = (residual_ratio_sq * identity_weights).sum()
        total = TRAIT_WEIGHT * trait_loss + IDENTITY_WEIGHT * identity_loss + FEATURE_PENALTY * residual_penalty
        total.backward()
        optimizer.step()
        history["trait_loss"].append(float(trait_loss.detach()))
        history["identity_cosine_loss"].append(float(identity_loss.detach()))
        history["residual_penalty"].append(float(residual_penalty.detach()))
        history["total_loss"].append(float(total.detach()))
    adapter.eval()
    return adapter, history


def score_metrics(rows: list[dict[str, Any]], target_names: list[str]) -> dict[str, Any]:
    out = {}
    for trait in target_names:
        selected = [r for r in rows if r["trait"] == trait and r["trained_output"]]
        if not selected:
            out[trait] = {"known_photos": 0, "cats": 0, "equal_cat_weighted_auc": None}
            continue
        by_cat = defaultdict(list)
        for row in selected:
            by_cat[row["cat"]].append(row)
        y = np.asarray([r["label"] for r in selected], dtype=int)
        s = np.asarray([r["score_logit"] for r in selected], dtype=float)
        w = np.asarray([1.0 / len(by_cat[r["cat"]]) for r in selected])
        mixed_auc = []
        for cat_rows in by_cat.values():
            cy = np.asarray([r["label"] for r in cat_rows], dtype=int)
            if len(set(cy.tolist())) > 1:
                auc = weighted_auc(cy, np.asarray([r["score_logit"] for r in cat_rows]), np.ones(len(cy)))
                if auc is not None:
                    mixed_auc.append(auc)
        out[trait] = {"known_photos": len(selected), "cats": len(by_cat),
            "positive_photos": int(y.sum()), "negative_photos": int(len(y)-y.sum()),
            "cats_with_both_labels": sum(len({r["label"] for r in v}) > 1 for v in by_cat.values()),
            "equal_cat_weighted_auc": weighted_auc(y, s, w),
            "within_cat_mixed_cats": len(mixed_auc),
            "within_cat_mean_auc": float(np.mean(mixed_auc)) if mixed_auc else None}
    return out


def main() -> None:
    global row_cats_current, photo_head_w, photo_head_b
    OUT.mkdir(parents=True, exist_ok=True)
    with PHOTO_HEADS.open("rb") as stream:
        photo_head_sha = hashlib.sha256(stream.read()).hexdigest()
    heads = np.load(PHOTO_HEADS, allow_pickle=False)
    head_metadata = json.loads(str(heads["metadata_json"].item()))
    if (head_metadata.get("encoder_revision") != "R6"
            or head_metadata.get("weight_sha256") != R6_CHECKPOINT_SHA256
            or head_metadata.get("feature_space") != "backbone_output"
            or list(heads["arm_names"]).index("photo_labels_with_profile_fallback") != ARM_INDEX
            or str(heads["arm_names"][ARM_INDEX]) != "photo_labels_with_profile_fallback"
            or list(heads["trait_names"]) != list(NEW_TRAITS)):
        raise ValueError("Photo-C fold head artifact does not match R6 feature/readout contract")
    with PHOTO_FOLDS.open(encoding="utf-8") as stream:
        fold_doc = json.load(stream)
    with PROFILE_EVIDENCE.open(encoding="utf-8") as stream:
        profile_payload = json.load(stream)
    profile = {canonical(row["cat"]): {trait: evidence.get("label") for trait, evidence in row["traits"].items()}
               for row in profile_payload["rows"]}
    views, external_cats, label_hashes = load_external()
    raw_by_source, raw_manifest_meta = raw_source_features()
    for view in views:
        key = (view["serial"], view["crop"])
        if key not in raw_by_source:
            raise ValueError(f"No raw source feature for good photo {key}")
        view["feature"] = raw_by_source[key]
    if len(views) != 75:
        raise ValueError(f"Expected the audited 75 good deduplicated source photos, got {len(views)}")
    folds = {cat: int(fold) for cat, fold in fold_doc["fold_by_cat"].items()}
    if set(folds) != external_cats:
        raise ValueError("Photo-refinement outer folds do not cover the full external cat union")

    base_ids, base_raw, base_manifest, base_meta = load_base_raw()
    with TRAIN_ANNOTATIONS.open(encoding="utf-8-sig", newline="") as stream:
        annotations = {int(r["review_id"]): r for r in csv.DictReader(stream)}
    active_positions = [i for i, rid in enumerate(base_ids) if annotations[rid].get("excluded") != "True"]
    active_cats = [canonical(base_manifest[base_ids[i]]["cat"]) for i in active_positions]
    external_lower = {canonical(cat) for cat in external_cats}
    base_keep = [i for i, cat in enumerate(active_cats) if cat not in external_lower]
    base_cats = [active_cats[i] for i in base_keep]
    base_x = base_raw[np.asarray(active_positions)[base_keep]]
    if len(base_cats) != 130:
        raise ValueError(f"Expected 130 base profile cats, got {len(base_cats)}")
    # Verify exact frozen projector on saved old vectors before training.
    projector = load_identity_projection_head(CHECKPOINT, expected_sha256=R6_CHECKPOINT_SHA256, device="cpu")
    with torch.no_grad():
        projected = F.normalize(projector(torch.as_tensor(base_raw, dtype=torch.float32)), p=2, dim=1).numpy()
    cached = base_meta["cached_embeddings"]
    cached_unit = cached / np.linalg.norm(cached, axis=1, keepdims=True)
    projection_cosine = np.sum(projected * cached_unit, axis=1)
    projection_validation = {"rows": len(base_ids), "minimum_cosine": float(projection_cosine.min()),
                             "mean_cosine": float(projection_cosine.mean()),
                             "max_abs_cosine_error": float(np.max(np.abs(1-projection_cosine)))}
    if projection_validation["minimum_cosine"] < 0.9999:
        raise ValueError(f"Frozen identity projection failed cached-vector check: {projection_validation}")

    trait_index = {name: i for i, name in enumerate(NEW_TRAITS)}
    loss_cols = [trait_index[name] for name in LOSS_TARGETS]
    output_rows = []
    query_vectors = []
    fold_loss = {}
    saved_down_w = np.zeros((5, RANK, 1024), dtype=np.float32)
    saved_down_b = np.zeros((5, RANK), dtype=np.float32)
    saved_up_w = np.zeros((5, 1024, RANK), dtype=np.float32)
    saved_up_b = np.zeros((5, 1024), dtype=np.float32)
    fold_trained = np.zeros((5, len(NEW_TRAITS)), dtype=bool)
    for fold in range(5):
        torch.manual_seed(SEED + fold)
        heldout = {cat for cat, assigned in folds.items() if assigned == fold}
        train_external = external_lower - heldout
        raw_x, y_profile, y_photo, row_cats, row_kind, fallback, train_views = training_rows(
            base_x, base_cats, profile, views, train_external)
        labels_c, label_weights_c, trained_c, _support = arm_weights(
            y_profile, y_photo, row_cats, row_kind, fallback, train_views,
            "photo_labels_with_profile_fallback")
        readout_w = heads["weights"][fold, ARM_INDEX]
        readout_b = heads["bias"][fold, ARM_INDEX]
        head_trained = heads["trained"][fold, ARM_INDEX].astype(bool)
        photo_head_w, photo_head_b = readout_w, readout_b
        # C-fold readout must be the exact outer fold and trained without the
        # heldout cat union; the artifact has no all-data fallback path here.
        if np.any(~head_trained[loss_cols]):
            raise ValueError(f"Frozen C-fold readout lacks a selected loss target in fold {fold}")
        row_cats_current = np.asarray(row_cats)
        adapter, loss_history = fit_adapter(raw_x, labels_c, label_weights_c, loss_cols, projector)
        fold_loss[str(fold)] = {
            "heldout_cats": sorted(heldout), "train_external_cats": sorted(train_external),
            "training_rows": len(raw_x), "base_profile_rows": len(base_cats),
            "photo_rows": len(train_views), "loss_targets": list(LOSS_TARGETS),
            "readout_arm": "photo_labels_with_profile_fallback", "readout_fold": fold,
            "readout_sha256": photo_head_sha, "torch_seed": SEED + fold,
            "start_loss": {k: v[0] for k, v in loss_history.items()},
            "end_loss": {k: v[-1] for k, v in loss_history.items()},
        }
        saved_down_w[fold] = adapter.down.weight.detach().numpy()
        saved_down_b[fold] = adapter.down.bias.detach().numpy()
        saved_up_w[fold] = adapter.up.weight.detach().numpy()
        saved_up_b[fold] = adapter.up.bias.detach().numpy()
        fold_trained[fold] = head_trained
        test_views = [v for v in views if v["cat"] in heldout]
        test_raw = np.stack([v["feature"] for v in test_views])
        with torch.no_grad():
            t_raw = torch.as_tensor(test_raw, dtype=torch.float32)
            _adapt_raw, adapt_unit, delta, unit = adapter(t_raw)
            old_unit = F.normalize(t_raw, p=2, dim=1)
            delta_norms = torch.linalg.vector_norm(delta, ord=2, dim=1).numpy()
            feature_changes = torch.linalg.vector_norm(adapt_unit - old_unit, ord=2, dim=1).numpy()
            baseline_logits = old_unit.numpy() @ readout_w + readout_b
            adapted_logits = adapt_unit.numpy() @ readout_w + readout_b
            id_old = F.normalize(projector(t_raw), p=2, dim=1)
            id_new = F.normalize(projector(_adapt_raw), p=2, dim=1)
            id_cosines = (id_old * id_new).sum(1).numpy()
            adapted_raw_np = _adapt_raw.numpy()
        for i, view in enumerate(test_views):
            query_row = {"fold": fold, "cat": view["cat"], "serial": view["serial"],
                         "crop": view["crop"], "review_ids": view["review_ids"],
                         "input_norm": float(np.linalg.norm(test_raw[i])),
                         "capped_residual_norm": float(delta_norms[i]),
                         "actual_unit_feature_change": float(feature_changes[i]),
                         "identity_cosine_old_vs_adapted": float(id_cosines[i]),
                         "adapter_sha256": None}
            query_vectors.append({**query_row, "adapted_backbone_feature": adapted_raw_np[i]})
            for j, trait in enumerate(NEW_TRAITS):
                label = view["labels"].get(trait)
                if label not in (0, 1):
                    continue
                for mode, logits in (("baseline", baseline_logits), ("adapted", adapted_logits)):
                    output_rows.append({"fold": fold, "mode": mode, "cat": view["cat"],
                        "serial": view["serial"], "crop": view["crop"], "trait": trait,
                        "label": int(label), "score_logit": float(logits[i, j]),
                        "readout_trained": bool(head_trained[j]),
                        "loss_target": trait in LOSS_TARGETS,
                        "capped_residual_norm": float(delta_norms[i]),
                        "actual_unit_feature_change": float(feature_changes[i]),
                        "id_cosine_old_vs_adapted": float(id_cosines[i])})

    for fold in range(5):
        adapter_rows = [r for r in query_vectors if r["fold"] == fold]
        if adapter_rows:
            weight_digest = hashlib.sha256(saved_down_w[fold].tobytes() + saved_down_b[fold].tobytes()
                                           + saved_up_w[fold].tobytes() + saved_up_b[fold].tobytes()).hexdigest()
            for row in adapter_rows:
                row["adapter_sha256"] = weight_digest
    score_path = OUT / "outer_photo_trait_scores.csv"
    with score_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader(); writer.writerows(output_rows)
    adapted_path = OUT / "adapted_query_features.npz"
    query_meta_rows = [{k: v for k, v in row.items() if k != "adapted_backbone_feature"} for row in query_vectors]
    np.savez_compressed(adapted_path,
        review_ids=np.asarray([row["review_ids"][0] for row in query_vectors], dtype=np.int32),
        serials=np.asarray([row["serial"] for row in query_vectors], dtype=np.int64),
        crops=np.asarray([row["crop"] for row in query_vectors], dtype=np.int32),
        cats=np.asarray([row["cat"] for row in query_vectors]),
        folds=np.asarray([row["fold"] for row in query_vectors], dtype=np.int32),
        adapted_raw_backbone_features=np.stack([row["adapted_backbone_feature"] for row in query_vectors]),
        metadata_json=json.dumps({"feature_space": "backbone_output",
            "feature_stage": "final_backbone_pooled_before_identity_projection", "norm_restoration": True,
            "source_photo_refinement_folds_sha256": file_sha256(PHOTO_FOLDS),
            "source_feature_hashes": raw_manifest_meta["inputs"],
            "adapter_folds_sha256": None, "checkpoint_sha256": R6_CHECKPOINT_SHA256,
            "source_metadata_rows": query_meta_rows}))
    adapter_path = OUT / "adapter_folds.npz"
    adapter_sha = hashlib.sha256(saved_down_w.tobytes() + saved_down_b.tobytes()
                                + saved_up_w.tobytes() + saved_up_b.tobytes()).hexdigest()
    np.savez_compressed(adapter_path, down_weights=saved_down_w, down_bias=saved_down_b,
        up_weights=saved_up_w, up_bias=saved_up_b, readout_trained=fold_trained,
        trait_names=np.asarray(NEW_TRAITS), loss_targets=np.asarray(LOSS_TARGETS),
        metadata_json=json.dumps({"research_only": True, "encoder_revision": "R6",
            "weight_sha256": R6_CHECKPOINT_SHA256, "feature_space": "raw backbone_output",
            "feature_stage": "final_backbone_pooled_before_identity_projection",
            "readout_artifact_sha256": photo_head_sha, "readout_arm": "photo_labels_with_profile_fallback",
            "readout_fold_by_adapter_fold": list(range(5)), "rank": RANK,
            "residual_cap_l2": RESIDUAL_CAP, "residual_definition": "L2-projected raw residual on unit feature, then normalize and restore input norm; no tangent projection",
            "trait_loss_weight": TRAIT_WEIGHT, "identity_cosine_loss_weight": IDENTITY_WEIGHT,
            "residual_penalty_weight": FEATURE_PENALTY, "adam_lr": ADAM_LR, "steps": STEPS,
            "torch_seed_base": SEED,
            "outer_folds_sha256": file_sha256(PHOTO_FOLDS), "adapter_parameter_sha256": adapter_sha,
            "base_profile_training_cats": 130, "external_cat_union": len(external_cats),
            "external_good_photo_rows": len(views)}))
    # Patch query-feature metadata with the final adapter artifact hash.
    with np.load(adapted_path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "metadata_json"}
    meta = json.loads(str(np.load(adapted_path, allow_pickle=False)["metadata_json"].item()))
    meta["adapter_folds_sha256"] = file_sha256(adapter_path)
    np.savez_compressed(adapted_path, **arrays, metadata_json=json.dumps(meta))

    metric_summary = {}
    for mode in ("baseline", "adapted"):
        rows = [{**row, "trained_output": row["readout_trained"]}
                for row in output_rows if row["mode"] == mode]
        metric_summary[mode] = score_metrics(rows, list(NEW_TRAITS))
    id_cos = np.asarray([r["identity_cosine_old_vs_adapted"] for r in query_vectors])
    residuals = np.asarray([r["capped_residual_norm"] for r in query_vectors])
    changes = np.asarray([r["actual_unit_feature_change"] for r in query_vectors])
    report = {"metadata": {"research_only": True, "encoder_revision": "R6",
            "checkpoint_sha256": R6_CHECKPOINT_SHA256, "feature_stage": "final_backbone_pooled_before_identity_projection",
            "raw_feature_norm_preserved": True, "identity_projection_validation": projection_validation,
            "adapter_parameter_sha256": adapter_sha, "adapter_npz_sha256": file_sha256(adapter_path),
            "photo_c_fold_readout_sha256": photo_head_sha, "photo_outer_folds_sha256": file_sha256(PHOTO_FOLDS),
            "base_profile_cats": len(base_cats), "external_manifest_union_cats": len(external_cats),
            "good_photo_queries": len(query_vectors), "good_photo_cats": len({v["cat"] for v in views}),
            "external_feature_inputs": raw_manifest_meta,
            "external_label_hashes": label_hashes,
            "loss_targets_only": list(LOSS_TARGETS), "diagnostic_readouts": list(NEW_TRAITS),
            "readout_source": "same-fold photo_labels_with_profile_fallback slice from photo_refinement/fold_heads.npz only",
            "readout_fold_matching": "adapter fold k reads only photo-C fold-k weights; no full-fit head fallback",
            "adapter_rank": RANK, "residual_cap_l2": RESIDUAL_CAP,
            "residual_definition": "raw residual on unit feature L2-projected to 0.02, added, unit-normalized, then original raw norm restored; no tangent projection",
            "trait_loss_weight": TRAIT_WEIGHT, "identity_cosine_loss_weight": IDENTITY_WEIGHT,
            "residual_penalty_weight": FEATURE_PENALTY, "adam_lr": ADAM_LR, "steps": STEPS,
            "fallback_reliability": FALLBACK_RELIABILITY, "no_threshold_tuning": True,
            "no_encoder_finetuning": True, "no_production_deployment": True},
        "fold_training": fold_loss,
        "trait_metrics_all_10_readouts": metric_summary,
        "identity_drift": {"query_count": len(id_cos), "mean_cosine_old_vs_adapted": float(id_cos.mean()),
            "p05_cosine_old_vs_adapted": float(np.quantile(id_cos, .05)),
            "min_cosine_old_vs_adapted": float(id_cos.min()),
            "mean_capped_residual_l2": float(residuals.mean()), "max_capped_residual_l2": float(residuals.max()),
            "mean_actual_unit_feature_change_l2": float(changes.mean()),
            "p95_actual_unit_feature_change_l2": float(np.quantile(changes, .95)),
            "max_actual_unit_feature_change_l2": float(changes.max())},
        "limitations": [
            "This is a small feature-neck adapter after the frozen backbone, not full DINOv3 unfreezing or encoder fine-tuning.",
            "The R6 backbone, identity projection head, and all trait readouts remain frozen; only the rank-16 adapter is trained.",
            "External photos and labels were reused from prior exploratory work; this is not prospective validation.",
            "Trait readouts are uncalibrated and annotations are sparse exploratory visual judgments.",
            "Retrieval compares adapted query vectors against unchanged old reference vectors; reference vectors are not refreshed or adapted.",
            "No production deployment or threshold activation was performed.",
        ]}
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(OUT / "report.json"), "identity_drift": report["identity_drift"],
                      "trait_metrics": metric_summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
