"""Frozen-backbone appearance head. Research scores are not probabilities."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_trait_head(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        head = {key: data[key].copy() for key in ("trait_names", "weights", "bias")}
        head["metadata"] = json.loads(str(data["metadata_json"].item()))
    weights, bias = head["weights"], head["bias"]
    if (weights.ndim != 2 or weights.shape[0] != len(head["trait_names"])
            or weights.shape[1] != 1024
            or bias.shape != (weights.shape[0],) or not np.isfinite(weights).all()
            or not np.isfinite(bias).all()):
        raise ValueError("Invalid trait head")
    if head["metadata"].get("feature_space") != "backbone_output":
        raise ValueError("Appearance head requires backbone_output feature space")
    if head["metadata"].get("feature_normalization") != "l2":
        raise ValueError("Appearance head requires L2-normalized features")
    return head


def score_trait_head(features, head: dict, *, encoder_revision: str,
                     weight_sha256: str, feature_space: str,
                     input_region: str = "whole_cat") -> list[dict]:
    """Score one feature vector with exact checkpoint/region guards.

    Class-balanced training changes the effective prior. A positive logit is
    an experimental decision threshold, not calibrated confidence. These
    outputs alone are neither a visibility detector nor an identity explanation.
    """
    metadata = head["metadata"]
    if feature_space != "backbone_output" or metadata.get("feature_space") != feature_space:
        raise ValueError("Trait head feature_space mismatch")
    for key, value in (("encoder_revision", encoder_revision), ("weight_sha256", weight_sha256),
                       ("input_region", input_region)):
        if metadata.get(key) != value:
            raise ValueError(f"Trait head {key} mismatch")
    vector = np.asarray(features, dtype=float).reshape(-1)
    if (vector.shape != (head["weights"].shape[1],) or not np.isfinite(vector).all()
            or np.linalg.norm(vector) <= 1e-12):
        raise ValueError("Expected a finite nonzero backbone feature vector")
    logits = head["weights"] @ (vector / np.linalg.norm(vector)) + head["bias"]
    return [{"trait": str(name), "logit": float(value)}
            for name, value in zip(head["trait_names"], logits)]
