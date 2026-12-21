"""Run provenance-checked research inference for a frozen appearance head."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tomcat.vision.trait_head import load_trait_head, score_trait_head  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(head_path: Path, features_path: Path, manifest_path: Path, output_path: Path) -> dict:
    head = load_trait_head(head_path)
    head_meta = head["metadata"]
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not manifest:
        raise ValueError("Manifest must not be empty")
    if any("review_id" not in row or "cat" not in row for row in manifest):
        raise ValueError("Every manifest row must include review_id and cat")
    manifest_rows = manifest
    by_id = {int(row["review_id"]): row for row in manifest_rows}
    if len(by_id) != len(manifest_rows):
        raise ValueError("Manifest review IDs must be unique")

    with np.load(features_path, allow_pickle=False) as archive:
        if not {"review_ids", "backbone_features", "metadata_json"}.issubset(archive.files):
            raise ValueError("Feature archive is missing required arrays")
        review_ids = archive["review_ids"].astype(int)
        features = archive["backbone_features"]
        feature_meta = json.loads(str(archive["metadata_json"].item()))

    if features.shape != (len(review_ids), 1024):
        raise ValueError(f"Expected one 1024-D backbone feature per review ID; got {features.shape}")
    if len(set(review_ids.tolist())) != len(review_ids):
        raise ValueError("Feature review IDs must be unique")
    if set(review_ids.tolist()) != set(by_id):
        raise ValueError("Feature review ID coverage does not exactly match the manifest")
    if not np.isfinite(features).all():
        raise ValueError("Backbone features contain non-finite values")

    if feature_meta.get("feature_spaces", {}).get("backbone_features", "").startswith("1024-D final backbone output") is not True:
        raise ValueError("Feature archive backbone_features is not identified as the final backbone output")
    if feature_meta.get("input_region") != "whole_cat_backbone":
        raise ValueError("Feature archive input region mismatch")
    if head_meta.get("input_region") != "whole_cat":
        raise ValueError("Trait head input region mismatch")
    if feature_meta.get("encoder_revision") != head_meta.get("encoder_revision"):
        raise ValueError("Encoder revision mismatch")
    if feature_meta.get("weight_sha256") != head_meta.get("weight_sha256"):
        raise ValueError("Encoder weight checkpoint mismatch")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if feature_meta.get("manifest_sha256") != manifest_sha256:
        raise ValueError("Feature archive manifest checksum mismatch")
    production_match_cosine = feature_meta.get("production_match_min_cosine")
    if (not isinstance(production_match_cosine, (int, float))
            or not np.isfinite(production_match_cosine)
            or production_match_cosine < 0.9999):
        raise ValueError("Feature archive does not meet the production-match cosine threshold")

    predictions = []
    for review_id, vector in zip(review_ids, features):
        scores = score_trait_head(
            vector,
            head,
            encoder_revision=feature_meta["encoder_revision"],
            weight_sha256=feature_meta["weight_sha256"],
            feature_space="backbone_output",
            input_region=head_meta["input_region"],
        )
        predictions.append({
            "cat": by_id[int(review_id)]["cat"],
            "review_id": int(review_id),
            "logits": {item["trait"]: item["logit"] for item in scores},
        })

    metadata = {
        "head_sha256": sha256_file(head_path),
        "features_sha256": sha256_file(features_path),
        "manifest_sha256": manifest_sha256,
        "encoder_revision": feature_meta["encoder_revision"],
        "weight_sha256": feature_meta["weight_sha256"],
        "feature_space": "backbone_output",
        "feature_shape": list(features.shape),
        "input_region": feature_meta["input_region"],
        "trait_head_input_region": head_meta["input_region"],
        "production_match_min_cosine": float(production_match_cosine),
        "research_only": bool(head_meta.get("research_only", False)),
        "calibrated": bool(head_meta.get("calibrated", False)),
        "predictions_are_probabilities": False,
    }
    if metadata["research_only"] is not True or metadata["calibrated"] is not False:
        raise ValueError("Expected an explicitly research-only, uncalibrated trait head")
    result = {"metadata": metadata, "predictions": predictions}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True, type=Path, help="Frozen trait-head NPZ")
    parser.add_argument("--features", required=True, type=Path, help="Backbone feature NPZ")
    parser.add_argument("--manifest", required=True, type=Path, help="Review manifest JSON")
    parser.add_argument("--output", required=True, type=Path, help="Destination JSON")
    args = parser.parse_args()
    result = run(args.head, args.features, args.manifest, args.output)
    print(json.dumps({
        "output": str(args.output),
        "predictions": len(result["predictions"]),
        "logits_per_prediction": len(result["predictions"][0]["logits"]),
        "metadata": result["metadata"],
    }, indent=2))


if __name__ == "__main__":
    main()
