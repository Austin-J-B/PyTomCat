"""Research-only automatic assessability-gated trait description preview."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tomcat.vision.trait_assessability import (  # noqa: E402
    load_assessability_gate,
    score_assessability,
)
from tomcat.vision.trait_descriptions import describe_visible_traits  # noqa: E402
from tomcat.vision.trait_head import load_trait_head, score_trait_head  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_provenance(
    features_path: Path,
    manifest_path: Path,
    feature_meta: dict[str, Any],
    head: dict[str, Any],
    head_path: Path,
    trait_policy: dict[str, Any],
    gate: dict[str, Any],
) -> dict[str, str]:
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    features_sha = sha256_file(features_path)
    head_sha = sha256_file(head_path)
    head_meta = head["metadata"]
    gate_meta = gate["metadata"]
    policy_meta = trait_policy.get("metadata", {})
    gate_policy_meta = gate["policy"].get("gate_metadata", {})

    if head_meta.get("research_only") is not True or head_meta.get("calibrated") is not False:
        raise ValueError("Trait head must be explicitly research-only and uncalibrated")
    if trait_policy.get("research_only") is not True or trait_policy.get("head_sha256") != head_sha:
        raise ValueError("Trait description policy does not match this head")
    if (policy_meta.get("features_sha256") != head_meta.get("features_sha256")
            or policy_meta.get("manifest_sha256") != head_meta.get("manifest_sha256")
            or policy_meta.get("external_manifest_sha256") != manifest_sha
            or policy_meta.get("encoder_revision") != feature_meta.get("encoder_revision")
            or policy_meta.get("weight_sha256") != feature_meta.get("weight_sha256")):
        raise ValueError("Trait policy provenance does not match feature archive")
    if (head_meta.get("external_features_sha256") != features_sha
            or head_meta.get("external_manifest_sha256") != manifest_sha):
        raise ValueError("Trait head external feature provenance mismatch")
    if trait_policy.get("traits", {}).keys() != {"white_nose_blaze", "large_body_patches"}:
        raise ValueError("Automatic descriptions are restricted to the supported policy traits")
    if feature_meta.get("manifest_sha256") != manifest_sha:
        raise ValueError("Feature archive manifest checksum mismatch")
    if gate_meta.get("research_only") is not True or gate_meta.get("calibrated") is not False:
        raise ValueError("Assessability gate must be explicitly research-only and uncalibrated")
    if (gate_meta.get("features_sha256") != head_meta.get("features_sha256")
            or gate_meta.get("manifest_sha256") != head_meta.get("manifest_sha256")
            or gate_meta.get("external_manifest_sha256") != manifest_sha
            or gate_meta.get("encoder_revision") != feature_meta.get("encoder_revision")
            or gate_meta.get("weight_sha256") != feature_meta.get("weight_sha256")):
        raise ValueError("Assessability gate provenance does not match feature archive")
    if (gate_policy_meta.get("training_cats") != 142
            or gate_policy_meta.get("excluded_external_cat_count") != 17):
        raise ValueError("Assessability gate was not fitted on the required 142 training cats")
    if gate_policy_meta.get("gate_target") != "annotation_assessability_known_vs_missing":
        raise ValueError("Assessability gate target mismatch")

    cosine = feature_meta.get("production_match_min_cosine")
    if not isinstance(cosine, (int, float)) or not np.isfinite(cosine) or cosine < 0.9999:
        raise ValueError("Feature archive does not meet production-match cosine threshold")
    return {
        "features_sha256": features_sha,
        "head_sha256": head_sha,
        "manifest_sha256": manifest_sha,
        "gate_sha256": gate["gate_sha256"],
    }


def run(
    *,
    features_path: Path,
    head_path: Path,
    trait_policy_path: Path,
    gate_path: Path,
    gate_policy_path: Path,
    manifest_path: Path,
    output_path: Path,
    max_traits: int = 2,
) -> dict[str, Any]:
    """Score the 51 review photos without loading external annotation labels."""
    trait_head = load_trait_head(head_path)
    with np.load(features_path, allow_pickle=False) as archive:
        needed = {"review_ids", "backbone_features", "metadata_json"}
        if not needed.issubset(archive.files):
            raise ValueError("Feature archive is missing backbone feature arrays")
        review_ids = archive["review_ids"].astype(int)
        features = archive["backbone_features"].astype(float)
        feature_meta = json.loads(str(archive["metadata_json"].item()))

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Manifest must be a non-empty list")
    manifest_ids = [int(row["review_id"]) for row in manifest if isinstance(row, dict) and "review_id" in row]
    if len(manifest_ids) != len(manifest) or len(set(manifest_ids)) != len(manifest_ids):
        raise ValueError("Manifest must contain unique review IDs")
    if len(set(review_ids.tolist())) != len(review_ids):
        raise ValueError("Feature review IDs must be unique")
    if features.shape != (len(review_ids), 1024) or not np.isfinite(features).all():
        raise ValueError("Expected finite 1024-D backbone features")
    if set(review_ids.tolist()) != set(manifest_ids):
        raise ValueError("Feature review ID coverage must exactly match manifest")
    if feature_meta.get("input_region") != "whole_cat_backbone":
        raise ValueError("Feature archive input region mismatch")
    if not feature_meta.get("feature_spaces", {}).get("backbone_features", "").startswith(
        "1024-D final backbone output"
    ):
        raise ValueError("Archive backbone_features is not the final backbone output")

    trait_policy = json.loads(trait_policy_path.read_text(encoding="utf-8"))
    gate = load_assessability_gate(gate_path, gate_policy_path)
    provenance = _check_provenance(
        features_path, manifest_path, feature_meta, trait_head, head_path,
        trait_policy, gate,
    )
    trait_head_meta = trait_head["metadata"]
    if trait_head_meta.get("input_region") != "whole_cat":
        raise ValueError("Trait head input region mismatch")
    if (trait_head_meta.get("encoder_revision") != feature_meta.get("encoder_revision")
            or trait_head_meta.get("weight_sha256") != feature_meta.get("weight_sha256")):
        raise ValueError("Trait head encoder checkpoint mismatch")

    rows = []
    for review_id, vector in zip(review_ids.tolist(), features):
        raw_scores = score_trait_head(
            vector, trait_head,
            encoder_revision=feature_meta["encoder_revision"],
            weight_sha256=feature_meta["weight_sha256"],
            feature_space="backbone_output",
            input_region=trait_head_meta["input_region"],
        )
        logits = {row["trait"]: row["logit"] for row in raw_scores}
        gate_scores = score_assessability(
            vector, gate,
            encoder_revision=feature_meta["encoder_revision"],
            weight_sha256=feature_meta["weight_sha256"],
            feature_space="backbone_output",
            input_region="whole_cat",
        )
        assessability = {row["trait"]: row for row in gate_scores}

        # Gate-positive means annotation-assessable and is used only as an
        # eligibility surrogate. Gate-negative/inactive remains unknown rather
        # than asserting physical invisibility.
        visibility = {
            trait: (True if assessability.get(trait, {}).get("assessable") is True else None)
            for trait in trait_policy["traits"]
        }
        description = describe_visible_traits(
            logits,
            trait_policy,
            provenance["head_sha256"],
            visibility,
            max_traits=max_traits,
        )
        rows.append({
            "review_id": int(review_id),
            "assessability": gate_scores,
            **description,
        })

    output = {
        "metadata": {
            **provenance,
            "trait_policy_sha256": sha256_file(trait_policy_path),
            "assessability_policy_sha256": sha256_file(gate_policy_path),
            "assessability_gate_target": gate["metadata"]["gate_target"],
            "training_cats": gate["policy"]["gate_metadata"]["training_cats"],
            "excluded_external_cat_count": gate["policy"]["gate_metadata"]["excluded_external_cat_count"],
            "production_match_min_cosine": float(feature_meta["production_match_min_cosine"]),
            "research_only": True,
            "actual_ID_explanation": False,
            "calibrated": False,
            "predictions_are_probabilities": False,
            "visibility_source": "automatic annotation-assessability gate",
            "visibility_semantics": "gate-positive is an eligibility surrogate, not physical visibility truth",
            "external_annotations_used_at_inference": False,
        },
        "descriptions": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("cache/trait_poc/anatomical_review/multiview_backbone.npz"))
    parser.add_argument("--head", type=Path, default=Path("cache/trait_poc/frozen_head/expanded_transfer/transfer_head.npz"))
    parser.add_argument("--trait-policy", type=Path, default=Path("cache/trait_poc/frozen_head/description_policy/policy.json"))
    parser.add_argument("--gate", type=Path, default=Path("cache/trait_poc/frozen_head/assessability_gate/gate.npz"))
    parser.add_argument("--gate-policy", type=Path, default=Path("cache/trait_poc/frozen_head/assessability_gate/policy.json"))
    parser.add_argument("--manifest", type=Path, default=Path("cache/trait_poc/distinctive_review/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/research/frozen_head/automatic_descriptions/description_preview.json"))
    parser.add_argument("--max-traits", type=int, default=2)
    args = parser.parse_args()
    result = run(
        features_path=args.features,
        head_path=args.head,
        trait_policy_path=args.trait_policy,
        gate_path=args.gate,
        gate_policy_path=args.gate_policy,
        manifest_path=args.manifest,
        output_path=args.output,
        max_traits=args.max_traits,
    )
    print(json.dumps({
        "output": str(args.output),
        "photos": len(result["descriptions"]),
        "descriptions_with_features": sum(bool(row["emitted"]) for row in result["descriptions"]),
        "emitted_features": sum(len(row["emitted"]) for row in result["descriptions"]),
        "metadata": result["metadata"],
    }, indent=2))


if __name__ == "__main__":
    main()
