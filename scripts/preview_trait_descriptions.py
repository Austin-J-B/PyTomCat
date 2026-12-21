"""Create visibility-gated research descriptions from a wrapped logit preview."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tomcat.vision.trait_descriptions import describe_visible_traits  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def run(preview_path: Path, policy_path: Path, visibility_path: Path,
        output_path: Path, *, max_traits: int = 3) -> dict[str, Any]:
    preview = load_json(preview_path)
    policy = load_json(policy_path)
    visibility_data = load_json(visibility_path)
    if not isinstance(preview, dict) or not isinstance(preview.get("metadata"), dict):
        raise ValueError("Runtime preview must contain wrapped metadata and predictions")
    metadata = preview["metadata"]
    if metadata.get("research_only") is not True:
        raise ValueError("Runtime preview is not marked research_only")
    if metadata.get("calibrated") is not False or metadata.get("predictions_are_probabilities") is not False:
        raise ValueError("Expected explicitly uncalibrated signed logits")
    head_sha256 = metadata.get("head_sha256")
    if not isinstance(head_sha256, str) or not head_sha256:
        raise ValueError("Runtime preview metadata is missing head_sha256")
    if not isinstance(policy, dict) or policy.get("research_only") is not True:
        raise ValueError("Description policy must be marked research_only")
    if policy.get("head_sha256") != head_sha256:
        raise ValueError("Runtime preview head SHA-256 does not match description policy")
    if not isinstance(visibility_data, dict):
        raise ValueError("Visibility input must map review IDs to per-trait visibility")

    predictions = preview.get("predictions")
    if not isinstance(predictions, list):
        raise ValueError("Runtime preview predictions must be a list")
    rows = []
    seen_ids: set[str] = set()
    for row in predictions:
        if not isinstance(row, dict) or "review_id" not in row or not isinstance(row.get("logits"), dict):
            raise ValueError("Every prediction must include review_id and a logits mapping")
        review_key = str(row["review_id"])
        if review_key in seen_ids:
            raise ValueError(f"Duplicate review_id {review_key}")
        seen_ids.add(review_key)
        per_image_visibility = visibility_data.get(review_key, {})
        if not isinstance(per_image_visibility, dict):
            raise ValueError(f"Visibility for review_id {review_key} must be a mapping")
        result = describe_visible_traits(
            row["logits"], policy, head_sha256, per_image_visibility,
            max_traits=max_traits,
        )
        rows.append({"review_id": row["review_id"], **result})

    output = {
        "metadata": {
            "head_sha256": head_sha256,
            "policy_sha256": sha256_file(policy_path),
            "runtime_preview_sha256": sha256_file(preview_path),
            "visibility_sha256": sha256_file(visibility_path),
            "research_only": True,
            "actual_ID_explanation": False,
            "calibrated": False,
            "predictions_are_probabilities": False,
            "visibility_source": visibility_data.get("_metadata", {}).get("source", "caller_supplied"),
            "visibility_is_trait_truth": False,
        },
        "descriptions": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", required=True, type=Path, help="Wrapped runtime preview JSON")
    parser.add_argument("--policy", required=True, type=Path, help="Research-only description policy JSON")
    parser.add_argument("--visibility", required=True, type=Path, help="Per-review, per-trait caller visibility JSON")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON path")
    parser.add_argument("--max-traits", type=int, default=3)
    args = parser.parse_args()
    result = run(args.preview, args.policy, args.visibility, args.output, max_traits=args.max_traits)
    counts = {
        "descriptions": len(result["descriptions"]),
        "with_features": sum(bool(row["emitted"]) for row in result["descriptions"]),
        "emitted_features": sum(len(row["emitted"]) for row in result["descriptions"]),
    }
    print(json.dumps({"output": str(args.output), **counts, "metadata": result["metadata"]}, indent=2))


if __name__ == "__main__":
    main()
