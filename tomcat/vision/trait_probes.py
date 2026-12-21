"""Load and score lightweight concept directions in the DINOv3 embedding space.

Artifacts are produced by ``scripts/embedding_trait_poc.py``. Scores are signed
standardized margins, not probabilities; callers should apply thresholds only
after evaluating them on held-out cats.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_trait_probes(path: str | Path) -> dict[str, Any]:
    """Load the compact NumPy artifact produced by the trait POC."""
    with np.load(Path(path), allow_pickle=False) as data:
        probes = {
            "trait_names": [str(x) for x in data["trait_names"].tolist()],
            "directions": np.asarray(data["directions"], dtype=np.float32),
            "thresholds": np.asarray(data["thresholds"], dtype=np.float32),
            "scales": np.asarray(data["scales"], dtype=np.float32),
            "metadata": json.loads(str(data["metadata_json"].item())),
        }
    if probes["directions"].ndim != 2:
        raise ValueError("Trait probe directions must be a [traits, dimensions] matrix")
    n_traits = len(probes["trait_names"])
    if probes["directions"].shape[0] != n_traits:
        raise ValueError("Trait probe names do not match the number of directions")
    if probes["thresholds"].shape != (n_traits,) or probes["scales"].shape != (n_traits,):
        raise ValueError("Trait probe thresholds/scales do not match the number of traits")
    if any(not np.isfinite(probes[k]).all() for k in ("directions", "thresholds", "scales")):
        raise ValueError("Trait artifact contains nonfinite values")
    if np.any(probes["scales"] <= 0):
        raise ValueError("Trait scales must be positive")
    return probes


def score_trait_embedding(
    embedding: np.ndarray | list[float], probes: dict[str, Any], *, input_region: str = "whole_cat",
    feature_space: str = "identity_projection",
) -> list[dict[str, float | str]]:
    """Return sorted concept margins for one 512-D embedding.

    The embedding is normalized before scoring, matching TomCat's cosine-space
    representation. A positive margin means it lies on the positive side of
    the probe threshold; it is not a calibrated confidence or probability.
    """
    expected_region = probes.get("metadata", {}).get("input_region", "whole_cat")
    if input_region != expected_region:
        raise ValueError(f"Probe expects {expected_region!r} embeddings, received {input_region!r}")
    expected_space = probes.get("metadata", {}).get("feature_space", "identity_projection")
    if feature_space != expected_space:
        raise ValueError(f"Probe expects feature space {expected_space!r}, received {feature_space!r}")
    query = np.asarray(embedding, dtype=np.float32).reshape(-1)
    directions = np.asarray(probes["directions"], dtype=np.float32)
    if query.size != directions.shape[1]:
        raise ValueError(
            f"Embedding has {query.size} dimensions; probes expect {directions.shape[1]}"
        )
    norm = float(np.linalg.norm(query))
    if not np.isfinite(query).all() or not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Cannot score an empty or zero embedding")
    raw = (query / norm) @ directions.T
    margins = (raw - probes["thresholds"]) / np.maximum(probes["scales"], 1e-6)
    order = np.argsort(-margins)
    return [
        {"trait": str(probes["trait_names"][i]), "margin": float(margins[i])}
        for i in order
    ]


def compare_trait_evidence(
    query: np.ndarray | list[float],
    candidate: np.ndarray | list[float],
    alternative: np.ndarray | list[float],
    probes: dict[str, Any],
    *,
    allowed_traits: list[str],
    input_region: str = "whole_cat",
) -> dict[str, Any]:
    """Compare visual concepts for two cosine-similarity identity candidates.

    Candidate vectors should be the actual reference vectors used by the
    identity scorer. Sensitivity is the local derivative of the candidate's
    cosine advantage when moving a normalized query along a unit concept
    direction. It is an embedding-space association, not pixel attribution
    or a causal explanation. Correlated concepts must not be added together.
    Callers explicitly select concepts appropriate for their application.
    """
    if probes.get("metadata", {}).get("feature_space", "identity_projection") != "identity_projection":
        raise ValueError("Identity comparisons require probes in the production identity projection space")
    vectors = []
    dimensions = np.asarray(probes["directions"]).shape[1]
    for value in (query, candidate, alternative):
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if (vector.size != dimensions or not np.isfinite(vector).all()
                or not np.isfinite(norm) or norm <= 1e-12):
            raise ValueError("Comparison requires finite, nonzero embeddings of the expected size")
        vectors.append(vector / norm)
    q, c, a = vectors
    scores = [{row["trait"]: row["margin"] for row in score_trait_embedding(v, probes, input_region=input_region)}
              for v in vectors]
    unknown = set(allowed_traits) - set(probes["trait_names"])
    if unknown:
        raise ValueError(f"Unknown traits: {sorted(unknown)}")
    delta = c - a
    rows = []
    for trait in dict.fromkeys(allowed_traits):
        i = probes["trait_names"].index(trait)
        direction = np.asarray(probes["directions"][i], dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            continue
        direction /= norm
        tangent = direction - float(q @ direction) * q
        rows.append({"trait": trait, "query_margin": scores[0][trait],
                     "candidate_margin": scores[1][trait],
                     "alternative_margin": scores[2][trait],
                     "candidate_margin_gap": scores[1][trait] - scores[2][trait],
                     "local_cosine_advantage_derivative": float(tangent @ delta)})
    return {"candidate_cosine": float(q @ c), "alternative_cosine": float(q @ a),
            "cosine_advantage": float(q @ delta), "traits": rows,
            "semantics": "exploratory concept associations; margins are not probabilities; derivatives are not additive attributions"}


_TRAIT_PHRASES = {
    "gray": "gray fur", "white": "white fur", "black": "black fur",
    "brown": "brown fur", "orange": "orange fur",
    "long_coat": "a long coat", "short_coat": "a short coat",
    "striped_or_marbled_coat": "a striped or marbled coat", "solid_coat": "a solid coat",
    "white_paws_or_socks": "white paws or socks",
    "white_chest_or_belly": "a white chest or belly", "calico": "calico or tortie markings",
    "forehead_M": "an M-shaped forehead marking",
    "fine_body_stripes": "fine stripes on the body or legs",
    "high_white_body": "white covering much of the visible body",
    "large_body_patches": "large contrasting patches on the body",
    "white_muzzle": "a white muzzle or chin",
    "white_lower_legs": "white socks extending above the paws",
    "white_nose_blaze": "a white blaze along the nose bridge",
}


def describe_trait_hypothesis(
    embedding: np.ndarray | list[float], probes: dict[str, Any], *,
    allowed_traits: list[str], min_margin: float = 0.5, max_traits: int = 4,
    input_region: str = "whole_cat", feature_space: str = "identity_projection",
) -> dict[str, Any]:
    """Draft a cautious visual description for offline review, with abstention.

    The margin cutoff is a display heuristic, not a calibrated precision
    guarantee. This function must not be presented as a verified description.
    Identity, temperament, and momentary behavior cannot be supplied here.
    """
    if not np.isfinite(min_margin) or min_margin < 0 or max_traits < 1:
        raise ValueError("Require a finite nonnegative cutoff and positive max_traits")
    unknown = set(allowed_traits) - set(_TRAIT_PHRASES)
    if unknown:
        raise ValueError(f"No visual phrase for traits: {sorted(unknown)}")
    missing = set(allowed_traits) - set(probes["trait_names"])
    if missing:
        raise ValueError(f"Traits absent from artifact: {sorted(missing)}")
    selected = []
    incompatible = {"long_coat": "short_coat", "short_coat": "long_coat",
                    "solid_coat": "striped_or_marbled_coat",
                    "striped_or_marbled_coat": "solid_coat"}
    for row in score_trait_embedding(embedding, probes, input_region=input_region, feature_space=feature_space):
        trait = str(row["trait"])
        if trait not in allowed_traits or row["margin"] < min_margin:
            continue
        if incompatible.get(trait) in [r["trait"] for r in selected]:
            continue
        selected.append(row)
        if len(selected) == max_traits:
            break
    phrases = [_TRAIT_PHRASES[str(row["trait"])] for row in selected]
    return {"text": "Visual cues suggest " + ", ".join(phrases) + "." if phrases else
                    "There is not enough visual evidence for a description.",
            "traits": selected, "abstained": not bool(selected),
            "status": "exploratory hypothesis", "margin_cutoff": min_margin,
            "feature_space": feature_space, "input_region": input_region}
