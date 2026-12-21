"""Research-only, visibility-gated descriptions from frozen trait-head logits.

A visibility judgment is caller-supplied context, not a trait label. Missing,
false, and unknown visibility all abstain; this module never describes a
below-threshold feature as absent.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def describe_visible_traits(
    logits: Mapping[str, float],
    policy: Mapping[str, Any],
    head_sha256: str,
    visibility: Mapping[str, bool | None],
    *,
    max_traits: int = 3,
) -> dict[str, Any]:
    """Render supported visible features using externally supplied thresholds.

    Scores are signed logits, not probabilities. Visibility must be supplied by
    the caller for every feature they want considered; absent keys are unknown.
    """
    if not isinstance(logits, Mapping):
        raise TypeError("logits must be a mapping of trait names to signed scores")
    if not isinstance(policy, Mapping) or policy.get("research_only") is not True:
        raise ValueError("A research_only policy is required")
    policy_head = policy.get("head_sha256")
    if not isinstance(policy_head, str) or not policy_head:
        raise ValueError("Policy must include head_sha256")
    if not isinstance(head_sha256, str) or head_sha256 != policy_head:
        raise ValueError("Trait head SHA-256 does not match description policy")
    if not isinstance(visibility, Mapping):
        raise TypeError("visibility mapping is required")
    if isinstance(max_traits, bool) or not isinstance(max_traits, int) or max_traits < 1:
        raise ValueError("max_traits must be a positive integer")

    numeric_logits: dict[str, float] = {}
    for trait, score in logits.items():
        if not isinstance(trait, str):
            raise ValueError("Logit trait names must be strings")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"Logit for {trait!r} must be numeric")
        value = float(score)
        if not math.isfinite(value):
            raise ValueError(f"Logit for {trait!r} is non-finite")
        numeric_logits[trait] = value

    traits = policy.get("traits")
    if not isinstance(traits, Mapping):
        raise ValueError("Policy traits must be a mapping")
    emitted: list[dict[str, Any]] = []
    abstained: list[dict[str, str]] = []

    for trait, rule in traits.items():
        if not isinstance(trait, str) or not isinstance(rule, Mapping):
            raise ValueError("Each policy trait must map a string name to a rule")
        phrase = rule.get("phrase")
        threshold = rule.get("threshold")
        if not isinstance(phrase, str) or not phrase.strip():
            raise ValueError(f"Policy phrase missing for {trait!r}")
        if rule.get("active", True) is False:
            abstained.append({"trait": trait, "reason": "policy_inactive"})
            continue
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError(f"Policy threshold missing for {trait!r}")
        threshold = float(threshold)
        if not math.isfinite(threshold):
            raise ValueError(f"Policy threshold for {trait!r} is non-finite")
        if rule.get("comparator", "score >= threshold") != "score >= threshold":
            raise ValueError(f"Unsupported policy comparator for {trait!r}")

        if trait not in numeric_logits:
            abstained.append({"trait": trait, "reason": "logit_missing"})
            continue
        if visibility.get(trait, None) is not True:
            reason = "not_visible" if visibility.get(trait, None) is False else "visibility_unknown"
            abstained.append({"trait": trait, "reason": reason})
            continue
        score = numeric_logits[trait]
        if score < threshold:
            abstained.append({"trait": trait, "reason": "score_below_threshold"})
            continue
        if len(emitted) >= max_traits:
            abstained.append({"trait": trait, "reason": "max_traits"})
            continue
        emitted.append({
            "trait": trait,
            "phrase": phrase.strip(),
            "logit": score,
            "threshold": threshold,
        })

    if emitted:
        phrases = [item["phrase"] for item in emitted]
        description = "Possible visible features: " + "; ".join(phrases) + "."
    else:
        description = "Insufficient supported visible traits to describe."

    return {
        "description": description,
        "emitted": emitted,
        "abstained": abstained,
        "research_only": True,
        "actual_ID_explanation": False,
        "calibrated": False,
        "predictions_are_probabilities": False,
    }
