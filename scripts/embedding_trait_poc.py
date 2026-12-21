"""Proof of concept: discover cat traits in frozen DINOv3 gallery embeddings.

Uses the current gallery plus weak labels extracted from the CatDatabase's
physical descriptions. It does not train or modify the identity encoder and
does not require new annotations. Validation is leave-one-cat-out so multiple
photos of one cat never appear on both sides of a probe evaluation.

Example:
    python scripts/embedding_trait_poc.py \
        --gallery cache/trait_poc/R7.0.3_cat_DINOv3_gallery.npz \
        --descriptions cache/trait_poc/CatDatabase.csv \
        --output-dir cache/trait_poc/results \
        --encoder-revision R6 \
        --source-as-of 2026-10-22T18:27:52Z

Outputs: a Markdown report, per-cat out-of-fold scores, and a NumPy probe file
that can score future 512-D embeddings with signed standardized margins.
Those margins are not probabilities.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


_NAME_PREFIX = re.compile(r"^\s*\d+\s*[.)\-:]?\s*")
_COLOR_PATTERNS = {
    "gray": re.compile(r"\b(?:gray|grey)(?:ish)?\b", re.I),
    "white": re.compile(r"\bwhite\b", re.I),
    "black": re.compile(r"\bblack\b", re.I),
    "brown": re.compile(r"\bbrown\b", re.I),
    "orange": re.compile(r"\b(?:orange|ginger|gingery)\b", re.I),
}
_PATTERN_PATTERNS = {
    "tabby": re.compile(r"\btabby\b", re.I),
    "calico": re.compile(r"\b(?:calico|tortico|tortie|tortoiseshell)\b", re.I),
    "tuxedo": re.compile(r"\btuxedo\b", re.I),
}
_ALTERNATE_PATTERNS = re.compile(
    r"\b(?:tabby|calico|tortico|tortoiseshell|tortie|tuxedo|piebald|colorpoint|siamese)\b", re.I
)
_LONG_COAT = re.compile(
    r"\b(?:long[- ]?haired|long[- ]?hair|long ?hair|long fur|long coat|medium[- ]long coat)\b",
    re.I,
)
_SHORT_COAT = re.compile(
    r"\b(?:short[- ]?haired|short[- ]?hair|short fur|short(?:[- ]\w+){1,3} fur|short[- ]?coated|short coat|"
    r"short[- ]to[- ]medium(?:[- ]length)?(?: fur| coat)?|sleek coat)\b",
    re.I,
)
_FLUFFY_COAT = re.compile(r"\b(?:fluffy|super fluffy)\b", re.I)
_SOLID_COAT = re.compile(
    r"\b(?:solid|all|fully|full)\s+(?:black|gray|grey|white|orange|brown|ginger)\b",
    re.I,
)
_PATTERNED_COAT = re.compile(
    r"\b(?:tabby|tabbico|calico|tortie|tortico|tortoiseshell|tuxedo|piebald|brindle|brindled|"
    r"marble|marbled|striped|stripes?|stripy|spotted|mottled)\b",
    re.I,
)
_STRIPE_OR_MARBLE = re.compile(
    r"\b(?:tabby|tabbico|brindle|brindled|marble|marbled|striped|stripes?|stripy)\b",
    re.I,
)
_NO_PATTERN = re.compile(
    r"\b(?:no|without|unmarked|unpatterned|plain)\s+(?:coat\s+)?(?:stripes?|spots?|markings?|pattern)\b|"
    r"\b(?:solid|unmarked|unpatterned)\s+(?:coat|color|colour)\b",
    re.I,
)
_COLOR_PAIRS = (
    ("gray_white", "gray", "white"),
    ("gray_black", "gray", "black"),
    ("gray_brown", "gray", "brown"),
    ("gray_orange", "gray", "orange"),
    ("white_black", "white", "black"),
    ("white_brown", "white", "brown"),
    ("white_orange", "white", "orange"),
    ("black_brown", "black", "brown"),
    ("black_orange", "black", "orange"),
    ("brown_orange", "brown", "orange"),
)
_EYE_COLORS = {
    "green": re.compile(r"\bgreen\b.{0,14}\beyes?\b|\beyes?\b.{0,14}\bgreen\b", re.I),
    "blue": re.compile(r"\bblue\b.{0,14}\beyes?\b|\beyes?\b.{0,14}\bblue\b", re.I),
    "warm": re.compile(r"\b(?:yellow|gold(?:en)?|amber|orange)\b.{0,14}\beyes?\b|\beyes?\b.{0,14}\b(?:yellow|gold(?:en)?|amber|orange)\b", re.I),
    "other": re.compile(r"\b(?:brown|hazel|copper)\b.{0,14}\beyes?\b|\beyes?\b.{0,14}\b(?:brown|hazel|copper)\b", re.I),
}
_WHITE_PAW_MARKING = re.compile(
    r"\bwhite\b.{0,16}\b(?:paws?|paw\s*tips?|feet|socks?|stockings?|toes)\b|"
    r"\b(?:paws?|paw\s*tips?|feet|socks?|stockings?|toes)\b.{0,16}\bwhite\b",
    re.I,
)
_OTHER_PAW_MARKING = re.compile(
    r"\b(?:black|dark|gray|grey|brown|orange)\b.{0,16}\b(?:paws?|feet|socks?|stockings?|toes)\b|"
    r"\b(?:paws?|feet|socks?|stockings?|toes)\b.{0,16}\b(?:black|dark|gray|grey|brown|orange)\b",
    re.I,
)
_WHITE_CHEST_MARKING = re.compile(
    r"\bwhite\b.{0,16}\b(?:chest|bib|bibbed|belly|stomach|underside)\b|"
    r"\b(?:chest|bib|belly|stomach|underside)\b.{0,16}\bwhite\b",
    re.I,
)
_OTHER_CHEST_MARKING = re.compile(
    r"\b(?:black|dark|gray|grey|brown|orange)\b.{0,16}\b(?:chest|bib|belly|stomach|underside)\b|"
    r"\b(?:chest|bib|belly|stomach|underside)\b.{0,16}\b(?:black|dark|gray|grey|brown|orange)\b",
    re.I,
)
_WHITE_FACE_MARKING = re.compile(
    r"\bwhite\b.{0,18}\b(?:face|muzzle|chin|blaze|snout|cheek|streak)\b|"
    r"\b(?:face|muzzle|chin|blaze|snout|cheek)\b.{0,18}\bwhite\b",
    re.I,
)
_OTHER_FACE_MARKING = re.compile(
    r"\b(?:black|dark|gray|grey|brown|orange)\b.{0,18}\b(?:face|muzzle|chin|snout|cheek)\b|"
    r"\b(?:face|muzzle|chin|snout|cheek)\b.{0,18}\b(?:black|dark|gray|grey|brown|orange)\b",
    re.I,
)
_SOLID_NON_WHITE = re.compile(
    r"\b(?:solid|all|fully|full)\s+(?:black|gray|grey|brown|orange|ginger)\b",
    re.I,
)
_NO_WHITE_PAW = re.compile(r"\b(?:no|without)\s+white\s+(?:on\s+)?(?:paws?|feet|toes)\b", re.I)
_NO_WHITE_CHEST = re.compile(r"\b(?:no|without)\s+white\s+(?:on\s+)?(?:chest|bib|belly|stomach|underside)\b", re.I)
_NO_WHITE_FACE = re.compile(r"\b(?:no|without)\s+white\s+(?:on\s+)?(?:face|muzzle|chin|blaze|snout|cheek)\b", re.I)
_WHITE_ANY_REGION = re.compile(
    r"\bwhite\b.{0,25}\b(?:paws?|feet|socks?|boots?|legs?|chest|bib|belly|stomach|underside|face|"
    r"muzzle|chin|blaze|snout|cheek|tail|markings?|patch(?:es)?|toes|throat|neck)\b|"
    r"\b(?:paws?|feet|socks?|boots?|legs?|chest|bib|belly|stomach|underside|face|muzzle|chin|blaze|"
    r"snout|cheek|tail|markings?|patch(?:es)?|toes|throat|neck)\b.{0,25}\bwhite\b",
    re.I,
)
_TAIL_RINGS = re.compile(
    r"\b(?:rings?|ringed|striped|stripes|stripey|stripy|banded)\b.{0,20}\btail\b|"
    r"\btail\b.{0,20}\b(?:rings?|ringed|striped|stripes|stripey|stripy|banded)\b",
    re.I,
)
_NO_TAIL_RINGS = re.compile(
    r"\b(?:no|without|unringed|unstriped|solid|plain)\b.{0,18}\b(?:rings?|stripes?|tail)\b|"
    r"\b(?:solid|plain|unringed|unstriped)\b.{0,10}\btail\b",
    re.I,
)
_ROUND_BUILD = re.compile(r"\b(?:fat|flabby|rotund|chubby|chunky|plump|rounder?)\b", re.I)
_SLIM_BUILD = re.compile(r"\b(?:skinny|thin|scrawny|slender|lean)\b", re.I)
_BODY_PART = re.compile(r"\b(?:tail|face|cheek|paw|leg|arm|ear|nose|eye|coat|fur|hair|muzzle)\b", re.I)


def _body_shape_cue(pattern: re.Pattern[str], text: str) -> bool:
    """Match body-shape adjectives without treating a skinny tail or round face as body shape."""
    for match in pattern.finditer(text):
        context = text[max(0, match.start() - 24) : min(len(text), match.end() + 24)]
        if not _BODY_PART.search(context):
            return True
    return False


def _has_coat_stripe(text: str) -> bool:
    if re.search(r"\b(?:tabby|tabbico|brindle|brindled|marble|marbled)\b", text, re.I):
        return True
    for match in re.finditer(r"\b(?:striped|stripes?|stripey|stripy)\b", text, re.I):
        context = text[max(0, match.start() - 24) : min(len(text), match.end() + 24)]
        if not re.search(r"\btail\b", context, re.I):
            return True
    return False


def _has_fluffy_coat(text: str) -> bool:
    for match in _FLUFFY_COAT.finditer(text):
        context = text[max(0, match.start() - 18) : min(len(text), match.end() + 18)]
        if not re.search(r"\btail\b", context, re.I):
            return True
    return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_description_rows(path: Path) -> dict[str, str]:
    """Read the CatDatabase CSV by column position; it has duplicate blank headers."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        raise ValueError(f"Description CSV is empty: {path}")
    header = rows[0]
    try:
        description_col = header.index("Physical Description")
    except ValueError as exc:
        raise ValueError("CSV has no 'Physical Description' column") from exc
    # The first column is the cat name. Other blank-named columns in the sheet
    # make DictReader unsuitable here.
    by_name: dict[str, str] = {}
    for row in rows[1:]:
        if len(row) <= description_col:
            continue
        raw_name = str(row[0] or "").strip()
        if not raw_name:
            continue
        name = _NAME_PREFIX.sub("", raw_name).strip()
        if name:
            by_name[name.casefold()] = str(row[description_col] or "").strip()
    return by_name


def _load_gallery(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], str | None]:
    with np.load(path, allow_pickle=True) as gallery:
        embeddings = np.asarray(gallery["emb"], dtype=np.float32)
        labels = np.asarray(gallery["label"], dtype=np.int64)
        meta_raw = gallery["meta"].item()
    meta = json.loads(str(meta_raw))
    class_to_idx = {str(name): int(idx) for name, idx in meta["class_to_idx"].items()}
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    names = [idx_to_class.get(int(label), "") for label in labels]
    match = re.search(r"R(\d+(?:\.\d+)*)_cat_DINOv3_gallery", path.name, re.I)
    return embeddings, labels, names, match.group(1) if match else None


def _weak_labels(description: str) -> dict[str, int | None]:
    """Extract positive, explicit-negative, or unknown labels from profile text.

    Omitted traits remain unknown. For coat colors, a different explicitly
    mentioned color is a weak negative. For patterns and coat length, a named
    alternative is required before using a negative label.
    """
    text = str(description or "")
    colors = {name: bool(pattern.search(text)) for name, pattern in _COLOR_PATTERNS.items()}
    any_color = any(colors.values())
    labels: dict[str, int | None] = {}
    for name, present in colors.items():
        labels[name] = 1 if present else (0 if any_color else None)

    for pair_name, color_a, color_b in _COLOR_PAIRS:
        both_present = colors[color_a] and colors[color_b]
        labels[pair_name] = 1 if both_present else (0 if any_color else None)

    patterns = {name: bool(pattern.search(text)) for name, pattern in _PATTERN_PATTERNS.items()}
    any_pattern = bool(_ALTERNATE_PATTERNS.search(text))
    for name, present in patterns.items():
        labels[name] = 1 if present else (0 if any_pattern else None)

    labels["colorpoint"] = (
        1
        if re.search(r"\b(?:colorpoint|colourpoint|siamese|pointed coat)\b", text, re.I)
        else (0 if any_pattern else None)
    )

    eye_present = {name: bool(pattern.search(text)) for name, pattern in _EYE_COLORS.items()}
    any_eye_color = any(eye_present.values())
    for trait, cue in (("green_eye_color", "green"), ("blue_eye_color", "blue"), ("warm_eye_color", "warm")):
        labels[trait] = (
            1 if eye_present[cue] else (0 if any_eye_color else None)
        )

    labels["white_paws_or_socks"] = (
        1
        if _WHITE_PAW_MARKING.search(text)
        else (
            0
            if _OTHER_PAW_MARKING.search(text)
            or _SOLID_NON_WHITE.search(text)
            or _NO_WHITE_PAW.search(text)
            else None
        )
    )
    labels["white_chest_or_belly"] = (
        1
        if _WHITE_CHEST_MARKING.search(text)
        else (
            0
            if _OTHER_CHEST_MARKING.search(text)
            or _SOLID_NON_WHITE.search(text)
            or _NO_WHITE_CHEST.search(text)
            else None
        )
    )
    labels["white_face_marking"] = (
        1
        if _WHITE_FACE_MARKING.search(text)
        else (
            0
            if _OTHER_FACE_MARKING.search(text)
            or _SOLID_NON_WHITE.search(text)
            or _NO_WHITE_FACE.search(text)
            else None
        )
    )
    labels["tail_rings_or_stripes"] = (
        1 if _TAIL_RINGS.search(text) else (0 if _NO_TAIL_RINGS.search(text) else None)
    )

    has_long = bool(_LONG_COAT.search(text))
    has_short = bool(_SHORT_COAT.search(text))
    has_fluffy = _has_fluffy_coat(text)
    labels["long_coat"] = 1 if has_long else (0 if has_short else None)
    labels["short_coat"] = 1 if has_short else (0 if has_long else None)
    labels["fluffy_or_longhaired"] = 1 if has_long or has_fluffy else (0 if has_short else None)
    labels["striped_or_marbled_coat"] = (
        1
        if _has_coat_stripe(text)
        else (0 if _SOLID_COAT.search(text) or _NO_PATTERN.search(text) else None)
    )
    patterned = bool(_PATTERNED_COAT.search(text))
    solid = bool(_SOLID_COAT.search(text))
    labels["solid_coat"] = 1 if solid and not patterned else (0 if patterned and not solid else None)
    labels["white_markings"] = (
        1 if _WHITE_ANY_REGION.search(text) else (0 if _SOLID_NON_WHITE.search(text) else None)
    )
    labels["round_or_heavy_build"] = (
        1 if _body_shape_cue(_ROUND_BUILD, text) else (0 if _body_shape_cue(_SLIM_BUILD, text) else None)
    )
    return labels


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else np.zeros_like(vector)


def _auc(y: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[y == 1]
    negative = scores[y == 0]
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    delta = positive[:, None] - negative[None, :]
    return float(((delta > 0).sum() + 0.5 * (delta == 0).sum()) / delta.size)


def _average_precision(y: np.ndarray, scores: np.ndarray) -> float:
    positives = int((y == 1).sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_y = y[order]
    precision = np.cumsum(sorted_y) / (np.arange(sorted_y.size) + 1)
    return float((precision * sorted_y).sum() / positives)


def _bootstrap_intervals(
    y: np.ndarray, scores: np.ndarray, *, seed: int, replicates: int = 600
) -> dict[str, list[float]]:
    positive = scores[y == 1]
    negative = scores[y == 0]
    if positive.size < 2 or negative.size < 2:
        return {"auc95": [float("nan"), float("nan")], "ap95": [float("nan"), float("nan")]}
    rng = np.random.default_rng(seed)
    aucs = np.empty(replicates, dtype=np.float64)
    aps = np.empty(replicates, dtype=np.float64)
    for i in range(replicates):
        p = rng.choice(positive, positive.size, replace=True)
        n = rng.choice(negative, negative.size, replace=True)
        aucs[i] = _auc(np.r_[np.ones(p.size, dtype=np.int8), np.zeros(n.size, dtype=np.int8)], np.r_[p, n])
        aps[i] = _average_precision(np.r_[np.ones(p.size, dtype=np.int8), np.zeros(n.size, dtype=np.int8)], np.r_[p, n])
    return {
        "auc95": [float(x) for x in np.quantile(aucs, [0.025, 0.975])],
        "ap95": [float(x) for x in np.quantile(aps, [0.025, 0.975])],
    }


def _loo_cav_scores(prototypes: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Leave one cat out; direction is positive minus negative cat prototype mean."""
    scores = np.full(y.size, np.nan, dtype=np.float64)
    for held_out in range(y.size):
        train = np.arange(y.size) != held_out
        pos = prototypes[train & (y == 1)]
        neg = prototypes[train & (y == 0)]
        if pos.size == 0 or neg.size == 0:
            continue
        direction = _unit(pos.mean(axis=0) - neg.mean(axis=0))
        pos_center = float((pos @ direction).mean())
        neg_center = float((neg @ direction).mean())
        scale = float(np.sqrt((pos @ direction).var() + (neg @ direction).var()) / np.sqrt(2.0))
        scale = max(scale, 1e-6)
        scores[held_out] = (float(prototypes[held_out] @ direction) - (pos_center + neg_center) / 2.0) / scale
    return scores


def _loo_cav_photo_summaries(
    embeddings: np.ndarray,
    gallery_labels: np.ndarray,
    cat_class_labels: np.ndarray,
    prototypes: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score each held-out cat's individual crops, then summarize by cat.

    The concept direction is learned without that cat. Per-cat summaries keep
    cats with thousands of reference crops from dominating the evaluation.
    """
    medians = np.full(y.size, np.nan, dtype=np.float64)
    p10 = np.full(y.size, np.nan, dtype=np.float64)
    p90 = np.full(y.size, np.nan, dtype=np.float64)
    for held_out in range(y.size):
        train = np.arange(y.size) != held_out
        pos = prototypes[train & (y == 1)]
        neg = prototypes[train & (y == 0)]
        if pos.size == 0 or neg.size == 0:
            continue
        direction = _unit(pos.mean(axis=0) - neg.mean(axis=0))
        pos_scores = pos @ direction
        neg_scores = neg @ direction
        threshold = float((pos_scores.mean() + neg_scores.mean()) / 2.0)
        scale = float(np.sqrt(pos_scores.var() + neg_scores.var()) / np.sqrt(2.0))
        scale = max(scale, 1e-6)
        photo_mask = gallery_labels == int(cat_class_labels[held_out])
        margins = (embeddings[photo_mask] @ direction - threshold) / scale
        if margins.size:
            medians[held_out] = float(np.median(margins))
            p10[held_out] = float(np.quantile(margins, 0.10))
            p90[held_out] = float(np.quantile(margins, 0.90))
    return medians, p10, p90


def _loo_knn_scores(prototypes: np.ndarray, y: np.ndarray, k: int = 5) -> np.ndarray:
    """Zero-training nearest-neighbor trait transfer between cat prototypes."""
    similarities = prototypes @ prototypes.T
    np.fill_diagonal(similarities, -np.inf)
    scores = np.full(y.size, np.nan, dtype=np.float64)
    for i in range(y.size):
        neighbors = np.argsort(-similarities[i])[: min(k, y.size - 1)]
        scores[i] = float(y[neighbors].mean())
    return scores


def _axis_correlations(
    prototypes: np.ndarray, y: np.ndarray, *, seed: int, permutations: int
) -> dict[str, Any]:
    centered_x = prototypes - prototypes.mean(axis=0, keepdims=True)
    y_float = y.astype(np.float64)
    centered_y = y_float - y_float.mean()
    denom = np.sqrt(np.maximum((centered_x**2).sum(axis=0) * (centered_y**2).sum(), 1e-20))
    correlations = (centered_x.T @ centered_y) / denom
    order = np.argsort(-np.abs(correlations))[:5]
    observed = float(np.abs(correlations[order[0]]))
    rng = np.random.default_rng(seed)
    max_null = np.empty(permutations, dtype=np.float64)
    for i in range(permutations):
        permuted = rng.permutation(y_float)
        permuted -= permuted.mean()
        null_denom = np.sqrt(np.maximum((centered_x**2).sum(axis=0) * (permuted**2).sum(), 1e-20))
        max_null[i] = float(np.max(np.abs((centered_x.T @ permuted) / null_denom)))
    p_value = (1 + int((max_null >= observed).sum())) / (permutations + 1)
    return {
        "all_correlations": [float(value) for value in correlations],
        "top_axes": [
            {"dimension_1_based": int(idx + 1), "r": float(correlations[idx])}
            for idx in order
        ],
        "max_axis_abs_r": observed,
        "max_stat_permutation_p": float(p_value),
    }


def _final_cav(prototypes: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float]:
    pos = prototypes[y == 1]
    neg = prototypes[y == 0]
    direction = _unit(pos.mean(axis=0) - neg.mean(axis=0))
    pos_scores = pos @ direction
    neg_scores = neg @ direction
    threshold = float((pos_scores.mean() + neg_scores.mean()) / 2.0)
    scale = float(np.sqrt(pos_scores.var() + neg_scores.var()) / np.sqrt(2.0))
    return direction.astype(np.float32), threshold, max(scale, 1e-6)


def analyze(
    gallery_path: Path,
    descriptions_path: Path,
    output_dir: Path,
    *,
    encoder_revision: str,
    source_as_of: str,
    min_class_size: int,
    permutations: int,
    seed: int,
    min_cats_per_label: int = 8,
) -> dict[str, Any]:
    embeddings, labels, gallery_names, gallery_version = _load_gallery(gallery_path)
    descriptions = _read_description_rows(descriptions_path)
    unique_labels = sorted(set(int(x) for x in labels))
    name_by_label = {int(labels[i]): gallery_names[i] for i in range(labels.size)}

    prototypes: list[np.ndarray] = []
    cat_names: list[str] = []
    cat_descriptions: list[str] = []
    cat_counts: list[int] = []
    cat_class_labels: list[int] = []
    for label in unique_labels:
        name = name_by_label.get(label, "")
        description = descriptions.get(name.casefold())
        if description is None:
            continue
        mask = labels == label
        if int(mask.sum()) < min_class_size:
            continue
        prototypes.append(_unit(embeddings[mask].mean(axis=0)))
        cat_names.append(name)
        cat_descriptions.append(description)
        cat_counts.append(int(mask.sum()))
        cat_class_labels.append(label)

    if len(cat_names) < 20:
        raise ValueError(f"Only {len(cat_names)} matched cats; refusing to produce a probe report")
    x = np.stack(prototypes).astype(np.float64)
    extracted = [_weak_labels(description) for description in cat_descriptions]
    concept_names = list(extracted[0].keys())
    label_counts = {
        concept: {
            "positive": sum(row[concept] == 1 for row in extracted),
            "negative": sum(row[concept] == 0 for row in extracted),
            "unknown": sum(row[concept] is None for row in extracted),
        }
        for concept in concept_names
    }

    results: dict[str, Any] = {}
    oof: dict[str, np.ndarray] = {}
    oof_photo: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    final_directions: dict[str, np.ndarray] = {}
    final_thresholds: dict[str, float] = {}
    final_scales: dict[str, float] = {}
    coordinate_rows: list[tuple[str, int, float, float]] = []
    for concept_index, concept in enumerate(concept_names):
        known_idx = np.array([i for i, row in enumerate(extracted) if row[concept] is not None], dtype=np.int64)
        y = np.array([int(extracted[i][concept]) for i in known_idx], dtype=np.int8)
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        if min(n_pos, n_neg) < min_cats_per_label:
            results[concept] = {
                **label_counts[concept],
                "status": f"skipped: fewer than {min_cats_per_label} explicit positive or negative cat descriptions",
            }
            continue
        known_x = x[known_idx]
        cav_scores = _loo_cav_scores(known_x, y)
        photo_medians, photo_p10, photo_p90 = _loo_cav_photo_summaries(
            embeddings,
            labels,
            np.asarray(cat_class_labels, dtype=np.int64)[known_idx],
            known_x,
            y,
        )
        knn_scores = _loo_knn_scores(known_x, y, k=5)
        valid = np.isfinite(cav_scores) & np.isfinite(knn_scores) & np.isfinite(photo_medians)
        valid_idx = known_idx[valid]
        y_eval = y[valid]
        cav_scores = cav_scores[valid]
        knn_scores = knn_scores[valid]
        photo_medians = photo_medians[valid]
        photo_p10 = photo_p10[valid]
        photo_p90 = photo_p90[valid]
        axis = _axis_correlations(
            known_x[valid], y_eval, seed=seed + concept_index, permutations=permutations
        )
        coordinate_rows.extend(
            (
                concept,
                dimension + 1,
                correlation,
                float(axis["max_stat_permutation_p"]),
            )
            for dimension, correlation in enumerate(axis.pop("all_correlations"))
        )
        cav_ci = _bootstrap_intervals(y_eval, cav_scores, seed=seed + 500 + concept_index)
        knn_ci = _bootstrap_intervals(y_eval, knn_scores, seed=seed + 1000 + concept_index)
        results[concept] = {
            **label_counts[concept],
            "status": "ok",
            "loo_cav": {
                "roc_auc": _auc(y_eval, cav_scores),
                "average_precision": _average_precision(y_eval, cav_scores),
                "ap_baseline": float(y_eval.mean()),
                **cav_ci,
            },
            "loo_cav_photo_median": {
                "roc_auc": _auc(y_eval, photo_medians),
                "average_precision": _average_precision(y_eval, photo_medians),
                "ap_baseline": float(y_eval.mean()),
                "median_within_cat_p10": float(np.median(photo_p10)),
                "median_within_cat_p90": float(np.median(photo_p90)),
            },
            "loo_knn5": {
                "roc_auc": _auc(y_eval, knn_scores),
                "average_precision": _average_precision(y_eval, knn_scores),
                "ap_baseline": float(y_eval.mean()),
                **knn_ci,
            },
            "coordinate_scan": axis,
        }
        oof[concept] = np.full(len(cat_names), np.nan, dtype=np.float64)
        oof_photo[concept] = (
            np.full(len(cat_names), np.nan, dtype=np.float64),
            np.full(len(cat_names), np.nan, dtype=np.float64),
            np.full(len(cat_names), np.nan, dtype=np.float64),
        )
        for local_i, original_i in enumerate(valid_idx):
            oof[concept][original_i] = cav_scores[local_i]
            oof_photo[concept][0][original_i] = photo_medians[local_i]
            oof_photo[concept][1][original_i] = photo_p10[local_i]
            oof_photo[concept][2][original_i] = photo_p90[local_i]
        direction, threshold, scale = _final_cav(x[known_idx], y)
        final_directions[concept] = direction
        final_thresholds[concept] = threshold
        final_scales[concept] = scale

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": "tomcat_embedding_trait_cavs_v1",
        "gallery_version": gallery_version,
        "encoder_revision": encoder_revision,
        "embedding_dim": int(embeddings.shape[1]),
        "min_cats_per_label": int(min_cats_per_label),
        "gallery_sha256": _sha256(gallery_path),
        "descriptions_sha256": _sha256(descriptions_path),
        "source_as_of": source_as_of,
        "n_gallery_embeddings": int(embeddings.shape[0]),
        "n_gallery_cats": len(unique_labels),
        "n_matched_cats": len(cat_names),
        "n_matched_gallery_images": int(sum(cat_counts)),
        "gallery_refs_per_matched_cat": {
            "min": int(min(cat_counts)),
            "median": float(np.median(cat_counts)),
            "max": int(max(cat_counts)),
            "microwave": next((int(cat_counts[i]) for i, n in enumerate(cat_names) if n.casefold() == "microwave"), None),
            "dumpster": next((int(cat_counts[i]) for i, n in enumerate(cat_names) if n.casefold() == "dumpster"), None),
        },
        "label_policy": "Positive when description explicitly mentions trait; negative only with explicit alternative; otherwise unknown. For coat regions, explicit non-white solid coats are weak negatives.",
        "score_semantics": "signed standardized CAV margin; not a probability",
    }
    np.savez_compressed(
        output_dir / "trait_probes.npz",
        trait_names=np.array(list(final_directions.keys()), dtype=str),
        directions=np.stack(list(final_directions.values())).astype(np.float32)
        if final_directions else np.empty((0, embeddings.shape[1]), dtype=np.float32),
        thresholds=np.array([final_thresholds[k] for k in final_directions], dtype=np.float32),
        scales=np.array([final_scales[k] for k in final_directions], dtype=np.float32),
        metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)),
    )
    with (output_dir / "coordinate_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "trait",
            "dimension_1_based",
            "correlation_r",
            "trait_max_stat_permutation_p",
        ])
        writer.writerows(coordinate_rows)
    with (output_dir / "out_of_fold_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "cat", "gallery_images", "description",
            *[f"{name}_label" for name in concept_names],
            *[f"{name}_loo_cav_prototype_margin" for name in concept_names],
            *[f"{name}_loo_cav_photo_median_margin" for name in concept_names],
            *[f"{name}_loo_cav_photo_p10_margin" for name in concept_names],
            *[f"{name}_loo_cav_photo_p90_margin" for name in concept_names],
        ])
        for i, name in enumerate(cat_names):
            labels_for_cat = [extracted[i][concept] if extracted[i][concept] is not None else "" for concept in concept_names]
            margins = [oof.get(concept, np.full(len(cat_names), np.nan))[i] for concept in concept_names]
            photo_medians = [oof_photo.get(concept, (np.full(len(cat_names), np.nan),) * 3)[0][i] for concept in concept_names]
            photo_p10 = [oof_photo.get(concept, (np.full(len(cat_names), np.nan),) * 3)[1][i] for concept in concept_names]
            photo_p90 = [oof_photo.get(concept, (np.full(len(cat_names), np.nan),) * 3)[2][i] for concept in concept_names]
            fmt = lambda values: ["" if not np.isfinite(v) else f"{v:.6f}" for v in values]
            writer.writerow([name, cat_counts[i], cat_descriptions[i], *labels_for_cat, *fmt(margins), *fmt(photo_medians), *fmt(photo_p10), *fmt(photo_p90)])

    report = {
        "metadata": metadata,
        "label_counts": label_counts,
        "traits": results,
        "matched_cats": cat_names,
        "unmatched_gallery_cats": [name_by_label[label] for label in unique_labels if name_by_label.get(label, "").casefold() not in descriptions],
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "report.md").write_text(_markdown_report(report, gallery_path, descriptions_path, permutations), encoding="utf-8")
    return report


def _fmt(value: Any) -> str:
    if not isinstance(value, (float, int, np.floating, np.integer)) or not np.isfinite(value):
        return "—"
    return f"{float(value):.3f}"


def _markdown_report(report: dict[str, Any], gallery: Path, descriptions: Path, permutations: int) -> str:
    meta = report["metadata"]
    lines = [
        "# DINOv3 trait probe proof of concept",
        "",
        f"- Gallery: `{gallery}` (R{meta['gallery_version'] or 'unknown'}; {meta['n_gallery_embeddings']:,} embeddings, {meta['n_gallery_cats']} cats)",
        f"- Descriptions: `{descriptions}`; {meta['n_matched_cats']} gallery cats matched to descriptions; {meta['source_as_of'] or 'source date not specified'}",
        f"- Encoder revision: {meta['encoder_revision']}; dimensions: {meta['embedding_dim']}",
        f"- Label rule: {meta['label_policy']}",
        f"- Minimum per-class cat count: {meta['min_cats_per_label']}",
        "- Validation: leave one cat out; each cat is one evaluation unit. The probe direction is the positive minus negative mean cat prototype.",
        f"- Gallery references per matched cat: min {meta['gallery_refs_per_matched_cat']['min']}, median {meta['gallery_refs_per_matched_cat']['median']:.0f}, max {meta['gallery_refs_per_matched_cat']['max']}; Microwave {meta['gallery_refs_per_matched_cat']['microwave']}, Dumpster {meta['gallery_refs_per_matched_cat']['dumpster']}.",
        "- This is a weak-label feasibility check. A description that omits a trait is unknown, not negative. Reported margins are not probabilities.",
        "",
        "| Trait | Pos. cats | Neg. cats | Unknown | CAV prototype LOO AUC (95% cat bootstrap CI) | CAV photo-median LOO AUC | Photo-median AP (baseline) | 5-NN AUC | Top axis (r; max-stat p) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, result in report["traits"].items():
        if result.get("status") != "ok":
            lines.append(f"| {name} | {result['positive']} | {result['negative']} | {result['unknown']} | {result['status']} | — | — | — | — |")
            continue
        cav = result["loo_cav"]
        photo = result["loo_cav_photo_median"]
        knn = result["loo_knn5"]
        axis = result["coordinate_scan"]
        top = axis["top_axes"][0]
        auc = f"{_fmt(cav['roc_auc'])} [{_fmt(cav['auc95'][0])}, {_fmt(cav['auc95'][1])}]"
        photo_ap = f"{_fmt(photo['average_precision'])} ({_fmt(photo['ap_baseline'])})"
        top_axis = f"d{top['dimension_1_based']} ({_fmt(top['r'])}; p={_fmt(axis['max_stat_permutation_p'])})"
        lines.append(f"| {name} | {result['positive']} | {result['negative']} | {result['unknown']} | {auc} | {_fmt(photo['roc_auc'])} | {photo_ap} | {_fmt(knn['roc_auc'])} | {top_axis} |")
    lines.extend([
        "",
        f"Axis p-values use {permutations} permutations and compare the largest absolute correlation across all 512 dimensions, reducing the winner's-curse from scanning many coordinates.",
        "",
        "## Interpretation",
        "",
        "- ROC-AUC 0.5 is chance ranking. Average precision should be compared with its positive-class baseline shown in parentheses.",
        "- The 5-NN score transfers description-derived labels through cosine neighbors between one prototype per cat; it trains no classifier.",
        "- Photo-median metrics learn each direction without the held-out cat, score that cat's individual gallery crops, then summarize those scores by cat. The p10/p90 margins in the CSV show within-cat photo variation.",
        "- The CAV is a simple frozen-embedding concept direction. Strong leave-one-cat-out performance would support a future per-image trait sidecar; weak performance means these descriptions are not enough to claim that trait from a single photo.",
        "- `coordinate_scores.csv` contains the correlation for every one of the 512 embedding dimensions for each evaluable trait. Its permutation value is trait-level and adjusts for scanning all 512 dimensions.",
        "- The results do not prove that a trait caused an identity decision. They test whether the embedding geometry aligns with a trait label derived from the profile text.",
        "",
        f"Unmatched gallery cats: {', '.join(report['unmatched_gallery_cats']) or 'none'}.",
        "",
        f"Gallery SHA-256: `{meta['gallery_sha256']}`  ",
        f"Description CSV SHA-256: `{meta['descriptions_sha256']}`",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", required=True, type=Path, help="R7.x DINOv3 gallery .npz")
    parser.add_argument("--descriptions", required=True, type=Path, help="Production CatDatabase CSV export")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--encoder-revision", default="unknown")
    parser.add_argument("--source-as-of", default="")
    parser.add_argument("--min-class-size", type=int, default=1)
    parser.add_argument(
        "--min-cats-per-label",
        type=int,
        default=8,
        help="Require this many positive and negative cats; lower only for exploratory runs.",
    )
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.permutations < 99:
        parser.error("--permutations must be at least 99")
    if args.min_cats_per_label < 2:
        parser.error("--min-cats-per-label must be at least 2")
    report = analyze(
        args.gallery,
        args.descriptions,
        args.output_dir,
        encoder_revision=args.encoder_revision,
        source_as_of=args.source_as_of,
        min_class_size=args.min_class_size,
        min_cats_per_label=args.min_cats_per_label,
        permutations=args.permutations,
        seed=args.seed,
    )
    print(report["metadata"])
    print((args.output_dir / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
