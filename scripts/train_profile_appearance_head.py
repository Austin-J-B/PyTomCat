"""Train an exploratory frozen R6 appearance head with profile-derived labels.

The ten added labels use only explicit physical-description mentions; omitted
colors or patterns remain unknown. The encoder is frozen. External photo
labels are held at the cat level and never used to select thresholds or fit
the transfer head.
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
import torch

from embedding_trait_poc import _auc, _read_description_rows


NEW_TRAITS = (
    "coat_color_gray", "coat_color_white", "coat_color_black",
    "coat_color_orange", "coat_color_brown", "pattern_tabby",
    "pattern_calico", "pattern_tortoiseshell", "pattern_tuxedo",
    "pattern_solid",
)
COLOR_TERMS = {
    "gray": re.compile(r"\b(?:gray|grey)(?:ish)?\b", re.I),
    "white": re.compile(r"\bwhite\b", re.I),
    "black": re.compile(r"\bblack\b", re.I),
    "orange": re.compile(r"\b(?:orange|ginger|gingery|rust)\b", re.I),
    "brown": re.compile(r"\bbrown(?:ish)?\b", re.I),
}
_EXCLUDED_COLOR_CONTEXT = re.compile(
    r"\b(?:eye|eyes|iris|nose leather|nose skin|paw pads?|skin|leash|background|building)\b", re.I
)
_EXHAUSTIVE_SINGLE_COLOR = re.compile(
    r"\b(?:solid|all|entirely|uniformly|fully|pure)\s+"
    r"(gray|grey|white|black|orange|ginger|gingery|rust|brown)\b"
    r"(?!\s+(?:(?:on|around|over)\s+)?(?:the\s+)?"
    r"(?:face|muzzle|cheek|chin|chest|belly|underside|tail|leg|paw|foot|feet|toe|toes|ear|nose|"
    r"patch(?:es)?|markings?|stripe(?:s)?))", re.I
)
_TABBY = re.compile(
    r"\b(?:tabby|tabbico|brindle|brindled|marble|marbled|striped|stripes?|stripey|stripy)\b", re.I
)
_CALICO = re.compile(r"\bcalico\b", re.I)
_TORTIE = re.compile(r"\b(?:tortoiseshell|tortie)\b", re.I)
_TORTICO = re.compile(r"\btortico\b", re.I)
_TUXEDO = re.compile(r"\btuxedo\b", re.I)
_SOLID = re.compile(
    r"\b(?:solid|unmarked|unpatterned|plain)\s+"
    r"(?:gray|grey|white|black|orange|ginger|brown)\b"
    r"(?!\s+(?:(?:on|around|over)\s+)?(?:the\s+)?"
    r"(?:face|muzzle|cheek|chin|chest|belly|underside|tail|leg|paw|foot|feet|toe|toes|ear|nose|"
    r"patch(?:es)?|markings?|stripe(?:s)?))",
    re.I,
)
_EXPLICIT_PATTERN_NEGATION = {
    "pattern_tabby": re.compile(r"\b(?:no|without|not)\s+(?:tabby|strip(?:e|es|ed|ing)|marble[ds]?)\b", re.I),
    "pattern_calico": re.compile(r"\b(?:no|without|not)\s+calico\b", re.I),
    "pattern_tortoiseshell": re.compile(r"\b(?:no|without|not)\s+(?:tortoiseshell|tortie)\b", re.I),
    "pattern_tuxedo": re.compile(r"\b(?:no|without|not)\s+tuxedo\b", re.I),
    "pattern_solid": re.compile(r"\b(?:not|never)\s+(?:a\s+)?solid\b", re.I),
}
_NEGATION_PREFIX = re.compile(r"\b(?:no|without|not|never)\b(?:\s+\w+){0,2}\s*$", re.I)
_COLOR_WHOLE_NEGATION = re.compile(
    r"\b(?:no|without|not|never)\s+(?:any\s+)?"
    r"(gray|grey|white|black|orange|ginger|gingery|rust|brown)(?!\s+(?:toes?|paws?|feet|legs?|eyes?|nose|pads?|collar))\b",
    re.I,
)
_COLOR_LOCAL_NEGATION = re.compile(
    r"\b(?:no|without|not|never)\s+(?:any\s+)?"
    r"(gray|grey|white|black|orange|ginger|gingery|rust|brown)\s+"
    r"(?:on\s+)?(?:toes?|paws?|feet|legs?|eyes?|nose|pads?|collar)\b", re.I,
)
_COLOR_FUR_HINT = re.compile(
    r"\b(?:coat|fur|hair|tabby|markings?|patch(?:es)?|body|back|belly|chest|face|muzzle|"
    r"blaze|bridge|stripe|legs?|paws?|toes?)\b", re.I
)
_COLOR_EXPLICIT_PART_NEGATION = re.compile(
    r"\b(?:not|no|without)\s+(?:a\s+)?(?:gray|grey|white|black|orange|ginger|gingery|rust|brown)\b",
    re.I,
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scoped_negation(text: str, match: re.Match[str]) -> bool:
    # Only a nearby negation in the same comma/sentence clause applies.
    start = max(text.rfind(mark, 0, match.start()) for mark in (".", ";", ",", "!", "?")) + 1
    prefix = text[start:match.start()]
    return bool(_NEGATION_PREFIX.search(prefix[-40:]))


def _mention_spans(text: str, pattern: re.Pattern[str], *, fur_only: bool = False):
    matches = []
    for match in pattern.finditer(text):
        if _scoped_negation(text, match):
            continue
        context = text[max(0, match.start() - 12):min(len(text), match.end() + 12)]
        if _EXCLUDED_COLOR_CONTEXT.search(context):
            # Eye outline/blaze language denotes fur, but eye/nose/pad color
            # alone is not coat color.
            if not re.search(r"\b(?:eye outline|white fur around eyes|nose blaze|nose bridge blaze)\b", context, re.I):
                continue
        if fur_only and not _COLOR_FUR_HINT.search(context):
            # Standalone color adjectives in these physical descriptions are
            # usually coat descriptions. This rejects clearly unrelated uses.
            if re.search(r"\b(?:eyes?|iris|nose|skin|paw pads?|collar|leash|background|building)\b", context, re.I):
                continue
        matches.append({"start": match.start(), "end": match.end(), "text": match.group(0)})
    return matches


def profile_labels(description: str) -> tuple[dict[str, int | None], dict[str, dict[str, Any]]]:
    """Extract auditable profile labels; omitted or ambiguous cues stay null."""
    text = str(description or "")
    labels: dict[str, int | None] = {}
    evidence: dict[str, dict[str, Any]] = {}
    color_spans: dict[str, list[dict[str, Any]]] = {}
    for color, pattern in COLOR_TERMS.items():
        color_spans[color] = _mention_spans(text, pattern, fur_only=True)
    positive_colors = {color for color, spans in color_spans.items() if spans}
    exhaustive = _EXHAUSTIVE_SINGLE_COLOR.search(text)
    exhaustive_color = None
    if exhaustive and not positive_colors - {
        "gray" if exhaustive.group(1).lower() in {"gray", "grey"} else
        "orange" if exhaustive.group(1).lower() in {"ginger", "gingery", "rust"} else exhaustive.group(1).lower()
    }:
        token = exhaustive.group(1).lower()
        exhaustive_color = ("gray" if token in {"gray", "grey"} else
                            "orange" if token in {"ginger", "gingery", "rust"} else token)
    global_negations = []
    for match in _COLOR_WHOLE_NEGATION.finditer(text):
        if not _COLOR_LOCAL_NEGATION.match(text[match.start():]):
            global_negations.append({"start": match.start(), "end": match.end(), "text": match.group(0)})
    color_alias = {"gray": "gray", "grey": "gray", "white": "white", "black": "black",
                   "orange": "orange", "ginger": "orange", "gingery": "orange", "rust": "orange",
                   "brown": "brown"}
    for color in COLOR_TERMS:
        key = f"coat_color_{color}"
        explicit_negative = [span for span in global_negations
                             if color_alias.get(re.search(r"gray|grey|white|black|orange|ginger|gingery|rust|brown", span["text"], re.I).group(0).lower()) == color]
        if color_spans[color] and explicit_negative:
            value, rule = None, "conflicting_positive_and_negative_color_mentions"
        elif color_spans[color]:
            value, rule = 1, "explicit_positive_coat_color_mention"
        elif exhaustive_color is not None:
            value, rule = int(color == exhaustive_color), "explicit_exhaustive_single_color_description"
        elif explicit_negative:
            value, rule = 0, "explicit_global_coat_color_negation"
        else:
            value, rule = None, "omitted_or_localized_color_unknown"
        labels[key] = value
        exhaustive_spans = []
        if value == 0 and exhaustive is not None and exhaustive_color is not None:
            exhaustive_spans = [{"start": exhaustive.start(), "end": exhaustive.end(),
                                 "text": exhaustive.group(0)}]
        evidence[key] = {"label": value, "rule": rule,
                         "spans": color_spans[color] if value == 1 else
                                  explicit_negative[:1] if explicit_negative and value == 0 else
                                  exhaustive_spans if value == 0 else []}

    pattern_rules = {
        "pattern_tabby": _TABBY,
        "pattern_calico": _CALICO,
        "pattern_tortoiseshell": _TORTIE,
        "pattern_tuxedo": _TUXEDO,
    }
    solid_spans = _mention_spans(text, _SOLID)
    # Only explicit pattern-neutral terms (solid/plain/unpatterned) qualify.
    # Generic exhaustive color wording such as “all black” establishes a
    # color, but does not rule out tabby or another coat pattern.
    whole_solid = bool(solid_spans and exhaustive_color is not None)
    positive_patterns: dict[str, list[dict[str, Any]]] = {}
    for trait, pattern in pattern_rules.items():
        positive_patterns[trait] = _mention_spans(text, pattern)
        if trait == "pattern_tabby":
            positive_patterns[trait] = [
                span for span in positive_patterns[trait]
                if not (re.search(r"\b(?:stripes?|striped|stripey|stripy)\b", span["text"], re.I)
                        and re.search(r"\btail\b", text[max(0, span["start"] - 20):span["end"] + 20], re.I))
            ]
        neg = _EXPLICIT_PATTERN_NEGATION[trait]
        neg_spans = [{"start": m.start(), "end": m.end(), "text": m.group(0)}
                     for m in neg.finditer(text)]
        if positive_patterns[trait] and (neg_spans or whole_solid):
            value, rule = None, "conflicting_positive_and_negative_pattern_mentions"
        elif positive_patterns[trait]:
            value, rule = 1, "explicit_positive_pattern_mention"
        elif neg_spans:
            value, rule = 0, "explicit_pattern_negation"
        elif whole_solid:
            value, rule = 0, "explicit_exhaustive_solid_coat_alternative"
            neg_spans = solid_spans[:1]
        else:
            value, rule = None, "pattern_not_explicitly_described"
        labels[trait] = value
        evidence[trait] = {"label": value, "rule": rule,
                           "spans": positive_patterns[trait] if value == 1 else neg_spans[:1] if value == 0 else []}

    tortico = _TORTICO.search(text)
    patterned_mentions = [span for trait in pattern_rules for span in positive_patterns[trait]]
    explicitly_patterned = bool(patterned_mentions)
    if tortico:
        value, rule, spans = None, "tortico_profile_term_is_ambiguous", []
    elif solid_spans and not explicitly_patterned and len(positive_colors) <= 1:
        value, rule, spans = 1, "explicit_single_color_unpatterned_description", solid_spans
    elif solid_spans and explicitly_patterned:
        value, rule, spans = None, "conflicting_solid_and_patterned_description", []
    elif explicitly_patterned:
        value, rule, spans = 0, "explicit_alternative_pattern_description", patterned_mentions[:1]
    elif _EXPLICIT_PATTERN_NEGATION["pattern_solid"].search(text):
        value, rule = 0, "explicit_solid_pattern_negation"
        spans = [{"start": m.start(), "end": m.end(), "text": m.group(0)}
                 for m in _EXPLICIT_PATTERN_NEGATION["pattern_solid"].finditer(text)][:1]
    else:
        value, rule, spans = None, "uniform_single_color_not_established", []
    labels["pattern_solid"] = value
    evidence["pattern_solid"] = {"label": value, "rule": rule, "spans": spans}
    return labels, evidence


def load_features(path: Path, manifest_path: Path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        ids = data["review_ids"].astype(int).tolist()
        x = data["backbone_features"].astype(np.float64)
    manifest = {int(row["review_id"]): row for row in json.loads(manifest_path.read_text(encoding="utf-8"))}
    if (set(ids) != set(manifest) or metadata.get("manifest_sha256") != sha(manifest_path)
            or x.shape != (len(ids), 1024) or not np.isfinite(x).all()
            or np.any(np.linalg.norm(x, axis=1) <= 1e-12)
            or metadata.get("production_match_min_cosine", 0) < .9999
            or metadata.get("feature_spaces", {}).get("backbone_features")
               != "1024-D final backbone output before R6 identity projection"
            or metadata.get("encoder_revision") != "R6"
            or metadata.get("input_region") not in {"whole_cat", "whole_cat_backbone"}):
        raise ValueError(f"Invalid or mismatched backbone feature archive: {path}")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return ids, x, manifest, metadata


def fit_head(x: np.ndarray, y: np.ndarray, steps: int, penalty: float, min_class_cats: int = 4):
    """Class-balanced masked logistic heads; columns with no labels stay unused."""
    torch.set_num_threads(1)
    known = np.isfinite(y)
    pos = ((y == 1) & known).sum(0)
    neg = ((y == 0) & known).sum(0)
    eligible = (pos >= min_class_cats) & (neg >= min_class_cats)
    if not np.any(eligible):
        return np.zeros((x.shape[1], y.shape[1])), np.zeros(y.shape[1]), eligible
    xx = torch.tensor(x, dtype=torch.float32)
    yy = torch.tensor(np.nan_to_num(y), dtype=torch.float32)
    mask = torch.tensor(known, dtype=torch.float32)
    mass_np = np.zeros_like(y, dtype=np.float64)
    for j in np.flatnonzero(eligible):
        mass_np[:, j] = np.where(y[:, j] == 1, .5 / pos[j], .5 / neg[j]) * known[:, j]
    mass = torch.tensor(mass_np, dtype=torch.float32)
    weights = torch.zeros((x.shape[1], y.shape[1]), requires_grad=True)
    bias = torch.zeros(y.shape[1], requires_grad=True)
    optimizer = torch.optim.Adam([weights, bias], lr=.05)
    columns = np.flatnonzero(eligible)
    for _ in range(steps):
        optimizer.zero_grad()
        logits = xx @ weights[:, columns] + bias[columns]
        loss_raw = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, yy[:, columns], reduction="none"
        )
        loss = (loss_raw * mass[:, columns]).sum(0).mean() + penalty * weights[:, columns].square().sum(0).mean()
        loss.backward()
        optimizer.step()
    return weights.detach().numpy(), bias.detach().numpy(), eligible


def oof_scores(x: np.ndarray, y: np.ndarray, cats: list[str], trait: str,
               steps: int, penalty: float, min_class_cats: int = 4, seed: int = 20261023):
    known = np.flatnonzero(np.isfinite(y))
    labels = y[known].astype(int)
    positive = known[labels == 1]
    negative = known[labels == 0]
    n_folds = min(5, len(positive), len(negative))
    if n_folds < 2:
        return [], {"folds": 0, "auc": None, "reason": "too_few_class_groups"}
    rng = np.random.default_rng(seed + sum(map(ord, trait)))
    folds = [[] for _ in range(n_folds)]
    for indices in (positive.copy(), negative.copy()):
        rng.shuffle(indices)
        for fold, group in enumerate(np.array_split(indices, n_folds)):
            folds[fold].extend(map(int, group))
    rows = []
    for fold, test_list in enumerate(folds):
        test = np.asarray(test_list, dtype=int)
        train = np.setdiff1d(known, test)
        if min(int((y[train] == 1).sum()), int((y[train] == 0).sum())) < min_class_cats:
            return [], {"folds": 0, "auc": None, "reason": "insufficient_train_class_groups"}
        w, b, eligible = fit_head(x[train], y[train, None], steps, penalty, min_class_cats)
        if not eligible[0]:
            continue
        scores = x[test] @ w[:, 0] + b[0]
        for idx, score in zip(test, scores):
            rows.append({"cat": cats[idx], "trait": trait, "fold": fold,
                         "label": int(y[idx]), "oof_logit": float(score)})
    auc = _auc(np.asarray([r["label"] for r in rows]), np.asarray([r["oof_logit"] for r in rows])) if rows else None
    return rows, {"folds": n_folds, "auc": auc,
                  "positive_cats": len(positive), "negative_cats": len(negative),
                  "oof_cats": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("cache/trait_poc/anatomical_review/all_reference_backbone.npz"))
    parser.add_argument("--manifest", type=Path, default=Path("cache/trait_poc/visual_review/manifest_all.json"))
    parser.add_argument("--annotations", type=Path, default=Path("cache/trait_poc/visual_review/results_exact/visual_annotations.csv"))
    parser.add_argument("--descriptions", type=Path, default=Path("cache/trait_poc/anatomical_review/production_CatDatabase.csv"))
    parser.add_argument("--external-features", type=Path, default=Path("cache/trait_poc/anatomical_review/multiview_backbone.npz"))
    parser.add_argument("--external-manifest", type=Path, default=Path("cache/trait_poc/distinctive_review/manifest.json"))
    parser.add_argument("--external-labels", type=Path, nargs="*", default=[Path("cache/trait_poc/profile_appearance/visual_labels_distinctive.json")])
    parser.add_argument("--corrected-external-features", type=Path, default=Path("cache/trait_poc/coat_review_corrected/backbone_features.npz"))
    parser.add_argument("--corrected-external-manifest", type=Path, default=Path("cache/trait_poc/coat_review_corrected/evaluation_manifest.json"))
    parser.add_argument("--corrected-external-labels", type=Path,
                        default=Path("cache/trait_poc/profile_appearance/visual_labels_coat.json"),
                        help="Optional second blind label file; its cats join the exclusion union before fitting")
    parser.add_argument("--output-dir", type=Path, default=Path("cache/trait_poc/profile_appearance"))
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--penalty", type=float, default=.01)
    parser.add_argument("--min-class-cats", type=int, default=4)
    parser.add_argument("--audit-only", action="store_true",
                        help="Export profile evidence/counts without fitting any head")
    args = parser.parse_args()

    ids, x, manifest, feature_meta = load_features(args.features, args.manifest)
    with args.annotations.open(encoding="utf-8-sig", newline="") as stream:
        annotation_rows = {int(row["review_id"]): row for row in csv.DictReader(stream)}
    if set(annotation_rows) != set(ids):
        raise ValueError("Annotation and source feature coverage differ")
    if any(annotation_rows[key]["cat"] != manifest[key]["cat"] for key in ids):
        raise ValueError("Annotation and feature manifests disagree on photo-to-cat mapping")
    profiles = _read_description_rows(args.descriptions)

    active_idx = [i for i, rid in enumerate(ids) if annotation_rows[rid].get("excluded") != "True"]
    active_ids = [ids[i] for i in active_idx]
    train_x = x[active_idx]
    cats = [manifest[rid]["cat"] for rid in active_ids]
    if len(set(cats)) != len(cats):
        raise ValueError("Expected one source reference image per active cat")

    existing_names = ["asymmetric_face", "broad_face", "broad_swirl_markings", "bushy_tail",
                      "dark_tail_tip", "fine_body_stripes", "fluffy_neck_ruff", "forehead_M",
                      "frontal_head", "high_white_body", "large_body_patches", "large_ears",
                      "long_coat", "pink_nose", "resting_body", "ringed_tail", "tail_upright",
                      "white_lower_legs", "white_muzzle", "white_nose_blaze"]
    original = np.array([
        [float(annotation_rows[rid][name]) if annotation_rows[rid].get(name) in ("0", "1") else np.nan
         for name in existing_names]
        for rid in active_ids
    ], dtype=np.float64)
    profile_y = []
    profile_evidence = []
    missing_profile_cats = []
    for cat in cats:
        text = profiles.get(cat.casefold())
        if text is None:
            missing_profile_cats.append(cat)
            profile_y.append([np.nan] * len(NEW_TRAITS))
            profile_evidence.append({"cat": cat, "description": None,
                                     "traits": {name: {"label": None, "rule": "no_profile_description", "spans": []}
                                                for name in NEW_TRAITS}})
        else:
            found, evidence = profile_labels(text)
            profile_y.append([float(found[key]) if found[key] in (0, 1) else np.nan for key in NEW_TRAITS])
            profile_evidence.append({"cat": cat, "description": text, "traits": evidence})
    y = np.column_stack([original, np.asarray(profile_y, dtype=np.float64)])
    trait_names = existing_names + list(NEW_TRAITS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    profile_counts_full = {
        name: {"positive": int(np.sum(y[:, len(existing_names) + j] == 1)),
              "negative": int(np.sum(y[:, len(existing_names) + j] == 0)),
              "unknown": int(np.isnan(y[:, len(existing_names) + j]).sum())}
        for j, name in enumerate(NEW_TRAITS)
    }
    (args.output_dir / "profile_label_evidence.json").write_text(
        json.dumps({
            "source_csv": str(args.descriptions),
            "source_csv_sha256": sha(args.descriptions),
            "source_field": "Physical Description",
            "profile_label_policy": "Positive only from explicit coat/pattern mentions; negatives only from explicit local/global negation or exhaustive single-color coat claims; omitted/ambiguous mentions unknown.",
            "evidence_spans_are_zero_based_half_open": True,
            "profile_label_counts_full_corpus": profile_counts_full,
            "rows": profile_evidence,
        }, indent=2), encoding="utf-8"
    )
    if args.audit_only:
        print(json.dumps({"cats": len(cats), "profile_label_counts_full_corpus": profile_counts_full,
                          "evidence_path": str(args.output_dir / "profile_label_evidence.json")}, indent=2))
        return

    cohorts = [{"name": "distinctive_review", "features": args.external_features,
                "manifest_path": args.external_manifest, "labels": args.external_labels}]
    if args.corrected_external_features.is_file() and args.corrected_external_manifest.is_file():
        cohorts.append({"name": "coat_review_corrected", "features": args.corrected_external_features,
                        "manifest_path": args.corrected_external_manifest,
                        "labels": [args.corrected_external_labels] if args.corrected_external_labels else []})
    for cohort in cohorts:
        cohort["ids"], cohort["x"], cohort["manifest"], cohort["meta"] = load_features(
            cohort["features"], cohort["manifest_path"]
        )
        for field in ("encoder_revision", "weight_sha256"):
            if feature_meta.get(field) != cohort["meta"].get(field):
                raise ValueError(f"Training/{cohort['name']} feature {field} mismatch")
        if len(cohort["ids"]) != len(cohort["manifest"]):
            raise ValueError(f"Feature/manifest coverage mismatch in {cohort['name']}")
    external_cat_names = {
        str(row["cat"]).strip().casefold()
        for cohort in cohorts for row in cohort["manifest"].values()
    }
    external_cats = external_cat_names
    train_mask = np.asarray([cat.strip().casefold() not in external_cats for cat in cats], dtype=bool)
    if external_cats & {cat.strip().casefold() for cat, keep in zip(cats, train_mask) if keep}:
        raise ValueError("An external-cohort cat leaked into transfer training")

    full_w, full_b, full_eligible = fit_head(train_x, y, args.steps, args.penalty, args.min_class_cats)
    transfer_w, transfer_b, transfer_eligible = fit_head(
        train_x[train_mask], y[train_mask], args.steps, args.penalty, args.min_class_cats
    )
    # Require explicit support in the transfer training set; no class is
    # synthesized from a missing profile mention.
    transfer_counts = {
        name: {"positive_cats": int(np.sum((y[train_mask, j] == 1))),
              "negative_cats": int(np.sum((y[train_mask, j] == 0))),
              "known_cats": int(np.isfinite(y[train_mask, j]).sum()),
              "trained": bool(transfer_eligible[j])}
        for j, name in enumerate(trait_names)
    }
    # Drop ineligible columns from released compact heads, retaining all 30
    # targets and the reasons in report.json.
    selected = np.flatnonzero(transfer_eligible)
    full_selected = np.flatnonzero(full_eligible)
    common_metadata = {
        "encoder_revision": feature_meta.get("encoder_revision"),
        "weight_sha256": feature_meta.get("weight_sha256"),
        "feature_space": "backbone_output", "input_region": "whole_cat",
        "feature_normalization": "l2", "research_only": True, "calibrated": False,
        "steps": args.steps, "penalty": args.penalty,
        "training_features_sha256": sha(args.features),
        "training_manifest_sha256": sha(args.manifest),
        "training_annotations_sha256": sha(args.annotations),
        "profile_database_sha256": sha(args.descriptions),
        "external_cohorts": [
            {"name": cohort["name"], "features_sha256": sha(cohort["features"]),
             "manifest_sha256": sha(cohort["manifest_path"]),
             "photos": len(cohort["ids"]),
             "cats": len({str(r["cat"]).strip().casefold() for r in cohort["manifest"].values()}),
             "label_paths": [str(p) for p in cohort["labels"] if p is not None]}
            for cohort in cohorts
        ],
        "full_training_cats": len(cats), "transfer_training_cats": int(train_mask.sum()),
        "external_cats": len(external_cats), "external_cats_excluded": sorted(external_cats),
        "profile_source_column": "Physical Description only; personality, TNR status, and other fields unused",
        "added_profile_traits": list(NEW_TRAITS),
        "profile_label_policy": "Only explicit positive mentions or explicit exhaustive negatives; omitted/ambiguous mentions are unknown",
    }
    np.savez_compressed(
        args.output_dir / "transfer_head.npz",
        trait_names=np.asarray([trait_names[j] for j in selected]),
        weights=transfer_w[:, selected], bias=transfer_b[selected],
        metadata_json=json.dumps({**common_metadata, "head_kind": "external-cat-excluded transfer head",
                                  "trained_outputs": [trait_names[j] for j in selected],
                                  "training_cats": int(train_mask.sum())}),
    )
    np.savez_compressed(
        args.output_dir / "appearance_head.npz",
        trait_names=np.asarray([trait_names[j] for j in full_selected]),
        weights=full_w[:, full_selected], bias=full_b[full_selected],
        metadata_json=json.dumps({**common_metadata, "head_kind": "full original-corpus head",
                                  "trained_outputs": [trait_names[j] for j in full_selected],
                                  "training_cats": len(cats)}),
    )

    transfer_cats = [cat for cat, keep in zip(cats, train_mask) if keep]
    transfer_x_oof = train_x[train_mask]
    transfer_y_oof = y[train_mask]
    oof_rows = []
    oof_summary = {}
    for j, name in enumerate(trait_names):
        rows, summary = oof_scores(transfer_x_oof, transfer_y_oof[:, j], transfer_cats,
                                  name, args.steps, args.penalty, args.min_class_cats)
        oof_rows.extend(rows)
        oof_summary[name] = summary
    if oof_rows:
        with (args.output_dir / "oof_cat_scores.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(oof_rows[0]))
            writer.writeheader(); writer.writerows(oof_rows)

    external_label_hashes = {}
    external_photo_scores = []
    external_cat_scores = []
    combined_candidates: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    external_summary = {}
    trained_column = {trait_names[j]: k for k, j in enumerate(selected)}
    for cohort in cohorts:
        observations: dict[int, dict[str, Any]] = {}
        label_source_metadata = []
        for path in cohort["labels"]:
            if path is None:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = payload if isinstance(payload, list) else payload.get("records", [])
            label_source_metadata.append({
                "path": str(path), "sha256": sha(path),
                "schema_version": payload.get("schema_version") if isinstance(payload, dict) else None,
                "rubric_sha256": payload.get("rubric_sha256") if isinstance(payload, dict) else None,
                "annotation_blinding": payload.get("annotation_blinding") if isinstance(payload, dict) else None,
            })
            for row in rows:
                rid = int(row["review_id"])
                if rid not in cohort["manifest"]:
                    raise ValueError(f"External label references unknown photo ID {rid} in {cohort['name']}")
                image_hashes = payload.get("image_sha256_by_review_id", {}) if isinstance(payload, dict) else {}
                expected_image_hash = image_hashes.get(str(rid))
                feature_image_hash = cohort["meta"].get("crop_sha256", {}).get(str(rid))
                if expected_image_hash and feature_image_hash and expected_image_hash != feature_image_hash:
                    raise ValueError(f"External labels/features refer to different pixels for {cohort['name']} photo ID {rid}")
                current = observations.setdefault(rid, {"quality": row.get("quality"), "labels": {}})
                if current["quality"] != row.get("quality"):
                    raise ValueError(f"Quality mismatch for {cohort['name']} photo ID {rid}")
                overlap = set(current["labels"]) & set(row.get("labels", {}))
                if overlap:
                    raise ValueError(f"Duplicate external label keys for {cohort['name']} photo ID {rid}: {sorted(overlap)}")
                current["labels"].update(row.get("labels", {}))
        external_label_hashes[cohort["name"]] = label_source_metadata
        if not observations:
            external_summary[cohort["name"]] = {"labeled_photos": 0, "status": "awaiting blind photo labels"}
            continue

        photo_rows = []
        cat_values: dict[str, dict[str, list[tuple[int, float]]]] = {}
        scores = cohort["x"] @ transfer_w[:, selected] + transfer_b[selected]
        for index, rid in enumerate(cohort["ids"]):
            row = observations.get(rid)
            if row is None or row["quality"] != "good":
                continue
            cat = cohort["manifest"][rid]["cat"]
            for trait, value in row["labels"].items():
                if trait not in trained_column or type(value) is not int or value not in (0, 1):
                    continue
                score = float(scores[index, trained_column[trait]])
                manifest_row = cohort["manifest"][rid]
                photo_row = {"cohort": cohort["name"], "review_id": rid, "cat": cat,
                             "serial": manifest_row.get("serial"), "crop": manifest_row.get("crop"),
                             "trait": trait, "label": value, "head_logit": score}
                photo_rows.append(photo_row)
                source_key = (trait, int(manifest_row["serial"]), int(manifest_row["crop"]))
                combined_candidates.setdefault(source_key, []).append(photo_row)
                cat_values.setdefault(trait, {}).setdefault(cat, []).append((value, score))
        cohort_cat_rows = []
        cohort_summary = {}
        for trait, by_cat in cat_values.items():
            stable = [(cat, vals) for cat, vals in by_cat.items() if len({v for v, _ in vals}) == 1]
            labels_cat = np.asarray([vals[0][0] for _, vals in stable], dtype=int)
            scores_cat = np.asarray([np.mean([s for _, s in vals]) for _, vals in stable], dtype=float)
            pos, neg = int((labels_cat == 1).sum()), int((labels_cat == 0).sum())
            cohort_summary[trait] = {"positive_cats": pos, "negative_cats": neg,
                                     "conflicting_cats_excluded": len(by_cat) - len(stable),
                                     "labeled_photos": sum(len(v) for v in by_cat.values()),
                                     "head_auc": _auc(labels_cat, scores_cat) if min(pos, neg) >= 2 else None}
            for (cat, vals), label, score in zip(stable, labels_cat, scores_cat):
                cohort_cat_rows.append({"cohort": cohort["name"], "cat": cat, "trait": trait,
                                        "label": int(label), "known_photos": len(vals),
                                        "head_logit": float(score)})
        external_photo_scores.extend(photo_rows)
        external_cat_scores.extend(cohort_cat_rows)
        external_summary[cohort["name"]] = {
            "labeled_photos": len(observations), "good_photos_scored": len({r["review_id"] for r in photo_rows}),
            "traits": cohort_summary, "label_sources": label_source_metadata,
        }
    if external_photo_scores:
        with (args.output_dir / "external_photo_scores.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(external_photo_scores[0]))
            writer.writeheader(); writer.writerows(external_photo_scores)
    if external_cat_scores:
        with (args.output_dir / "external_cat_scores.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(external_cat_scores[0]))
            writer.writeheader(); writer.writerows(external_cat_scores)

    # The two reviewed cohorts can contain the same source crop under
    # different review IDs. Deduplicate by original serial/crop, excluding
    # conflicting duplicate labels without consulting model scores.
    deduplicated: dict[str, dict[str, list[dict[str, Any]]]] = {}
    duplicate_conflicts: dict[str, int] = {}
    duplicate_sources: dict[str, int] = {}
    for (trait, serial, crop), rows in combined_candidates.items():
        labels_for_source = {int(row["label"]) for row in rows}
        duplicate_sources[trait] = duplicate_sources.get(trait, 0) + 1
        if len(labels_for_source) != 1:
            duplicate_conflicts[trait] = duplicate_conflicts.get(trait, 0) + 1
            continue
        # Duplicate observations of the same pixels have identical extractor
        # inputs. Averaging is deterministic and does not select a label.
        cat_names = {str(row["cat"]).strip().casefold() for row in rows}
        if len(cat_names) != 1:
            raise ValueError(f"Same serial/crop maps to multiple cats: {serial}/{crop}")
        cat = next(iter(cat_names))
        deduplicated.setdefault(trait, {}).setdefault(cat, []).append({
            "label": next(iter(labels_for_source)),
            "score": float(np.mean([row["head_logit"] for row in rows])),
            "source_key": f"{serial}:{crop}",
            "duplicate_rows": len(rows),
        })
    combined_summary = {}
    combined_cat_rows = []
    for trait, by_cat in deduplicated.items():
        stable = [(cat, vals) for cat, vals in by_cat.items()
                  if len({int(v["label"]) for v in vals}) == 1]
        labels_cat = np.asarray([vals[0]["label"] for _, vals in stable], dtype=int)
        scores_cat = np.asarray([np.mean([v["score"] for v in vals]) for _, vals in stable], dtype=float)
        pos, neg = int((labels_cat == 1).sum()), int((labels_cat == 0).sum())
        combined_summary[trait] = {
            "unique_source_photos": int(sum(len(vals) for vals in by_cat.values())),
            "positive_cats": pos, "negative_cats": neg,
            "conflicting_duplicate_source_photos_excluded": duplicate_conflicts.get(trait, 0),
            "conflicting_cats_excluded": len(by_cat) - len(stable),
            "head_auc": _auc(labels_cat, scores_cat) if min(pos, neg) >= 2 else None,
        }
        for (cat, vals), label, score in zip(stable, labels_cat, scores_cat):
            combined_cat_rows.append({"cat": cat, "trait": trait, "label": int(label),
                                      "unique_source_photos": len(vals), "head_logit": float(score)})
    if combined_cat_rows:
        with (args.output_dir / "external_cat_scores_combined_deduplicated.csv").open(
                "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(combined_cat_rows[0]))
            writer.writeheader(); writer.writerows(combined_cat_rows)

    report = {
        "metadata": {**common_metadata,
                     "profile_label_counts": {name: {"positive": transfer_counts[name]["positive_cats"],
                                                       "negative": transfer_counts[name]["negative_cats"],
                                                       "unknown": int(train_mask.sum()) - transfer_counts[name]["known_cats"]}
                                               for name in NEW_TRAITS},
                     "external_label_sources": external_label_hashes,
                     "external_labeled_photos": sum(v.get("labeled_photos", 0) for v in external_summary.values()),
                     "external_exclusion_union_cats": len(external_cats),
                     "external_exclusion_union_canonical_names_sha256": hashlib.sha256(
                         "\n".join(sorted(external_cats)).encode("utf-8")
                     ).hexdigest(),
                     "distinctive_review_blinding": "partially blind exploratory photo annotation; prior-report/name snippets were exposed but no model predictions were viewed",
                     "missing_profile_cats": len(missing_profile_cats)},
        "candidate_outputs": len(trait_names),
        "trained_full_outputs": [trait_names[j] for j in full_selected],
        "trained_transfer_outputs": [trait_names[j] for j in selected],
        "transfer_training_counts": transfer_counts,
        "cat_group_oof": oof_summary,
        "external_transfer": external_summary,
        "external_transfer_combined_deduplicated": combined_summary,
        "external_deduplication": {
            "source_identity": "(serial, crop) from each cohort's evaluation manifest",
            "duplicate_source_photos_by_trait": duplicate_sources,
            "conflicting_duplicate_source_photos_excluded_by_trait": duplicate_conflicts,
            "conflicts_excluded_without_using_model_predictions": True,
        },
        "limitations": [
            "Profile-derived color and pattern targets are weak text labels; omitted profile mentions remain unknown.",
            "External photo review labels are automated visual judgments, not certified ground truth.",
            "All cats in the external cohort are excluded from the transfer fit.",
            "The source cohort was assembled in prior exploratory work, not prospectively sampled.",
            "Scores are uncalibrated logits, not probabilities, visibility estimates, or identity explanations.",
            "No encoder fine-tuning or production deployment was performed.",
        ],
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
