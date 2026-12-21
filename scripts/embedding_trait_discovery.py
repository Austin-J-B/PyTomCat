"""Audit colony shortcuts and discover unnamed visual variation without labels.

Uses the same frozen production embedding snapshot as embedding_trait_poc.py.
Colony-held-out scores are evaluated within each held-out colony, avoiding
cross-fold score calibration assumptions. Residual PCA is descriptive only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from embedding_trait_poc import (
    _NAME_PREFIX, _auc, _final_cav, _load_gallery, _sha256, _unit, _weak_labels,
)


def read_profiles(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    header = rows.pop(0)
    columns = {name: header.index(name) for name in
               ("Physical Description", "Location")}
    profiles = {}
    for row in rows:
        if not row or not row[0].strip():
            continue
        name = _NAME_PREFIX.sub("", row[0]).strip().casefold()
        profiles[name] = {key: row[i].strip() if i < len(row) else ""
                          for key, i in columns.items()}
    return profiles


def colony_audit(x, groups, labels):
    folds = []
    for group in sorted(set(groups)):
        # Multi-location profiles overlap colonies and cannot define a clean holdout.
        if not group or "," in group or group == "All over!":
            continue
        test = np.array([g == group and y is not None for g, y in zip(groups, labels)])
        # Exclude any multi-location profile containing the held-out colony.
        train = np.array([group not in [s.strip() for s in g.split(",")]
                          and bool(g) and "All over!" not in g and y is not None
                          for g, y in zip(groups, labels)])
        yt = np.array([int(labels[i]) for i in np.flatnonzero(test)])
        yr = np.array([int(labels[i]) for i in np.flatnonzero(train)])
        if min(int((yr == 1).sum()), int((yr == 0).sum())) < 4:
            continue
        if not np.any(yt == 1) or not np.any(yt == 0):
            continue
        direction, threshold, scale = _final_cav(x[train], yr)
        scores = (x[test] @ direction - threshold) / scale
        pairs = int((yt == 1).sum() * (yt == 0).sum())
        folds.append({"colony": group, "positive": int((yt == 1).sum()),
                      "negative": int((yt == 0).sum()), "pairs": pairs,
                      "auc": _auc(yt, scores)})
    pairs = sum(f["pairs"] for f in folds)
    return {"pair_weighted_within_colony_auc":
            sum(f["auc"] * f["pairs"] for f in folds) / pairs if pairs else None,
            "n_colonies": len(folds), "n_comparable_pairs": pairs, "folds": folds}


def run(args):
    embeddings, labels, names, _ = _load_gallery(args.gallery)
    if not np.isfinite(embeddings).all():
        raise ValueError("Gallery contains nonfinite embeddings")
    embeddings = embeddings.astype(np.float64)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Gallery contains zero embeddings")
    embeddings /= norms
    with np.load(args.gallery, allow_pickle=True) as gallery:
        gallery_meta = json.loads(str(gallery["meta"].item()))
    references = gallery_meta.get("records", [])
    if references and len(references) != len(embeddings):
        raise ValueError("Gallery reference rows are not aligned with embeddings")
    profiles = read_profiles(args.descriptions)
    cats, vectors, counts, masks = [], [], [], []
    excluded = []
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        name = names[int(np.flatnonzero(mask)[0])]
        if name.casefold() not in profiles:
            continue
        if re.search(r"\braccoon\b", profiles[name.casefold()]["Physical Description"], re.I):
            excluded.append({"name": name, "reason": "profile explicitly describes a raccoon"})
            continue
        cats.append(name)
        masks.append(mask)
        vectors.append(_unit(embeddings[mask].mean(axis=0)))
        counts.append(int(mask.sum()))
    x = np.stack(vectors)
    records = [profiles[n.casefold()] for n in cats]
    groups = [r["Location"] for r in records]
    weak = [_weak_labels(r["Physical Description"]) for r in records]
    with args.report.open(encoding="utf-8") as stream:
        previous = json.load(stream)
    if previous["metadata"]["gallery_sha256"] != _sha256(args.gallery):
        raise ValueError("Trait report does not match this gallery")
    if previous["metadata"]["descriptions_sha256"] != _sha256(args.descriptions):
        raise ValueError("Trait report does not match these descriptions")
    audits = {}
    for trait in previous["traits"]:
        audits[trait] = colony_audit(x, groups, [w[trait] for w in weak])

    with np.load(args.probes, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        if metadata["gallery_sha256"] != _sha256(args.gallery):
            raise ValueError("Probes do not match gallery")
        trait_names = data["trait_names"].tolist()
        directions = data["directions"].astype(np.float64)
    # Remove the span, rather than summing correlated trait projections.
    core = ["gray", "white", "black", "brown", "orange", "tabby", "calico",
            "long_coat", "white_paws_or_socks", "white_chest_or_belly"]
    known = directions[[trait_names.index(t) for t in core if t in trait_names]]
    _, s, vt = np.linalg.svd(known, full_matrices=False)
    basis = vt[s > s[0] * 1e-8]
    centered = x - x.mean(axis=0)
    residual = centered - (centered @ basis.T) @ basis
    _, singular, modes = np.linalg.svd(residual, full_matrices=False)
    total = float(np.square(singular).sum())
    components = []
    mode_directions = []
    cat_residual_energy = float(np.square(residual).sum() / len(cats))
    for i in range(min(args.components, len(singular))):
        direction = modes[i]
        # Fix sign for repeatable presentation.
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        mode_directions.append(direction)
        scores = residual @ direction
        order = np.argsort(scores)
        between = float(np.var(scores))
        within = float(np.mean([np.var(embeddings[m] @ direction, ddof=1)
                                for m in masks if int(m.sum()) >= 2]))
        def examples(indices):
            examples_out = []
            for j in indices:
                image_indices = np.flatnonzero(masks[j])
                # A typical crop is useful for inspecting the cat's morphology.
                representative = int(image_indices[np.argmax(embeddings[masks[j]] @ x[j])])
                examples_out.append({"cat": cats[j], "score": float(scores[j]),
                                     "photos": counts[j],
                                     "description": records[j]["Physical Description"],
                                     "location": groups[j],
                                     "representative_gallery_row": representative,
                                     "reference": references[representative] if references else None})
            return examples_out
        components.append({"mode": i + 1,
                           "fraction_of_residual_variance": float(singular[i] ** 2 / total),
                           "between_cat_variance": between,
                           "mean_within_cat_photo_variance": within,
                           "between_to_within_ratio": between / within if within > 0 else None,
                           "low_examples": examples(order[:5]),
                           "high_examples": examples(order[-5:][::-1])})
    result = {"metadata": {**previous["metadata"],
              "analysis": "colony audit and descriptive residual PCA",
              "excluded_profiles": excluded,
              "n_discovery_cats": len(cats),
              "n_cats_with_repeated_photos": sum(n >= 2 for n in counts),
              "removed_traits": [t for t in core if t in trait_names],
              "removed_span_rank": int(len(basis)),
              "remaining_between_cat_energy_fraction": cat_residual_energy /
                  float(np.square(centered).sum() / len(cats)),
              "scope": "visual appearance only"},
              "colony_audits": audits, "unnamed_residual_modes": components}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "unnamed_modes.npz",
                        center=x.mean(axis=0), removed_basis=basis,
                        directions=np.stack(mode_directions),
                        metadata_json=np.array(json.dumps(result["metadata"])))
    (args.output_dir / "discovery.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Beyond color: colony holdouts and unnamed visual modes", "",
             f"{len(cats)} analyzed cats from {len(embeddings):,} gallery crops. Source: {metadata['source_as_of']}.", "",
             f"Excluded profiles: {excluded or 'none'}. Prior AUC uses the original trait report sample.", "",
             "## Do trait scores survive a new colony?", "",
             "Each fold trains on other colonies and compares positive/negative cats within the held-out colony. "
             "Ambiguous multi-colony test profiles are excluded. The combined AUC weights folds by comparable cat pairs; "
             "it is descriptive and has no confidence interval. Sparse folds can dominate.", "",
             "| Trait | Previous cat-held-out AUC | Colony-held-out AUC | Colonies | Cat pairs |",
             "|---|---:|---:|---:|---:|"]
    for name, audit in audits.items():
        value = audit["pair_weighted_within_colony_auc"]
        prior = previous["traits"].get(name, {}).get("loo_cav", {}).get("roc_auc")
        lines.append(f"| {name} | {prior:.3f} | {value:.3f} | {audit['n_colonies']} | {audit['n_comparable_pairs']} |"
                     if prior is not None and value is not None else
                     f"| {name} | {prior if prior is not None else '—'} | {f'{value:.3f}' if value is not None else 'insufficient data'} | {audit['n_colonies']} | {audit['n_comparable_pairs']} |")
    lines.extend(["", "## Unnamed visual structure", "",
                  f"Removing the span of {len(basis)} existing concept directions leaves "
                  f"{result['metadata']['remaining_between_cat_energy_fraction']:.1%} of centered between-cat energy.", "",
                  "PCA finds remaining directions without new labels. Removing a linear span does not remove every "
                  "trace of color or pattern. Modes may describe anatomy, pose, lighting, background, or identity. "
                  "Names below are inspection examples, not newly discovered semantic labels.", "",
                  "| Mode | Residual variance | Between/within photo variance | Low examples | High examples |",
                  "|---|---:|---:|---|---|"])
    for mode in components:
        ratio = mode["between_to_within_ratio"]
        lines.append(f"| {mode['mode']} | {mode['fraction_of_residual_variance']:.1%} | "
                     f"{ratio:.2f} | {', '.join(e['cat'] for e in mode['low_examples'])} | "
                     f"{', '.join(e['cat'] for e in mode['high_examples'])} |")
    lines.extend(["", "Ratios above 1 indicate greater variation between cat averages than within a cat's photos "
                  "along that direction. PCA selected these directions on this same sample, so these ratios are "
                  "descriptive, optimistic, and do not validate a new trait. Cats have equal weight; within-cat "
                  "sample variance uses only cats with at least two photos. See JSON for source hashes, all folds and descriptions.", ""])
    (args.output_dir / "discovery.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"cats": len(cats), "modes": len(components), "output": str(args.output_dir)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gallery", "descriptions", "probes", "report", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--components", type=int, default=12)
    args = parser.parse_args()
    if args.components < 1:
        parser.error("components must be positive")
    run(args)
