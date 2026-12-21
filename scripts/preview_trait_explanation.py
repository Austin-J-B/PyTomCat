"""Draft exploratory descriptions and compare two identities from saved embeddings.

The default query is the first stored crop of --cat. It is excluded from that
cat's reference mean, but the trait probes may have seen this cat during
training. These are demonstrations, not held-out accuracy measurements.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tomcat.vision.trait_probes import (
    compare_trait_evidence, describe_trait_hypothesis, load_trait_probes,
)
from embedding_trait_poc import _load_gallery, _sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", required=True, type=Path)
    parser.add_argument("--probes", required=True, type=Path)
    parser.add_argument("--cat", required=True)
    parser.add_argument("--alternative", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--query-row", type=int)
    parser.add_argument("--traits", nargs="+", help="Explicit visual concepts to include in this preview")
    args = parser.parse_args()
    p = load_trait_probes(args.probes)
    if p["metadata"]["gallery_sha256"] != _sha256(args.gallery):
        parser.error("Gallery and probe artifact hashes differ")
    emb, _, names, _ = _load_gallery(args.gallery)
    names = np.array([n.casefold() for n in names])
    target = np.flatnonzero(names == args.cat.casefold())
    other = np.flatnonzero(names == args.alternative.casefold())
    if args.cat.casefold() == args.alternative.casefold() or len(target) < 2 or not len(other):
        parser.error("Need two different known cats and at least two target crops")
    row = int(target[0]) if args.query_row is None else args.query_row
    if row not in target:
        parser.error("Query row must belong to target cat")
    target = target[target != row]
    traits = args.traits or [t for t in ("gray", "white", "black", "brown", "orange", "long_coat",
              "short_coat", "striped_or_marbled_coat", "solid_coat",
              "white_paws_or_socks", "white_chest_or_belly", "calico", "forehead_M",
              "fine_body_stripes", "high_white_body", "large_body_patches", "white_muzzle",
              "white_lower_legs") if t in p["trait_names"]]
    result = {"cat": args.cat, "alternative": args.alternative, "query_gallery_row": row,
              "description": describe_trait_hypothesis(emb[row], p, allowed_traits=traits),
              "comparison": compare_trait_evidence(emb[row], emb[target].mean(axis=0),
                              emb[other].mean(axis=0), p, allowed_traits=traits),
              "metadata": p["metadata"],
              "evaluation": "gallery demonstration; not held-out trait evaluation; candidate means may differ from production ranking"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["description"]["text"])
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
