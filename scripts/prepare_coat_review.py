"""Prepare a blind, description-seeded long-coat multi-view review cohort.

Descriptions are weak seeds for selecting candidate cats, not visual labels.
The script reads the exact production gallery and photo-metadata snapshots,
then copies existing crops into a new, randomized research cohort. It never
changes source photos, galleries, or production state.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tomcat.vision.gallery_file import read_gallery


PREFIX = re.compile(r"^\s*\d+\s*[.)\-:]?\s*")
COLOR = {
    "black": re.compile(r"\bblack\b", re.I),
    "white": re.compile(r"\bwhite\b", re.I),
    "gray": re.compile(r"\b(?:gray|grey)\b", re.I),
    "brown": re.compile(r"\bbrown\b", re.I),
    "orange": re.compile(r"\b(?:orange|ginger|rusty|cream)\b", re.I),
}
LONG_CUE = re.compile(r"\b(?:long\s?hair(?:ed)?|long\s?coat|longhair|fluffy|shaggy)\b", re.I)
PATTERN = {
    "tabby": re.compile(r"\btabby\b", re.I),
    "piebald": re.compile(r"\b(?:piebald|tuxedo|white\s+(?:belly|bib|boots|socks))\b", re.I),
    "calico": re.compile(r"\b(?:calico|tortie|tortoiseshell)\b", re.I),
    "solid": re.compile(r"\b(?:solid|all\s+(?:black|gray|grey|white|orange|brown))\b", re.I),
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def namekey(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", PREFIX.sub("", str(value)).casefold())


def timestamp(value: str) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def parse_palette(desc: str) -> frozenset[str]:
    text = re.sub(r"\b(?:orange|ginger|blue|green|yellow|amber|copper)\s+eyes?\b", "", desc, flags=re.I)
    return frozenset(k for k, p in COLOR.items() if p.search(text))


def parse_patterns(desc: str) -> frozenset[str]:
    return frozenset(k for k, p in PATTERN.items() if p.search(desc))


def long_coat_seed(desc: str) -> bool:
    for match in LONG_CUE.finditer(desc):
        context = desc[max(0, match.start()-18):min(len(desc), match.end()+18)]
        if match.group(0).casefold() == "fluffy" and re.search(r"\btail\b", context, re.I):
            continue
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gallery", type=Path, required=True)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--descriptions", type=Path, required=True)
    ap.add_argument("--photo-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--positive-cats", type=int, default=8)
    ap.add_argument("--control-cats", type=int, default=8)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--minimum-days", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261023)
    args = ap.parse_args()
    if min(args.positive_cats, args.control_cats, args.views) < 1 or args.minimum_days < 1:
        ap.error("counts and minimum-days must be positive")

    gallery = read_gallery(args.gallery)
    embs = np.asarray(gallery["emb"], dtype=np.float32)
    recs = list(gallery.get("records") or [])
    if embs.ndim != 2 or embs.shape[1] != 512 or len(recs) != len(embs):
        raise ValueError(f"Gallery records/features mismatch: {len(recs)} / {embs.shape}")

    with args.descriptions.open(encoding="utf-8-sig", newline="") as f:
        dr = list(csv.reader(f))
    if not dr:
        raise ValueError("Descriptions CSV is empty")
    desc_col = dr[0].index("Physical Description")
    descriptions = {}
    raw_names = {}
    for row in dr[1:]:
        if len(row) > desc_col and row[0].strip():
            key = namekey(row[0])
            descriptions[key] = row[desc_col].strip()
            raw_names[key] = PREFIX.sub("", row[0]).strip()

    photos = {}
    with args.photos.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            m = re.search(r"(\d+)", str(row.get("Serial Number", "")))
            if not m:
                continue
            serial = int(m.group(1))
            boxes = [x.strip() for x in str(row.get("Box Coordinates", "")).split("|")]
            times = str(row.get("Timestamp", ""))
            try:
                when = timestamp(times)
            except (ValueError, TypeError):
                continue
            for crop, box in enumerate(boxes, 1):
                vals = box.split()
                if len(vals) != 4:
                    continue
                try:
                    x, y, w, h = map(float, vals)
                except ValueError:
                    continue
                if min(x, y, w, h) < 0 or w <= 0 or h <= 0:
                    continue
                photos[(serial, crop)] = {"box": [x, y, w, h], "timestamp": when,
                                          "source_timestamp": times}

    # Gather gallery-backed local crops and rank candidate cats by photo count.
    per_cat: dict[str, list[dict]] = {}
    for i, rec in enumerate(recs):
        try:
            serial, crop = int(rec["serial"]), int(rec["crop"])
            cat = str(rec.get("cat_name") or "")
        except (KeyError, TypeError, ValueError):
            continue
        key = namekey(cat)
        photo = photos.get((serial, crop))
        path = args.photo_dir / f"sn{serial:04d}.jpg"
        if key not in descriptions or photo is None or not path.is_file():
            continue
        per_cat.setdefault(key, []).append({"cat": raw_names.get(key, cat), "key": key,
            "gallery_index": i, "serial": serial, "crop": crop, "photo_path": path,
            **photo})

    def views_for(key: str) -> list[dict]:
        candidates = sorted(per_cat.get(key, []), key=lambda r: r["timestamp"])
        # Choose earliest, then the most temporally separated available views.
        if len(candidates) < args.views:
            return []
        chosen = [candidates[0]]
        while len(chosen) < args.views:
            valid = [r for r in candidates if r not in chosen and all(
                abs((r["timestamp"] - p["timestamp"]).total_seconds()) >= args.minimum_days * 86400
                for p in chosen)]
            if not valid:
                return []
            nxt = max(valid, key=lambda r: min(abs((r["timestamp"]-p["timestamp"]).total_seconds()) for p in chosen))
            chosen.append(nxt)
        return chosen

    positives = [k for k, d in descriptions.items() if long_coat_seed(d) and views_for(k)]
    positives.sort(key=lambda k: (-len(per_cat[k]), raw_names.get(k, k).casefold()))
    controls = [k for k in descriptions if not long_coat_seed(descriptions[k]) and views_for(k)]

    # Match palette exactly; prefer overlap in coarse pattern cues, then richer photo availability.
    pairs, used = [], set()
    for pos in positives:
        if len(pairs) >= args.positive_cats:
            break
        palette = parse_palette(descriptions[pos])
        pool = [c for c in controls if c not in used and parse_palette(descriptions[c]) == palette]
        if not pool:
            continue
        ppat = parse_patterns(descriptions[pos])
        pool.sort(key=lambda c: (-len(ppat & parse_patterns(descriptions[c])),
                                 -len(per_cat[c]), raw_names.get(c, c).casefold()))
        ctrl = pool[0]
        pairs.append((pos, ctrl))
        used.add(ctrl)
    if len(pairs) < min(args.positive_cats, args.control_cats):
        raise RuntimeError(f"Only {len(pairs)} exact-palette pairs have {args.views} separated views; requested {args.positive_cats}")
    pairs = pairs[:args.positive_cats]
    if args.control_cats != args.positive_cats:
        pairs = pairs[:min(args.positive_cats, args.control_cats)]

    chosen = []
    for positive, control in pairs:
        for cohort, key in (("description_seeded_longcoat", positive), ("palette_control", control)):
            views = views_for(key)
            for view_i, row in enumerate(views):
                chosen.append({**row, "cohort": cohort, "view_index": view_i,
                               "description": descriptions[key]})
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(chosen))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = args.output_dir / "images"
    images_dir.mkdir(exist_ok=True)
    manifest, private = [], []
    for review_id, idx in enumerate(order, 1):
        row = chosen[int(idx)]
        with Image.open(row["photo_path"]) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        x, y, w, h = row["box"]
        # Photo metadata stores normalized center-x, center-y, width, height.
        box = [max(0, round((x-w/2) * img.width)), max(0, round((y-h/2) * img.height)),
               min(img.width, round((x+w/2) * img.width)), min(img.height, round((y+h/2) * img.height))]
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Invalid crop box for serial {row['serial']} crop {row['crop']}")
        crop = img.crop(box)
        out = images_dir / f"review_{review_id:03d}.jpg"
        crop.save(out, quality=95)
        manifest.append({"review_id": review_id, "image": f"images/{out.name}",
                         "image_sha256": sha(out), "size": list(crop.size)})
        private.append({"review_id": review_id, "cohort": row["cohort"], "cat": row["cat"],
                        "description": row["description"], "serial": row["serial"], "crop": row["crop"],
                        "timestamp": row["source_timestamp"], "gallery_index": row["gallery_index"],
                        "source_photo_sha256": sha(row["photo_path"]), "image_sha256": sha(out),
                        "crop_box_pixels": box, "crop_box_source_cxcywh": row["box"],
                        "view_index": row["view_index"]})
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.output_dir / "selection_private.json").write_text(json.dumps({
        "positive_control_pairs": [{"positive_cat": raw_names[p], "control_cat": raw_names[c],
            "palette": sorted(parse_palette(descriptions[p])),
            "positive_description_seed": descriptions[p], "control_description": descriptions[c]}
            for p, c in pairs],
        "photos": private,
        "metadata": {"gallery_sha256": sha(args.gallery), "gallery_rows": len(recs),
            "photo_metadata_sha256": sha(args.photos), "descriptions_sha256": sha(args.descriptions),
            "minimum_days": args.minimum_days, "views_per_cat": args.views,
            "seed": args.seed, "crop_coordinate_interpretation": "normalized center-x, center-y, width, height",
            "selection_note": "Description cues identify candidates only; they do not assert photo-visible coat traits. Controls are exact description-palette matches."}
    }, indent=2), encoding="utf-8")
    print(json.dumps({"cats": len(pairs)*2, "photos": len(manifest), "pairs": len(pairs),
                      "review_ids": len(manifest), "positive_cats_with_adequate_views": len(positives)}))


if __name__ == "__main__":
    main()
