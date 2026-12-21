"""Append newly logged, described-cat crops to a local copy of a gallery.

This is an offline research utility. It reads the photo metadata, physical
descriptions, source photos, and gallery, then calls the configured Modal CV
backend for embeddings. It never changes the active gallery. Run on the
production host into /tmp to avoid transferring the photo archive.

The output is another GalleryFile-compatible NPZ that can be passed to
``embedding_trait_poc.py``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Permit running a copied one-off script from /tmp while importing the
# production checkout selected as the current working directory.
_repo_root = Path.cwd()
if not (_repo_root / "tomcat").is_dir():
    _repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_repo_root))

from tomcat.config import settings
from tomcat.services import gallery_updater
from tomcat.services.local_photos import photo_root
from tomcat.vision.backend import ModalBackend, get_backend


_PREFIX_RE = re.compile(r"^\s*\d+\s*[.)\-:]?\s*")
_SERIAL_RE = re.compile(r"sn?(\d+)", re.I)
_SKIP_LABEL_KEYS = {"notacat", "needsreview", "rejected"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _clean_name(value: str) -> str:
    return _PREFIX_RE.sub("", str(value or "")).strip()


def _name_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _clean_name(value).casefold())


def _read_descriptions(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        raise ValueError(f"Description CSV is empty: {path}")
    try:
        description_col = rows[0].index("Physical Description")
    except ValueError as exc:
        raise ValueError("Description CSV lacks 'Physical Description'") from exc
    descriptions: dict[str, str] = {}
    for row in rows[1:]:
        if len(row) <= description_col:
            continue
        key = _name_key(row[0] if row else "")
        description = str(row[description_col] or "").strip()
        if key and description:
            descriptions[key] = description
    return descriptions


def _serial_number(value: str) -> int | None:
    match = _SERIAL_RE.search(str(value or ""))
    return int(match.group(1)) if match else None


def _gallery_keys(meta: dict[str, Any]) -> set[tuple[int, int, str]]:
    keys: set[tuple[int, int, str]] = set()
    for record in meta.get("records") or []:
        try:
            keys.add((int(record["serial"]), int(record["crop"]), _name_key(record["cat_name"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not keys:
        for value in meta.get("path") or []:
            match = re.search(r"crop://sn(\d+)_c(\d+):(.+)$", str(value), re.I)
            if match:
                keys.add((int(match.group(1)), int(match.group(2)), _name_key(match.group(3))))
    return keys


def _photo_index(root: Path) -> dict[int, Path]:
    files: dict[int, Path] = {}
    for path in root.iterdir():
        if not path.is_file():
            continue
        match = re.match(r"sn(\d+)\.(?:jpe?g|png|webp)$", path.name, re.I)
        if match:
            files[int(match.group(1))] = path
    return files


def _crop_bytes(
    image: Image.Image,
    coords: str,
    *,
    pad_pct: float,
    min_pixels: int,
) -> tuple[bytes | None, str, int]:
    box = gallery_updater._parse_box(coords)
    if box is None:
        return None, "invalid_box", 0
    cx, cy, width, height = box
    image_width, image_height = image.size
    x1 = (cx - width / 2.0) * image_width
    y1 = (cy - height / 2.0) * image_height
    x2 = (cx + width / 2.0) * image_width
    y2 = (cy + height / 2.0) * image_height
    expanded = gallery_updater._expand_box(
        x1, y1, x2, y2, float(pad_pct), image_width, image_height
    )
    left, top, right, bottom = (int(value) for value in expanded)
    if right <= left or bottom <= top:
        return None, "empty_box", 0
    area = (right - left) * (bottom - top)
    if area < int(min_pixels):
        return None, "below_min_pixels", area
    crop = image.crop((left, top, right, bottom))
    output = io.BytesIO()
    crop.save(output, format="JPEG", quality=95)
    return output.getvalue(), "ok", area


def _embed_adaptive(backend: ModalBackend, images: list[Image.Image]) -> np.ndarray:
    try:
        result = np.asarray(backend.embed_crops(images), dtype=np.float32)
        if result.shape != (len(images), 512):
            raise ValueError(f"Unexpected embedding shape: {result.shape}")
        return result
    except Exception:
        if len(images) <= 1:
            raise
        middle = len(images) // 2
        return np.concatenate(
            [_embed_adaptive(backend, images[:middle]), _embed_adaptive(backend, images[middle:])],
            axis=0,
        )


def build(
    *,
    gallery_path: Path,
    photo_metadata_path: Path,
    descriptions_path: Path,
    output_path: Path,
    photo_root_path: Path,
    encoder_revision: str,
    batch_size: int,
    min_pixels: int,
    pad_pct: float,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    with np.load(gallery_path, allow_pickle=True) as data:
        base_embeddings = np.asarray(data["emb"], dtype=np.float32)
        base_labels = np.asarray(data["label"], dtype=np.int64)
        base_meta = json.loads(str(data["meta"].item()))
    if base_embeddings.ndim != 2 or base_embeddings.shape[1] != 512:
        raise ValueError(f"Expected a [N, 512] gallery, got {base_embeddings.shape}")
    if base_labels.shape != (base_embeddings.shape[0],):
        raise ValueError("Gallery labels are not aligned with embeddings")
    if len(base_meta.get("records") or []) != base_embeddings.shape[0]:
        raise ValueError("Gallery records are not aligned with embeddings")
    if len(base_meta.get("path") or []) != base_embeddings.shape[0]:
        raise ValueError("Gallery paths are not aligned with embeddings")

    descriptions = _read_descriptions(descriptions_path)
    existing_keys = _gallery_keys(base_meta)
    with photo_metadata_path.open("r", encoding="utf-8-sig", newline="") as stream:
        photo_rows = list(csv.DictReader(stream))
    photo_files = _photo_index(photo_root_path)

    # Collect only new crops with a matching physical description. Sorting
    # makes the output and its provenance deterministic.
    pending: dict[tuple[int, int, str], tuple[str, str]] = {}
    rows_with_labels = 0
    for row in photo_rows:
        coords = str(row.get("Box Coordinates") or "").split("|")
        raw_labels = str(row.get("Box Cat IDs") or "").split("|")
        if not any(value.strip() for value in raw_labels):
            continue
        rows_with_labels += 1
        serial = _serial_number(str(row.get("Serial Number") or ""))
        if serial is None:
            continue
        for crop_index, (raw_coord, raw_label) in enumerate(zip(coords, raw_labels), start=1):
            cat_name = gallery_updater._normalize_label(raw_label)
            if not cat_name:
                continue
            key_name = _name_key(cat_name)
            if key_name in _SKIP_LABEL_KEYS or key_name not in descriptions:
                continue
            key = (serial, crop_index, key_name)
            if key in existing_keys or key in pending:
                continue
            pending[key] = (cat_name, raw_coord)

    backend = get_backend()
    if not isinstance(backend, ModalBackend):
        raise RuntimeError("This extraction must use the configured production Modal R6 backend")

    appended_embeddings: list[np.ndarray] = []
    appended_records: list[dict[str, Any]] = []
    skip_counts: Counter[str] = Counter()
    crop_area_bins: Counter[str] = Counter()
    batch_items: list[tuple[int, int, str, str, int]] = []
    batch_images: list[Image.Image] = []
    completed = 0

    def submit_batch() -> None:
        nonlocal completed, batch_items, batch_images
        if not batch_images:
            return
        embedded = _embed_adaptive(backend, batch_images)
        norms = np.linalg.norm(embedded, axis=1, keepdims=True)
        if not np.all(np.isfinite(embedded)) or np.any(norms < 1e-12):
            raise ValueError("Modal returned non-finite or zero embeddings")
        embedded = embedded / norms
        appended_embeddings.append(embedded)
        for serial, crop_index, cat_name, _crop_key, crop_area in batch_items:
            crop_id = f"sn{serial:04d}_c{crop_index:02d}"
            path_value = f"crop://{crop_id}:{cat_name}"
            appended_records.append({
                "cat_name": cat_name,
                "crop_id": crop_id,
                "path": path_value,
                "serial": int(serial),
                "crop": int(crop_index),
                "crop_area_px": int(crop_area),
                "source": "photo_metadata",
            })
        completed += len(batch_images)
        if completed % max(batch_size * 10, 1) < batch_size:
            print(f"embedded {completed} new crops", flush=True)
        batch_items = []
        batch_images = []

    for (serial, crop_index, key_name), (cat_name, coords) in sorted(pending.items()):
        source_path = photo_files.get(serial)
        if source_path is None:
            skip_counts["missing_source_photo"] += 1
            continue
        try:
            with Image.open(source_path) as source:
                image = source.convert("RGB")
            encoded, reason, crop_area = _crop_bytes(
                image, coords, pad_pct=pad_pct, min_pixels=min_pixels
            )
        except Exception:
            skip_counts["unreadable_source_photo"] += 1
            continue
        if encoded is None:
            skip_counts[reason] += 1
            if reason == "below_min_pixels":
                if crop_area < 10_000:
                    crop_area_bins["under_10k"] += 1
                elif crop_area < 30_000:
                    crop_area_bins["10k_to_30k"] += 1
                elif crop_area < 60_000:
                    crop_area_bins["30k_to_60k"] += 1
                else:
                    crop_area_bins["60k_to_minimum"] += 1
            continue
        if crop_area < 30_000:
            crop_area_bins["10k_to_30k"] += 1
        elif crop_area < 60_000:
            crop_area_bins["30k_to_60k"] += 1
        elif crop_area < 122_500:
            crop_area_bins["60k_to_minimum"] += 1
        else:
            crop_area_bins["at_least_122_5k"] += 1
        with Image.open(io.BytesIO(encoded)) as cropped:
            batch_images.append(cropped.convert("RGB"))
        batch_items.append((serial, crop_index, cat_name, key_name, crop_area))
        if len(batch_images) >= batch_size:
            submit_batch()
    submit_batch()

    if not appended_embeddings:
        raise RuntimeError("No new described-cat crops could be embedded")

    extra_embeddings = np.concatenate(appended_embeddings, axis=0)
    if extra_embeddings.shape[0] != len(appended_records):
        raise ValueError("Embedded rows and metadata rows are misaligned")

    class_to_idx = {str(name): int(idx) for name, idx in base_meta["class_to_idx"].items()}
    class_key_to_name = {_name_key(name): name for name in class_to_idx}
    extra_labels: list[int] = []
    for record in appended_records:
        key_name = _name_key(record["cat_name"])
        canonical_name = class_key_to_name.get(key_name)
        if canonical_name is None:
            canonical_name = record["cat_name"]
            class_to_idx[canonical_name] = max(class_to_idx.values(), default=-1) + 1
            class_key_to_name[key_name] = canonical_name
        record["cat_name"] = canonical_name
        record["path"] = f"crop://{record['crop_id']}:{canonical_name}"
        extra_labels.append(class_to_idx[canonical_name])

    expanded_meta = dict(base_meta)
    expanded_meta["class_to_idx"] = class_to_idx
    expanded_meta["path"] = list(base_meta["path"]) + [record["path"] for record in appended_records]
    expanded_meta["records"] = list(base_meta["records"]) + appended_records
    expanded_meta["trait_poc_extension"] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "encoder_revision": encoder_revision,
        "source_gallery_sha256": _sha256(gallery_path),
        "photo_metadata_sha256": _sha256(photo_metadata_path),
        "descriptions_sha256": _sha256(descriptions_path),
        "photo_metadata_rows": len(photo_rows),
        "photo_metadata_rows_with_labels": rows_with_labels,
        "new_described_crop_candidates": len(pending),
        "new_described_crops_embedded": int(extra_embeddings.shape[0]),
        "min_pixels": int(min_pixels),
        "pad_pct": float(pad_pct),
        "skip_counts": dict(skip_counts),
        "new_crop_area_bins": dict(crop_area_bins),
        "score_semantics": "gallery embeddings; trait margins are not probabilities",
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        emb=np.concatenate([base_embeddings, extra_embeddings], axis=0).astype(np.float32),
        label=np.concatenate([base_labels, np.asarray(extra_labels, dtype=np.int64)]),
        meta=np.array(json.dumps(expanded_meta, ensure_ascii=False)),
    )
    result = {
        **expanded_meta["trait_poc_extension"],
        "base_embeddings": int(base_embeddings.shape[0]),
        "expanded_embeddings": int(base_embeddings.shape[0] + extra_embeddings.shape[0]),
        "base_cats": len(base_meta["class_to_idx"]),
        "expanded_cats": len(class_to_idx),
        "output_path": str(output_path),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--photo-metadata", type=Path, required=True)
    parser.add_argument("--descriptions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--photo-root", type=Path, default=photo_root())
    parser.add_argument("--encoder-revision", default="R6")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-pixels", type=int, default=gallery_updater._DEFAULT_MIN_PIXELS)
    parser.add_argument("--pad-pct", type=float, default=float(settings.cv_pad_pct))
    args = parser.parse_args()
    build(
        gallery_path=args.gallery,
        photo_metadata_path=args.photo_metadata,
        descriptions_path=args.descriptions,
        output_path=args.output,
        photo_root_path=args.photo_root,
        encoder_revision=args.encoder_revision,
        batch_size=args.batch_size,
        min_pixels=args.min_pixels,
        pad_pct=args.pad_pct,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
