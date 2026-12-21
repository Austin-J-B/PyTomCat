"""Measure frozen-head score changes across paired image preprocessing routes.

This is a small, fixed-box research probe. It does not run YOLO and does not
select thresholds or fit models. The primary contrast holds the recorded crop
box and 3% padding constant, comparing cat-crop JPEG transport with full-photo
JPEG transport followed by that same crop.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_IDS = [6, 13, 17, 8, 43, 4, 47, 1, 19, 24, 25, 36]
LABEL_FILES = [
    Path("docs/research/coat_review/labels_1.json"),
    Path("docs/research/coat_review/labels_2.json"),
    Path("docs/research/coat_review/labels_3.json"),
]


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jpg_bytes(image: Image.Image, quality: int = 92) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def decode_jpeg(payload: bytes) -> Image.Image:
    with Image.open(io.BytesIO(payload)) as image:
        return image.convert("RGB").copy()


def exif_oriented_source(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB").copy()


def production_open_rgb(path: Path, limit: int) -> Image.Image:
    """Mirror `_open_rgb_image` and `_enforce_max_dim` for source-image input."""
    with Image.open(path) as source:
        width, height = source.size
        if limit > 0 and (width > limit or height > limit):
            if width > height:
                target = (int(limit), max(1, int(height * (limit / width))))
            else:
                target = (max(1, int(width * (limit / height))), int(limit))
            source.draft(None, target)
        image = ImageOps.exif_transpose(source)
        if image.mode != "RGB":
            image = image.convert("RGB")
        else:
            image.load()
        return resize_long_edge(image, limit).copy()


def resize_long_edge(image: Image.Image, limit: int) -> Image.Image:
    width, height = image.size
    if limit <= 0 or (width <= limit and height <= limit):
        return image
    if width > height:
        target = (int(limit), max(1, int(height * (limit / width))))
    else:
        target = (max(1, int(width * (limit / height))), int(limit))
    return image.resize(target, resample=Image.Resampling.BILINEAR)


def crop_box(image_size: tuple[int, int], cxcywh: list[float], padding: float) -> tuple[float, float, float, float]:
    width, height = image_size
    cx, cy, box_w, box_h = cxcywh
    x1, x2 = (cx - box_w / 2) * width, (cx + box_w / 2) * width
    y1, y2 = (cy - box_h / 2) * height, (cy + box_h / 2) * height
    pad_w, pad_h = (x2 - x1) * padding, (y2 - y1) * padding
    return (max(0.0, x1 - pad_w), max(0.0, y1 - pad_h),
            min(float(width), x2 + pad_w), min(float(height), y2 + pad_h))


def pil_crop_bytes(image: Image.Image, box: tuple[float, float, float, float]) -> bytes:
    crop = image.crop(box)
    buffer = io.BytesIO()
    crop.save(buffer, format="PNG")
    return buffer.getvalue()


def crop_pixel_bounds(image_size: tuple[int, int], box: tuple[float, float, float, float]) -> list[int]:
    width, height = image_size
    # PIL's crop converts floating endpoints to integer pixel boundaries.
    return [max(0, min(width, int(math.floor(box[0])))),
            max(0, min(height, int(math.floor(box[1])))),
            max(0, min(width, int(math.floor(box[2])))),
            max(0, min(height, int(math.floor(box[3]))))]


def reproduce_review_crop_sha(source: Image.Image, cxcywh: list[float]) -> tuple[str, list[int]]:
    width, height = source.size
    cx, cy, box_w, box_h = cxcywh
    bounds = [max(0, round((cx - box_w / 2) * width)),
              max(0, round((cy - box_h / 2) * height)),
              min(width, round((cx + box_w / 2) * width)),
              min(height, round((cy + box_h / 2) * height))]
    crop = source.crop(bounds)
    buffer = io.BytesIO()
    crop.save(buffer, format="JPEG", quality=95)
    return sha_bytes(buffer.getvalue()), bounds


def load_review_inputs(selection_path: Path, label_paths: list[Path], review_dir: Path,
                       photos_csv: Path, photo_root: Path, selected_ids: list[int]) -> tuple[list[dict], dict]:
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    current_metadata_sha = sha_file(photos_csv)
    expected_metadata_sha = selection.get("metadata", {}).get("photo_metadata_sha256")
    if expected_metadata_sha and current_metadata_sha != expected_metadata_sha:
        raise ValueError("Current production photo metadata hash differs from the cohort selection snapshot")
    private_rows = {int(row["review_id"]): row for row in selection["photos"]}
    labels = {}
    for path in label_paths:
        for row in json.loads(path.read_text(encoding="utf-8")):
            labels[int(row["review_id"])] = row
    metadata_rows = {}
    with photos_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            serial_text = str(row.get("Serial Number", ""))
            digits = "".join(ch for ch in serial_text if ch.isdigit())
            if not digits:
                continue
            serial = int(digits)
            boxes = [part.strip() for part in str(row.get("Box Coordinates", "")).split("|")]
            for crop_no, box in enumerate(boxes, 1):
                vals = box.split()
                if len(vals) == 4:
                    try:
                        metadata_rows[(serial, crop_no)] = list(map(float, vals))
                    except ValueError:
                        pass
    rows = []
    for review_id in selected_ids:
        if review_id not in private_rows or review_id not in labels:
            raise ValueError(f"Missing selected source or annotation for review ID {review_id}")
        source = private_rows[review_id]
        label = labels[review_id]
        if label.get("quality") != "good":
            raise ValueError(f"Selected review ID {review_id} is not quality-good")
        patch_label = label.get("labels", {}).get("large_body_patches")
        if patch_label not in (0, 1):
            raise ValueError(f"Selected review ID {review_id} lacks a known large_body_patches label")
        key = (int(source["serial"]), int(source["crop"]))
        recorded_box = metadata_rows.get(key)
        selected_box = [float(v) for v in source["crop_box_source_cxcywh"]]
        if recorded_box is None or not np.allclose(recorded_box, selected_box, atol=1e-6, rtol=0):
            raise ValueError(f"Source metadata box does not match private selection for ID {review_id}")
        source_path = photo_root / f"sn{key[0]:04d}.jpg"
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        source_sha = sha_file(source_path)
        if source_sha != source["source_photo_sha256"]:
            raise ValueError(f"Source photo hash mismatch for review ID {review_id}")
        rows.append({"review_id": review_id, "cat": source["cat"], "serial": key[0],
                     "crop": key[1], "source_path": source_path,
                     "source_sha256": source_sha, "cxcywh": selected_box,
                     "image_sha256": source["image_sha256"], "quality": label["quality"],
                     "large_body_patches_label": int(patch_label)})
    if len({row["cat"].casefold() for row in rows}) != len(rows):
        raise ValueError("The selected paired set must contain one photo per cat")
    counts = {str(value): sum(row["large_body_patches_label"] == value for row in rows)
              for value in (0, 1)}
    if counts != {"0": len(rows) // 2, "1": len(rows) // 2}:
        raise ValueError(f"Selected labels are not balanced: {counts}")
    hashes = {str(path): sha_file(path) for path in [selection_path, photos_csv, *label_paths]}
    return rows, {"selection": selection, "input_hashes": hashes, "label_counts": counts}


def encode_variants(source: Image.Image, row: dict, *, max_dimension: int,
                    padding: float, saved_crop: Image.Image | None = None) -> dict[str, dict]:
    box0 = crop_box(source.size, row["cxcywh"], 0.0)
    boxp = crop_box(source.size, row["cxcywh"], padding)
    direct_crop0 = source.crop(box0)
    direct_cropp = source.crop(boxp)
    variants: dict[str, dict] = {}
    if saved_crop is not None:
        variants["saved_review_crop_q95_then_crop_jpeg92"] = {
            "transport_bytes": jpg_bytes(saved_crop, 92),
            "crop_box_pixels": None,
            "transport_scope": "saved corrected review crop (source crop was JPEG quality 95)",
        }
    variants["cat_crop_jpeg92_unpadded"] = {
        "transport_bytes": jpg_bytes(direct_crop0, 92),
        "crop_box_pixels": crop_pixel_bounds(source.size, box0),
        "transport_scope": "fixed source box crop then JPEG quality 92",
    }
    variants["cat_crop_jpeg92_pad03"] = {
        "transport_bytes": jpg_bytes(direct_cropp, 92),
        "crop_box_pixels": crop_pixel_bounds(source.size, boxp),
        "transport_scope": "same fixed source box with 3% padding then JPEG quality 92",
    }
    full_transport = decode_jpeg(jpg_bytes(source, 92))
    full_box = crop_box(full_transport.size, row["cxcywh"], padding)
    variants["full_photo_jpeg92_then_crop_noresize_pad03"] = {
        "transport_bytes": pil_crop_bytes(full_transport, full_box),
        "crop_box_pixels": crop_pixel_bounds(full_transport.size, full_box),
        "full_photo_transport_sha256": sha_bytes(jpg_bytes(source, 92)),
        "transport_scope": "full source JPEG quality 92, decode, fixed padded box crop; no max-edge resize",
    }
    resized = production_open_rgb(row["source_path"], max_dimension)
    resized_transport_bytes = jpg_bytes(resized, 92)
    resized_transport = decode_jpeg(resized_transport_bytes)
    resize_box = crop_box(resized_transport.size, row["cxcywh"], padding)
    variants["bot_full_photo_maxedge_jpeg92_then_crop_pad03"] = {
        "transport_bytes": pil_crop_bytes(resized_transport, resize_box),
        "crop_box_pixels": crop_pixel_bounds(resized_transport.size, resize_box),
        "full_photo_transport_sha256": sha_bytes(resized_transport_bytes),
        "source_dimensions_after_production_open": list(resized.size),
        "transport_scope": f"EXIF-oriented source, max long edge {max_dimension}, full photo JPEG quality 92, decode, fixed padded box crop",
    }
    return variants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo-root", type=Path, default=Path("cache/PicsOfCats/Pictures"))
    parser.add_argument("--photos", type=Path, default=Path("cache/trait_poc/freshness_20261023/production_photos.csv"))
    parser.add_argument("--selection", type=Path, default=Path("docs/research/coat_review/selection_private.json"))
    parser.add_argument("--review-dir", type=Path, default=Path("cache/trait_poc/coat_review_corrected/images"))
    parser.add_argument("--weights", type=Path, default=Path("weights/R6_cat_DINOv3_encoder.pth"))
    parser.add_argument("--head", type=Path, default=Path("cache/trait_poc/frozen_head/expanded_transfer/transfer_head.npz"))
    parser.add_argument("--trait-policy", type=Path, default=Path("cache/trait_poc/frozen_head/description_policy/policy.json"))
    parser.add_argument("--gate", type=Path, default=Path("cache/trait_poc/frozen_head/assessability_gate/gate.npz"))
    parser.add_argument("--gate-policy", type=Path, default=Path("cache/trait_poc/frozen_head/assessability_gate/policy.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("cache/trait_poc/preprocessing_transfer"))
    parser.add_argument("--review-ids", type=int, nargs="+", default=DEFAULT_IDS)
    parser.add_argument("--max-dimension", type=int, default=5000)
    parser.add_argument("--padding", type=float, default=0.03)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if len(args.review_ids) != 12 or args.max_dimension < 448 or not 0 <= args.padding <= 0.5:
        parser.error("Require exactly 12 IDs, max dimension >=448, and padding in [0,0.5]")

    from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    import timm
    import torch
    from tomcat.vision.appearance_description import load_appearance_description_models
    from tomcat.vision.trait_assessability import score_assessability

    selection_path = args.selection.resolve()
    rows, input_info = load_review_inputs(selection_path, LABEL_FILES, args.review_dir,
                                         args.photos, args.photo_root, args.review_ids)
    models = load_appearance_description_models(args.head, args.trait_policy, args.gate, args.gate_policy)
    checkpoint_sha = sha_file(args.weights)
    if checkpoint_sha != models["head_metadata"].get("weight_sha256"):
        raise ValueError("R6 checkpoint does not match frozen head metadata")

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model("vit_large_patch16_dinov3", pretrained=False, num_classes=0)
            self.head = torch.nn.Sequential(torch.nn.Linear(1024, 512, bias=True),
                                            torch.nn.BatchNorm1d(512), torch.nn.PReLU())

    model = Encoder()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
    model = model.to(args.device).eval()
    transform = Compose([Resize((448, 448)), ToTensor(),
                         Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
    names = models["head_names"].tolist()
    head_index = {name: i for i, name in enumerate(names)}
    policy = models["trait_policy"]["traits"]["large_body_patches"]
    threshold = policy["threshold"]
    out_rows = []
    features_by_variant: dict[str, list[np.ndarray]] = {}
    for position, row in enumerate(rows, 1):
        source = exif_oriented_source(row["source_path"])
        reproduced_crop_sha, reproduced_crop_box = reproduce_review_crop_sha(source, row["cxcywh"])
        if reproduced_crop_sha != row["image_sha256"]:
            raise ValueError(f"Corrected review crop cannot be reproduced from source for ID {row['review_id']}")
        with Image.open(args.review_dir / f"review_{row['review_id']:03d}.jpg") as saved:
            saved_crop = saved.convert("RGB").copy()
        variants = encode_variants(source, row, max_dimension=args.max_dimension,
                                  padding=args.padding, saved_crop=saved_crop)
        variant_result = {}
        for variant_name, variant in variants.items():
            crop_or_transport = decode_jpeg(variant["transport_bytes"]) if variant_name in {
                "saved_review_crop_q95_then_crop_jpeg92", "cat_crop_jpeg92_unpadded",
                "cat_crop_jpeg92_pad03"} else Image.open(io.BytesIO(variant["transport_bytes"])).convert("RGB")
            tensor = transform(crop_or_transport).unsqueeze(0).to(args.device)
            with torch.inference_mode():
                tokens = model.backbone.forward_features(tensor)
                feature = model.backbone.forward_head(tokens)[0].detach().float().cpu().numpy()
            norm = float(np.linalg.norm(feature))
            if feature.shape != (1024,) or not np.isfinite(feature).all() or norm <= 0:
                raise ValueError(f"Invalid R6 feature for {row['review_id']}:{variant_name}")
            unit = feature / norm
            logits = models["weights"] @ unit + models["bias"]
            gates = score_assessability(
                unit, models["gate"], encoder_revision="R6", weight_sha256=checkpoint_sha,
                feature_space="backbone_output", input_region="whole_cat")
            gate_item = next(item for item in gates if item["trait"] == "large_body_patches")
            score = float(logits[head_index["large_body_patches"]])
            emitted = bool(policy["active"] and gate_item["active"]
                           and gate_item["assessable"] is True and score >= threshold)
            variant_result[variant_name] = {
                "score_logit": score,
                "threshold": float(threshold),
                "gate_score_logit": float(gate_item["score"]),
                "gate_active": bool(gate_item["active"]),
                "assessability_proxy_positive": gate_item["assessable"] is True,
                "emitted_under_frozen_policy": emitted,
                "crop_box_pixels": variant["crop_box_pixels"],
                "crop_box_sha256": sha_bytes(variant["transport_bytes"]),
                "full_photo_transport_sha256": variant.get("full_photo_transport_sha256"),
                "transport_scope": variant["transport_scope"],
            }
            features_by_variant.setdefault(variant_name, []).append(unit.astype(np.float64))
        out_rows.append({"review_id": row["review_id"], "quality": row["quality"],
                         "large_body_patches_label": row["large_body_patches_label"],
                         "source": {"serial": row["serial"], "crop": row["crop"],
                                    "photo_sha256": row["source_sha256"],
                                    "normalized_box_cxcywh": row["cxcywh"],
                                    "corrected_review_crop_sha256_verified": reproduced_crop_sha,
                                    "unpadded_crop_box_pixels": reproduced_crop_box,
                                    "source_dimensions_after_exif": list(source.size)},
                         "variants": variant_result})
        print(f"{position}/{len(rows)} review {row['review_id']}: scored {len(variants)} routes", flush=True)

    primary_a = "cat_crop_jpeg92_pad03"
    primary_b = "bot_full_photo_maxedge_jpeg92_then_crop_pad03"
    secondary_pairs = {
        "padding_effect": ("cat_crop_jpeg92_unpadded", primary_a),
        "source_transport_order_effect_noresize": (primary_a, "full_photo_jpeg92_then_crop_noresize_pad03"),
        "maxedge_resize_effect": ("full_photo_jpeg92_then_crop_noresize_pad03", primary_b),
        "primary_crop_jpeg_vs_bot_pipeline": (primary_a, primary_b),
    }
    pair_stats = {}
    all_variant_names = list(features_by_variant)
    for label, (left, right) in secondary_pairs.items():
        delta = np.array([r["variants"][right]["score_logit"] - r["variants"][left]["score_logit"]
                          for r in out_rows], dtype=float)
        a, b = np.stack(features_by_variant[left]), np.stack(features_by_variant[right])
        cosine = np.sum(a * b, axis=1)
        flip_ids = [r["review_id"] for r in out_rows
                    if r["variants"][left]["emitted_under_frozen_policy"] !=
                    r["variants"][right]["emitted_under_frozen_policy"]]
        pair_stats[label] = {
            "left_variant": left, "right_variant": right,
            "mean_logit_delta_right_minus_left": float(np.mean(delta)),
            "median_absolute_logit_delta": float(np.median(np.abs(delta))),
            "max_absolute_logit_delta": float(np.max(np.abs(delta))),
            "mean_feature_cosine": float(np.mean(cosine)),
            "min_feature_cosine": float(np.min(cosine)),
            "emission_flip_count": len(flip_ids), "emission_flip_review_ids": flip_ids,
        }

    metadata = {
        "research_only": True,
        "study": "paired fixed-recorded-box preprocessing sensitivity; no YOLO",
        "selected_review_ids": args.review_ids,
        "one_photo_per_cat": True,
        "large_body_label_counts": input_info["label_counts"],
        "selection_note": "IDs were selected before running the paired variants to balance known labels and include baseline policy emissions; selection is not a prospective accuracy sample.",
        "fixed_box_source": "coat_review_corrected selection_private.json plus production_photos.csv; exact metadata boxes verified",
        "preprocessing": {
            "max_long_edge": args.max_dimension, "max_resize": "bilinear, aspect ratio preserved, floor integer dimension",
            "full_photo_transport": "PIL RGB JPEG quality 92, then decode",
            "cat_crop_transport": "fixed recorded source box crop, then PIL RGB JPEG quality 92, then decode",
            "padding_pct": args.padding, "resize": [448, 448],
            "normalization": "ImageNet mean/std [0.485,0.456,0.406] / [0.229,0.224,0.225]",
            "exif_orientation": "EXIF transpose before all crop routes",
            "bot_source_open": "PIL JPEG draft toward max-edge target, EXIF transpose, RGB conversion, then bilinear max-edge enforcement before full-photo JPEG transport",
            "box": "same normalized source center-x, center-y, width, height for each paired crop; crop routes apply same padding unless explicitly named unpadded",
        },
        "artifact_hashes": {
            "r6_checkpoint_sha256": checkpoint_sha,
            "head_sha256": models["head_sha256"],
            "trait_policy_sha256": models["trait_policy_sha256"],
            "gate_sha256": models["gate"]["gate_sha256"],
            "gate_policy_sha256": models["gate_policy_sha256"],
            **input_info["input_hashes"],
        },
        "policy": {"trait": "large_body_patches", "threshold_logit": float(threshold),
                    "active": bool(policy["active"]), "calibrated": False,
                    "assessability_is_physical_visibility": False},
        "preprocessing_variants": all_variant_names,
        "pair_summaries": pair_stats,
        "sample_limitations": [
            "Only 12 photos from 12 selected cats were measured; this is not an accuracy sample.",
            "The frozen threshold was selected on training out-of-fold labels and was not tuned here.",
            "Recorded crop boxes held the region fixed; no YOLO detection or crop-box error was measured.",
            "The bot variant includes the default 5000-pixel long-edge cap and 3% padding approximation.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "preprocessing_probe.json"
    output_path.write_text(json.dumps({"metadata": metadata, "rows": out_rows}, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "pair_summaries": pair_stats}, indent=2))


if __name__ == "__main__":
    main()
