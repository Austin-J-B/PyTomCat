"""Regression tests for host-side downscaling of Modal RPC images and coordinate rescaling.

Run: python scripts/test_modal_rpc_downscale.py
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from typing import List
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _test_support  # noqa: F401
import numpy as np
from PIL import Image

FAILURES: List[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  PASS {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}{('  -> ' + detail) if detail else ''}")


def _make_jpeg(w: int, h: int, color=(80, 140, 200)) -> bytes:
    img = Image.new("RGB", (w, h), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    img.close()
    return buf.getvalue()


class _RemoteMethod:
    def __init__(self, fn):
        self.remote = fn


class _FakeModalInstance:
    pass


def test_config_sam_max_dim_default() -> None:
    print("\n[1] settings.cv_sam_max_dim default")
    from tomcat.config import settings

    check("cv_sam_max_dim defaults to 1024", settings.cv_sam_max_dim == 1024, f"got={settings.cv_sam_max_dim!r}")


def test_modal_detect_downscale_and_rescale() -> None:
    print("\n[2] ModalBackend.detect downscaling, passthrough threshold, and box rescaling")
    from tomcat.config import settings
    from tomcat.vision.backend import ModalBackend

    prev_detect_imgsz = settings.cv_detect_imgsz
    prev_max_dim = settings.cv_max_image_dim
    try:
        settings.cv_detect_imgsz = 640
        settings.cv_max_image_dim = 5000

        backend = ModalBackend()
        captured = []

        # Landscape oversized image (4000x3000 -> 640x480) via detect_only, including out-of-bounds box clipping
        inst = _FakeModalInstance()
        inst.detect_only = _RemoteMethod(
            lambda image_bytes, **kwargs: captured.append(image_bytes) or {
                "detections": [
                    {"box": (64.0, 48.0, 320.0, 240.0), "conf": 0.91},
                    {"box": (-5.0, -2.0, 650.0, 490.0), "conf": 0.77},
                ]
            }
        )
        backend._instance = inst

        landscape = Image.new("RGB", (4000, 3000), color=(30, 60, 90))
        dets = backend.detect(landscape)
        landscape.close()
        with Image.open(io.BytesIO(captured[-1])) as sent:
            sent_size = sent.size
        check("landscape 4000x3000 downscales to 640x480", sent_size == (640, 480), f"size={sent_size}")
        check(
            "landscape detect_only box rescaled to exact original coords",
            dets[0].xyxy == (400.0, 300.0, 2000.0, 1500.0),
            f"got={dets[0].xyxy}",
        )
        check(
            "landscape out-of-bounds box clipped to [0, orig_w] x [0, orig_h]",
            dets[1].xyxy == (0.0, 0.0, 4000.0, 3000.0),
            f"got={dets[1].xyxy}",
        )

        # Portrait oversized image (3000x4000 -> 480x640) via detect_and_embed fallback
        captured.clear()
        legacy = _FakeModalInstance()
        legacy.detect_only = _RemoteMethod(
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("detect_only not found"))
        )
        legacy.detect_and_embed = _RemoteMethod(
            lambda image_bytes, **kwargs: captured.append(image_bytes) or {
                "detections": [
                    {"box": (48.0, 64.0, 240.0, 320.0), "conf": 0.88},
                    {"box": (-1.0, 10.0, 500.0, 660.0), "conf": 0.66},
                ]
            }
        )
        backend._instance = legacy

        portrait = Image.new("RGB", (3000, 4000), color=(90, 60, 30))
        dets = backend.detect(portrait)
        portrait.close()
        with Image.open(io.BytesIO(captured[-1])) as sent:
            sent_size = sent.size
        check("portrait 3000x4000 downscales to 480x640", sent_size == (480, 640), f"size={sent_size}")
        check(
            "portrait detect_and_embed fallback box rescaled to exact original coords",
            dets[0].xyxy == (300.0, 400.0, 1500.0, 2000.0),
            f"got={dets[0].xyxy}",
        )
        check(
            "portrait fallback out-of-bounds box clipped to [0, orig_w] x [0, orig_h]",
            dets[1].xyxy == (0.0, 62.5, 3000.0, 4000.0),
            f"got={dets[1].xyxy}",
        )

        # Passthrough threshold: <= cv_detect_imgsz passes raw bytes; > cv_detect_imgsz re-encodes & downscales
        captured.clear()
        inst2 = _FakeModalInstance()
        inst2.detect_only = _RemoteMethod(
            lambda image_bytes, **kwargs: captured.append(image_bytes) or {
                "detections": [{"box": (10.0, 20.0, 100.0, 120.0), "conf": 0.95}]
            }
        )
        backend._instance = inst2

        small_raw = _make_jpeg(640, 480)
        with Image.open(io.BytesIO(small_raw)) as small_img:
            small_dets = backend.detect(small_img, raw_bytes=small_raw)
        check(
            "plain JPEG at exact cv_detect_imgsz (640x480) passes raw bytes through",
            captured[-1] == small_raw and small_dets[0].xyxy == (10.0, 20.0, 100.0, 120.0),
            f"same={captured[-1] == small_raw} box={small_dets[0].xyxy}",
        )

        over_raw = _make_jpeg(641, 480)
        with Image.open(io.BytesIO(over_raw)) as over_img:
            backend.detect(over_img, raw_bytes=over_raw)
        with Image.open(io.BytesIO(captured[-1])) as sent:
            over_sent_size = sent.size
        check(
            "plain JPEG above cv_detect_imgsz (641x480) does not passthrough and downscales <= 640",
            captured[-1] != over_raw and max(over_sent_size) <= 640,
            f"same={captured[-1] == over_raw} size={over_sent_size}",
        )

        tiny_raw = _make_jpeg(320, 240)
        with Image.open(io.BytesIO(tiny_raw)) as tiny_img:
            tiny_dets = backend.detect(tiny_img, raw_bytes=tiny_raw)
        check(
            "small image (320x240) requires no downscaling and passes through",
            captured[-1] == tiny_raw and tiny_dets[0].xyxy == (10.0, 20.0, 100.0, 120.0),
            f"same={captured[-1] == tiny_raw} box={tiny_dets[0].xyxy}",
        )
    finally:
        settings.cv_detect_imgsz = prev_detect_imgsz
        settings.cv_max_image_dim = prev_max_dim


def test_modal_embed_crops_resize() -> None:
    print("\n[3] ModalBackend.embed_crops resizes all crops to (cv_clf_imgsz, cv_clf_imgsz) bilinear")
    from tomcat.config import settings
    from tomcat.vision.backend import ModalBackend

    prev_clf_imgsz = settings.cv_clf_imgsz
    try:
        settings.cv_clf_imgsz = 448
        captured_batches = []
        backend = ModalBackend()
        inst = _FakeModalInstance()
        inst.embed_crops = _RemoteMethod(
            lambda crop_bytes: captured_batches.append(list(crop_bytes))
            or [[float(i)] * 4 for i in range(len(crop_bytes))]
        )
        backend._instance = inst

        # Build a gradient crop to verify BILINEAR matches PIL.Image.Resampling.BILINEAR exactly
        arr = np.zeros((900, 600, 3), dtype=np.uint8)
        arr[..., 0] = np.linspace(0, 255, 600, dtype=np.uint8)[None, :]
        arr[..., 1] = np.linspace(0, 255, 900, dtype=np.uint8)[:, None]
        arr[..., 2] = 128
        large_crop = Image.fromarray(arr, mode="RGB")
        small_crop = Image.new("RGB", (120, 200), color=(40, 180, 90))
        exact_crop = Image.new("RGB", (448, 448), color=(200, 50, 100))

        expected_buf = io.BytesIO()
        large_crop.resize((448, 448), Image.Resampling.BILINEAR).save(expected_buf, format="JPEG", quality=92)
        expected_bytes = expected_buf.getvalue()

        embs = backend.embed_crops([large_crop, small_crop, exact_crop])
        large_crop.close()
        small_crop.close()
        exact_crop.close()

        check("embed_crops returns float32 numpy array", embs.dtype == np.float32 and embs.shape == (3, 4))
        sent_sizes = []
        for b in captured_batches[-1]:
            with Image.open(io.BytesIO(b)) as sent:
                sent_sizes.append(sent.size)
        check(
            "every crop resized to (448, 448) before JPEG encode",
            sent_sizes == [(448, 448), (448, 448), (448, 448)],
            f"sizes={sent_sizes}",
        )
        check(
            "resized JPEG matches PIL.Image.Resampling.BILINEAR quality 92 exactly",
            captured_batches[-1][0] == expected_bytes,
            f"len_got={len(captured_batches[-1][0])} len_exp={len(expected_bytes)}",
        )
    finally:
        settings.cv_clf_imgsz = prev_clf_imgsz


def test_sam_refine_one_box_downscale_and_rescale() -> None:
    print("\n[4] _sam_refine_one_box downscaling and full-res coordinate rescaling")
    from tomcat.config import settings
    from tomcat.vision import vision as V
    from tomcat.vision.backend import LocalBackend, ModalBackend

    prev_sam_max_dim = settings.cv_sam_max_dim
    try:
        settings.cv_sam_max_dim = 1024

        # 1. Oversized landscape guard crop (2048x1024 inside 2400x1400 image) -> exact 2x downscale to 1024x512
        img_array = np.zeros((1400, 2400, 3), dtype=np.uint8)
        guard_box = (200.0, 100.0, 2248.0, 1124.0)  # crop_w=2048, crop_h=1024
        detector_box = (600.0, 300.0, 1400.0, 900.0)  # rel=(400, 200, 1200, 800) -> scaled=(200, 100, 600, 400)
        prompt_box = (580.0, 280.0, 1420.0, 920.0)  # rel=(380, 180, 1220, 820) -> scaled=(190, 90, 610, 410)

        captured_sam = []

        class StubModalBackend(ModalBackend):
            def sam_refine_crop(self, crop_bytes, prompt_box_arg):
                with Image.open(io.BytesIO(crop_bytes)) as sent:
                    w, h = sent.size
                captured_sam.append({"size": (w, h), "prompt": list(prompt_box_arg)})
                # Return a tight mask inside scaled detector box: x in [210, 590), y in [110, 390)
                mask = np.zeros((1, h, w), dtype=bool)
                mask[0, 110:390, 210:590] = True
                return mask

        with patch("tomcat.vision.backend.get_backend", return_value=StubModalBackend()):
            chosen_box, diag = V._sam_refine_one_box(
                img_array,
                prompt_box,
                detector_box=detector_box,
                guard_box=guard_box,
            )

            batch_boxes, _, _, _ = V._sam_refine_boxes_batch(
                img_array, [list(prompt_box)], detector_boxes=[list(detector_box)],
                guard_boxes=[list(guard_box)],
            )
            check("batch path preserves oversized crop scaling",
                  len(captured_sam) == 2 and batch_boxes[0] == chosen_box,
                  f"calls={len(captured_sam)} boxes={batch_boxes}")

        check(
            "landscape guard crop 2048x1024 downscaled to 1024x512 on ModalBackend",
            captured_sam[-1]["size"] == (1024, 512),
            f"got={captured_sam[-1]['size']}",
        )
        check(
            "prompt_box scaled into downscaled crop space",
            captured_sam[-1]["prompt"] == [190.0, 90.0, 610.0, 410.0],
            f"got={captured_sam[-1]['prompt']}",
        )
        # Expected abs_box: gx1 + [210, 590]*2 = [620, 1380], gy1 + [110, 390]*2 = [320, 880]
        check(
            "refined box mapped back to exact original coordinates",
            chosen_box == (620.0, 320.0, 1380.0, 880.0),
            f"got={chosen_box}",
        )
        poly = diag.get("polygon") or []
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        check(
            "polygon points mapped back to full-res coordinates",
            len(poly) >= 3
            and abs(min(xs) - 620.0) <= 2.0
            and abs(max(xs) - 1380.0) <= 2.0
            and abs(min(ys) - 320.0) <= 2.0
            and abs(max(ys) - 880.0) <= 2.0,
            f"poly_x=({min(xs) if xs else None}, {max(xs) if xs else None}) poly_y=({min(ys) if ys else None}, {max(ys) if ys else None})",
        )
        tile = diag.get("mask_tile") or {}
        check(
            "mask_tile bounds mapped back to full-res coordinates",
            (tile.get("x1"), tile.get("y1"), tile.get("x2"), tile.get("y2")) == (620.0, 320.0, 1380.0, 880.0),
            f"tile_bounds={(tile.get('x1'), tile.get('y1'), tile.get('x2'), tile.get('y2'))}",
        )
        tile_png = base64.b64decode(tile.get("png_b64") or "")
        with Image.open(io.BytesIO(tile_png)) as tile_img:
            tile_px = tile_img.size
        check(
            "mask_tile PNG stays compact at scaled mask resolution (380x280)",
            tile_px == (380, 280),
            f"tile_px={tile_px}",
        )
        check(
            "guard-rail metrics preserved after downscaling",
            diag.get("selected_source") in {"tight", "iou"}
            and diag.get("detector_mask_ratio", 0.0) == 1.0
            and 0.8 < diag.get("detector_coverage", 0.0) < 1.0
            and 0.8 < diag.get("area_ratio", 0.0) < 1.0,
            f"diag_metrics={{src:{diag.get('selected_source')}, dmr:{diag.get('detector_mask_ratio')}, cov:{diag.get('detector_coverage')}, ar:{diag.get('area_ratio')}}}",
        )

        # 2. Oversized portrait guard crop (1024x2048 -> 512x1024)
        img_portrait = np.zeros((2200, 1200, 3), dtype=np.uint8)
        p_guard = (50.0, 60.0, 1074.0, 2108.0)  # 1024x2048
        p_det = (250.0, 460.0, 850.0, 1660.0)  # rel=(200, 400, 800, 1600) -> scaled=(100, 200, 400, 800)
        captured_sam.clear()

        class StubPortraitModal(ModalBackend):
            def sam_refine_crop(self, crop_bytes, prompt_box_arg):
                with Image.open(io.BytesIO(crop_bytes)) as sent:
                    w, h = sent.size
                captured_sam.append({"size": (w, h), "prompt": list(prompt_box_arg)})
                mask = np.zeros((1, h, w), dtype=bool)
                mask[0, 210:790, 110:390] = True
                return mask

        with patch("tomcat.vision.backend.get_backend", return_value=StubPortraitModal()):
            p_box, p_diag = V._sam_refine_one_box(
                img_portrait,
                p_det,
                detector_box=p_det,
                guard_box=p_guard,
            )
        check(
            "portrait guard crop 1024x2048 downscaled to 512x1024",
            captured_sam[-1]["size"] == (512, 1024),
            f"got={captured_sam[-1]['size']}",
        )
        check(
            "portrait refined box mapped back to full-res coordinates",
            p_box == (270.0, 480.0, 830.0, 1640.0),
            f"got={p_box}",
        )

        # 3. Small guard crop (400x300 <= 1024) stays unscaled on ModalBackend
        small_img = np.zeros((500, 600, 3), dtype=np.uint8)
        s_guard = (50.0, 50.0, 450.0, 350.0)  # 400x300
        s_det = (100.0, 100.0, 300.0, 250.0)  # rel=(50, 50, 250, 200)
        captured_sam.clear()

        class StubSmallModal(ModalBackend):
            def sam_refine_crop(self, crop_bytes, prompt_box_arg):
                with Image.open(io.BytesIO(crop_bytes)) as sent:
                    w, h = sent.size
                captured_sam.append({"size": (w, h), "prompt": list(prompt_box_arg)})
                mask = np.zeros((1, h, w), dtype=bool)
                mask[0, 55:195, 55:245] = True
                return mask

        with patch("tomcat.vision.backend.get_backend", return_value=StubSmallModal()):
            s_box, _ = V._sam_refine_one_box(
                small_img,
                s_det,
                detector_box=s_det,
                guard_box=s_guard,
            )
        check(
            "small guard crop 400x300 stays unscaled on ModalBackend",
            captured_sam[-1]["size"] == (400, 300) and captured_sam[-1]["prompt"] == [50.0, 50.0, 250.0, 200.0],
            f"got={captured_sam[-1]}",
        )
        check("small guard crop box stays exact 1:1", s_box == (105.0, 105.0, 295.0, 245.0), f"got={s_box}")

        # 4. LocalBackend behavior remains unchanged even when guard crop > cv_sam_max_dim
        captured_local = []

        class StubLocalBackend(LocalBackend):
            def sam_refine_crop(self, crop_bytes, prompt_box_arg):
                with Image.open(io.BytesIO(crop_bytes)) as sent:
                    w, h = sent.size
                captured_local.append({"size": (w, h), "prompt": list(prompt_box_arg)})
                return np.zeros((0, 0, 0), dtype=bool)

        with patch("tomcat.vision.backend.get_backend", return_value=StubLocalBackend()):
            V._sam_refine_one_box(
                img_array,
                prompt_box,
                detector_box=detector_box,
                guard_box=guard_box,
            )
        check(
            "LocalBackend receives unscaled 2048x1024 guard crop",
            captured_local[-1]["size"] == (2048, 1024)
            and captured_local[-1]["prompt"] == [380.0, 180.0, 1220.0, 820.0],
            f"got={captured_local[-1]}",
        )
    finally:
        settings.cv_sam_max_dim = prev_sam_max_dim


def main() -> int:
    print("=" * 70)
    print("Modal RPC downscale and coordinate rescaling tests")
    print("=" * 70)
    test_config_sam_max_dim_default()
    test_modal_detect_downscale_and_rescale()
    test_modal_embed_crops_resize()
    test_sam_refine_one_box_downscale_and_rescale()
    print("\n" + "=" * 70)
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
