"""Regression test for the decoded-image memory ceiling.

The budget used to take a flat 45% of MemTotal. On the 4GB production box that
allowed ~1.7GB of decoded images on top of the ~1.4GB the process already needs
for torch, the gallery and the labeler caches, so it climbed to ~3.4GB and the
kernel OOM-killed it -- repeatedly, taking sshd and the tunnel with it.

Three things have to hold now:
  * the ceiling follows the cgroup limit, because /proc/meminfo reports host RAM
    even when systemd caps the unit with MemoryMax;
  * the budget leaves the process's own baseline out of its share;
  * resident memory is recorded next to what was reserved. The kills continued
    after the ceiling shipped, so something holds memory that never calls
    reserve(); the gap between the two is what identifies it, and it has to
    reach the log before the kernel kills the process.

Run:  python scripts/test_image_budget.py
"""
from __future__ import annotations

import io
import os
import sys
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

#Sends this process's machine log to a scratch directory, so the tests do
#not write records into the corpus the real logs are analysed from.
import _test_support  # noqa: F401

from tomcat.services import image_budget as IB  # noqa: E402

MB = 1024 * 1024
GB = 1024 ** 3
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print("  %-4s %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "  -> " + detail))
    if not ok:
        FAILURES.append(name)


def budget_with(*, ceiling: int, env: dict | None = None) -> int:
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith("LABELER_IMAGE_BUDGET")}
    clean.update(env or {})
    with mock.patch.dict(os.environ, clean, clear=True), \
            mock.patch.object(IB, "_memory_ceiling_bytes", lambda: ceiling):
        return IB._default_budget_bytes()


def test_cgroup_limit_parsing():
    print("\n[1] cgroup limit parsing")

    def reader(content: str):
        def _open(path, *a, **kw):
            if path == "/sys/fs/cgroup/memory.max":
                return io.StringIO(content)
            raise FileNotFoundError(path)
        return _open

    with mock.patch("builtins.open", reader("2936012800")):
        check("v2 numeric limit is used", IB._cgroup_limit_bytes() == 2936012800,
              str(IB._cgroup_limit_bytes()))
    with mock.patch("builtins.open", reader("max")):
        check("'max' means unlimited", IB._cgroup_limit_bytes() is None,
              str(IB._cgroup_limit_bytes()))
    with mock.patch("builtins.open", reader(str(1 << 63))):
        check("v1 unlimited sentinel ignored", IB._cgroup_limit_bytes() is None,
              str(IB._cgroup_limit_bytes()))
    with mock.patch("builtins.open", reader("not-a-number")):
        check("garbage ignored", IB._cgroup_limit_bytes() is None,
              str(IB._cgroup_limit_bytes()))


def test_ceiling_prefers_cgroup():
    print("\n[2] ceiling follows the cgroup, not the host")
    with mock.patch.object(IB, "_total_ram_bytes", lambda: 4 * GB), \
            mock.patch.object(IB, "_cgroup_limit_bytes", lambda: 2800 * MB):
        check("capped unit uses its cgroup limit",
              IB._memory_ceiling_bytes() == 2800 * MB, str(IB._memory_ceiling_bytes()))
    with mock.patch.object(IB, "_total_ram_bytes", lambda: 4 * GB), \
            mock.patch.object(IB, "_cgroup_limit_bytes", lambda: None):
        check("uncapped unit uses host RAM",
              IB._memory_ceiling_bytes() == 4 * GB, str(IB._memory_ceiling_bytes()))


def test_budget_leaves_baseline_room():
    print("\n[3] budget leaves room for the process baseline")
    capped = budget_with(ceiling=2800 * MB)
    check("under MemoryMax=2.8G the budget is headroom-bound",
          capped == 2800 * MB - 1600 * MB, "%dMB" % (capped / MB))
    check("and peak stays under the cap",
          capped + 1600 * MB <= 2800 * MB, "%dMB" % (capped / MB))

    roomy = budget_with(ceiling=16 * GB)
    check("on a large box the fraction still binds",
          roomy == int(16 * GB * 0.45), "%dMB" % (roomy / MB))

    tiny = budget_with(ceiling=1 * GB)
    check("a ceiling below the reserve falls back to the floor",
          tiny == IB._MIN_BUDGET_BYTES, "%dMB" % (tiny / MB))


def test_env_overrides():
    print("\n[4] explicit overrides still win")
    check("LABELER_IMAGE_BUDGET_MB is absolute",
          budget_with(ceiling=2800 * MB, env={"LABELER_IMAGE_BUDGET_MB": "700"}) == 700 * MB)
    #A bigger reserve has to bind before the fraction does, or it proves nothing:
    #at 800MB the 45% share is the smaller of the two and wins on its own.
    check("a larger reserve shrinks the budget",
          budget_with(ceiling=2800 * MB, env={"LABELER_IMAGE_BUDGET_RESERVE_MB": "2400"})
          == 400 * MB,
          "%dMB" % (budget_with(ceiling=2800 * MB,
                                env={"LABELER_IMAGE_BUDGET_RESERVE_MB": "2400"}) / MB))
    check("fraction is still honoured",
          budget_with(ceiling=2800 * MB, env={"LABELER_IMAGE_BUDGET_FRACTION": "0.10"})
          == int(2800 * MB * 0.10))


def test_rss_tracking():
    """Resident memory is recorded against what was reserved.

    The ceiling bounds what the decode paths ask for, and the box still gets
    OOM-killed -- so something holds memory that never calls reserve(). These
    numbers are the evidence: a large unaccounted figure says the consumer is
    outside this budget and no ceiling here would have stopped it.
    """
    print("\n[5] resident memory tracking")

    budget = IB.ImageMemoryBudget(budget_bytes=512 * MB)
    fake_rss = {"value": 300 * MB}

    with mock.patch.object(IB, "process_rss_bytes", lambda: fake_rss["value"]):
        with budget.reserve(64 * MB):
            pass
        stats = budget.stats()
    check("resident memory is reported", stats["rss_mb"] == 300,
          "rss_mb=%r" % stats["rss_mb"])
    check("and its high-water mark", stats["rss_peak_mb"] == 300,
          "rss_peak_mb=%r" % stats["rss_peak_mb"])
    #300MB resident, 64MB of it reserved: the rest is the interesting part.
    check("memory the budget cannot account for",
          stats["unaccounted_peak_mb"] == 300 - 64,
          "unaccounted=%r" % stats["unaccounted_peak_mb"])

    print("\n[6] the high-water mark only moves up, and is throttled")
    budget = IB.ImageMemoryBudget(budget_bytes=512 * MB)
    fake_rss = {"value": 1000 * MB}
    with mock.patch.object(IB, "process_rss_bytes", lambda: fake_rss["value"]):
        with budget.reserve(MB):
            pass
        peak_high = budget.stats()["rss_peak_mb"]
        #A later, smaller sample must not lower the peak: the peak is what the
        #OOM killer reacted to.
        fake_rss["value"] = 100 * MB
        budget._rss_sampled_mono = 0.0
        with budget.reserve(MB):
            pass
        after = budget.stats()
    check("the peak holds", peak_high == 1000 and after["rss_peak_mb"] == 1000,
          "peak=%r then %r" % (peak_high, after["rss_peak_mb"]))
    check("the current reading follows the process down",
          after["rss_mb"] == 100, "rss_mb=%r" % after["rss_mb"])

    #Sampling is throttled, or a busy session would read /proc per decode.
    budget = IB.ImageMemoryBudget(budget_bytes=512 * MB)
    reads = {"n": 0}

    def counting_rss():
        reads["n"] += 1
        return 200 * MB

    with mock.patch.object(IB, "process_rss_bytes", counting_rss):
        for _ in range(50):
            with budget.reserve(MB):
                pass
    check("50 reservations do not mean 100 /proc reads", reads["n"] <= 2,
          "reads=%d" % reads["n"])

    print("\n[7] an unreadable /proc is not fatal")
    budget = IB.ImageMemoryBudget(budget_bytes=512 * MB)
    with mock.patch.object(IB, "process_rss_bytes", lambda: 0):
        with budget.reserve(MB):
            pass
        stats = budget.stats()
    check("the budget still works", stats["rss_mb"] == 0 and stats["budget_mb"] == 512,
          "stats=%r" % stats)


def test_rss_reader():
    print("\n[8] the reader itself")
    value = IB.process_rss_bytes()
    #0 on a platform without /proc and without psutil; a real size otherwise.
    check("returns a plausible value", value == 0 or value > 1024 * 1024,
          "value=%r" % value)

    #The production host is Linux, so /proc/self/statm is the path that
    #actually runs -- development is usually somewhere that falls through to
    #psutil, which would leave the real parse untested.
    #Fields: size resident shared text lib data dt, in pages.
    real_open = open

    def statm_open(path, *a, **kw):
        if path == "/proc/self/statm":
            return io.StringIO("132000 45678 3210 12 0 90000 0\n")
        return real_open(path, *a, **kw)

    with mock.patch("builtins.open", statm_open):
        parsed = IB.process_rss_bytes()
    check("the second field is resident pages",
          parsed == 45678 * IB._PAGE_SIZE,
          "parsed=%r expected=%r" % (parsed, 45678 * IB._PAGE_SIZE))

    def broken_open(path, *a, **kw):
        if path == "/proc/self/statm":
            return io.StringIO("garbage\n")
        return real_open(path, *a, **kw)

    with mock.patch("builtins.open", broken_open):
        with mock.patch.dict(sys.modules, {"psutil": None}):
            check("garbage reads as unknown, not a crash",
                  IB.process_rss_bytes() == 0)


def _is_pil_closed(img) -> bool:
    im = getattr(img, "_im", None)
    if im is None:
        return True
    return isinstance(getattr(im, "ex", None), Exception)


def _make_test_image(w: int = 320, h: int = 240, *, fmt: str = "JPEG", exif=None) -> bytes:
    from PIL import Image

    img = Image.new("RGB", (w, h), color=(90, 140, 200))
    buf = io.BytesIO()
    save_kw = {"format": fmt}
    if fmt == "JPEG":
        save_kw["quality"] = 90
    if exif is not None:
        save_kw["exif"] = exif
    img.save(buf, **save_kw)
    img.close()
    return buf.getvalue()


def test_vision_reservation_lifecycle():
    print("\n[9] vision entrypoints reserve from image_budget.BUDGET and release before return")
    import numpy as np
    from PIL import Image
    from tomcat.config import settings
    from tomcat.vision import backend as B
    from tomcat.vision import vision as V

    jpeg_bytes = _make_test_image(400, 300)
    expected_single = IB.estimate_decode_bytes(
        400, 300, max_edge=int(getattr(settings, "cv_max_image_dim", 0) or 0)
    )

    class StubBackend:
        supports_local_tensor_embed = False

        def detect(self, img):
            return [V.Det((40.0, 30.0, 200.0, 180.0), 0.91)]

        def embed_crops(self, crops):
            return np.ones((len(crops), 4), dtype=np.float32)

        def sam_refine_crop(self, crop_bytes, prompt_box):
            with Image.open(io.BytesIO(crop_bytes)) as crop:
                cw, ch = crop.size
            mask = np.zeros((1, ch, cw), dtype=bool)
            x1 = max(0, int(prompt_box[0]))
            y1 = max(0, int(prompt_box[1]))
            x2 = min(cw, max(x1 + 2, int(prompt_box[2])))
            y2 = min(ch, max(y1 + 2, int(prompt_box[3])))
            mask[0, y1:y2, x1:x2] = True
            return mask

    stub = StubBackend()
    real_gallery = (V._gallery_emb, V._gallery_names, V._gallery_cat_indices)
    try:
        V._gallery_emb = V._l2_normalize(np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32))
        V._gallery_names = ["Miso", "Twix"]
        V._rebuild_gallery_cat_indices()

        with mock.patch.object(B, "get_backend", lambda: stub), \
                mock.patch.object(V, "_ensure_gallery", lambda: None):
            #detect()
            budget = IB.ImageMemoryBudget(budget_bytes=64 * MB)
            with mock.patch.object(IB, "BUDGET", budget):
                res = V.detect(jpeg_bytes, include_boxed_image=False)
            check("detect returns detections", len(res.results) == 1, str(res.results))
            check("detect reserves decoded frame bytes", budget._peak >= expected_single,
                  f"peak={budget._peak} expected>={expected_single}")
            check("detect releases reservation on return", budget._in_use == 0,
                  f"in_use={budget._in_use}")

            #identify_boxes()
            budget = IB.ImageMemoryBudget(budget_bytes=64 * MB)
            with mock.patch.object(IB, "BUDGET", budget):
                res = V.identify_boxes(
                    jpeg_bytes,
                    [(0.5, 0.5, 0.2, 0.2)],
                    rerank=False,
                    include_ref_thumbs=False,
                    refs_per=0,
                )
            check("identify_boxes returns candidates", len(res.results) == 1, str(len(res.results)))
            check("identify_boxes reserves decoded frame bytes", budget._peak >= expected_single,
                  f"peak={budget._peak} expected>={expected_single}")
            check("identify_boxes releases reservation on return", budget._in_use == 0,
                  f"in_use={budget._in_use}")

            #manual_review_candidates() -> _embed_query_from_box()
            budget = IB.ImageMemoryBudget(budget_bytes=64 * MB)
            with mock.patch.object(IB, "BUDGET", budget):
                rows = V.manual_review_candidates(
                    jpeg_bytes,
                    (0.5, 0.5, 0.2, 0.2),
                    refs_per=0,
                    rerank=False,
                )
            check("manual_review_candidates returns rows", len(rows) == 2, str(len(rows)))
            check("manual_review_candidates reserves decoded frame bytes", budget._peak >= expected_single,
                  f"peak={budget._peak} expected>={expected_single}")
            check("manual_review_candidates releases reservation on return", budget._in_use == 0,
                  f"in_use={budget._in_use}")

            #refine_boxes_with_diagnostics()
            budget = IB.ImageMemoryBudget(budget_bytes=64 * MB)
            opened_imgs = []
            real_open = V._open_rgb_image

            def tracking_open(src):
                im = real_open(src)
                opened_imgs.append(im)
                return im

            with mock.patch.object(IB, "BUDGET", budget), \
                    mock.patch.object(V, "_open_rgb_image", tracking_open):
                ref = V.refine_boxes_with_diagnostics(
                    jpeg_bytes,
                    [(0.5, 0.5, 0.4, 0.4)],
                    passes=1,
                )
            check("refine_boxes_with_diagnostics returns refined box", len(ref.boxes) == 1, str(ref.boxes))
            check("refine_boxes_with_diagnostics accounts for PIL + numpy copy",
                  budget._peak >= expected_single * 2,
                  f"peak={budget._peak} expected>={expected_single * 2}")
            check("refine_boxes_with_diagnostics closes PIL image",
                  len(opened_imgs) == 1 and _is_pil_closed(opened_imgs[0]),
                  f"opened={len(opened_imgs)} closed={_is_pil_closed(opened_imgs[0]) if opened_imgs else None}")
            check("refine_boxes_with_diagnostics releases reservation on return",
                  budget._in_use == 0, f"in_use={budget._in_use}")
    finally:
        V._gallery_emb, V._gallery_names, V._gallery_cat_indices = real_gallery


def test_full_frame_released_before_embed_crops():
    print("\n[10] identify_boxes and _embed_query_from_box release full frame before embed_crops")
    import numpy as np
    from tomcat.config import settings
    from tomcat.vision import backend as B
    from tomcat.vision import vision as V

    jpeg_bytes = _make_test_image(600, 400)
    full_frame_cost = IB.estimate_decode_bytes(
        600, 400, max_edge=int(getattr(settings, "cv_max_image_dim", 0) or 0)
    )
    real_open = V._open_rgb_image
    real_gallery = (V._gallery_emb, V._gallery_names, V._gallery_cat_indices)
    try:
        V._gallery_emb = V._l2_normalize(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
        V._gallery_names = ["Miso"]
        V._rebuild_gallery_cat_indices()

        for label, runner in (
            ("identify_boxes", lambda: V.identify_boxes(
                jpeg_bytes, [(0.5, 0.5, 0.1, 0.1)],
                rerank=False, include_ref_thumbs=False, refs_per=0,
            )),
            ("multi_crop", lambda: V.identify_boxes(
                jpeg_bytes, [(0.4, 0.4, 0.1, 0.1), (0.6, 0.6, 0.1, 0.1)],
                rerank=False, include_ref_thumbs=False, refs_per=0,
            )),
            ("_embed_query_from_box", lambda: V._embed_query_from_box(
                jpeg_bytes, (0.5, 0.5, 0.1, 0.1),
            )),
        ):
            budget = IB.ImageMemoryBudget(budget_bytes=64 * MB)
            if label == "multi_crop":
                # A batch larger than the budget must be admitted as one unit.
                budget._budget = 1
            opened = []
            observed = {}

            def tracking_open(src):
                im = real_open(src)
                opened.append(im)
                return im

            class ObservingBackend:
                supports_local_tensor_embed = False

                def embed_crops(self, crops):
                    observed["frame_closed"] = bool(opened and _is_pil_closed(opened[-1]))
                    observed["in_use_during_embed"] = int(budget._in_use)
                    observed["crop_count"] = len(crops)
                    observed["crop_cost"] = sum(IB.estimate_decode_bytes(*c.size) for c in crops)
                    return np.ones((len(crops), 4), dtype=np.float32)

            with mock.patch.object(IB, "BUDGET", budget), \
                    mock.patch.object(V, "_open_rgb_image", tracking_open), \
                    mock.patch.object(B, "get_backend", lambda: ObservingBackend()), \
                    mock.patch.object(V, "_ensure_gallery", lambda: None):
                runner()

            if label == "multi_crop":
                check("batch has two crops without nested waits",
                      observed["crop_count"] == 2 and budget._waits == 0, str(observed))
            check(f"{label}: full-frame PIL image closed before embed_crops",
                  observed.get("frame_closed") is True, str(observed))
            check(f"{label}: full-frame reservation released and crop budget held during embed_crops",
                  0 < observed.get("in_use_during_embed", 0) < full_frame_cost
                  and observed.get("in_use_during_embed") == observed.get("crop_cost"),
                  f"in_use={observed.get('in_use_during_embed')} crop={observed.get('crop_cost')} full={full_frame_cost}")
            check(f"{label}: crop budget released after return",
                  budget._in_use == 0, f"in_use={budget._in_use}")
    finally:
        V._gallery_emb, V._gallery_names, V._gallery_cat_indices = real_gallery


def test_single_pass_detect_refine_and_post_detect():
    print("\n[11] single-pass detect-and-refine decodes once with output and error parity")
    import asyncio
    import json
    import numpy as np
    from PIL import Image
    from tomcat.handlers import labeler
    from tomcat.vision import backend as B
    from tomcat.vision import vision as V

    jpeg_bytes = _make_test_image(320, 240)
    raw_det = V.Det((40.0, 30.0, 200.0, 180.0), 0.92)

    class DeterministicBackend:
        supports_local_tensor_embed = False

        def detect(self, img):
            return [raw_det]

        def sam_refine_crop(self, crop_bytes, prompt_box):
            with Image.open(io.BytesIO(crop_bytes)) as crop:
                cw, ch = crop.size
            mask = np.zeros((1, ch, cw), dtype=bool)
            x1 = max(0, int(round(prompt_box[0])) + 2)
            y1 = max(0, int(round(prompt_box[1])) + 2)
            x2 = min(cw, max(x1 + 10, int(round(prompt_box[2])) - 2))
            y2 = min(ch, max(y1 + 10, int(round(prompt_box[3])) - 2))
            mask[0, y1:y2, x1:x2] = True
            return mask

    stub = DeterministicBackend()
    with mock.patch.object(B, "get_backend", lambda: stub), \
            mock.patch.object(V, "_ensure_sam", lambda: None), \
            mock.patch.object(V, "_sam", object()):
        ref_detect = V.detect(jpeg_bytes, include_boxed_image=False)
        iw, ih = ref_detect.image_size
        x1, y1, x2, y2 = ref_detect.results[0]["box"]
        yolo_box = ((x1 + x2) / 2 / iw, (y1 + y2) / 2 / ih, (x2 - x1) / iw, (y2 - y1) / ih)
        ref_refine = V.refine_boxes_with_diagnostics(jpeg_bytes, [yolo_box], passes=1)

    expected_raw = [f"{yolo_box[0]:.6f} {yolo_box[1]:.6f} {yolo_box[2]:.6f} {yolo_box[3]:.6f}"]
    rx1, ry1, rx2, ry2 = ref_refine.boxes[0]
    expected_refined = [
        f"{(rx1 + rx2) / 2 / iw:.6f} {(ry1 + ry2) / 2 / ih:.6f} {(rx2 - rx1) / iw:.6f} {(ry2 - ry1) / ih:.6f}"
    ]
    expected_polygons = labeler._normalize_abs_polygons(list(ref_refine.polygons or []), iw, ih)
    expected_tiles = labeler._normalize_abs_mask_tiles(list(ref_refine.mask_tiles or []), iw, ih)

    class FakeRequest:
        def __init__(self, body):
            self._body = body
            self.headers = {}

        async def json(self):
            return dict(self._body)

    async def fake_fetch(*_a, **_kw):
        return jpeg_bytes

    open_calls = {"n": 0}
    real_open = V._open_rgb_image

    def counting_open(src):
        open_calls["n"] += 1
        return real_open(src)

    budget = IB.ImageMemoryBudget(budget_bytes=64 * MB)
    labeler._detect_result_cache.clear()
    with mock.patch.object(IB, "BUDGET", budget), \
            mock.patch.object(B, "get_backend", lambda: stub), \
            mock.patch.object(V, "_ensure_sam", lambda: None), \
            mock.patch.object(V, "_sam", object()), \
            mock.patch.object(V, "_open_rgb_image", counting_open), \
            mock.patch.object(labeler, "_fetch_image_bytes_for_labeler", fake_fetch):
        resp = asyncio.run(labeler.post_detect(FakeRequest({"url": "https://example.invalid/cat.jpg", "fast": False})))

    payload = json.loads(resp.text)
    check("post_detect fast=False returns 200", resp.status == 200, f"status={resp.status}")
    check("post_detect fast=False invokes _open_rgb_image once", open_calls["n"] == 1,
          f"open_calls={open_calls['n']}")
    check("post_detect releases budget after return", budget._in_use == 0, f"in_use={budget._in_use}")
    check("raw boxes match two-call path", payload.get("raw_boxes") == expected_raw,
          f"{payload.get('raw_boxes')} != {expected_raw}")
    check("refined boxes match two-call path", payload.get("boxes") == expected_refined,
          f"{payload.get('boxes')} != {expected_refined}")
    check("polygons match two-call path", payload.get("sam_polygons") == expected_polygons,
          f"got={payload.get('sam_polygons')} expected={expected_polygons}")
    check("mask tiles match two-call path", payload.get("sam_mask_tiles") == expected_tiles,
          f"got={payload.get('sam_mask_tiles')} expected={expected_tiles}")

    #Preserve SAM error status codes: TimeoutError -> 504, other error -> 503.
    def raising_timeout(*_a, **_kw):
        raise TimeoutError("sam timed out")

    def raising_runtime(*_a, **_kw):
        raise RuntimeError("sam exploded")

    labeler._detect_result_cache.clear()
    with mock.patch.object(B, "get_backend", lambda: stub), \
            mock.patch.object(V, "_refine_absolute_boxes_with_diagnostics", raising_timeout), \
            mock.patch.object(labeler, "_fetch_image_bytes_for_labeler", fake_fetch):
        resp_timeout = asyncio.run(labeler.post_detect(FakeRequest({"url": "https://example.invalid/t.jpg", "fast": False})))
    check("inline SAM timeout returns HTTP 504", resp_timeout.status == 504, f"status={resp_timeout.status}")

    labeler._detect_result_cache.clear()
    with mock.patch.object(B, "get_backend", lambda: stub), \
            mock.patch.object(V, "_refine_absolute_boxes_with_diagnostics", raising_runtime), \
            mock.patch.object(labeler, "_fetch_image_bytes_for_labeler", fake_fetch):
        resp_fail = asyncio.run(labeler.post_detect(FakeRequest({"url": "https://example.invalid/f.jpg", "fast": False})))
    check("inline SAM failure returns HTTP 503", resp_fail.status == 503, f"status={resp_fail.status}")


def test_modal_detect_raw_bytes_passthrough():
    print("\n[12] ModalBackend.detect raw-bytes pass-through parity")
    from PIL import Image
    from tomcat.config import settings
    from tomcat.vision import vision as V
    from tomcat.vision.backend import ModalBackend

    class RemoteMethod:
        def __init__(self, fn):
            self.remote = fn

    class Instance:
        pass

    captured = []
    backend = ModalBackend()
    backend._instance = Instance()
    backend._instance.detect_only = RemoteMethod(
        lambda image_bytes, **kwargs: captured.append(image_bytes) or {
            "detections": [{"box": (1.0, 2.0, 30.0, 40.0), "conf": 0.9}]
        }
    )

    prev_max_dim = settings.cv_max_image_dim
    try:
        settings.cv_max_image_dim = 160

        #1. Plain upright JPEG within cv_max_image_dim -> exact pass-through.
        plain_jpeg = _make_test_image(120, 80, fmt="JPEG")
        plain_img = V._enforce_max_dim(V._open_rgb_image(io.BytesIO(plain_jpeg)))
        captured.clear()
        dets = backend.detect(plain_img, raw_bytes=plain_jpeg)
        plain_img.close()
        check("plain upright JPEG passes original bytes without re-encoding",
              len(captured) == 1 and captured[0] == plain_jpeg and len(dets) == 1,
              f"same={captured[0] == plain_jpeg if captured else None}")

        metadata = Image.Exif()
        metadata[315] = "private author"
        tagged = _make_test_image(120, 80, exif=metadata)
        with V._open_rgb_image(io.BytesIO(tagged)) as upright:
            backend.detect(upright, raw_bytes=tagged)
        with Image.open(io.BytesIO(captured[-1])) as sent:
            check("upright JPEG metadata is stripped", 315 not in sent.getexif(), str(sent.getexif()))

        #2. EXIF-rotated JPEG -> re-encodes normalized pixels.
        exif = Image.Exif()
        exif[V._EXIF_ORIENTATION_TAG] = 6
        rotated_jpeg = _make_test_image(120, 80, fmt="JPEG", exif=exif)
        rotated_img = V._enforce_max_dim(V._open_rgb_image(io.BytesIO(rotated_jpeg)))
        captured.clear()
        backend.detect(rotated_img, raw_bytes=rotated_jpeg)
        rotated_img.close()
        with Image.open(io.BytesIO(captured[0])) as sent:
            sent_size = sent.size
            sent_rotated = V._has_exif_orientation(sent)
        check("EXIF-rotated JPEG is re-encoded upright",
              captured[0] != rotated_jpeg and sent_size == (80, 120) and not sent_rotated,
              f"size={sent_size} rotated={sent_rotated}")

        #3. PNG input -> re-encodes to JPEG.
        png_bytes = _make_test_image(120, 80, fmt="PNG")
        png_img = V._enforce_max_dim(V._open_rgb_image(io.BytesIO(png_bytes)))
        captured.clear()
        backend.detect(png_img, raw_bytes=png_bytes)
        png_img.close()
        with Image.open(io.BytesIO(captured[0])) as sent:
            sent_fmt = sent.format
            sent_size = sent.size
        check("PNG input falls back to normalized JPEG encode",
              captured[0] != png_bytes and sent_fmt == "JPEG" and sent_size == (120, 80),
              f"fmt={sent_fmt} size={sent_size}")

        #4. Oversized JPEG (> cv_max_image_dim) -> re-encodes clamped dimensions.
        big_jpeg = _make_test_image(300, 200, fmt="JPEG")
        big_img = V._enforce_max_dim(V._open_rgb_image(io.BytesIO(big_jpeg)))
        captured.clear()
        backend.detect(big_img, raw_bytes=big_jpeg)
        big_img.close()
        with Image.open(io.BytesIO(captured[0])) as sent:
            sent_size = sent.size
        check("oversized JPEG falls back to clamped JPEG encode",
              captured[0] != big_jpeg and max(sent_size) <= 160,
              f"size={sent_size}")

        #5. Legacy call without raw_bytes still works.
        captured.clear()
        legacy_img = Image.new("RGB", (64, 48))
        backend.detect(legacy_img)
        legacy_img.close()
        check("legacy detect(img) without raw_bytes still encodes JPEG",
              len(captured) == 1 and len(captured[0]) > 0)
    finally:
        settings.cv_max_image_dim = prev_max_dim


def main():
    print("=" * 70)
    print("image budget regression tests")
    print("=" * 70)
    test_cgroup_limit_parsing()
    test_ceiling_prefers_cgroup()
    test_budget_leaves_baseline_room()
    test_env_overrides()
    test_rss_tracking()
    test_rss_reader()
    test_vision_reservation_lifecycle()
    test_full_frame_released_before_embed_crops()
    test_single_pass_detect_refine_and_post_detect()
    test_modal_detect_raw_bytes_passthrough()
    print("\n" + "=" * 70)
    if FAILURES:
        print("FAILED (%d): %s" % (len(FAILURES), ", ".join(FAILURES)))
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
