"""Regression tests for labeler media HTTP caching headers.

Verifies that:
- /api/labeler/cached_image/{sn} emits ``Cache-Control: private, max-age=86400``
  and a deterministic ETag on 200 responses, returns 304 Not Modified on
  matching If-None-Match, never emits ``public``, and keeps ``no-store`` on
  error responses.
- /api/labeler/ref_crop/{sn}/{crop} emits ``Cache-Control: private, max-age=3600``
  and a content-based ETag on 200 responses (both fresh and server-cached),
  returns 304 Not Modified on matching If-None-Match, never emits ``public``,
  and emits ``Cache-Control: no-store`` on 400, 404, 410, 422, 500, and 502
  error responses.

Run: python scripts/test_labeler_media_caching.py
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path
from typing import List
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Stubs whatever of the CV and Google stacks is not installed, and isolates logs.
import _test_support  # noqa: F401

from aiohttp.test_utils import make_mocked_request

from tomcat.handlers import labeler

FAILURES: List[str] = []


def check(label: str, expected, actual) -> None:
    if expected == actual:
        print(f"  PASS {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}\n       expected {expected!r}\n       got      {actual!r}")


def make_req(path: str, match_info: dict | None = None, **headers):
    return make_mocked_request("GET", path, headers=headers, match_info=match_info or {})


async def _run_tests() -> None:
    print("=" * 70)
    print("labeler media caching regression tests")
    print("=" * 70)

    # ------------------------------------------------------------------
    # [1] get_cached_image: local storage path
    # ------------------------------------------------------------------
    print("\n[1] get_cached_image local photo returns private max-age=86400 + ETag + 304")
    with tempfile.TemporaryDirectory(prefix="tomcat-labeler-media-") as tmpdir:
        photo_path = Path(tmpdir) / "sn4201.jpg"
        photo_bytes = b"\xff\xd8\xff\xe0LOCAL_PHOTO_BYTES_4201\xff\xd9"
        photo_path.write_bytes(photo_bytes)

        with patch.object(labeler.local_photos, "get_local_photo_path", return_value=photo_path), \
             patch.object(labeler, "_log_local_mode_once", new=AsyncMock()):
            r200 = await labeler.get_cached_image(make_req("/api/labeler/cached_image/4201", {"sn": "4201"}))
            check("local 200 status", 200, r200.status)
            check("local 200 body", photo_bytes, r200.body)
            check("local 200 Cache-Control", "private, max-age=86400", r200.headers.get("Cache-Control"))
            check("local 200 never public", False, "public" in (r200.headers.get("Cache-Control") or ""))
            check("local 200 has ETag", True, (r200.headers.get("ETag") or "").startswith('"'))
            check("local 200 X-Labeler-Cache", "local", r200.headers.get("X-Labeler-Cache"))
            etag = r200.headers["ETag"]

            r200_again = await labeler.get_cached_image(make_req("/api/labeler/cached_image/4201", {"sn": "4201"}))
            check("local ETag deterministic", etag, r200_again.headers.get("ETag"))

            r304 = await labeler.get_cached_image(
                make_req("/api/labeler/cached_image/4201", {"sn": "4201"}, **{"If-None-Match": etag})
            )
            check("local 304 status", 304, r304.status)
            check("local 304 empty body", b"", r304.body or b"")
            check("local 304 ETag", etag, r304.headers.get("ETag"))
            check("local 304 Cache-Control", "private, max-age=86400", r304.headers.get("Cache-Control"))

            r304_weak = await labeler.get_cached_image(
                make_req("/api/labeler/cached_image/4201", {"sn": "4201"}, **{"If-None-Match": f"W/{etag}"})
            )
            check("local weak If-None-Match returns 304", 304, r304_weak.status)

            r200_stale = await labeler.get_cached_image(
                make_req("/api/labeler/cached_image/4201", {"sn": "4201"}, **{"If-None-Match": '"stale"'})
            )
            check("local stale If-None-Match returns 200", 200, r200_stale.status)

    # ------------------------------------------------------------------
    # [2] get_cached_image: cache-backed path
    # ------------------------------------------------------------------
    print("\n[2] get_cached_image cache-backed photo returns private max-age=86400 + ETag + 304")
    cached_bytes = b"\xff\xd8\xff\xe0CACHED_PHOTO_BYTES_4202\xff\xd9"
    with patch.object(labeler.local_photos, "get_local_photo_path", return_value=None), \
         patch.object(labeler.labeler_cache, "get_cached_image_async", new=AsyncMock(return_value=cached_bytes)), \
         patch.object(labeler, "_log_local_mode_once", new=AsyncMock()):
        r200 = await labeler.get_cached_image(make_req("/api/labeler/cached_image/4202", {"sn": "4202"}))
        check("cache 200 status", 200, r200.status)
        check("cache 200 body", cached_bytes, r200.body)
        check("cache 200 Cache-Control", "private, max-age=86400", r200.headers.get("Cache-Control"))
        check("cache 200 never public", False, "public" in (r200.headers.get("Cache-Control") or ""))
        check("cache 200 X-Labeler-Cache", "cache", r200.headers.get("X-Labeler-Cache"))
        cache_etag = r200.headers["ETag"]
        check("cache 200 has ETag", True, cache_etag.startswith('"'))

        r304 = await labeler.get_cached_image(
            make_req("/api/labeler/cached_image/4202", {"sn": "4202"}, **{"If-None-Match": f'"other", {cache_etag}'})
        )
        check("cache 304 status", 304, r304.status)
        check("cache 304 empty body", b"", r304.body or b"")
        check("cache 304 Cache-Control", "private, max-age=86400", r304.headers.get("Cache-Control"))

    # ------------------------------------------------------------------
    # [3] get_cached_image: error responses keep Cache-Control: no-store
    # ------------------------------------------------------------------
    print("\n[3] get_cached_image errors emit Cache-Control: no-store")
    with patch.object(labeler, "_log_local_mode_once", new=AsyncMock()):
        r400 = await labeler.get_cached_image(make_req("/api/labeler/cached_image/not-a-num", {"sn": "not-a-num"}))
        check("cached_image 400 status", 400, r400.status)
        check("cached_image 400 no-store", "no-store", r400.headers.get("Cache-Control"))

    with patch.object(labeler.local_photos, "get_local_photo_path", return_value=None), \
         patch.object(labeler.labeler_cache, "get_cached_image_async", new=AsyncMock(return_value=None)), \
         patch.object(labeler, "_log_local_mode_once", new=AsyncMock()):
        r404 = await labeler.get_cached_image(make_req("/api/labeler/cached_image/4203", {"sn": "4203"}))
        check("cached_image 404 status", 404, r404.status)
        check("cached_image 404 no-store", "no-store", r404.headers.get("Cache-Control"))

    with patch.object(labeler.local_photos, "get_local_photo_path", side_effect=RuntimeError("boom")), \
         patch.object(labeler, "_log_local_mode_once", new=AsyncMock()):
        r500 = await labeler.get_cached_image(make_req("/api/labeler/cached_image/4204", {"sn": "4204"}))
        check("cached_image 500 status", 500, r500.status)
        check("cached_image 500 no-store", "no-store", r500.headers.get("Cache-Control"))

    # ------------------------------------------------------------------
    # [4] get_ref_crop: fresh render + server-cached render + 304
    # ------------------------------------------------------------------
    print("\n[4] get_ref_crop returns private max-age=3600 + content ETag + 304")
    labeler._ref_crop_result_cache.clear()
    labeler._ref_crop_negative_cache.clear()
    crop_jpeg_v1 = b"\xff\xd8\xff\xe0REF_CROP_V1\xff\xd9"
    crop_jpeg_v2 = b"\xff\xd8\xff\xe0REF_CROP_V2\xff\xd9"

    with patch.object(labeler, "_is_flagged_ref_serial", return_value=False), \
         patch.object(labeler, "_ensure_photo_crop_index_cache", new=AsyncMock()), \
         patch.dict(labeler._photo_crop_index_cache, {(5001, 1): {"box": "0.5 0.5 0.2 0.2", "url": ""}}, clear=True), \
         patch.object(labeler.labeler_cache, "get_cached_image_async", new=AsyncMock(return_value=b"src-img")), \
         patch.object(labeler, "_render_ref_crop_jpeg", return_value=(crop_jpeg_v1, None, None)):
        r200_fresh = await labeler.get_ref_crop(
            make_req("/api/labeler/ref_crop/5001/1", {"sn": "5001", "crop": "1"})
        )
        check("ref_crop fresh 200 status", 200, r200_fresh.status)
        check("ref_crop fresh 200 content-type", "image/jpeg", r200_fresh.content_type)
        check("ref_crop fresh 200 body", crop_jpeg_v1, r200_fresh.body)
        check("ref_crop fresh 200 Cache-Control", "private, max-age=3600", r200_fresh.headers.get("Cache-Control"))
        check("ref_crop fresh 200 never public", False, "public" in (r200_fresh.headers.get("Cache-Control") or ""))
        crop_etag = r200_fresh.headers.get("ETag") or ""
        check("ref_crop fresh 200 has ETag", True, crop_etag.startswith('"'))

        # Second request hits _ref_crop_result_cache directly.
        r200_cached = await labeler.get_ref_crop(
            make_req("/api/labeler/ref_crop/5001/1", {"sn": "5001", "crop": "1"})
        )
        check("ref_crop cached 200 status", 200, r200_cached.status)
        check("ref_crop cached 200 Cache-Control", "private, max-age=3600", r200_cached.headers.get("Cache-Control"))
        check("ref_crop cached 200 same ETag", crop_etag, r200_cached.headers.get("ETag"))

        r304_cached = await labeler.get_ref_crop(
            make_req("/api/labeler/ref_crop/5001/1", {"sn": "5001", "crop": "1"}, **{"If-None-Match": crop_etag})
        )
        check("ref_crop cached 304 status", 304, r304_cached.status)
        check("ref_crop cached 304 empty body", b"", r304_cached.body or b"")
        check("ref_crop cached 304 ETag", crop_etag, r304_cached.headers.get("ETag"))
        check("ref_crop cached 304 Cache-Control", "private, max-age=3600", r304_cached.headers.get("Cache-Control"))

    # Content-based ETag changes when rendered crop bytes change.
    labeler._ref_crop_result_cache.clear()
    with patch.object(labeler, "_is_flagged_ref_serial", return_value=False), \
         patch.object(labeler, "_ensure_photo_crop_index_cache", new=AsyncMock()), \
         patch.dict(labeler._photo_crop_index_cache, {(5001, 1): {"box": "0.5 0.5 0.2 0.2", "url": ""}}, clear=True), \
         patch.object(labeler.labeler_cache, "get_cached_image_async", new=AsyncMock(return_value=b"src-img")), \
         patch.object(labeler, "_render_ref_crop_jpeg", return_value=(crop_jpeg_v2, None, None)):
        r200_v2 = await labeler.get_ref_crop(
            make_req("/api/labeler/ref_crop/5001/1", {"sn": "5001", "crop": "1"}, **{"If-None-Match": crop_etag})
        )
        check("ref_crop changed bytes returns 200", 200, r200_v2.status)
        check("ref_crop ETag reflects content", True, r200_v2.headers.get("ETag") != crop_etag)

    # ------------------------------------------------------------------
    # [5] get_ref_crop: error responses emit Cache-Control: no-store
    # ------------------------------------------------------------------
    print("\n[5] get_ref_crop error responses (400/404/410/422/500/502) emit Cache-Control: no-store")
    labeler._ref_crop_result_cache.clear()
    labeler._ref_crop_negative_cache.clear()

    r400_sn = await labeler.get_ref_crop(make_req("/api/labeler/ref_crop/bad/1", {"sn": "bad", "crop": "1"}))
    check("ref_crop 400 invalid serial status", 400, r400_sn.status)
    check("ref_crop 400 invalid serial no-store", "no-store", r400_sn.headers.get("Cache-Control"))

    r400_crop = await labeler.get_ref_crop(make_req("/api/labeler/ref_crop/5002/0", {"sn": "5002", "crop": "0"}))
    check("ref_crop 400 invalid crop status", 400, r400_crop.status)
    check("ref_crop 400 invalid crop no-store", "no-store", r400_crop.headers.get("Cache-Control"))

    with patch.object(labeler, "_is_flagged_ref_serial", return_value=True):
        r410 = await labeler.get_ref_crop(make_req("/api/labeler/ref_crop/5002/1", {"sn": "5002", "crop": "1"}))
        check("ref_crop 410 status", 410, r410.status)
        check("ref_crop 410 no-store", "no-store", r410.headers.get("Cache-Control"))

    with patch.object(labeler, "_is_flagged_ref_serial", return_value=False), \
         patch.object(labeler, "_ensure_photo_crop_index_cache", new=AsyncMock()), \
         patch.object(labeler, "_refresh_photo_crop_index_after_miss", new=AsyncMock()), \
         patch.dict(labeler._photo_crop_index_cache, {}, clear=True):
        r404 = await labeler.get_ref_crop(make_req("/api/labeler/ref_crop/5003/1", {"sn": "5003", "crop": "1"}))
        check("ref_crop 404 missing entry status", 404, r404.status)
        check("ref_crop 404 missing entry no-store", "no-store", r404.headers.get("Cache-Control"))

        # Immediate repeat hits _ref_crop_recently_failed -> also 404 with no-store.
        r404_recent = await labeler.get_ref_crop(make_req("/api/labeler/ref_crop/5003/1", {"sn": "5003", "crop": "1"}))
        check("ref_crop 404 recently failed status", 404, r404_recent.status)
        check("ref_crop 404 recently failed no-store", "no-store", r404_recent.headers.get("Cache-Control"))

    labeler._ref_crop_negative_cache.clear()
    with patch.object(labeler, "_is_flagged_ref_serial", return_value=False), \
         patch.object(labeler, "_ensure_photo_crop_index_cache", new=AsyncMock()), \
         patch.dict(labeler._photo_crop_index_cache, {(5004, 1): {"box": "0.5 0.5 0.2 0.2", "url": ""}}, clear=True), \
         patch.object(labeler.labeler_cache, "get_cached_image_async", new=AsyncMock(return_value=None)), \
         patch.object(labeler, "_fetch_image_bytes_for_labeler", new=AsyncMock(return_value=None)):
        r502 = await labeler.get_ref_crop(make_req("/api/labeler/ref_crop/5004/1", {"sn": "5004", "crop": "1"}))
        check("ref_crop 502 status", 502, r502.status)
        check("ref_crop 502 no-store", "no-store", r502.headers.get("Cache-Control"))

    labeler._ref_crop_negative_cache.clear()
    with patch.object(labeler, "_is_flagged_ref_serial", return_value=False), \
         patch.object(labeler, "_ensure_photo_crop_index_cache", new=AsyncMock()), \
         patch.dict(labeler._photo_crop_index_cache, {(5005, 1): {"box": "0.5 0.5 0.2 0.2", "url": ""}}, clear=True), \
         patch.object(labeler.labeler_cache, "get_cached_image_async", new=AsyncMock(return_value=b"src-img")), \
         patch.object(labeler, "_render_ref_crop_jpeg", return_value=(None, "invalid_bounds", "bad box")):
        r422 = await labeler.get_ref_crop(make_req("/api/labeler/ref_crop/5005/1", {"sn": "5005", "crop": "1"}))
        check("ref_crop 422 status", 422, r422.status)
        check("ref_crop 422 no-store", "no-store", r422.headers.get("Cache-Control"))

    labeler._ref_crop_negative_cache.clear()
    with patch.object(labeler, "_is_flagged_ref_serial", return_value=False), \
         patch.object(labeler, "_ensure_photo_crop_index_cache", new=AsyncMock()), \
         patch.dict(labeler._photo_crop_index_cache, {(5006, 1): {"box": "0.5 0.5 0.2 0.2", "url": ""}}, clear=True), \
         patch.object(labeler.labeler_cache, "get_cached_image_async", new=AsyncMock(return_value=b"src-img")), \
         patch.object(labeler, "_render_ref_crop_jpeg", return_value=(None, "decode_failed", "corrupt")):
        r500_render = await labeler.get_ref_crop(make_req("/api/labeler/ref_crop/5006/1", {"sn": "5006", "crop": "1"}))
        check("ref_crop 500 render error status", 500, r500_render.status)
        check("ref_crop 500 render error no-store", "no-store", r500_render.headers.get("Cache-Control"))

    with patch.object(labeler, "_is_flagged_ref_serial", side_effect=RuntimeError("unexpected")):
        r500_exc = await labeler.get_ref_crop(make_req("/api/labeler/ref_crop/5007/1", {"sn": "5007", "crop": "1"}))
        check("ref_crop 500 exception status", 500, r500_exc.status)
        check("ref_crop 500 exception no-store", "no-store", r500_exc.headers.get("Cache-Control"))


def main() -> int:
    asyncio.run(_run_tests())
    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} failure(s).")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
