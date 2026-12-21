"""Regression tests for the labeler request hot paths.

These cover the three amplification bugs that let one person labeling saturate
the whole web server (which surfaced as Cloudflare 524s on the login endpoint,
since a wedged event loop stalls every request, not just the labeler's):

  1. A ref-crop cache miss forced a full photo-metadata index rebuild, and
     concurrent misses each got their own rebuild instead of sharing one.
  2. Every save cleared every rendered reference crop, so the UI re-rendered
     the whole gallery from disk after each save.
  3. A local photo lookup miss forced a full recursive rescan of the photo
     library, every single time, for serials that are permanently absent.

Run:  python scripts/test_labeler_hot_paths.py
"""
from __future__ import annotations

import asyncio
import csv
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#The code under test is plain cache bookkeeping, but importing the labeler
#module drags in the CV and Google stacks. _test_support stubs whatever is not
#installed, so this runs on a bare checkout like the other scripts/test_*.py.
import _test_support  # noqa: F401

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print("  %-4s %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "  -> " + detail))
    if not ok:
        FAILURES.append(name)


def test_labeler_work_does_not_wait_for_default_executor() -> None:
    """CV RPCs and queue scans remain schedulable when the shared pool is full."""
    from tomcat.handlers import labeler

    started = threading.Event()
    release = threading.Event()

    def occupy_default_worker() -> None:
        started.set()
        release.wait(5.0)

    async def run() -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-default"))
        blocker = loop.run_in_executor(None, occupy_default_worker)
        try:
            deadline = time.monotonic() + 2.0
            while not started.is_set() and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            check("default executor blocker started", started.is_set())

            cv_result = await asyncio.wait_for(
                labeler._run_labeler_cv(lambda: "cv-ready"), timeout=1.0
            )
            queue_result = await asyncio.wait_for(
                labeler._run_labeler_queue_scan(lambda: "queue-ready"), timeout=1.0
            )
            check("CV executor runs while default pool is occupied", cv_result == "cv-ready")
            check("queue scan executor runs while default pool is occupied", queue_result == "queue-ready")
            check("default worker stayed occupied during isolated work", not blocker.done())
        finally:
            release.set()
            await asyncio.wait_for(blocker, timeout=2.0)

    asyncio.run(run())


def test_reference_cache_builds_in_bounded_batches() -> None:
    """Reference embeddings stay aligned while large crop batches are released."""
    import numpy as np
    from PIL import Image
    from tomcat.services import catsheets
    from tomcat.vision import vision as V

    original = (
        V._ensure_gallery,
        V.get_all_cats,
        V._collect_labeler_ref_entries,
        V._embed_crops,
        V._LABELER_REF_CACHE_BUILD_BATCH_SIZE,
        catsheets.get_photo_metadata_rows,
    )
    row_count = 5
    rows = [[""] * 10]
    for serial in range(1, row_count + 1):
        row = [""] * 10
        row[V.COL_SERIAL] = f"sn{serial:04d}"
        row[V.COL_BOX_COORDS] = "0.5 0.5 0.2 0.2"
        row[V.COL_BOX_CAT_IDS] = "Miso"
        rows.append(row)
    batch_sizes: list[int] = []

    def collect(entries, *, thumb_size):
        batch_sizes.append(len(entries))
        crops = [Image.new("RGB", (2, 2), color=(sn, 0, 0)) for sn, _, _ in entries]
        refs = [{"serial": sn, "crop": crop_idx} for sn, _, crop_idx in entries]
        return crops, refs

    try:
        V._ensure_gallery = lambda: None
        V.get_all_cats = lambda: ["Miso"]
        V._collect_labeler_ref_entries = collect
        V._embed_crops = lambda crops: np.asarray(
            [[float(crop.getpixel((0, 0))[0]), 1.0] for crop in crops],
            dtype=np.float32,
        )
        V._LABELER_REF_CACHE_BUILD_BATCH_SIZE = 2
        catsheets.get_photo_metadata_rows = lambda ttl_sec=None: rows
        result = asyncio.run(V._build_ref_cache(max_per_cat=250, thumb_size=32))
    finally:
        (
            V._ensure_gallery,
            V.get_all_cats,
            V._collect_labeler_ref_entries,
            V._embed_crops,
            V._LABELER_REF_CACHE_BUILD_BATCH_SIZE,
            catsheets.get_photo_metadata_rows,
        ) = original

    pack = result.get("Miso") or {}
    check("reference build respects its image batch ceiling", [2, 2, 1], batch_sizes)
    check("reference embeddings survive batched build", (row_count, 2), pack.get("emb").shape)
    check("reference metadata remains aligned", list(range(1, row_count + 1)), [r["serial"] for r in pack.get("refs", [])])


def test_crop_index_rebuild_is_shared() -> None:
    """Concurrent forced rebuilds collapse into one full metadata scan."""
    from tomcat.handlers import labeler

    builds = {"n": 0}

    def fake_build():
        builds["n"] += 1
        return {(1, 1): {"serial": 1, "crop": 1, "url": "", "box": "0.5 0.5 0.2 0.2"}}

    original_build = labeler._build_photo_crop_index_cache
    labeler._build_photo_crop_index_cache = fake_build
    labeler._photo_crop_index_cache = {}
    labeler._photo_crop_index_built_mono = 0.0
    try:
        async def run() -> None:
            #First call populates the (empty) cache.
            await labeler._ensure_photo_crop_index_cache(force=False)
            #Then twelve simultaneous misses, matching the UI's ref-image
            #concurrency, all asking for a forced rebuild at once.
            await asyncio.gather(*[
                labeler._ensure_photo_crop_index_cache(force=True) for _ in range(12)
            ])

        asyncio.run(run())
        check(
            "12 concurrent forced rebuilds cost at most 2 metadata scans",
            builds["n"] <= 2,
            "scans=%d" % builds["n"],
        )

        #A crop that is absent from the metadata misses on every request, so the
        #miss path has to stop rebuilding after the first attempt.
        builds["n"] = 0
        labeler._photo_crop_index_miss_rebuild_next_mono = 0.0

        async def run_misses() -> None:
            for _ in range(20):
                await labeler._refresh_photo_crop_index_after_miss()

        asyncio.run(run_misses())
        check(
            "20 sequential misses cause at most 1 metadata scan",
            builds["n"] <= 1,
            "scans=%d" % builds["n"],
        )
    finally:
        labeler._build_photo_crop_index_cache = original_build
        labeler._photo_crop_index_cache = {}
        labeler._photo_crop_index_built_mono = 0.0
        labeler._photo_crop_index_miss_rebuild_next_mono = 0.0


def test_save_evicts_only_touched_serials() -> None:
    """A save drops its own rendered crops and leaves everyone else's cached."""
    from tomcat.handlers import labeler

    labeler._ref_crop_result_cache.clear()
    labeler._ref_crop_cache_keys_by_serial.clear()

    keys = {}
    for serial in (11, 12, 13):
        key = labeler._ref_crop_cache_key(serial, 1, 128)
        keys[serial] = key
        labeler._cache_set_bytes(
            labeler._ref_crop_result_cache,
            key,
            b"jpeg-bytes",
            max_items=labeler._REF_CROP_RESULT_CACHE_MAX,
            ttl_sec=labeler._REF_CROP_RESULT_TTL_SEC,
        )
        labeler._remember_ref_crop_cache_key(serial, key)

    dropped = labeler._drop_ref_crop_renders_for_serials([12])
    check("saving serial 12 evicts exactly its own render", dropped == 1, "dropped=%d" % dropped)
    check("evicted serial is gone", keys[12] not in labeler._ref_crop_result_cache)
    check(
        "untouched serials stay cached",
        keys[11] in labeler._ref_crop_result_cache and keys[13] in labeler._ref_crop_result_cache,
    )

    labeler._ref_crop_result_cache.clear()
    labeler._ref_crop_cache_keys_by_serial.clear()


def test_unresolvable_author_is_not_refetched() -> None:
    """An author Discord cannot resolve goes into backoff instead of re-fetching."""
    from tomcat.handlers import labeler

    labeler._discord_context_unresolved.clear()
    key = ("author", 555, 777)
    check("unknown author starts resolvable", not labeler._context_lookup_failed(key))
    labeler._mark_context_lookup_failed(key)
    check("failed author is skipped on the next pass", labeler._context_lookup_failed(key))
    labeler._discord_context_unresolved.clear()


def test_missing_serial_does_not_rescan_every_time() -> None:
    """Repeated lookups of an absent serial trigger at most one library rescan."""
    from tomcat.services import local_photos

    root = Path(tempfile.mkdtemp(prefix="tomcat_photos_"))
    scans = {"n": 0}
    original_scan = local_photos._scan_index
    original_root = local_photos.photo_root

    def counting_scan(scan_root, exts):
        scans["n"] += 1
        return original_scan(scan_root, exts)

    try:
        (root / "sn0001.jpg").write_bytes(b"not-a-real-jpeg")
        local_photos.photo_root = lambda: root
        local_photos._scan_index = counting_scan
        local_photos._INDEX_NEXT_REFRESH_MONO = 0.0
        local_photos._INDEX_ROOT_SIG = ("", 0, 0)
        local_photos._INDEX_MISS_RESCAN_NEXT_MONO = 0.0

        found = local_photos.get_local_photo_path(1)
        check("present serial resolves", found is not None)

        scans["n"] = 0
        for _ in range(25):
            #Serial 9999 has no file and never will, which is the case that used
            #to walk the whole library on each call.
            local_photos.get_local_photo_path(9999)
        check(
            "25 lookups of an absent serial cause at most 1 rescan",
            scans["n"] <= 1,
            "scans=%d" % scans["n"],
        )
    finally:
        local_photos._scan_index = original_scan
        local_photos.photo_root = original_root
        local_photos._INDEX_NEXT_REFRESH_MONO = 0.0
        local_photos._INDEX_ROOT_SIG = ("", 0, 0)
        local_photos._INDEX_MISS_RESCAN_NEXT_MONO = 0.0
        shutil.rmtree(root, ignore_errors=True)


def test_annotation_saves_are_validated_and_reported() -> None:
    """Save validation is atomic and reports only rows that actually exist."""
    from tomcat.services import local_photos

    root = Path(tempfile.mkdtemp(prefix="tomcat_metadata_"))
    metadata_path = root / "metadata.csv"
    original_storage = local_photos.ensure_storage_ready
    try:
        with metadata_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=local_photos.CSV_HEADERS)
            writer.writeheader()
            writer.writerow({
                "Serial Number": "sn1",
                "Box Coordinates": "old-box",
                "Box Cat IDs": "old-cat",
                "Label Author": "",
            })
        local_photos.ensure_storage_ready = lambda: (root, metadata_path)

        outcome = local_photos.update_metadata_annotations([
            {"serial": 1, "box_coords": "new-box"},
            {"serial": "sn1", "box_cat_ids": "1. Twix"},
            {"serial": 999, "box_coords": "missing-box"},
        ], "tester", refresh=False)
        check("duplicate serial updates merge by field", outcome["requested"] == 2)
        check("save reports only rows written", outcome["saved_serials"] == [1])
        check("save reports missing serials", outcome["missing_serials"] == [999])

        with metadata_path.open("r", newline="", encoding="utf-8-sig") as handle:
            saved_row = next(csv.DictReader(handle))
        check(
            "merged fields are both persisted",
            saved_row["Box Coordinates"] == "new-box" and saved_row["Box Cat IDs"] == "1. Twix",
        )

        before_invalid_save = metadata_path.read_bytes()
        rejected = False
        try:
            local_photos.update_metadata_annotations([
                {"serial": 1, "box_cat_ids": "1. Twix|1. twix"},
            ], "tester", refresh=False)
        except local_photos.AnnotationUpdateError:
            rejected = True
        check("duplicate cat labels reject the batch", rejected)
        check("a rejected batch leaves metadata unchanged", metadata_path.read_bytes() == before_invalid_save)

        prefixed_duplicate_rejected = False
        try:
            local_photos.update_metadata_annotations([
                {"serial": 1, "box_cat_ids": "1. Twix|Twix"},
            ], "tester", refresh=False)
        except local_photos.AnnotationUpdateError:
            prefixed_duplicate_rejected = True
        check("numeric prefixes cannot hide duplicate cat labels", prefixed_duplicate_rejected)

        before_failed_rewrite = metadata_path.read_bytes()
        rewrite_failed = False

        def fail_rewrite(_row):
            raise RuntimeError("synthetic write failure")

        try:
            local_photos._rewrite_metadata_rows(metadata_path, fail_rewrite)
        except RuntimeError:
            rewrite_failed = True
        check("failed metadata rewrites propagate", rewrite_failed)
        check("failed metadata rewrites preserve the original", metadata_path.read_bytes() == before_failed_rewrite)
        check("failed metadata rewrites clean up temp files", not metadata_path.with_name("metadata.csv.tmp").exists())

        clear_outcome = local_photos.clear_metadata_annotations([1, 999], "reviewer")
        check("clear reports the existing serial", clear_outcome["results"][1]["ok"])
        check("clear reports a missing serial", clear_outcome["results"][999]["not_found"])
        with metadata_path.open("r", newline="", encoding="utf-8-sig") as handle:
            cleared_row = next(csv.DictReader(handle))
        check(
            "clear uses the atomic rewrite path",
            cleared_row["Box Coordinates"] == "" and cleared_row["Box Cat IDs"] == "",
        )

        local_photos.update_metadata_annotations(
            [{"serial": 1, "box_coords": "Rejected", "box_cat_ids": ""}],
            "old-migration",
            refresh=False,
        )
        restore_outcome = local_photos.restore_rejected_metadata_annotations(
            [{"serial": 1, "box_coords": "0.5 0.5 0.2 0.3", "box_cat_ids": "Melvin"}],
            "legacy-wildlife-v1",
            refresh=False,
        )
        check("legacy recovery restores blanket rejections", restore_outcome["restored_serials"] == [1])
        with metadata_path.open("r", newline="", encoding="utf-8-sig") as handle:
            restored_row = next(csv.DictReader(handle))
        check(
            "legacy recovery writes the reviewed box and label",
            restored_row["Box Coordinates"] == "0.5 0.5 0.2 0.3"
            and restored_row["Box Cat IDs"] == "Melvin",
        )
        second_restore = local_photos.restore_rejected_metadata_annotations(
            [{"serial": 1, "box_coords": "0.1 0.1 0.1 0.1", "box_cat_ids": "Stove"}],
            "legacy-wildlife-v1",
            refresh=False,
        )
        check("legacy recovery never overwrites reviewed rows", second_restore["restored"] == 0)
    finally:
        local_photos.ensure_storage_ready = original_storage
        shutil.rmtree(root, ignore_errors=True)


def test_legacy_wildlife_manifest() -> None:
    from tomcat.services.legacy_wildlife import load_legacy_wildlife_annotations

    annotations = load_legacy_wildlife_annotations()
    labels = {str(row.get("box_cat_ids") or "") for row in annotations}
    serials = [int(row.get("serial") or 0) for row in annotations]
    check("legacy wildlife manifest contains 49 reviewed crops", len(annotations) == 49)
    check("legacy wildlife manifest exposes both labels", labels == {"Melvin", "Stove"})
    check("legacy wildlife manifest serials are unique", len(serials) == len(set(serials)))


def test_gallery_rebuild_notification_transport() -> None:
    from tomcat.services import gallery_updater

    captured: dict[str, object] = {}
    original_urlopen = gallery_updater.urllib.request.urlopen
    original_token = gallery_updater.settings.discord_token
    original_channel = gallery_updater.settings.ch_logging

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["authorization"] = request.get_header("Authorization")
        captured["body"] = request.data
        captured["timeout"] = timeout
        return FakeResponse()

    try:
        gallery_updater.settings.discord_token = "test-token"
        gallery_updater.settings.ch_logging = 12345
        gallery_updater.urllib.request.urlopen = fake_urlopen
        sent = gallery_updater._send_rebuild_notification("R7 finished")
        check("gallery rebuild notifications report success", sent)
        check("gallery rebuild notifications target CH_LOGGING", str(captured.get("url", "")).endswith("/12345/messages"))
        check("gallery rebuild notifications authenticate as the bot", captured.get("authorization") == "Bot test-token")
        check("gallery rebuild notifications include the result", b"R7 finished" in bytes(captured.get("body") or b""))
    finally:
        gallery_updater.urllib.request.urlopen = original_urlopen
        gallery_updater.settings.discord_token = original_token
        gallery_updater.settings.ch_logging = original_channel


def test_failed_ref_crops_do_not_accumulate() -> None:
    """The known-bad crop record expires and stays bounded.

    Entries always carried an expiry, but nothing removed them, so the dict grew
    for the life of the process: one entry per crop that ever failed to render,
    across a photo table of ~12,000 rows.
    """
    from tomcat.handlers import labeler

    original_max = labeler._REF_CROP_NEGATIVE_CACHE_MAX
    labeler._ref_crop_negative_cache.clear()
    labeler._REF_CROP_NEGATIVE_CACHE_MAX = 100
    try:
        labeler._mark_ref_crop_failed(7, 1, 600.0)
        check("a recent failure is remembered", labeler._ref_crop_recently_failed(7, 1))
        labeler._mark_ref_crop_failed(8, 1, -1.0)
        check("an expired failure is ignored", not labeler._ref_crop_recently_failed(8, 1))
        check("an unseen crop is not known bad", not labeler._ref_crop_recently_failed(999, 9))

        labeler._ref_crop_negative_cache.clear()
        for serial in range(150):
            labeler._mark_ref_crop_failed(serial, 0, -1.0)
        check("expired entries are purged past the cap",
              len(labeler._ref_crop_negative_cache) <= 100,
              "%d entries" % len(labeler._ref_crop_negative_cache))

        labeler._ref_crop_negative_cache.clear()
        for serial in range(150):
            labeler._mark_ref_crop_failed(serial, 0, 600.0 + serial)
        check("live entries are capped too",
              len(labeler._ref_crop_negative_cache) <= 100,
              "%d entries" % len(labeler._ref_crop_negative_cache))
        check("the entries kept are the ones with longest to run",
              labeler._ref_crop_recently_failed(149, 0)
              and not labeler._ref_crop_recently_failed(0, 0))
    finally:
        labeler._REF_CROP_NEGATIVE_CACHE_MAX = original_max
        labeler._ref_crop_negative_cache.clear()


def test_rendered_crop_cache_has_a_byte_budget() -> None:
    """Rendered crops are bounded by size, not just by count.

    A count cap says nothing about memory when the payloads are JPEGs: at the
    default warm size of 480px, three thousand of them can reach a couple of
    hundred megabytes on a host with four gigabytes in total.
    """
    from tomcat.handlers import labeler

    def total(cache) -> int:
        return sum(len(value) for _ts, value in cache.values())

    cache: dict = {}
    for i in range(200):
        labeler._cache_set_bytes(cache, "k%d" % i, b"x" * 10_000,
                                 max_items=10_000, max_bytes=100_000, ttl_sec=600)
    check("the byte budget is enforced", total(cache) <= 100_000,
          "%d bytes" % total(cache))
    check("the newest entry survives eviction", "k199" in cache)
    check("the oldest entry is the one dropped", "k0" not in cache)

    cache = {}
    for i in range(50):
        labeler._cache_set_bytes(cache, "k%d" % i, b"y" * 10, max_items=10, ttl_sec=600)
    check("the count cap still works without a budget", len(cache) <= 10,
          "%d entries" % len(cache))

    cache = {}
    for i in range(50):
        labeler._cache_set_bytes(cache, "k%d" % i, b"z" * 1000,
                                 max_items=5, max_bytes=10_000_000, ttl_sec=600)
    check("the count cap still binds under a generous budget", len(cache) <= 5,
          "%d entries" % len(cache))

    #A crop larger than the whole budget must still be served, not evicted on
    #the way in and not looped over forever.
    cache = {}
    labeler._cache_set_bytes(cache, "big", b"q" * 500_000,
                             max_items=100, max_bytes=1000, ttl_sec=600)
    check("an oversized payload is still stored", "big" in cache)

    cache = {}
    labeler._cache_set_bytes(cache, "old", b"a" * 10,
                             max_items=100, max_bytes=10_000, ttl_sec=600)
    cache["old"] = (time.monotonic() - 10_000, b"a" * 10)
    labeler._cache_set_bytes(cache, "new", b"b" * 10,
                             max_items=100, max_bytes=10_000, ttl_sec=600)
    check("expired entries are still pruned", "old" not in cache and "new" in cache)


def test_labeler_cv_deadline_frees_worker() -> None:
    """_run_labeler_cv propagates remote_call_deadline and frees the worker on timeout."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from tomcat.handlers import labeler
    from tomcat.vision.backend import ModalBackend, _remote_call_state

    release = threading.Event()
    started = threading.Event()

    class ModalTimeout(Exception):
        pass

    class Call:
        object_id = "fc-labeler-timeout"

        def get(self, timeout=None):
            if not release.wait(timeout):
                raise ModalTimeout("no remote result")
            return {"detections": []}

    class Method:
        def remote(self, *args, **kwargs):
            started.set()
            release.wait()
            return {"detections": []}

        def spawn(self, *args, **kwargs):
            started.set()
            return Call()

    async def run() -> None:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-labeler-cv")
        backend = ModalBackend()
        backend._instance = SimpleNamespace(detect_and_embed=Method())
        try:
            with patch.object(labeler, "_LABELER_CV_EXECUTOR", executor), \
                    patch.dict(sys.modules, {"modal.exception": SimpleNamespace(TimeoutError=ModalTimeout)}):
                seen_deadline = await labeler._run_labeler_cv(
                    lambda: getattr(_remote_call_state, "deadline", None),
                    timeout_sec=1.5,
                )
                after_deadline = await labeler._run_labeler_cv(
                    lambda: getattr(_remote_call_state, "deadline", None),
                )
                check("worker thread receives a remote_call_deadline when timeout_sec is set",
                      isinstance(seen_deadline, float) and seen_deadline > time.monotonic())
                check("worker thread clears deadline after the call finishes",
                      after_deadline is None, f"after={after_deadline!r}")

                timed_out = False
                try:
                    await asyncio.wait_for(
                        labeler._run_labeler_cv(
                            lambda: backend.detect_and_embed(b"img", conf=0.5, detect_imgsz=640, pad_pct=0.1),
                            timeout_sec=0.1,
                        ),
                        timeout=0.5,
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    timed_out = True
                check("stalled Modal call times out within labeler budget", timed_out)
                check("stalled Modal call started via spawn", started.is_set())

                try:
                    next_result = await asyncio.wait_for(
                        labeler._run_labeler_cv(lambda: "next-labeler-call", timeout_sec=1.0),
                        timeout=1.0,
                    )
                except (asyncio.TimeoutError, TimeoutError):
                    next_result = "worker-wedged"
                check("next labeler CV call runs on the freed worker",
                      next_result == "next-labeler-call", f"got={next_result!r}")
        finally:
            release.set()
            executor.shutdown(wait=True, cancel_futures=True)

    asyncio.run(run())


def test_detector_warm_task_uses_bounded_timeout() -> None:
    """Startup detector warmup passes a bounded timeout to _run_labeler_cv."""
    from unittest.mock import patch
    from tomcat.handlers import labeler

    seen: list[object] = []

    async def fake_run_cv(fn, *args, timeout_sec=None, **kwargs):
        seen.append((fn, timeout_sec))
        raise TimeoutError("warm timed out")

    async def run() -> None:
        orig_done = labeler._detector_warm_done
        orig_task = labeler._detector_warm_task
        try:
            labeler._detector_warm_done = False
            labeler._detector_warm_task = None
            with patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv):
                labeler._kick_detector_warm_task()
                task = labeler._detector_warm_task
                check("detector warm task was scheduled", task is not None)
                if task is not None:
                    await asyncio.wait_for(task, timeout=1.0)
            check("detector warm passes a positive bounded timeout",
                  len(seen) == 1 and seen[0][1] == labeler._DETECTOR_WARM_TIMEOUT_SEC and float(seen[0][1]) > 0,
                  f"seen={seen!r}")
            check("detector warm marks done after timeout", labeler._detector_warm_done is True)
        finally:
            labeler._detector_warm_done = orig_done
            labeler._detector_warm_task = orig_task

    asyncio.run(run())


def test_labeler_cv_endpoints_return_504_and_release_semaphores() -> None:
    """All four labeler CV endpoints return HTTP 504 on TimeoutError and free semaphores."""
    import io
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    class FakeRequest:
        def __init__(self, payload: dict):
            self._payload = payload
            self.headers: dict[str, str] = {}

        async def json(self):
            return dict(self._payload)

    async def fake_cached_image(_serial: int):
        return jpeg_bytes

    async def run() -> None:
        passed_timeouts: list[tuple[str, object]] = []

        async def run_cv_timeout(fn, *args, timeout_sec=None, **kwargs):
            passed_timeouts.append((getattr(fn, "__name__", str(fn)), timeout_sec))
            raise TimeoutError("synthetic modal budget exhausted")

        async def run_cv_detect_ok_sam_timeout(fn, *args, timeout_sec=None, **kwargs):
            name = getattr(fn, "__name__", str(fn))
            passed_timeouts.append((name, timeout_sec))
            if name == "detect_and_refine_with_diagnostics":
                check("combined call has a SAM budget", kwargs["sam_timeout_sec"] > 0)
                check("combined call has a detector deadline", kwargs["detect_deadline"] > 0)
                on_detect_done = kwargs.get("on_detect_done")
                if callable(on_detect_done):
                    on_detect_done()
                raise labeler.V.InlineSamRefineError(
                    TimeoutError("synthetic sam budget exhausted"),
                    timed_out=True,
                )
            if name == "detect":
                return SimpleNamespace(
                    boxed_jpeg=b"",
                    image_size=(64, 64),
                    results=[{"box": (4.0, 4.0, 40.0, 40.0), "conf": 0.9}],
                )
            raise TimeoutError("synthetic sam budget exhausted")

        orig_streak = labeler._identify_prefetch_timeout_streak
        orig_backoff = labeler._identify_prefetch_backoff_until_mono
        labeler._detect_result_cache.clear()
        labeler._refine_result_cache.clear()
        labeler._identify_result_cache.clear()
        try:
            labeler._identify_prefetch_timeout_streak = 0
            labeler._identify_prefetch_backoff_until_mono = 0.0

            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=run_cv_timeout):
                detect_sem_before = labeler._detect_sem._value
                resp = await labeler.post_detect(FakeRequest({"serial": 1001, "fast": True}))
                check("post_detect returns 504 on detect TimeoutError", resp.status == 504, f"status={resp.status}")
                check("post_detect releases _detect_sem on TimeoutError",
                      labeler._detect_sem._value == detect_sem_before)

                refine_sem_before = labeler._refine_sem._value
                resp = await labeler.post_refine(FakeRequest({"serial": 1002, "boxes": ["0.5 0.5 0.4 0.4"]}))
                check("post_refine returns 504 on TimeoutError", resp.status == 504, f"status={resp.status}")
                check("post_refine releases _refine_sem on TimeoutError",
                      labeler._refine_sem._value == refine_sem_before)

                identify_sem_before = labeler._identify_sem._value
                resp = await labeler.post_identify(FakeRequest({
                    "serial": 1003,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                    "prefetch": True,
                }))
                check("post_identify returns 504 on TimeoutError", resp.status == 504, f"status={resp.status}")
                check("post_identify releases _identify_sem on TimeoutError",
                      labeler._identify_sem._value == identify_sem_before)
                check("post_identify prefetch timeout increments backoff streak",
                      labeler._identify_prefetch_timeout_streak == 1
                      and labeler._identify_prefetch_backoff_until_mono > time.monotonic())

                manual_sem_before = labeler._manual_sem._value
                resp = await labeler.post_manual_candidates(FakeRequest({
                    "serial": 1004,
                    "box": "0.5 0.5 0.4 0.4",
                }))
                check("post_manual_candidates returns 504 on TimeoutError", resp.status == 504, f"status={resp.status}")
                check("post_manual_candidates releases _manual_sem on TimeoutError",
                      labeler._manual_sem._value == manual_sem_before)

            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=run_cv_detect_ok_sam_timeout):
                detect_sem_before = labeler._detect_sem._value
                resp = await labeler.post_detect(FakeRequest({"serial": 1005, "fast": False}))
                check("post_detect returns 504 on inline SAM TimeoutError", resp.status == 504, f"status={resp.status}")
                check("post_detect releases _detect_sem on inline SAM TimeoutError",
                      labeler._detect_sem._value == detect_sem_before)

            check("all endpoint CV calls passed explicit timeout_sec",
                  all(t is not None and float(t) > 0 for _name, t in passed_timeouts) and len(passed_timeouts) == 5,
                  f"passed={passed_timeouts!r}")
        finally:
            labeler._identify_prefetch_timeout_streak = orig_streak
            labeler._identify_prefetch_backoff_until_mono = orig_backoff
            labeler._detect_result_cache.clear()
            labeler._refine_result_cache.clear()
            labeler._identify_result_cache.clear()

    asyncio.run(run())


def test_labeler_cv_notifies_modal_activity_safely() -> None:
    """_run_labeler_cv refreshes Modal keep-warm and swallows notify exceptions."""
    from unittest.mock import patch
    from tomcat.handlers import labeler
    from tomcat.vision import backend as B

    async def run() -> None:
        calls: list[int] = []
        logged: list[tuple] = []

        async def fake_notify() -> None:
            calls.append(1)

        with patch.object(B, "notify_modal_activity", side_effect=fake_notify):
            r1 = await labeler._run_labeler_cv(lambda: "ok-no-timeout")
            r2 = await labeler._run_labeler_cv(lambda: "ok-timeout", timeout_sec=5.0)
        check("_run_labeler_cv calls notify_modal_activity for untimed and timed calls",
              len(calls) == 2 and r1 == "ok-no-timeout" and r2 == "ok-timeout",
              f"calls={len(calls)} r1={r1!r} r2={r2!r}")

        async def failing_notify() -> None:
            raise RuntimeError("keep-warm ping exploded")

        with patch.object(B, "notify_modal_activity", side_effect=failing_notify), \
                patch.object(labeler, "log_action", side_effect=lambda *a: logged.append(a)):
            r3 = await labeler._run_labeler_cv(lambda: "still-works", timeout_sec=5.0)
        check("_run_labeler_cv succeeds when notify_modal_activity raises", r3 == "still-works", f"r3={r3!r}")
        check(
            "_run_labeler_cv logs modal_keep_warm_notify_error on notify failure",
            any(entry and entry[0] == "modal_keep_warm_notify_error" for entry in logged),
            f"logged={logged!r}",
        )

    asyncio.run(run())


def _is_pil_closed(img) -> bool:
    im = getattr(img, "_im", None)
    if im is None:
        return True
    return isinstance(getattr(im, "ex", None), Exception)


def test_labeler_open_rgb_image_skips_noop_copies_and_closes_intermediates() -> None:
    """_open_rgb_image skips no-op transpose/convert and closes superseded intermediates."""
    import io
    from unittest.mock import patch
    from PIL import Image, ImageOps
    from tomcat.handlers import labeler

    def encode_img(img: Image.Image, fmt: str = "JPEG", **kw) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format=fmt, **kw)
        img.close()
        return buf.getvalue()

    upright_bytes = encode_img(Image.new("RGB", (40, 20), color=(10, 20, 30)), "JPEG", quality=90)
    exif_1 = Image.Exif()
    exif_1[labeler._EXIF_ORIENTATION_TAG] = 1
    orient1_bytes = encode_img(Image.new("RGB", (40, 20), color=(10, 20, 30)), "JPEG", quality=90, exif=exif_1)
    exif_6 = Image.Exif()
    exif_6[labeler._EXIF_ORIENTATION_TAG] = 6
    orient6_bytes = encode_img(Image.new("RGB", (40, 20), color=(10, 20, 30)), "JPEG", quality=90, exif=exif_6)
    rgba_bytes = encode_img(Image.new("RGBA", (30, 18), color=(10, 20, 30, 255)), "PNG")

    transpose_calls = 0
    convert_calls = 0
    opened_imgs: list[Image.Image] = []
    real_open = Image.open
    real_transpose = ImageOps.exif_transpose
    real_convert = Image.Image.convert

    def spy_open(*args, **kwargs):
        im = real_open(*args, **kwargs)
        opened_imgs.append(im)
        return im

    def spy_transpose(im, *args, **kwargs):
        nonlocal transpose_calls
        transpose_calls += 1
        return real_transpose(im, *args, **kwargs)

    def spy_convert(self, *args, **kwargs):
        nonlocal convert_calls
        convert_calls += 1
        return real_convert(self, *args, **kwargs)

    with patch.object(labeler.Image, "open", side_effect=spy_open), \
            patch.object(labeler.ImageOps, "exif_transpose", side_effect=spy_transpose), \
            patch.object(Image.Image, "convert", autospec=True, side_effect=spy_convert):
        img = labeler._open_rgb_image(io.BytesIO(upright_bytes))
        try:
            check("upright RGB skips exif_transpose", transpose_calls == 0, f"calls={transpose_calls}")
            check("upright RGB skips convert('RGB')", convert_calls == 0, f"calls={convert_calls}")
            check("upright RGB loads pixels", not _is_pil_closed(img) and img.im is not None)
        finally:
            img.close()

        img = labeler._open_rgb_image(io.BytesIO(orient1_bytes))
        try:
            check("orientation=1 skips exif_transpose", transpose_calls == 0, f"calls={transpose_calls}")
            check("orientation=1 skips convert('RGB')", convert_calls == 0, f"calls={convert_calls}")
        finally:
            img.close()

        opened_imgs.clear()
        img = labeler._open_rgb_image(io.BytesIO(orient6_bytes))
        try:
            check("orientation=6 calls exif_transpose", transpose_calls == 1, f"calls={transpose_calls}")
            check("orientation=6 swaps dimensions", img.size == (20, 40), f"size={img.size}")
            check("orientation=6 closes superseded original image",
                  len(opened_imgs) == 1 and _is_pil_closed(opened_imgs[0]))
        finally:
            img.close()

        opened_imgs.clear()
        transpose_calls = 0
        convert_calls = 0
        img = labeler._open_rgb_image(io.BytesIO(rgba_bytes))
        try:
            check("RGBA skips exif_transpose", transpose_calls == 0, f"calls={transpose_calls}")
            check("RGBA calls convert('RGB')", convert_calls == 1, f"calls={convert_calls}")
            check("RGBA returns RGB image", img.mode == "RGB", f"mode={img.mode}")
            check("RGBA closes superseded intermediate image",
                  len(opened_imgs) == 1 and _is_pil_closed(opened_imgs[0]))
        finally:
            img.close()


def test_labeler_budgeted_image_cleanup() -> None:
    """PIL images in crop rendering, quality decode, and size probe close before budget exit."""
    import contextlib
    import io
    from unittest.mock import patch
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (120, 80), color=(80, 120, 160)).save(buf, format="JPEG", quality=90)
    jpeg_bytes = buf.getvalue()

    real_open = Image.open
    real_crop = Image.Image.crop
    real_reserve = labeler.image_budget.BUDGET.reserve

    def run_and_check_closed(fn):
        tracked_imgs: list[Image.Image] = []
        tracked_crops: list[Image.Image] = []
        closed_at_budget_exit: list[bool] = []

        def spy_open(*args, **kwargs):
            im = real_open(*args, **kwargs)
            tracked_imgs.append(im)
            return im

        def spy_crop(self, *args, **kwargs):
            c = real_crop(self, *args, **kwargs)
            tracked_crops.append(c)
            return c

        @contextlib.contextmanager
        def spy_reserve(cost):
            with real_reserve(cost):
                try:
                    yield
                finally:
                    # Assert inside the budget context right before it releases.
                    all_handles = list(tracked_imgs) + list(tracked_crops)
                    closed_at_budget_exit.append(bool(all_handles) and all(_is_pil_closed(h) for h in all_handles))

        with patch.object(labeler.Image, "open", side_effect=spy_open), \
                patch.object(Image.Image, "crop", autospec=True, side_effect=spy_crop), \
                patch.object(labeler.image_budget.BUDGET, "reserve", side_effect=spy_reserve):
            result = fn()
        return result, tracked_imgs, tracked_crops, closed_at_budget_exit

    # 1. _oriented_image_size closes its header-only handle.
    header_imgs: list[Image.Image] = []

    def spy_header_open(*args, **kwargs):
        im = real_open(*args, **kwargs)
        header_imgs.append(im)
        return im

    with patch.object(labeler.Image, "open", side_effect=spy_header_open):
        size = labeler._oriented_image_size(jpeg_bytes)
    check("_oriented_image_size returns dimensions", size == (120, 80), f"size={size}")
    check("_oriented_image_size closes PIL handle",
          len(header_imgs) == 1 and _is_pil_closed(header_imgs[0]))

    # 2. _render_ref_crop_jpeg normal path.
    (out_bytes, err, _detail), imgs, crops, closed_before_exit = run_and_check_closed(
        lambda: labeler._render_ref_crop_jpeg(jpeg_bytes, (0.5, 0.5, 0.5, 0.5), 64, 0.1)
    )
    check("_render_ref_crop_jpeg succeeds", out_bytes is not None and err is None)
    check("_render_ref_crop_jpeg closes img and crop before budget exits",
          len(crops) == 1 and closed_before_exit == [True],
          f"imgs={len(imgs)} crops={len(crops)} closed={closed_before_exit}")

    # 3. _render_ref_crop_jpeg invalid_bounds path.
    (out_bytes, err, _detail), imgs, crops, closed_before_exit = run_and_check_closed(
        lambda: labeler._render_ref_crop_jpeg(jpeg_bytes, (2.5, 2.5, 0.1, 0.1), 64, 0.0)
    )
    check("_render_ref_crop_jpeg returns invalid_bounds", out_bytes is None and err == "invalid_bounds")
    check("_render_ref_crop_jpeg closes img on invalid_bounds before budget exits",
          closed_before_exit == [True], f"closed={closed_before_exit}")

    # 4. _render_ref_crop_jpeg exception during save.
    save_raised = False

    def fail_save(self, *args, **kwargs):
        raise RuntimeError("synthetic jpeg save failure")

    try:
        with patch.object(Image.Image, "save", autospec=True, side_effect=fail_save):
            run_and_check_closed(
                lambda: labeler._render_ref_crop_jpeg(jpeg_bytes, (0.5, 0.5, 0.5, 0.5), 64, 0.1)
            )
    except RuntimeError:
        save_raised = True
    check("_render_ref_crop_jpeg propagates save error", save_raised)

    tracked_imgs_err: list[Image.Image] = []
    tracked_crops_err: list[Image.Image] = []
    closed_on_err: list[bool] = []

    @contextlib.contextmanager
    def spy_reserve_err(cost):
        with real_reserve(cost):
            try:
                yield
            finally:
                all_h = list(tracked_imgs_err) + list(tracked_crops_err)
                closed_on_err.append(bool(all_h) and all(_is_pil_closed(h) for h in all_h))

    try:
        with patch.object(labeler.Image, "open", side_effect=lambda *a, **kw: (tracked_imgs_err.append(im := real_open(*a, **kw)) or im)), \
                patch.object(Image.Image, "crop", autospec=True, side_effect=lambda self, *a, **kw: (tracked_crops_err.append(c := real_crop(self, *a, **kw)) or c)), \
                patch.object(Image.Image, "save", autospec=True, side_effect=fail_save), \
                patch.object(labeler.image_budget.BUDGET, "reserve", side_effect=spy_reserve_err):
            labeler._render_ref_crop_jpeg(jpeg_bytes, (0.5, 0.5, 0.5, 0.5), 64, 0.1)
    except RuntimeError:
        pass
    check("_render_ref_crop_jpeg closes img and crop on save error before budget exits",
          len(tracked_crops_err) == 1 and closed_on_err == [True],
          f"closed={closed_on_err}")

    # 5. _decode_classify_quality_metrics normal path.
    (w, h, blur), imgs, _crops, closed_before_exit = run_and_check_closed(
        lambda: labeler._decode_classify_quality_metrics(jpeg_bytes)
    )
    check("_decode_classify_quality_metrics returns dimensions and blur",
          w == 120 and h == 80 and isinstance(blur, float))
    check("_decode_classify_quality_metrics closes img before budget exits",
          closed_before_exit == [True], f"closed={closed_before_exit}")


def test_post_refine_does_not_cache_passthrough_no_image() -> None:
    """Transient missing-image fallback in post_refine is not cached, so retries succeed."""
    import io
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (100, 100), color=(90, 90, 90)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    class FakeRequest:
        def __init__(self, payload: dict):
            self._payload = payload
            self.headers: dict[str, str] = {}

        async def json(self):
            return dict(self._payload)

    async def run() -> None:
        state = {"image_bytes": None, "cv_calls": 0}

        async def fake_cached_image(_serial: int):
            return state["image_bytes"]

        async def fake_fetch_image(_serial, _url):
            return state["image_bytes"]

        async def fake_meta_rows(ttl_sec=None):
            return []

        async def fake_run_cv(fn, *args, timeout_sec=None, **kwargs):
            state["cv_calls"] += 1
            return SimpleNamespace(
                boxes=[(10.0, 10.0, 90.0, 90.0)],
                polygons=[[]],
                mask_tiles=[{}],
                summary={"accepted_boxes": 1},
            )

        labeler._refine_result_cache.clear()
        try:
            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_fetch_image_bytes_for_labeler", side_effect=fake_fetch_image), \
                    patch.object(labeler, "_get_photo_metadata_rows_async", side_effect=fake_meta_rows), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv):
                req_payload = {"serial": 2001, "boxes": ["0.5 0.5 0.4 0.4"]}

                # First attempt: image unavailable -> fail-soft passthrough, NOT cached.
                resp1 = await labeler.post_refine(FakeRequest(req_payload))
                body1 = json.loads(resp1.text)
                check("missing image returns 200 fail-soft response", resp1.status == 200)
                check("missing image sets passthrough_no_image fallback",
                      body1.get("fallback") == "passthrough_no_image")
                check("passthrough_no_image is not stored in _refine_result_cache",
                      len(labeler._refine_result_cache) == 0,
                      f"cache_len={len(labeler._refine_result_cache)}")

                # Retry after image becomes available -> runs SAM refinement and caches result.
                state["image_bytes"] = jpeg_bytes
                resp2 = await labeler.post_refine(FakeRequest(req_payload))
                body2 = json.loads(resp2.text)
                check("retry after image recovery returns 200", resp2.status == 200)
                check("retry runs SAM refinement instead of serving stale fallback",
                      state["cv_calls"] == 1 and "fallback" not in body2,
                      f"cv_calls={state['cv_calls']} fallback={body2.get('fallback')!r}")
                check("successful SAM refinement is cached", len(labeler._refine_result_cache) == 1)

                # Third call hits the cache for the successful SAM result.
                resp3 = await labeler.post_refine(FakeRequest(req_payload))
                body3 = json.loads(resp3.text)
                check("subsequent call serves cached SAM refinement",
                      resp3.status == 200
                      and state["cv_calls"] == 1
                      and bool((body3.get("refine_diag") or {}).get("cache_hit")))
        finally:
            labeler._refine_result_cache.clear()

    asyncio.run(run())


def test_post_identify_warms_manual_metadata_ref_cache_on_demand() -> None:
    """post_identify warms _manual_metadata_ref_cache on demand and fails soft on error."""
    import io
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (80, 80), color=(110, 120, 130)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    class FakeRequest:
        def __init__(self, payload: dict):
            self._payload = payload
            self.headers: dict[str, str] = {}

        async def json(self):
            return dict(self._payload)

    async def fake_cached_image(_serial: int):
        return jpeg_bytes

    async def fake_ensure_crop_index(force: bool = False):
        return None

    async def run() -> None:
        orig_manual_cache = labeler._manual_metadata_ref_cache
        orig_manual_built = labeler._manual_metadata_ref_built_mono
        orig_crop_index = labeler._photo_crop_index_cache
        orig_crop_built = labeler._photo_crop_index_built_mono

        try:
            # Case 1: Empty fallback cache + candidate with 0 gallery refs -> warms cache on demand.
            labeler._identify_result_cache.clear()
            labeler._manual_metadata_ref_cache = {}
            labeler._manual_metadata_ref_built_mono = 0.0
            labeler._photo_crop_index_cache = {
                (501, 1): {"serial": 501, "crop": 1, "url": "", "box": "0.5 0.5 0.3 0.3"},
                (502, 1): {"serial": 502, "crop": 1, "url": "", "box": "0.5 0.5 0.3 0.3"},
            }
            labeler._photo_crop_index_built_mono = time.monotonic()

            catalog_calls = 0
            warm_calls = 0

            def fake_load_catalog():
                nonlocal catalog_calls
                catalog_calls += 1
                return {"miso": {"name": "Miso"}}, ["Miso"], {}

            async def fake_ensure_manual(alias_lookup, force: bool = False):
                nonlocal warm_calls
                warm_calls += 1
                labeler._manual_metadata_ref_cache = {
                    "Miso": [
                        {"serial": 501, "crop": 1, "box": "0.5 0.5 0.3 0.3", "source": "metadata_fallback"},
                        {"serial": 502, "crop": 1, "box": "0.5 0.5 0.3 0.3", "source": "metadata_fallback"},
                    ]
                }
                labeler._manual_metadata_ref_built_mono = time.monotonic()

            async def fake_run_cv_sparse(fn, *args, timeout_sec=None, **kwargs):
                return SimpleNamespace(
                    results=[{"crop": 1, "candidates": [{"name": "Miso", "score": 0.9, "refs": []}]}]
                )

            with patch.object(labeler.settings, "labeler_ref_per_candidate", 2, create=True), \
                    patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_ensure_crop_index), \
                    patch.object(labeler, "_load_profile_catalog", side_effect=fake_load_catalog), \
                    patch.object(labeler, "_ensure_manual_metadata_ref_cache", side_effect=fake_ensure_manual), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv_sparse), \
                    patch.object(labeler, "_schedule_ref_crop_warm", lambda *a, **kw: None):
                resp = await labeler.post_identify(FakeRequest({
                    "serial": 3001,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                }))
                body = json.loads(resp.text)
                refs = body["results"][0]["candidates"][0]["refs"]
                check("post_identify warms empty fallback cache on demand",
                      resp.status == 200 and catalog_calls == 1 and warm_calls == 1,
                      f"status={resp.status} catalog={catalog_calls} warm={warm_calls}")
                check("post_identify supplements candidate refs from warmed cache",
                      len(refs) == 2 and {r["serial"] for r in refs} == {501, 502},
                      f"refs={refs!r}")

                # Case 2: Cache is now warm -> second identify with different serial skips warming.
                resp2 = await labeler.post_identify(FakeRequest({
                    "serial": 3002,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                }))
                check("post_identify skips warming when fallback cache is already warm",
                      resp2.status == 200 and catalog_calls == 1 and warm_calls == 1,
                      f"catalog={catalog_calls} warm={warm_calls}")

                # Case 3a: Cache is invalidated (built_mono == 0.0) even on a freshly booted host
                # where time.monotonic() < _MANUAL_METADATA_REF_TTL_SEC -> warms again on demand.
                labeler._manual_metadata_ref_built_mono = 0.0
                with patch.object(labeler.time, "monotonic", return_value=15.0):
                    resp3 = await labeler.post_identify(FakeRequest({
                        "serial": 3003,
                        "boxes": ["0.5 0.5 0.4 0.4"],
                    }))
                check("post_identify re-warms invalidated fallback cache under low monotonic uptime",
                      resp3.status == 200 and catalog_calls == 2 and warm_calls == 2,
                      f"catalog={catalog_calls} warm={warm_calls}")

                # Case 3b: Cache is TTL-expired with a positive built_mono -> warms again on demand.
                now_expired = float(labeler._MANUAL_METADATA_REF_TTL_SEC) + 100.0
                labeler._manual_metadata_ref_built_mono = 50.0
                with patch.object(labeler.time, "monotonic", return_value=now_expired):
                    resp3b = await labeler.post_identify(FakeRequest({
                        "serial": 3006,
                        "boxes": ["0.5 0.5 0.4 0.4"],
                    }))
                check("post_identify re-warms expired fallback cache on demand",
                      resp3b.status == 200 and catalog_calls == 3 and warm_calls == 3,
                      f"catalog={catalog_calls} warm={warm_calls}")

            # Case 4: Candidates already meet ref_target -> skips warming even when cache is empty.
            labeler._identify_result_cache.clear()
            labeler._manual_metadata_ref_cache = {}
            labeler._manual_metadata_ref_built_mono = 0.0
            catalog_calls = 0
            warm_calls = 0

            async def fake_run_cv_full(fn, *args, timeout_sec=None, **kwargs):
                return SimpleNamespace(
                    results=[{
                        "crop": 1,
                        "candidates": [{
                            "name": "Miso",
                            "score": 0.9,
                            "refs": [
                                {"serial": 501, "crop": 1, "img": ""},
                                {"serial": 502, "crop": 1, "img": ""},
                            ],
                        }],
                    }]
                )

            with patch.object(labeler.settings, "labeler_ref_per_candidate", 2, create=True), \
                    patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_ensure_crop_index), \
                    patch.object(labeler, "_load_profile_catalog", side_effect=fake_load_catalog), \
                    patch.object(labeler, "_ensure_manual_metadata_ref_cache", side_effect=fake_ensure_manual), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv_full), \
                    patch.object(labeler, "_schedule_ref_crop_warm", lambda *a, **kw: None):
                resp4 = await labeler.post_identify(FakeRequest({
                    "serial": 3004,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                }))
                check("post_identify skips warming when DINO gallery already meets ref_target",
                      resp4.status == 200 and catalog_calls == 0 and warm_calls == 0,
                      f"catalog={catalog_calls} warm={warm_calls}")

            # Case 5: Warming error fails soft and keeps existing DINO gallery refs.
            labeler._identify_result_cache.clear()
            labeler._manual_metadata_ref_cache = {}
            labeler._manual_metadata_ref_built_mono = 0.0
            logged_events: list[str] = []

            def fail_catalog():
                raise RuntimeError("synthetic sheet outage")

            async def fake_run_cv_partial(fn, *args, timeout_sec=None, **kwargs):
                return SimpleNamespace(
                    results=[{
                        "crop": 1,
                        "candidates": [{
                            "name": "Miso",
                            "score": 0.9,
                            "refs": [{"serial": 501, "crop": 1, "img": ""}],
                        }],
                    }]
                )

            with patch.object(labeler.settings, "labeler_ref_per_candidate", 2, create=True), \
                    patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_ensure_crop_index), \
                    patch.object(labeler, "_load_profile_catalog", side_effect=fail_catalog), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv_partial), \
                    patch.object(labeler, "_schedule_ref_crop_warm", lambda *a, **kw: None), \
                    patch.object(labeler, "log_action", side_effect=lambda ev, *a, **kw: logged_events.append(ev)):
                resp5 = await labeler.post_identify(FakeRequest({
                    "serial": 3005,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                }))
                body5 = json.loads(resp5.text)
                refs5 = body5["results"][0]["candidates"][0]["refs"]
                check("post_identify fails soft on fallback cache warm error",
                      resp5.status == 200 and len(refs5) == 1 and refs5[0]["serial"] == 501,
                      f"status={resp5.status} refs={refs5!r}")
                check("post_identify logs fallback cache warm error",
                      "labeler_manual_metadata_ref_cache_error" in logged_events,
                      f"logged={logged_events!r}")
        finally:
            labeler._identify_result_cache.clear()
            labeler._manual_metadata_ref_cache = orig_manual_cache
            labeler._manual_metadata_ref_built_mono = orig_manual_built
            labeler._photo_crop_index_cache = orig_crop_index
            labeler._photo_crop_index_built_mono = orig_crop_built

    asyncio.run(run())


def test_item_context_cache_signature_and_reuse() -> None:
    """Missing serials skip rebuild on unchanged CSV and resolved payload loads cache once."""
    from tomcat.handlers import labeler
    from tomcat.services import local_photos

    tmp_dir = Path(tempfile.mkdtemp(prefix="tomcat_ctx_sig_"))
    csv_path = tmp_dir / "metadata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=local_photos.CSV_HEADERS)
        writer.writeheader()
        writer.writerow({
            "Discord URL": "https://cdn.example/1.jpg",
            "Timestamp": "2026-01-01T00:00:00Z",
            "Author ID": "111",
            "Channel": "222",
            "Guild ID": "333",
            "Message ID": "444",
            "Serial Number": "sn1",
            "Box Coordinates": "",
            "Box Cat IDs": "",
            "Label Author": "",
            "Comments": "",
        })

    orig_state = (
        local_photos.metadata_csv_path,
        local_photos.photo_root,
        labeler._build_photo_item_context_cache_sync,
        labeler._photo_item_context_cache,
        labeler._photo_item_context_cache_built_mono,
        labeler._photo_item_context_cache_sig,
        labeler._photo_item_context_cache_write_gen,
        labeler._resolve_author_display_name,
        labeler._resolve_channel_name,
    )
    builds = {"n": 0}
    orig_build = labeler._build_photo_item_context_cache_sync

    def counting_build():
        builds["n"] += 1
        return orig_build()

    async def fake_author(gid, uid, allow_fetch=True):
        return "Tester"

    async def fake_channel(cid, allow_fetch=True):
        return "#cats"

    try:
        local_photos.metadata_csv_path = lambda: csv_path
        local_photos.photo_root = lambda: tmp_dir
        with local_photos._METADATA_FILE_LOCK:
            local_photos._invalidate_metadata_cache_locked()
        labeler._build_photo_item_context_cache_sync = counting_build
        labeler._photo_item_context_cache = {}
        labeler._photo_item_context_cache_built_mono = 0.0
        labeler._photo_item_context_cache_sig = None
        labeler._photo_item_context_cache_write_gen = -1
        labeler._resolve_author_display_name = fake_author
        labeler._resolve_channel_name = fake_channel

        async def run() -> None:
            # First call builds once.
            cache1 = await labeler._get_photo_item_context_cache_async(serials=[1, 9999])
            check("initial context cache build populates serial 1", 1 in cache1)
            check("initial context cache build runs once", builds["n"] == 1, f"builds={builds['n']}")

            # Repeated calls with missing serials or force=True on unchanged CSV do not rebuild.
            await labeler._get_photo_item_context_cache_async(serials=[9999, 8888])
            await labeler._get_photo_item_context_cache_async(force=True, serials=[9999])
            check("missing serials on unchanged CSV do not rebuild cache", builds["n"] == 1, f"builds={builds['n']}")

            # _get_resolved_item_context_payload calls _get_photo_item_context_cache_async once.
            cache_calls = {"n": 0}
            orig_get_cache = labeler._get_photo_item_context_cache_async

            async def counting_get_cache(*args, **kwargs):
                cache_calls["n"] += 1
                return await orig_get_cache(*args, **kwargs)

            labeler._get_photo_item_context_cache_async = counting_get_cache
            try:
                payload = await labeler._get_resolved_item_context_payload(1, force_raw=True, allow_fetch=True)
            finally:
                labeler._get_photo_item_context_cache_async = orig_get_cache
            check("resolved payload returns context for serial 1", payload.get("has_context") is True)
            check(
                "resolved payload calls context cache getter once",
                cache_calls["n"] == 1,
                f"calls={cache_calls['n']}",
            )
            check("resolved payload does not rebuild unchanged CSV", builds["n"] == 1, f"builds={builds['n']}")

            # Appending to CSV updates signature and triggers one rebuild.
            local_photos._append_metadata_row(
                csv_path,
                local_photos._build_metadata_row(
                    discord_url="https://cdn.example/2.jpg",
                    timestamp="2026-01-02T00:00:00Z",
                    author_id="111",
                    channel="222",
                    guild_id="333",
                    message_id="445",
                    serial_token="sn2",
                ),
            )
            cache2 = await labeler._get_photo_item_context_cache_async(serials=[2])
            check("appended CSV triggers rebuild", builds["n"] == 2, f"builds={builds['n']}")
            check("rebuilt context cache contains serial 2", 2 in cache2)

        asyncio.run(run())
    finally:
        (
            local_photos.metadata_csv_path,
            local_photos.photo_root,
            labeler._build_photo_item_context_cache_sync,
            labeler._photo_item_context_cache,
            labeler._photo_item_context_cache_built_mono,
            labeler._photo_item_context_cache_sig,
            labeler._photo_item_context_cache_write_gen,
            labeler._resolve_author_display_name,
            labeler._resolve_channel_name,
        ) = orig_state
        with local_photos._METADATA_FILE_LOCK:
            local_photos._invalidate_metadata_cache_locked()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_post_identify_avoids_sync_has_local_photo() -> None:
    """post_identify uses _local_serials_async snapshot instead of has_local_photo on the loop."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from tomcat.handlers import labeler
    from tomcat.services import local_photos

    class FakeRequest:
        headers: dict[str, str] = {}

        def __init__(self, payload: dict):
            self._payload = payload

        async def json(self):
            return dict(self._payload)

    orig_crop_cache = dict(labeler._photo_crop_index_cache)
    orig_manual_cache = dict(labeler._manual_metadata_ref_cache)
    labeler._identify_result_cache.clear()
    try:
        labeler._photo_crop_index_cache = {
            (10, 1): {"serial": 10, "crop": 1, "url": "", "box": "0.5 0.5 0.2 0.2"},
            (20, 1): {"serial": 20, "crop": 1, "url": "", "box": "0.5 0.5 0.2 0.2"},
        }
        labeler._manual_metadata_ref_cache = {
            "Miso": [
                {"serial": 10, "crop": 1, "url": "", "box": "0.5 0.5 0.2 0.2"},
                {"serial": 20, "crop": 1, "url": "", "box": "0.5 0.5 0.2 0.2"},
            ],
        }

        async def run() -> None:
            import json as _json

            async def fake_cached_image(_serial: int):
                return b"jpeg-bytes"

            async def fake_run_cv(fn, *args, **kwargs):
                return SimpleNamespace(
                    results=[{"crop_index": 0, "candidates": [{"name": "Miso", "conf": 0.9, "refs": []}]}],
                    diag={},
                )

            async def fake_ensure_crop_index(*, force: bool = False):
                return None

            async def fake_local_serials(*, force_refresh: bool = False):
                return {20}

            def explode_has_local_photo(*args, **kwargs):
                raise AssertionError("has_local_photo must not be called synchronously in post_identify")

            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_ensure_crop_index), \
                    patch.object(labeler, "_local_serials_async", side_effect=fake_local_serials), \
                    patch.object(labeler, "_schedule_ref_crop_warm", lambda *a, **kw: None), \
                    patch.object(local_photos, "has_local_photo", side_effect=explode_has_local_photo):
                resp = await labeler.post_identify(FakeRequest({
                    "serial": 1,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                    "refs_per": 1,
                }))
                check("post_identify succeeds without sync has_local_photo", resp.status == 200, f"status={resp.status}")
                body = _json.loads(resp.text)
                refs = body["results"][0]["candidates"][0]["refs"]
                check("fallback selection prefers cached serial from snapshot", bool(refs) and refs[0]["serial"] == 20, f"refs={refs!r}")

        asyncio.run(run())
    finally:
        labeler._photo_crop_index_cache = orig_crop_cache
        labeler._manual_metadata_ref_cache = orig_manual_cache
        labeler._identify_result_cache.clear()


def test_post_refine_and_detect_offload_and_o1_serial_lookup() -> None:
    """post_refine offloads _vision_working_image_size; refine and detect avoid rows[1:] scans."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from tomcat.handlers import labeler

    class FakeRequest:
        headers: dict[str, str] = {}

        def __init__(self, payload: dict):
            self._payload = payload

        async def json(self):
            return dict(self._payload)

    labeler._detect_result_cache.clear()
    labeler._refine_result_cache.clear()

    async def run() -> None:
        loop_thread_id = threading.get_ident()
        size_thread_ids: list[int] = []
        fetched_urls: list[str] = []

        async def fake_no_cache(_serial: int):
            return None

        async def fake_fetch_image(serial_i, url, **kwargs):
            fetched_urls.append(str(url or ""))
            return b"jpeg-bytes"

        async def fake_context_cache(*, force: bool = False, serials=None):
            return {777: {"serial": 777, "url": "https://cdn.example/sn777.jpg"}}

        async def explode_rows(*args, **kwargs):
            raise AssertionError("_get_photo_metadata_rows_async linear scan must not be called")

        def spy_working_size(_image_bytes: bytes):
            size_thread_ids.append(threading.get_ident())
            return (100, 100)

        async def fake_run_cv_refine(fn, *args, **kwargs):
            return SimpleNamespace(
                boxes=[(10.0, 10.0, 50.0, 50.0)],
                polygons=[[]],
                mask_tiles=[{}],
                summary={"passes": 1},
            )

        async def fake_run_cv_detect(fn, *args, **kwargs):
            return SimpleNamespace(
                boxes=[(10.0, 10.0, 50.0, 50.0)],
                boxed_jpeg=b"",
                image_size=(100, 100),
            )

        with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_no_cache), \
                patch.object(labeler, "_fetch_image_bytes_for_labeler", side_effect=fake_fetch_image), \
                patch.object(labeler, "_get_photo_item_context_cache_async", side_effect=fake_context_cache), \
                patch.object(labeler, "_get_photo_metadata_rows_async", side_effect=explode_rows), \
                patch.object(labeler, "_vision_working_image_size", side_effect=spy_working_size), \
                patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv_refine):
            resp_refine = await labeler.post_refine(FakeRequest({
                "serial": 777,
                "boxes": ["0.3 0.3 0.4 0.4"],
            }))
            check("post_refine succeeds with O(1) serial URL lookup", resp_refine.status == 200, f"status={resp_refine.status}")
            check("post_refine resolved URL from context cache", fetched_urls == ["https://cdn.example/sn777.jpg"], f"urls={fetched_urls!r}")
            check(
                "post_refine ran _vision_working_image_size on a worker thread",
                len(size_thread_ids) == 1 and size_thread_ids[0] != loop_thread_id,
                f"loop={loop_thread_id}, size_threads={size_thread_ids!r}",
            )

        fetched_urls.clear()
        with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_no_cache), \
                patch.object(labeler, "_fetch_image_bytes_for_labeler", side_effect=fake_fetch_image), \
                patch.object(labeler, "_get_photo_item_context_cache_async", side_effect=fake_context_cache), \
                patch.object(labeler, "_get_photo_metadata_rows_async", side_effect=explode_rows), \
                patch.object(labeler, "_vision_working_image_size", side_effect=spy_working_size), \
                patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv_detect):
            resp_detect = await labeler.post_detect(FakeRequest({
                "serial": 777,
                "fast": True,
            }))
            check("post_detect succeeds with O(1) serial URL lookup", resp_detect.status == 200, f"status={resp_detect.status}")
            check("post_detect resolved URL from context cache", fetched_urls == ["https://cdn.example/sn777.jpg"], f"urls={fetched_urls!r}")

    try:
        asyncio.run(run())
    finally:
        labeler._detect_result_cache.clear()
        labeler._refine_result_cache.clear()


def test_manual_candidates_singleflight() -> None:
    """Concurrent post_manual_candidates misses coalesce into one CV/catalog run and clean up on errors."""
    import json
    from unittest.mock import patch
    from tomcat.handlers import labeler

    class FakeRequest:
        def __init__(self, body: dict):
            self._body = body
            self.headers = {}

        async def json(self) -> dict:
            return dict(self._body)

    async def run() -> None:
        labeler._manual_result_cache.clear()
        labeler._manual_inflight.clear()

        async def fake_cached_image(_serial: int) -> bytes:
            return b"fake-jpeg-bytes"

        async def fake_warm_refs(force: bool = False) -> None:
            return None

        async def fake_ensure_meta(_alias_lookup, force: bool = False) -> None:
            return None

        async def fake_ensure_crop_idx(force: bool = False) -> None:
            return None

        try:
            # 1. Two concurrent identical cache misses execute CV and catalog build once.
            cv_started = asyncio.Event()
            cv_release = asyncio.Event()
            counts = {"cv": 0, "catalog": 0}

            async def gated_run_cv(fn, *args, **kwargs):
                counts["cv"] += 1
                cv_started.set()
                await cv_release.wait()
                return [{"name": "Miso", "score": 0.91}]

            def fake_catalog(raw, *, alias_lookup, ordered_profile, prefer_serial=None):
                counts["catalog"] += 1
                return [{"name": "Miso", "display_name": "1. Miso", "cat_id": 1, "conf": 0.91, "refs": []}]

            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler.V, "warm_labeler_manual_refs", side_effect=fake_warm_refs), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=gated_run_cv), \
                    patch.object(labeler, "_load_profile_catalog", return_value=({}, [], {})), \
                    patch.object(labeler, "_ensure_manual_metadata_ref_cache", side_effect=fake_ensure_meta), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_ensure_crop_idx), \
                    patch.object(labeler, "_build_manual_candidate_catalog", side_effect=fake_catalog), \
                    patch.object(labeler, "_schedule_ref_crop_warm"):
                req_body = {"serial": 2001, "box": "0.5 0.5 0.3 0.3"}
                t1 = asyncio.create_task(labeler.post_manual_candidates(FakeRequest(req_body)))
                await asyncio.wait_for(cv_started.wait(), timeout=2.0)
                t2 = asyncio.create_task(labeler.post_manual_candidates(FakeRequest(req_body)))
                await asyncio.sleep(0.02)
                check("singleflight tracks active manual key", len(labeler._manual_inflight) == 1,
                      f"inflight={len(labeler._manual_inflight)}")
                cv_release.set()
                r1, r2 = await asyncio.wait_for(asyncio.gather(t1, t2), timeout=2.0)
                p1 = json.loads(r1.text)
                p2 = json.loads(r2.text)
                check("both coalesced requests return 200", r1.status == 200 and r2.status == 200,
                      f"statuses={(r1.status, r2.status)}")
                check("both coalesced requests receive identical candidates",
                      p1.get("candidates") == p2.get("candidates") and len(p1.get("candidates") or []) == 1)
                check("V.manual_review_candidates runs once for concurrent misses",
                      counts["cv"] == 1, f"cv_calls={counts['cv']}")
                check("_build_manual_candidate_catalog runs once for concurrent misses",
                      counts["catalog"] == 1, f"catalog_calls={counts['catalog']}")
                check("_manual_inflight is empty after success",
                      len(labeler._manual_inflight) == 0, f"inflight={len(labeler._manual_inflight)}")

            # 2. Timeout path cleans up _manual_inflight and allows subsequent requests to succeed.
            labeler._manual_result_cache.clear()
            timeout_started = asyncio.Event()
            timeout_release = asyncio.Event()
            timeout_calls = {"n": 0}

            async def timeout_then_succeed(fn, *args, **kwargs):
                timeout_calls["n"] += 1
                if timeout_calls["n"] == 1:
                    timeout_started.set()
                    await timeout_release.wait()
                    raise asyncio.TimeoutError("simulated manual timeout")
                return [{"name": "Twix", "score": 0.85}]

            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler.V, "warm_labeler_manual_refs", side_effect=fake_warm_refs), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=timeout_then_succeed), \
                    patch.object(labeler, "_load_profile_catalog", return_value=({}, [], {})), \
                    patch.object(labeler, "_ensure_manual_metadata_ref_cache", side_effect=fake_ensure_meta), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_ensure_crop_idx), \
                    patch.object(labeler, "_build_manual_candidate_catalog", return_value=[{"name": "Twix", "refs": []}]), \
                    patch.object(labeler, "_schedule_ref_crop_warm"):
                req_body = {"serial": 2002, "box": "0.4 0.4 0.2 0.2"}
                t_owner = asyncio.create_task(labeler.post_manual_candidates(FakeRequest(req_body)))
                await asyncio.wait_for(timeout_started.wait(), timeout=2.0)
                t_waiter = asyncio.create_task(labeler.post_manual_candidates(FakeRequest(req_body)))
                await asyncio.sleep(0.02)
                timeout_release.set()
                r_owner, r_waiter = await asyncio.wait_for(asyncio.gather(t_owner, t_waiter), timeout=2.0)
                check("owner returns 504 on timeout", r_owner.status == 504, f"status={r_owner.status}")
                check("waiter recovers cleanly after owner timeout", r_waiter.status == 200, f"status={r_waiter.status}")
                check("_manual_inflight is empty after timeout", len(labeler._manual_inflight) == 0,
                      f"inflight={len(labeler._manual_inflight)}")

            # 3. Unhandled exception path cleans up _manual_inflight so next request is not stuck.
            labeler._manual_result_cache.clear()
            err_calls = {"n": 0}

            def fail_once_profile():
                err_calls["n"] += 1
                if err_calls["n"] == 1:
                    raise RuntimeError("boom")
                return ({}, [], {})

            async def quick_cv(fn, *args, **kwargs):
                return [{"name": "Mango", "score": 0.77}]

            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler.V, "warm_labeler_manual_refs", side_effect=fake_warm_refs), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=quick_cv), \
                    patch.object(labeler, "_load_profile_catalog", side_effect=fail_once_profile), \
                    patch.object(labeler, "_ensure_manual_metadata_ref_cache", side_effect=fake_ensure_meta), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_ensure_crop_idx), \
                    patch.object(labeler, "_build_manual_candidate_catalog", return_value=[{"name": "Mango", "refs": []}]), \
                    patch.object(labeler, "_schedule_ref_crop_warm"):
                req_body = {"serial": 2003, "box": "0.3 0.3 0.2 0.2"}
                r_err = await labeler.post_manual_candidates(FakeRequest(req_body))
                check("unhandled error returns 500", r_err.status == 500, f"status={r_err.status}")
                check("_manual_inflight is empty after exception", len(labeler._manual_inflight) == 0,
                      f"inflight={len(labeler._manual_inflight)}")
                r_retry = await labeler.post_manual_candidates(FakeRequest(req_body))
                check("subsequent request after error succeeds with 200", r_retry.status == 200,
                      f"status={r_retry.status}")
        finally:
            labeler._manual_result_cache.clear()
            labeler._manual_inflight.clear()

    asyncio.run(run())


def test_cv_scheduler_priority_and_parallelism() -> None:
    """Foreground CV calls run in parallel across 2 workers and preempt queued background work."""
    import io
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(100, 120, 140)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    class FakeRequest:
        def __init__(self, payload: dict):
            self._payload = payload
            self.headers: dict[str, str] = {}

        async def json(self):
            return dict(self._payload)

    async def fake_cached_image(_serial: int):
        return jpeg_bytes

    async def run() -> None:
        # 1. Two simultaneous foreground calls run in parallel across both CV workers.
        both_started = threading.Event()
        release_fg = threading.Event()
        active_lock = threading.Lock()
        active = {"cur": 0, "max": 0}

        def parallel_fg_work(tag: str) -> str:
            with active_lock:
                active["cur"] += 1
                active["max"] = max(active["max"], active["cur"])
                if active["cur"] >= 2:
                    both_started.set()
            release_fg.wait(2.0)
            with active_lock:
                active["cur"] -= 1
            return tag

        t1 = asyncio.create_task(labeler._run_labeler_cv(parallel_fg_work, "fg1", priority="foreground"))
        t2 = asyncio.create_task(labeler._run_labeler_cv(parallel_fg_work, "fg2", priority="foreground"))
        deadline = time.monotonic() + 2.0
        while not both_started.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        snap_both = labeler._labeler_runtime_snapshot()["cv_scheduler"]
        check("two foreground calls occupy both CV workers in parallel",
              both_started.is_set() and active["max"] == 2 and snap_both["active_foreground"] == 2,
              f"max={active['max']} snap={snap_both!r}")
        release_fg.set()
        r1, r2 = await asyncio.wait_for(asyncio.gather(t1, t2), timeout=2.0)
        check("parallel foreground calls both complete", (r1, r2) == ("fg1", "fg2"))

        # 2. Queued foreground waiter wakes before queued background waiter when a slot frees.
        slot1_started = threading.Event()
        slot2_started = threading.Event()
        slot1_release = threading.Event()
        slot2_release = threading.Event()
        order: list[str] = []

        def hold_slot(started_ev: threading.Event, release_ev: threading.Event, name: str) -> str:
            started_ev.set()
            release_ev.wait(2.0)
            return name

        def record_run(name: str) -> str:
            order.append(name)
            return name

        h1 = asyncio.create_task(labeler._run_labeler_cv(hold_slot, slot1_started, slot1_release, "h1", priority="foreground"))
        h2 = asyncio.create_task(labeler._run_labeler_cv(hold_slot, slot2_started, slot2_release, "h2", priority="foreground"))
        deadline = time.monotonic() + 2.0
        while (not slot1_started.is_set() or not slot2_started.is_set()) and time.monotonic() < deadline:
            await asyncio.sleep(0.01)

        # Queue background first, then foreground while both slots are full.
        bg_waiter = asyncio.create_task(
            labeler._run_labeler_cv(record_run, "bg_queued", priority="background", fast_reject=False)
        )
        await asyncio.sleep(0.02)
        fg_waiter = asyncio.create_task(
            labeler._run_labeler_cv(record_run, "fg_queued", priority="foreground")
        )
        await asyncio.sleep(0.02)
        snap_queued = labeler._labeler_runtime_snapshot()["cv_scheduler"]
        check("runtime snapshot reports queued foreground and background waiters",
              snap_queued["queued_foreground"] == 1 and snap_queued["queued_background"] == 1,
              f"snap={snap_queued!r}")

        slot1_release.set()
        await asyncio.wait_for(h1, timeout=2.0)
        await asyncio.wait_for(fg_waiter, timeout=2.0)
        check("queued foreground waiter runs ahead of earlier queued background waiter",
              order == ["fg_queued"], f"order={order!r}")

        slot2_release.set()
        await asyncio.wait_for(h2, timeout=2.0)
        await asyncio.wait_for(bg_waiter, timeout=2.0)
        check("queued background waiter runs after foreground clears",
              order == ["fg_queued", "bg_queued"], f"order={order!r}")

        # 3. Startup detector warmup uses background tier so a foreground detect runs immediately.
        warm_started = threading.Event()
        warm_release = threading.Event()
        orig_done = labeler._detector_warm_done
        orig_task = labeler._detector_warm_task
        labeler._detect_result_cache.clear()
        try:
            labeler._detector_warm_done = False
            labeler._detector_warm_task = None

            def fake_warm():
                warm_started.set()
                warm_release.wait(2.0)

            def fake_fast_detect(_img_bytes, include_boxed_image=False):
                return SimpleNamespace(
                    boxed_jpeg=b"",
                    image_size=(64, 64),
                    results=[{"box": (8.0, 8.0, 48.0, 48.0), "conf": 0.95}],
                )

            with patch.object(labeler.V, "warm_labeler_detector", side_effect=fake_warm), \
                    patch.object(labeler.V, "detect", side_effect=fake_fast_detect), \
                    patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image):
                labeler._kick_detector_warm_task()
                deadline = time.monotonic() + 2.0
                while not warm_started.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                snap_warm = labeler._labeler_runtime_snapshot()["cv_scheduler"]
                check("detector warmup occupies background tier",
                      warm_started.is_set() and snap_warm["active_background"] == 1,
                      f"snap={snap_warm!r}")

                fg_resp = await asyncio.wait_for(
                    labeler.post_detect(FakeRequest({"serial": 2101, "fast": True, "prefetch": False})),
                    timeout=1.5,
                )
                check("foreground post_detect runs immediately while warmup holds background slot",
                      fg_resp.status == 200, f"status={fg_resp.status}")

                bg_resp = await asyncio.wait_for(
                    labeler.post_detect(FakeRequest({"serial": 2102, "fast": True, "prefetch": True})),
                    timeout=1.5,
                )
                check("prefetch post_detect fast-rejects with 429 while warmup holds background slot",
                      bg_resp.status == 429, f"status={bg_resp.status}")

                warm_release.set()
                if labeler._detector_warm_task is not None:
                    await asyncio.wait_for(labeler._detector_warm_task, timeout=2.0)
        finally:
            warm_release.set()
            labeler._detector_warm_done = orig_done
            labeler._detector_warm_task = orig_task
            labeler._detect_result_cache.clear()

        snap_end = labeler._labeler_runtime_snapshot()["cv_scheduler"]
        check("CV scheduler returns to zero active and queued slots",
              snap_end["active_total"] == 0 and snap_end["queued_total"] == 0,
              f"snap={snap_end!r}")

    asyncio.run(run())


def test_cv_prefetch_cap_and_fast_reject() -> None:
    """At most one prefetch occupies CV at once; excess prefetches get 429 while foreground runs."""
    import io
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(90, 90, 90)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    class FakeRequest:
        def __init__(self, payload: dict):
            self._payload = payload
            self.headers: dict[str, str] = {}

        async def json(self):
            return dict(self._payload)

    async def fake_cached_image(_serial: int):
        return jpeg_bytes

    async def run() -> None:
        prefetch1_started = threading.Event()
        prefetch1_release = threading.Event()
        detect_calls = {"n": 0}

        def fake_detect(_img_bytes, include_boxed_image=False):
            detect_calls["n"] += 1
            if detect_calls["n"] == 1:
                prefetch1_started.set()
                prefetch1_release.wait(2.0)
            return SimpleNamespace(
                boxed_jpeg=b"",
                image_size=(64, 64),
                results=[{"box": (6.0, 6.0, 42.0, 42.0), "conf": 0.9}],
            )

        orig_streak = labeler._identify_prefetch_timeout_streak
        orig_backoff = labeler._identify_prefetch_backoff_until_mono
        labeler._detect_result_cache.clear()
        labeler._refine_result_cache.clear()
        labeler._identify_result_cache.clear()
        try:
            labeler._identify_prefetch_timeout_streak = 0
            labeler._identify_prefetch_backoff_until_mono = 0.0

            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler.V, "detect", side_effect=fake_detect):
                prefetch1_task = asyncio.create_task(
                    labeler.post_detect(FakeRequest({"serial": 2201, "fast": True, "prefetch": True}))
                )
                deadline = time.monotonic() + 2.0
                while not prefetch1_started.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                snap_busy = labeler._labeler_runtime_snapshot()["cv_scheduler"]
                check("first prefetch acquires the single background slot",
                      prefetch1_started.is_set() and snap_busy["active_background"] == 1,
                      f"snap={snap_busy!r}")

                # Simultaneous second prefetch requests across detect, refine, identify all get 429 Busy.
                prefetch2_resp = await labeler.post_detect(
                    FakeRequest({"serial": 2202, "fast": True, "prefetch": True})
                )
                refine_bg_resp = await labeler.post_refine(
                    FakeRequest({"serial": 2203, "boxes": ["0.5 0.5 0.4 0.4"], "prefetch": True})
                )
                identify_bg_resp = await labeler.post_identify(
                    FakeRequest({"serial": 2204, "boxes": ["0.5 0.5 0.4 0.4"], "prefetch": True})
                )
                check("second concurrent detect prefetch returns 429 Busy",
                      prefetch2_resp.status == 429, f"status={prefetch2_resp.status}")
                check("concurrent refine prefetch returns 429 Busy",
                      refine_bg_resp.status == 429, f"status={refine_bg_resp.status}")
                check("concurrent identify prefetch returns 429 Busy",
                      identify_bg_resp.status == 429, f"status={identify_bg_resp.status}")
                check("fast-rejected identify prefetch does not bump timeout streak",
                      labeler._identify_prefetch_timeout_streak == 0)

                # Meanwhile a foreground detect runs immediately on the second CV worker.
                fg_resp = await asyncio.wait_for(
                    labeler.post_detect(FakeRequest({"serial": 2205, "fast": True, "prefetch": False})),
                    timeout=1.5,
                )
                check("foreground detect completes while background prefetch holds slot 1",
                      fg_resp.status == 200 and detect_calls["n"] == 2,
                      f"status={fg_resp.status} calls={detect_calls['n']}")

                prefetch1_release.set()
                prefetch1_resp = await asyncio.wait_for(prefetch1_task, timeout=2.0)
                check("first prefetch completes cleanly", prefetch1_resp.status == 200)

            snap_after = labeler._labeler_runtime_snapshot()["cv_scheduler"]
            check("no scheduler slots or detect_inflight entries leaked after prefetch cap test",
                  snap_after["active_total"] == 0 and len(labeler._detect_inflight) == 0,
                  f"snap={snap_after!r} inflight={len(labeler._detect_inflight)}")
        finally:
            prefetch1_release.set()
            labeler._identify_prefetch_timeout_streak = orig_streak
            labeler._identify_prefetch_backoff_until_mono = orig_backoff
            labeler._detect_result_cache.clear()
            labeler._refine_result_cache.clear()
            labeler._identify_result_cache.clear()

    asyncio.run(run())


def test_detect_singleflight_join_and_timeout() -> None:
    """Foreground post_detect joins an in-flight prefetch for the same key and handles timeout cleanly."""
    import io
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(70, 80, 90)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    class FakeRequest:
        def __init__(self, payload: dict):
            self._payload = payload
            self.headers: dict[str, str] = {}

        async def json(self):
            return dict(self._payload)

    async def fake_cached_image(_serial: int):
        return jpeg_bytes

    async def run() -> None:
        # 1. Foreground joins in-flight prefetch and triggers only one YOLO+SAM invocation.
        started = threading.Event()
        release = threading.Event()
        calls = {"n": 0}

        def fake_detect_and_refine(_img_bytes, **kwargs):
            calls["n"] += 1
            on_detect_done = kwargs.get("on_detect_done")
            started.set()
            release.wait(2.0)
            if callable(on_detect_done):
                on_detect_done()
            return SimpleNamespace(
                boxed_jpeg=b"",
                image_size=(64, 64),
                results=[{"box": (8.0, 8.0, 40.0, 40.0), "conf": 0.92}],
                refine=SimpleNamespace(
                    boxes=[(10.0, 10.0, 38.0, 38.0)],
                    polygons=[[]],
                    mask_tiles=[{}],
                    summary={"passes": 1, "boxes": 1, "accepted_boxes": 1},
                ),
                detect_ms=12.0,
                sam_ms=8.0,
            )

        labeler._detect_result_cache.clear()
        try:
            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler.V, "detect_and_refine_with_diagnostics", side_effect=fake_detect_and_refine):
                prefetch_task = asyncio.create_task(
                    labeler.post_detect(FakeRequest({"serial": 3001, "fast": False, "prefetch": True}))
                )
                deadline = time.monotonic() + 2.0
                while not started.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                snap_mid = labeler._labeler_runtime_snapshot()
                check("runtime snapshot reports active detect_singleflight entry",
                      snap_mid["inflight"]["detect_singleflight"] == 1,
                      f"inflight={snap_mid['inflight']!r}")

                fg_task = asyncio.create_task(
                    labeler.post_detect(FakeRequest({"serial": 3001, "fast": False, "prefetch": False}))
                )
                await asyncio.sleep(0.03)
                release.set()
                prefetch_resp, fg_resp = await asyncio.wait_for(
                    asyncio.gather(prefetch_task, fg_task),
                    timeout=2.0,
                )
                prefetch_body = json.loads(prefetch_resp.text)
                fg_body = json.loads(fg_resp.text)
                check("both prefetch and joined foreground detect return 200",
                      prefetch_resp.status == 200 and fg_resp.status == 200,
                      f"statuses={(prefetch_resp.status, fg_resp.status)}")
                check("singleflight triggers only one Modal detect+SAM invocation",
                      calls["n"] == 1, f"calls={calls['n']}")
                check("joined foreground response shares boxes and marks singleflight_join",
                      fg_body.get("boxes_yolo") == prefetch_body.get("boxes_yolo")
                      and bool((fg_body.get("detect_diag") or {}).get("singleflight_join")),
                      f"fg_diag={fg_body.get('detect_diag')!r}")
                check("detect_singleflight map clears after completion",
                      len(labeler._detect_inflight) == 0)

            # 2. Joiner timeout returns 504 safely without leaking _detect_inflight or scheduler slots.
            started2 = threading.Event()
            release2 = threading.Event()

            def slow_fast_detect(_img_bytes, include_boxed_image=False):
                started2.set()
                release2.wait(2.0)
                return SimpleNamespace(
                    boxed_jpeg=b"",
                    image_size=(64, 64),
                    results=[{"box": (8.0, 8.0, 40.0, 40.0), "conf": 0.9}],
                )

            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler.V, "detect", side_effect=slow_fast_detect), \
                    patch.object(labeler, "_DETECT_TIMEOUT_SEC", 0.08), \
                    patch.object(labeler, "_DETECT_PREFETCH_TIMEOUT_SEC", 0.4):
                owner_task = asyncio.create_task(
                    labeler.post_detect(FakeRequest({"serial": 3002, "fast": True, "prefetch": True}))
                )
                deadline = time.monotonic() + 2.0
                while not started2.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)

                # Patch prefetch timeout low just for the joiner wait_timeout calculation.
                with patch.object(labeler, "_DETECT_PREFETCH_TIMEOUT_SEC", 0.08):
                    joiner_resp = await asyncio.wait_for(
                        labeler.post_detect(FakeRequest({"serial": 3002, "fast": True, "prefetch": False})),
                        timeout=1.0,
                    )
                check("foreground singleflight joiner returns 504 on timeout",
                      joiner_resp.status == 504, f"status={joiner_resp.status}")

                release2.set()
                owner_resp = await asyncio.wait_for(owner_task, timeout=2.0)
                check("owner finishes cleanly after joiner timeout", owner_resp.status == 200)
                check("detect_inflight and scheduler slots are clean after joiner timeout",
                      len(labeler._detect_inflight) == 0
                      and labeler._labeler_runtime_snapshot()["cv_scheduler"]["active_total"] == 0)
        finally:
            release.set()
            release2.set()
            labeler._detect_result_cache.clear()

    asyncio.run(run())


def test_detect_releases_slots_and_singleflight_on_failure_and_cancel() -> None:
    """Timeout, inline SAM failure, and cancellation in post_detect leak zero slots or inflight entries."""
    import io
    from unittest.mock import patch
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(110, 110, 110)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    class FakeRequest:
        def __init__(self, payload: dict):
            self._payload = payload
            self.headers: dict[str, str] = {}

        async def json(self):
            return dict(self._payload)

    async def fake_cached_image(_serial: int):
        return jpeg_bytes

    async def run() -> None:
        labeler._detect_result_cache.clear()
        release_timeout = threading.Event()
        cancel_started = threading.Event()
        release_cancel = threading.Event()
        try:
            # 1. Detect timeout in non-fast path with real _run_labeler_cv / scheduler.
            def hanging_detect(_img_bytes, **kwargs):
                cancel_ev = kwargs.get("cancel_event")
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if release_timeout.is_set() or (cancel_ev is not None and cancel_ev.is_set()):
                        break
                    time.sleep(0.01)
                raise TimeoutError("synthetic detect timeout")

            sem_before = labeler._detect_sem._value
            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler.V, "detect_and_refine_with_diagnostics", side_effect=hanging_detect), \
                    patch.object(labeler, "_DETECT_TIMEOUT_SEC", 0.08):
                resp = await labeler.post_detect(FakeRequest({"serial": 4001, "fast": False}))
            check("running worker retains its slot", labeler._labeler_runtime_snapshot()["cv_scheduler"]["active_total"] == 1)
            release_timeout.set()
            for _ in range(100):
                if not labeler._labeler_runtime_snapshot()["cv_scheduler"]["active_total"]:
                    break
                await asyncio.sleep(0.01)
            snap1 = labeler._labeler_runtime_snapshot()["cv_scheduler"]
            check("post_detect timeout clears inflight, semaphore, and scheduler slot",
                  resp.status == 504
                  and labeler._detect_sem._value == sem_before
                  and len(labeler._detect_inflight) == 0
                  and snap1["active_total"] == 0,
                  f"status={resp.status} sem={labeler._detect_sem._value}/{sem_before} "
                  f"inflight={len(labeler._detect_inflight)} snap={snap1!r}")

            # 2. Inline SAM failure in non-fast path with real _run_labeler_cv / scheduler.
            def sam_error_detect(_img_bytes, **kwargs):
                raise labeler.V.InlineSamRefineError(RuntimeError("sam failed"), timed_out=False)

            sem_before = labeler._detect_sem._value
            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler.V, "detect_and_refine_with_diagnostics", side_effect=sam_error_detect):
                resp = await labeler.post_detect(FakeRequest({"serial": 4002, "fast": False}))
            snap2 = labeler._labeler_runtime_snapshot()["cv_scheduler"]
            check("post_detect inline SAM failure clears inflight, semaphore, and scheduler slot",
                  resp.status == 503
                  and labeler._detect_sem._value == sem_before
                  and len(labeler._detect_inflight) == 0
                  and snap2["active_total"] == 0,
                  f"status={resp.status} sem={labeler._detect_sem._value}/{sem_before} "
                  f"inflight={len(labeler._detect_inflight)} snap={snap2!r}")

            # 3. Task cancellation in non-fast path with real _run_labeler_cv / scheduler.
            def cancellable_detect(_img_bytes, **kwargs):
                cancel_ev = kwargs.get("cancel_event")
                cancel_started.set()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if release_cancel.is_set() or (cancel_ev is not None and cancel_ev.is_set()):
                        break
                    time.sleep(0.01)
                raise TimeoutError("cancelled")

            sem_before = labeler._detect_sem._value
            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler.V, "detect_and_refine_with_diagnostics", side_effect=cancellable_detect):
                task = asyncio.create_task(
                    labeler.post_detect(FakeRequest({"serial": 4003, "fast": False}))
                )
                deadline = time.monotonic() + 2.0
                while not cancel_started.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                task.cancel()
                cancelled = False
                try:
                    await task
                except asyncio.CancelledError:
                    cancelled = True
            check("running worker retains its slot", labeler._labeler_runtime_snapshot()["cv_scheduler"]["active_total"] == 1)
            release_cancel.set()
            for _ in range(100):
                if not labeler._labeler_runtime_snapshot()["cv_scheduler"]["active_total"]:
                    break
                await asyncio.sleep(0.01)
            snap3 = labeler._labeler_runtime_snapshot()["cv_scheduler"]
            check("post_detect cancellation clears inflight, semaphore, and scheduler slot",
                  cancelled
                  and labeler._detect_sem._value == sem_before
                  and len(labeler._detect_inflight) == 0
                  and snap3["active_total"] == 0,
                  f"cancelled={cancelled} sem={labeler._detect_sem._value}/{sem_before} "
                  f"inflight={len(labeler._detect_inflight)} snap={snap3!r}")
        finally:
            release_timeout.set()
            release_cancel.set()
            labeler._detect_result_cache.clear()

    asyncio.run(run())


def test_boot_cache_warm_populates_local_refs_without_modal_cv() -> None:
    """Boot warm populates local ref caches and skips Modal CV inference."""
    from unittest.mock import patch
    from types import SimpleNamespace
    import io
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(100, 120, 140)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    width = max(labeler.COL_SERIAL, labeler.COL_BOX_COORDS, labeler.COL_BOX_CAT_IDS, labeler.COL_URL) + 1
    header = ["h"] * width
    detect_row = [""] * width
    detect_row[labeler.COL_SERIAL] = "201"
    detect_row[labeler.COL_URL] = "http://x/201.jpg"
    classify_row = [""] * width
    classify_row[labeler.COL_SERIAL] = "202"
    classify_row[labeler.COL_BOX_COORDS] = "0.5 0.5 0.3 0.3"
    classify_row[labeler.COL_URL] = "http://x/202.jpg"
    rows = [header, detect_row, classify_row]

    async def run() -> None:
        calls: list[str] = []
        cv_calls: list[str] = []

        async def fake_warm_refs(force: bool = False):
            calls.append("warm_labeler_refs")
            return {"ready": True}

        async def fake_ensure_crop_index(force: bool = False):
            calls.append("ensure_photo_crop_index")

        async def fake_ensure_manual_refs(alias_lookup, force: bool = False):
            calls.append("ensure_manual_metadata_refs")

        def fake_schedule_classifier_crops(**kwargs):
            calls.append("schedule_classifier_ref_crop_warm")
            return True

        async def fake_refresh_local(*args, **kwargs):
            calls.append("refresh_local")
            return 2

        async def fake_warm_ctx(*args, **kwargs):
            calls.append("warm_ctx")

        async def fake_rows(*args, **kwargs):
            return rows

        async def fake_local_serials(*args, **kwargs):
            return {201, 202}

        async def fake_run_cv(fn, *args, **kwargs):
            name = getattr(fn, "__name__", str(fn))
            cv_calls.append(name)
            if name == "detect_and_refine_with_diagnostics":
                return SimpleNamespace(
                    boxed_jpeg=b"",
                    image_size=(64, 64),
                    results=[{"box": (8.0, 8.0, 48.0, 48.0), "conf": 0.9}],
                    refine=None,
                    detect_ms=5.0,
                    sam_ms=0.0,
                )
            return SimpleNamespace(results=[{"box": [0.5, 0.5, 0.3, 0.3], "candidates": []}])

        async def fake_cached_image(_sn: int):
            return jpeg_bytes

        orig_started = labeler._boot_cache_warm_started
        orig_task = labeler._boot_cache_warm_task
        orig_boot_cv = labeler._BOOT_WARM_CV_ENABLE
        orig_backend = labeler.settings.cv_backend
        labeler._detect_result_cache.clear()
        labeler._identify_result_cache.clear()
        try:
            # Case 1: cv_backend == "modal" (even with _BOOT_WARM_CV_ENABLE=True) -> zero CV calls
            labeler._boot_cache_warm_started = False
            labeler._boot_cache_warm_task = None
            labeler._BOOT_WARM_CV_ENABLE = True
            labeler.settings.cv_backend = "modal"

            with patch.object(labeler, "_get_photo_metadata_rows_async", side_effect=fake_rows), \
                    patch.object(labeler, "_load_profile_catalog", return_value=({}, [], {})), \
                    patch.object(labeler.V, "warm_labeler_refs", side_effect=fake_warm_refs), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_ensure_crop_index), \
                    patch.object(labeler, "_ensure_manual_metadata_ref_cache", side_effect=fake_ensure_manual_refs), \
                    patch.object(labeler, "_schedule_classifier_ref_crop_warm", side_effect=fake_schedule_classifier_crops), \
                    patch.object(labeler, "_refresh_local_photo_cache_state", side_effect=fake_refresh_local), \
                    patch.object(labeler, "_warm_item_context_cache_for_items", side_effect=fake_warm_ctx), \
                    patch.object(labeler, "_local_serials_async", side_effect=fake_local_serials), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv), \
                    patch.object(labeler, "_process_memory_snapshot", return_value={"rss_mb": 512}):
                labeler._kickoff_boot_cache_warm_once()
                if labeler._boot_cache_warm_task is not None:
                    await labeler._boot_cache_warm_task

            check("boot warm calls V.warm_labeler_refs", "warm_labeler_refs" in calls)
            check("boot warm calls _ensure_photo_crop_index_cache", "ensure_photo_crop_index" in calls)
            check("boot warm calls _ensure_manual_metadata_ref_cache", "ensure_manual_metadata_refs" in calls)
            check("boot warm calls _schedule_classifier_ref_crop_warm", "schedule_classifier_ref_crop_warm" in calls)
            check("boot warm issues zero Modal CV calls", cv_calls == [], f"cv_calls={cv_calls!r}")

            # Case 2: cv_backend == "local" with opt-in _BOOT_WARM_CV_ENABLE -> warms head items
            labeler._boot_cache_warm_started = False
            labeler._boot_cache_warm_task = None
            labeler._BOOT_WARM_CV_ENABLE = True
            labeler.settings.cv_backend = "local"

            with patch.object(labeler, "_get_photo_metadata_rows_async", side_effect=fake_rows), \
                    patch.object(labeler, "_load_profile_catalog", return_value=({}, [], {})), \
                    patch.object(labeler.V, "warm_labeler_refs", side_effect=fake_warm_refs), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_ensure_crop_index), \
                    patch.object(labeler, "_ensure_manual_metadata_ref_cache", side_effect=fake_ensure_manual_refs), \
                    patch.object(labeler, "_schedule_classifier_ref_crop_warm", side_effect=fake_schedule_classifier_crops), \
                    patch.object(labeler, "_refresh_local_photo_cache_state", side_effect=fake_refresh_local), \
                    patch.object(labeler, "_warm_item_context_cache_for_items", side_effect=fake_warm_ctx), \
                    patch.object(labeler, "_local_serials_async", side_effect=fake_local_serials), \
                    patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv), \
                    patch.object(labeler, "_schedule_ref_crop_warm", return_value=0), \
                    patch.object(labeler, "_process_memory_snapshot", return_value={"rss_mb": 512}):
                labeler._kickoff_boot_cache_warm_once()
                if labeler._boot_cache_warm_task is not None:
                    await labeler._boot_cache_warm_task

            check(
                "local opt-in boot warm populates detect and identify caches",
                len(labeler._detect_result_cache) == 1 and len(labeler._identify_result_cache) == 1,
                f"detect={len(labeler._detect_result_cache)}, identify={len(labeler._identify_result_cache)}",
            )
        finally:
            labeler._boot_cache_warm_started = orig_started
            labeler._boot_cache_warm_task = orig_task
            labeler._BOOT_WARM_CV_ENABLE = orig_boot_cv
            labeler.settings.cv_backend = orig_backend
            labeler._detect_result_cache.clear()
            labeler._identify_result_cache.clear()
            labeler._detect_cache_keys_by_serial.clear()
            labeler._identify_cache_keys_by_serial.clear()

    asyncio.run(run())


def test_bounded_queue_warm_and_guardrails() -> None:
    """Queue and post_cache_warm pre-warm bounded heads and shed on RSS/lag/generation."""
    from unittest.mock import patch
    from types import SimpleNamespace
    import io
    import json
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(140, 120, 100)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    class FakeRequest:
        def __init__(self, payload=None, query=None):
            self._payload = payload or {}
            self.query = query or {}
            self.headers: dict[str, str] = {}

        async def json(self):
            return dict(self._payload)

    async def fake_cached_image(_sn: int):
        return jpeg_bytes

    async def run() -> None:
        cv_calls: list[tuple[str, int]] = []
        ref_warm_generations: list[object] = []

        async def fake_run_cv(fn, *args, **kwargs):
            name = getattr(fn, "__name__", str(fn))
            cv_calls.append((name, len(args)))
            if name == "detect_and_refine_with_diagnostics":
                return SimpleNamespace(
                    boxed_jpeg=b"",
                    image_size=(64, 64),
                    results=[{"box": (8.0, 8.0, 48.0, 48.0), "conf": 0.9}],
                    refine=None,
                    detect_ms=4.0,
                    sam_ms=0.0,
                )
            return SimpleNamespace(
                results=[
                    {
                        "box": [0.5, 0.5, 0.3, 0.3],
                        "candidates": [
                            {"name": "Miso", "score": 0.91, "refs": [{"serial": 9001, "crop": 1}]}
                        ],
                    }
                ]
            )

        def fake_schedule_ref_crop_warm(pairs, **kwargs):
            ref_warm_generations.append(kwargs.get("generation"))
            return len(pairs)

        orig_window = labeler._QUEUE_CV_WARM_WINDOW
        orig_max_rss = labeler._BG_WARM_MAX_RSS_MB
        orig_lag = labeler._loop_lag_ms
        orig_warm_gen = labeler._warm_generation
        orig_crop_index = dict(labeler._photo_crop_index_cache)
        orig_crop_mono = labeler._photo_crop_index_built_mono
        labeler._detect_result_cache.clear()
        labeler._identify_result_cache.clear()
        labeler._detect_cache_keys_by_serial.clear()
        labeler._identify_cache_keys_by_serial.clear()
        try:
            labeler._QUEUE_CV_WARM_WINDOW = 2
            labeler._BG_WARM_MAX_RSS_MB = 3072
            labeler._loop_lag_ms = 0.0
            labeler._photo_crop_index_cache = {
                (9001, 1): {"serial": 9001, "crop": 1, "url": "http://x/9001.jpg", "box": "0.5 0.5 0.2 0.2"}
            }
            labeler._photo_crop_index_built_mono = time.monotonic()

            # 1. Bounded detect warm via post_cache_warm -> warms at most window=2 of 5 items,
            #    and foreground post_detect hits the warmed cache without another CV call.
            detect_items = [{"serial": 300 + i, "url": f"http://x/{300 + i}.jpg"} for i in range(5)]
            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv), \
                    patch.object(labeler, "_refresh_local_photo_cache_state", return_value=5), \
                    patch.object(labeler, "_warm_item_context_cache_for_items", return_value=None), \
                    patch.object(labeler, "_process_memory_snapshot", return_value={"rss_mb": 512}):
                resp = await labeler.post_cache_warm(
                    FakeRequest({"mode": "detect", "items": detect_items})
                )
                check("post_cache_warm detect returns 200", resp.status == 200)
                await asyncio.sleep(0.05)
                check(
                    "detect warm respects bounded window of 2",
                    len(labeler._detect_result_cache) == 2 and len(cv_calls) == 2,
                    f"cached={len(labeler._detect_result_cache)}, cv_calls={len(cv_calls)}",
                )
                fg_resp = await labeler.post_detect(
                    FakeRequest({"serial": 300, "url": "http://x/300.jpg", "fast": False})
                )
                fg_body = json.loads(fg_resp.text)
                check(
                    "foreground post_detect hits cache warmed by post_cache_warm",
                    fg_resp.status == 200 and fg_body.get("detect_diag", {}).get("cache_hit") is True and len(cv_calls) == 2,
                    f"status={fg_resp.status}, cv_calls={len(cv_calls)}",
                )

            # 2. Bounded classify warm -> warms at most window=2, matches foreground post_identify key,
            #    and passes batch generation to _schedule_ref_crop_warm.
            cv_calls.clear()
            ref_warm_generations.clear()
            classify_items = [
                {"serial": 400 + i, "url": f"http://x/{400 + i}.jpg", "boxes": "0.5 0.5 0.3 0.3"}
                for i in range(4)
            ]
            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv), \
                    patch.object(labeler.V, "warm_labeler_refs", return_value={"ready": True}), \
                    patch.object(labeler, "_schedule_ref_crop_warm", side_effect=fake_schedule_ref_crop_warm), \
                    patch.object(labeler, "_process_memory_snapshot", return_value={"rss_mb": 512}):
                task = labeler._schedule_queue_cv_warm("classify", classify_items)
                if task is not None:
                    await task
                check(
                    "classify warm respects bounded window of 2",
                    len(labeler._identify_result_cache) == 2 and len(cv_calls) == 2,
                    f"cached={len(labeler._identify_result_cache)}, cv_calls={len(cv_calls)}",
                )
                check(
                    "classify warm passes shared warm_generation to _schedule_ref_crop_warm",
                    len(ref_warm_generations) == 2
                    and ref_warm_generations[0] is not None
                    and ref_warm_generations[0] == ref_warm_generations[1],
                    f"gens={ref_warm_generations!r}",
                )
                fg_id_resp = await labeler.post_identify(
                    FakeRequest({
                        "serial": 400,
                        "url": "http://x/400.jpg",
                        "boxes": ["0.5 0.5 0.3 0.3"],
                        "prefetch": False,
                        "rerank": False,
                    })
                )
                check(
                    "foreground post_identify hits cache warmed by queue warm",
                    fg_id_resp.status == 200 and len(cv_calls) == 2,
                    f"status={fg_id_resp.status}, cv_calls={len(cv_calls)}",
                )

            # 3. RSS ceiling stops warming early
            cv_calls.clear()
            labeler._detect_result_cache.clear()
            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv), \
                    patch.object(labeler, "_process_memory_snapshot", return_value={"rss_mb": 3500}):
                stats_rss = await labeler._warm_queue_cv_items("detect", detect_items)
            check("RSS ceiling sheds all background warm items", stats_rss["warmed"] == 0 and stats_rss["shed"] == 2 and len(cv_calls) == 0)

            # 4. Loop lag ceiling stops warming early
            cv_calls.clear()
            labeler._loop_lag_ms = float(labeler._LOOP_LAG_SHED_BG_WORK_MS) + 50.0
            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv), \
                    patch.object(labeler, "_process_memory_snapshot", return_value={"rss_mb": 512}):
                stats_lag = await labeler._warm_queue_cv_items("detect", detect_items)
            check("loop lag sheds all background warm items", stats_lag["warmed"] == 0 and stats_lag["shed"] == 2 and len(cv_calls) == 0)

            # 5. Stale warm generation stops warming early
            cv_calls.clear()
            labeler._loop_lag_ms = 0.0
            labeler._warm_generation = 100
            with patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv), \
                    patch.object(labeler, "_process_memory_snapshot", return_value={"rss_mb": 512}):
                stats_stale = await labeler._warm_queue_cv_items("detect", detect_items, generation=1)
            check("stale _warm_generation sheds background warm items", stats_stale["warmed"] == 0 and stats_stale["shed"] == 2)
        finally:
            labeler._QUEUE_CV_WARM_WINDOW = orig_window
            labeler._BG_WARM_MAX_RSS_MB = orig_max_rss
            labeler._loop_lag_ms = orig_lag
            labeler._warm_generation = orig_warm_gen
            labeler._photo_crop_index_cache = orig_crop_index
            labeler._photo_crop_index_built_mono = orig_crop_mono
            labeler._detect_result_cache.clear()
            labeler._identify_result_cache.clear()
            labeler._detect_cache_keys_by_serial.clear()
            labeler._identify_cache_keys_by_serial.clear()

    asyncio.run(run())


def test_cv_cache_ttl_and_gallery_version_invalidation() -> None:
    """CV caches default to 3600s TTL and gallery version changes miss old keys."""
    from unittest.mock import patch
    from tomcat.handlers import labeler

    check(
        "default _CV_RESULT_TTL_SEC is 3600 seconds",
        float(labeler._CV_RESULT_TTL_SEC) == 3600.0,
        f"ttl={labeler._CV_RESULT_TTL_SEC}",
    )

    labeler._detect_result_cache.clear()
    labeler._identify_result_cache.clear()
    try:
        # Entry written 1800s ago (past old 180s TTL, within 3600s TTL) stays valid.
        now = time.monotonic()
        labeler._detect_result_cache["k_fresh"] = (now - 1800.0, {"boxes": ["0.5 0.5 0.2 0.2"]})
        labeler._detect_result_cache["k_expired"] = (now - 3700.0, {"boxes": ["0.1 0.1 0.1 0.1"]})
        check("entry older than 180s but under 3600s hits cache", labeler._cache_get(labeler._detect_result_cache, "k_fresh") is not None)
        check("entry older than 3600s expires", labeler._cache_get(labeler._detect_result_cache, "k_expired") is None)

        # Gallery version token changes produce distinct identify cache keys.
        with patch.object(labeler.V, "gallery_version_token", return_value="v1:gal_a:100"):
            k_v1 = labeler._identify_cache_key(
                501,
                "http://x/501.jpg",
                rerank=False,
                top_k=9,
                refs_per_query=15,
                include_ref_thumbs=False,
                boxes_sig="0.5 0.5 0.3 0.3",
            )
            labeler._cache_set(
                labeler._identify_result_cache,
                k_v1,
                {"results": [{"v": 1}]},
                max_items=labeler._IDENTIFY_RESULT_CACHE_MAX,
                serial=501,
                serial_index=labeler._identify_cache_keys_by_serial,
            )
            check("same gallery version hits identify cache", labeler._cache_get(labeler._identify_result_cache, k_v1) is not None)

        with patch.object(labeler.V, "gallery_version_token", return_value="v2:gal_b:120"):
            k_v2 = labeler._identify_cache_key(
                501,
                "http://x/501.jpg",
                rerank=False,
                top_k=9,
                refs_per_query=15,
                include_ref_thumbs=False,
                boxes_sig="0.5 0.5 0.3 0.3",
            )
            check("gallery version change produces new identify key", k_v1 != k_v2)
            check("gallery version change misses old identify cache entry", labeler._cache_get(labeler._identify_result_cache, k_v2) is None)
    finally:
        labeler._detect_result_cache.clear()
        labeler._identify_result_cache.clear()
        labeler._detect_cache_keys_by_serial.clear()
        labeler._identify_cache_keys_by_serial.clear()


def test_per_serial_flag_eviction_and_cached_ref_filtering() -> None:
    """Flagging serial A evicts only serial A and hides serial A from serial B's cached refs."""
    from unittest.mock import patch
    import json
    from tomcat.handlers import labeler

    class FakeRequest:
        def __init__(self, payload: dict):
            self._payload = payload
            self.headers: dict[str, str] = {}

        def get(self, key: str, default=None):
            return default

        async def json(self):
            return dict(self._payload)

    async def run() -> None:
        tmpdir = Path(tempfile.mkdtemp(prefix="tomcat_flag_test_"))
        orig_flagged_path = labeler._FLAGGED_REF_SERIALS_PATH
        orig_queue_path = labeler._FLAG_INCORRECT_QUEUE_PATH
        orig_flagged_set = set(labeler._flagged_ref_serials)
        orig_flagged_loaded = labeler._flagged_ref_serials_loaded
        orig_crop_index = dict(labeler._photo_crop_index_cache)
        orig_crop_mono = labeler._photo_crop_index_built_mono

        labeler._detect_result_cache.clear()
        labeler._refine_result_cache.clear()
        labeler._identify_result_cache.clear()
        labeler._manual_result_cache.clear()
        labeler._detect_cache_keys_by_serial.clear()
        labeler._refine_cache_keys_by_serial.clear()
        labeler._identify_cache_keys_by_serial.clear()
        labeler._manual_cache_keys_by_serial.clear()
        try:
            labeler._FLAGGED_REF_SERIALS_PATH = tmpdir / "flagged_ref_serials.json"
            labeler._FLAG_INCORRECT_QUEUE_PATH = tmpdir / "flag_incorrect_queue.json"
            labeler._flagged_ref_serials = set()
            labeler._flagged_ref_serials_loaded = True
            labeler._photo_crop_index_cache = {
                (1001, 1): {"serial": 1001, "crop": 1, "url": "", "box": "0.5 0.5 0.2 0.2"},
                (1002, 1): {"serial": 1002, "crop": 1, "url": "", "box": "0.5 0.5 0.2 0.2"},
                (1003, 1): {"serial": 1003, "crop": 1, "url": "", "box": "0.5 0.5 0.2 0.2"},
            }
            labeler._photo_crop_index_built_mono = time.monotonic()

            serial_a = 1001
            serial_b = 1002
            serial_c = 1003

            # Populate all 4 CV caches for both serial A and serial B.
            det_a = labeler._detect_cache_key(serial_a, "", fast=False)
            det_b = labeler._detect_cache_key(serial_b, "", fast=False)
            labeler._cache_set(labeler._detect_result_cache, det_a, {"boxes": ["0.5 0.5 0.2 0.2"]}, max_items=100, serial=serial_a, serial_index=labeler._detect_cache_keys_by_serial)
            labeler._cache_set(labeler._detect_result_cache, det_b, {"boxes": ["0.5 0.5 0.2 0.2"]}, max_items=100, serial=serial_b, serial_index=labeler._detect_cache_keys_by_serial)

            labeler._cache_set(labeler._refine_result_cache, "ref_a", {"boxes": ["0.5 0.5 0.2 0.2"]}, max_items=100, serial=serial_a, serial_index=labeler._refine_cache_keys_by_serial)
            labeler._cache_set(labeler._refine_result_cache, "ref_b", {"boxes": ["0.5 0.5 0.2 0.2"]}, max_items=100, serial=serial_b, serial_index=labeler._refine_cache_keys_by_serial)

            refs_per_target = max(1, int(getattr(labeler.settings, "labeler_ref_per_candidate", 5) or 5))
            refs_per_keep = max(refs_per_target, refs_per_target + 4)
            refs_per_query = max(refs_per_keep, refs_per_target * 3)
            top_k = max(1, int(getattr(labeler.settings, "labeler_top_k", 9) or 9))

            id_a = labeler._identify_cache_key(serial_a, "", rerank=False, top_k=top_k, refs_per_query=refs_per_query, include_ref_thumbs=False, boxes_sig="0.5 0.5 0.2 0.2")
            id_b = labeler._identify_cache_key(serial_b, "", rerank=False, top_k=top_k, refs_per_query=refs_per_query, include_ref_thumbs=False, boxes_sig="0.5 0.5 0.2 0.2")
            id_b_payload = {
                "results": [
                    {
                        "box": [0.5, 0.5, 0.2, 0.2],
                        "candidates": [
                            {
                                "name": "Miso",
                                "refs": [
                                    {"serial": serial_a, "crop": 1, "url": "/ref/a"},
                                    {"serial": serial_c, "crop": 1, "url": "/ref/c"},
                                ],
                            }
                        ],
                    }
                ]
            }
            labeler._cache_set(labeler._identify_result_cache, id_a, {"results": []}, max_items=100, serial=serial_a, serial_index=labeler._identify_cache_keys_by_serial)
            labeler._cache_set(labeler._identify_result_cache, id_b, id_b_payload, max_items=100, serial=serial_b, serial_index=labeler._identify_cache_keys_by_serial)

            man_a = labeler._hash_cache_key(
                "manual_candidates",
                labeler._MANUAL_CANDIDATE_PIPELINE_VERSION,
                labeler._current_gallery_version_token(),
                serial_a,
                "",
                "0.5 0.5 0.2 0.2",
                int(labeler._MANUAL_QUERY_REFS_PER_CAT),
                int(labeler._MANUAL_QUERY_REF_CAT_LIMIT),
                int(labeler._MANUAL_QUERY_REF_SEARCH_POOL),
                int(labeler._MANUAL_FALLBACK_REFS_PER_CAT),
            )
            man_b = labeler._hash_cache_key(
                "manual_candidates",
                labeler._MANUAL_CANDIDATE_PIPELINE_VERSION,
                labeler._current_gallery_version_token(),
                serial_b,
                "",
                "0.5 0.5 0.2 0.2",
                int(labeler._MANUAL_QUERY_REFS_PER_CAT),
                int(labeler._MANUAL_QUERY_REF_CAT_LIMIT),
                int(labeler._MANUAL_QUERY_REF_SEARCH_POOL),
                int(labeler._MANUAL_FALLBACK_REFS_PER_CAT),
            )
            man_b_payload = {
                "ready": True,
                "cache_status": {},
                "candidates": [
                    {
                        "name": "Miso",
                        "refs": [
                            {"serial": serial_a, "crop": 1, "url": "/ref/a"},
                            {"serial": serial_c, "crop": 1, "url": "/ref/c"},
                        ],
                    }
                ],
            }
            labeler._cache_set(labeler._manual_result_cache, man_a, {"ready": True, "candidates": []}, max_items=100, serial=serial_a, serial_index=labeler._manual_cache_keys_by_serial)
            labeler._cache_set(labeler._manual_result_cache, man_b, man_b_payload, max_items=100, serial=serial_b, serial_index=labeler._manual_cache_keys_by_serial)

            async def fake_enqueue(*args, **kwargs):
                return {"queued_new": True, "pending_count": 1}

            with patch.object(labeler, "_enqueue_flag_incorrect_job", side_effect=fake_enqueue):
                flag_resp = await labeler.post_flag_incorrect(FakeRequest({"serial": serial_a}))
            check("post_flag_incorrect returns 200", flag_resp.status == 200)

            check("serial A evicted from detect cache", det_a not in labeler._detect_result_cache)
            check("serial A evicted from refine cache", "ref_a" not in labeler._refine_result_cache)
            check("serial A evicted from identify cache", id_a not in labeler._identify_result_cache)
            check("serial A evicted from manual cache", man_a not in labeler._manual_result_cache)

            check("serial B preserved in detect cache", det_b in labeler._detect_result_cache)
            check("serial B preserved in refine cache", "ref_b" in labeler._refine_result_cache)
            check("serial B preserved in identify cache", id_b in labeler._identify_result_cache)
            check("serial B preserved in manual cache", man_b in labeler._manual_result_cache)

            # Cached identify hit for serial B strips flagged serial A from refs.
            with patch.object(labeler.V, "warm_labeler_refs", return_value={"ready": True}):
                id_resp = await labeler.post_identify(
                    FakeRequest({
                        "serial": serial_b,
                        "boxes": ["0.5 0.5 0.2 0.2"],
                        "prefetch": False,
                        "rerank": False,
                    })
                )
            id_json = json.loads(id_resp.text)
            id_ref_serials = [r["serial"] for r in id_json["results"][0]["candidates"][0]["refs"]]
            check("identify cache hit hides flagged serial A and keeps serial C", id_ref_serials == [serial_c], f"refs={id_ref_serials!r}")

            # Cached manual hit for serial B strips flagged serial A from refs.
            man_resp = await labeler.post_manual_candidates(
                FakeRequest({"serial": serial_b, "box": "0.5 0.5 0.2 0.2"})
            )
            man_json = json.loads(man_resp.text)
            man_ref_serials = [r["serial"] for r in man_json["candidates"][0]["refs"]]
            check("manual cache hit hides flagged serial A and keeps serial C", man_ref_serials == [serial_c], f"refs={man_ref_serials!r}")

            # Passing serials=None performs a full clear of all four CV caches.
            labeler._invalidate_labeler_caches_after_label_clears(None)
            check(
                "serials=None clears all four CV caches globally",
                not labeler._detect_result_cache
                and not labeler._refine_result_cache
                and not labeler._identify_result_cache
                and not labeler._manual_result_cache,
            )
        finally:
            labeler._FLAGGED_REF_SERIALS_PATH = orig_flagged_path
            labeler._FLAG_INCORRECT_QUEUE_PATH = orig_queue_path
            labeler._flagged_ref_serials = orig_flagged_set
            labeler._flagged_ref_serials_loaded = orig_flagged_loaded
            labeler._photo_crop_index_cache = orig_crop_index
            labeler._photo_crop_index_built_mono = orig_crop_mono
            labeler._detect_result_cache.clear()
            labeler._refine_result_cache.clear()
            labeler._identify_result_cache.clear()
            labeler._manual_result_cache.clear()
            labeler._detect_cache_keys_by_serial.clear()
            labeler._refine_cache_keys_by_serial.clear()
            labeler._identify_cache_keys_by_serial.clear()
            labeler._manual_cache_keys_by_serial.clear()
            shutil.rmtree(tmpdir, ignore_errors=True)

    asyncio.run(run())


def main() -> int:
    print("labeler hot paths")
    print("=" * 70)
    print("executor isolation")
    test_labeler_work_does_not_wait_for_default_executor()
    print("labeler CV deadline propagation")
    test_labeler_cv_deadline_frees_worker()
    print("detector warm timeout")
    test_detector_warm_task_uses_bounded_timeout()
    print("labeler CV endpoint 504 handling")
    test_labeler_cv_endpoints_return_504_and_release_semaphores()
    print("labeler CV keep-warm notification")
    test_labeler_cv_notifies_modal_activity_safely()
    print("CV scheduler priority and parallelism")
    test_cv_scheduler_priority_and_parallelism()
    print("CV prefetch cap and fast-reject")
    test_cv_prefetch_cap_and_fast_reject()
    print("detect singleflight join and timeout")
    test_detect_singleflight_join_and_timeout()
    print("detect leak checks on failure and cancellation")
    test_detect_releases_slots_and_singleflight_on_failure_and_cancel()
    print("labeler image decode copy guards")
    test_labeler_open_rgb_image_skips_noop_copies_and_closes_intermediates()
    print("labeler budgeted PIL cleanup")
    test_labeler_budgeted_image_cleanup()
    print("post_refine passthrough_no_image caching")
    test_post_refine_does_not_cache_passthrough_no_image()
    print("post_identify on-demand fallback ref warming")
    test_post_identify_warms_manual_metadata_ref_cache_on_demand()
    print("reference-cache memory bound")
    test_reference_cache_builds_in_bounded_batches()
    print("crop index rebuild")
    test_crop_index_rebuild_is_shared()
    print("ref crop eviction on save")
    test_save_evicts_only_touched_serials()
    print("discord context backoff")
    test_unresolvable_author_is_not_refetched()
    print("local photo lookup")
    test_missing_serial_does_not_rescan_every_time()
    print("annotation save validation")
    test_annotation_saves_are_validated_and_reported()
    print("legacy wildlife recovery")
    test_legacy_wildlife_manifest()
    print("gallery rebuild notifications")
    test_gallery_rebuild_notification_transport()
    print("failed ref crop record")
    test_failed_ref_crops_do_not_accumulate()
    print("rendered crop cache budget")
    test_rendered_crop_cache_has_a_byte_budget()

    print("\n" + "=" * 70)
    if FAILURES:
        print("FAILED (%d): %s" % (len(FAILURES), ", ".join(FAILURES)))
        return 1
    print("All checks passed.")
    return 0


def test_identify_prefetch_shares_cache_and_singleflight_with_foreground() -> None:
    """Foreground post_identify reuses prefetch cache and in-flight singleflight entries."""
    import io
    import json
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image
    from tomcat.handlers import labeler

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    class FakeRequest:
        def __init__(self, payload: dict):
            self._payload = payload
            self.headers: dict[str, str] = {}

        async def json(self):
            return dict(self._payload)

    async def fake_cached_image(_serial: int):
        return jpeg_bytes

    async def fake_noop_async(*_args, **_kwargs):
        return None

    async def run() -> None:
        orig_streak = labeler._identify_prefetch_timeout_streak
        orig_backoff = labeler._identify_prefetch_backoff_until_mono
        labeler._identify_result_cache.clear()
        labeler._identify_inflight.clear()
        try:
            labeler._identify_prefetch_timeout_streak = 0
            labeler._identify_prefetch_backoff_until_mono = 0.0

            refs_per_full = max(1, int(getattr(labeler.settings, "labeler_ref_per_candidate", 5) or 5))
            expected_refs_per_query = max(max(refs_per_full, refs_per_full + 4), refs_per_full * 3)

            # 1) Cache hit: foreground call after completed prefetch does not re-run identify_boxes.
            cache_calls: list[dict] = []

            async def fake_run_cv_cache(fn, *args, timeout_sec=None, **kwargs):
                cache_calls.append({
                    "name": getattr(fn, "__name__", str(fn)),
                    "refs_per": kwargs.get("refs_per"),
                    "timeout_sec": timeout_sec,
                })
                return SimpleNamespace(
                    results=[{
                        "crop_idx": 0,
                        "candidates": [{"name": "Twix", "score": 0.91, "refs": []}],
                    }]
                )

            with patch.object(labeler.V, "warm_labeler_refs", side_effect=fake_noop_async), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_noop_async), \
                    patch.object(labeler, "_schedule_ref_crop_warm"), \
                    patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv_cache):
                prefetch_resp = await labeler.post_identify(FakeRequest({
                    "serial": 2001,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                    "prefetch": True,
                }))
                fg_resp = await labeler.post_identify(FakeRequest({
                    "serial": 2001,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                    "prefetch": False,
                }))

            check("prefetch identify returns 200", prefetch_resp.status == 200, f"status={prefetch_resp.status}")
            check("foreground identify returns 200 on cache hit", fg_resp.status == 200, f"status={fg_resp.status}")
            check(
                "foreground hits _identify_result_cache after prefetch without calling identify_boxes twice",
                len(cache_calls) == 1 and cache_calls[0]["name"] == "identify_boxes",
                f"calls={cache_calls!r}",
            )
            check(
                "prefetch uses unified refs_per_query",
                len(cache_calls) == 1 and cache_calls[0]["refs_per"] == expected_refs_per_query,
                f"calls={cache_calls!r}, expected={expected_refs_per_query}",
            )
            check(
                "foreground receives identical cached payload from prefetch",
                json.loads(fg_resp.text) == json.loads(prefetch_resp.text),
                f"fg={fg_resp.text!r}, prefetch={prefetch_resp.text!r}",
            )

            # 2) Singleflight join: foreground call during active prefetch shares the in-flight request.
            labeler._identify_result_cache.clear()
            labeler._identify_inflight.clear()
            inflight_calls: list[dict] = []
            prefetch_started = asyncio.Event()
            release_prefetch = asyncio.Event()

            async def fake_run_cv_inflight(fn, *args, timeout_sec=None, **kwargs):
                inflight_calls.append({
                    "name": getattr(fn, "__name__", str(fn)),
                    "refs_per": kwargs.get("refs_per"),
                    "timeout_sec": timeout_sec,
                })
                prefetch_started.set()
                await asyncio.wait_for(release_prefetch.wait(), timeout=2.0)
                return SimpleNamespace(
                    results=[{
                        "crop_idx": 0,
                        "candidates": [{"name": "Mochi", "score": 0.88, "refs": []}],
                    }]
                )

            with patch.object(labeler.V, "warm_labeler_refs", side_effect=fake_noop_async), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_noop_async), \
                    patch.object(labeler, "_schedule_ref_crop_warm"), \
                    patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv_inflight):
                prefetch_task = asyncio.create_task(labeler.post_identify(FakeRequest({
                    "serial": 2002,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                    "prefetch": True,
                })))
                await asyncio.wait_for(prefetch_started.wait(), timeout=2.0)
                fg_task = asyncio.create_task(labeler.post_identify(FakeRequest({
                    "serial": 2002,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                    "prefetch": False,
                })))
                await asyncio.sleep(0.02)
                check(
                    "foreground waits on _identify_inflight while prefetch is active",
                    not fg_task.done() and len(labeler._identify_inflight) == 1,
                    f"fg_done={fg_task.done()}, inflight={len(labeler._identify_inflight)}",
                )
                release_prefetch.set()
                sf_prefetch_resp, sf_fg_resp = await asyncio.wait_for(
                    asyncio.gather(prefetch_task, fg_task),
                    timeout=2.0,
                )

            check("singleflight prefetch returns 200", sf_prefetch_resp.status == 200, f"status={sf_prefetch_resp.status}")
            check("singleflight foreground returns 200", sf_fg_resp.status == 200, f"status={sf_fg_resp.status}")
            check(
                "singleflight join calls identify_boxes only once",
                len(inflight_calls) == 1 and inflight_calls[0]["name"] == "identify_boxes",
                f"calls={inflight_calls!r}",
            )
            check(
                "singleflight foreground receives identical payload from prefetch",
                json.loads(sf_fg_resp.text) == json.loads(sf_prefetch_resp.text),
                f"fg={sf_fg_resp.text!r}, prefetch={sf_prefetch_resp.text!r}",
            )

            # 3) Edge case: if an active prefetch times out, joined foreground falls through with foreground timeout.
            labeler._identify_result_cache.clear()
            labeler._identify_inflight.clear()
            timeout_calls: list[dict] = []
            timeout_prefetch_started = asyncio.Event()
            release_timeout_prefetch = asyncio.Event()

            async def fake_run_cv_prefetch_timeout_then_fg_ok(fn, *args, timeout_sec=None, **kwargs):
                timeout_calls.append({
                    "name": getattr(fn, "__name__", str(fn)),
                    "timeout_sec": timeout_sec,
                })
                if len(timeout_calls) == 1:
                    timeout_prefetch_started.set()
                    await asyncio.wait_for(release_timeout_prefetch.wait(), timeout=2.0)
                    raise TimeoutError("synthetic prefetch timeout")
                return SimpleNamespace(
                    results=[{
                        "crop_idx": 0,
                        "candidates": [{"name": "Biscuit", "score": 0.93, "refs": []}],
                    }]
                )

            with patch.object(labeler.V, "warm_labeler_refs", side_effect=fake_noop_async), \
                    patch.object(labeler, "_ensure_photo_crop_index_cache", side_effect=fake_noop_async), \
                    patch.object(labeler, "_schedule_ref_crop_warm"), \
                    patch.object(labeler.labeler_cache, "get_cached_image_async", side_effect=fake_cached_image), \
                    patch.object(labeler, "_run_labeler_cv", side_effect=fake_run_cv_prefetch_timeout_then_fg_ok):
                to_prefetch_task = asyncio.create_task(labeler.post_identify(FakeRequest({
                    "serial": 2003,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                    "prefetch": True,
                })))
                await asyncio.wait_for(timeout_prefetch_started.wait(), timeout=2.0)
                to_fg_task = asyncio.create_task(labeler.post_identify(FakeRequest({
                    "serial": 2003,
                    "boxes": ["0.5 0.5 0.4 0.4"],
                    "prefetch": False,
                })))
                await asyncio.sleep(0.02)
                release_timeout_prefetch.set()
                to_prefetch_resp, to_fg_resp = await asyncio.wait_for(
                    asyncio.gather(to_prefetch_task, to_fg_task),
                    timeout=2.0,
                )

            check("timed-out prefetch returns 504", to_prefetch_resp.status == 504, f"status={to_prefetch_resp.status}")
            check("joined foreground falls through and returns 200 after prefetch timeout", to_fg_resp.status == 200, f"status={to_fg_resp.status}")
            check(
                "prefetch used prefetch timeout and foreground fallback used foreground timeout",
                len(timeout_calls) == 2
                and timeout_calls[0]["timeout_sec"] == labeler._IDENTIFY_PREFETCH_TIMEOUT_SEC
                and timeout_calls[1]["timeout_sec"] == labeler._IDENTIFY_TIMEOUT_SEC,
                f"calls={timeout_calls!r}",
            )
        finally:
            labeler._identify_prefetch_timeout_streak = orig_streak
            labeler._identify_prefetch_backoff_until_mono = orig_backoff
            labeler._identify_result_cache.clear()
            labeler._identify_inflight.clear()

    asyncio.run(run())


if __name__ == "__main__":
    test_identify_prefetch_shares_cache_and_singleflight_with_foreground()
    test_item_context_cache_signature_and_reuse()
    test_post_identify_avoids_sync_has_local_photo()
    test_post_refine_and_detect_offload_and_o1_serial_lookup()
    test_manual_candidates_singleflight()
    test_boot_cache_warm_populates_local_refs_without_modal_cv()
    test_bounded_queue_warm_and_guardrails()
    test_cv_cache_ttl_and_gallery_version_invalidation()
    test_per_serial_flag_eviction_and_cached_ref_filtering()
    raise SystemExit(main())
