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
    print("boot cache warm")
    test_boot_cache_warm_populates_local_refs_without_modal_cv()
    print("bounded queue CV warm and guardrails")
    test_bounded_queue_warm_and_guardrails()
    print("CV cache TTL and gallery version invalidation")
    test_cv_cache_ttl_and_gallery_version_invalidation()
    print("per-serial flag eviction and cached ref filtering")
    test_per_serial_flag_eviction_and_cached_ref_filtering()

    print("\n" + "=" * 70)
    if FAILURES:
        print("FAILED (%d): %s" % (len(FAILURES), ", ".join(FAILURES)))
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
