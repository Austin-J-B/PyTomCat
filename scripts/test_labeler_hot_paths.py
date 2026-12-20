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
            release_timeout.set()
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
            release_cancel.set()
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
    print("CV scheduler priority and parallelism")
    test_cv_scheduler_priority_and_parallelism()
    print("CV prefetch cap and fast-reject")
    test_cv_prefetch_cap_and_fast_reject()
    print("detect singleflight join and timeout")
    test_detect_singleflight_join_and_timeout()
    print("detect leak checks on failure and cancellation")
    test_detect_releases_slots_and_singleflight_on_failure_and_cancel()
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


if __name__ == "__main__":
    raise SystemExit(main())
