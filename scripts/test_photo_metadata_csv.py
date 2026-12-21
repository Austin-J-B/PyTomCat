"""Photo metadata CSV: one parse, and the shapes it has to survive.

"TomCatBot Pics.csv" is the record of every photo the bot has ever stored --
twelve thousand rows and four megabytes, and five consumers read all of it
(the labeler's item context, the gallery, the Catabase sync, cat photo counts,
and the sheet mirror). It is parsed with a plain csv.reader that places each
column once from the header row rather than per row.

Two things have to keep holding: the rows a DictReader would have produced, and
the same tolerance for files that do not match the current header exactly --
written by an older version, edited by hand, or truncated.

Run: python scripts/test_photo_metadata_csv.py
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#Stubs whatever of the CV and Google stacks is not installed, and gives
#tomcat.main a session secret. Must come before any tomcat import.
import _test_support  # noqa: F401

from tomcat.services import local_photos

H = local_photos.CSV_HEADERS
FAILURES: List[str] = []


def check(label: str, expected, actual) -> None:
    if expected == actual:
        print(f"  PASS {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}\n       expected {expected!r}\n       got      {actual!r}")


def parse(text: str) -> List[dict]:
    """Parse CSV text the way the metadata reader does."""
    path = Path(tempfile.mkdtemp(prefix="photocsv")) / "meta.csv"
    path.write_text(text, encoding="utf-8", newline="")
    return local_photos._read_metadata_rows_locked(path)


def cells(text: str) -> List[List[str]]:
    path = Path(tempfile.mkdtemp(prefix="photocsv")) / "meta.csv"
    path.write_text(text, encoding="utf-8", newline="")
    return local_photos._read_metadata_cells_locked(path)


def line(*values: str) -> str:
    return ",".join(values) + "\n"


def main() -> int:
    print("=" * 70)
    print("photo metadata CSV tests")
    print("=" * 70)

    canonical = line(*H)

    print("\n[1] an ordinary file")
    rows = parse(canonical + line("http://u/1", "2026-01-02T03:04:05", "7", "8", "9",
                                  "10", "1", "0 0 1 1", "3. Mittens", "aj", "hi"))
    check("one row", 1, len(rows))
    check("every header is a key", sorted(H), sorted(rows[0].keys()))
    check("a value lands under its own header", "1", rows[0]["Serial Number"])
    check("the last column", "hi", rows[0]["Comments"])

    print("\n[2] rows that do not have every column")
    rows = parse(canonical + line("http://u/1", "ts", "7"))
    check("the columns present", ("http://u/1", "ts", "7"),
          (rows[0]["Discord URL"], rows[0]["Timestamp"], rows[0]["Author ID"]))
    check("the rest are empty, not missing", "", rows[0]["Comments"])

    print("\n[3] columns beyond the header are dropped")
    rows = parse(canonical + line(*(["x"] * (len(H) + 3))))
    check("the row is header-width", len(H), len(rows[0]))
    check("still keyed by header", "x", rows[0]["Comments"])

    print("\n[4] a header in another order still reads correctly")
    #Rows written before a column was added, or a file somebody re-sorted.
    reordered = ["Serial Number", "Comments", "Discord URL"]
    rows = parse(line(*reordered) + line("42", "a note", "http://u/42"))
    check("serial", "42", rows[0]["Serial Number"])
    check("comment", "a note", rows[0]["Comments"])
    check("url", "http://u/42", rows[0]["Discord URL"])
    check("a column the file does not have", "", rows[0]["Box Cat IDs"])

    print("\n[5] empty and blank-line files")
    check("no header at all", [], parse(""))
    check("header only", [], parse(canonical))
    check("blank lines are skipped", 1,
          len(parse(canonical + "\n" + line(*(["y"] * len(H))) + "\n")))

    print("\n[6] quoting and embedded separators survive")
    rows = parse(canonical + '"http://u/1",ts,7,8,9,10,1,"0,0,1,1","a|b","aj","he said ""hi"""\n')
    check("a quoted comma stays one cell", "0,0,1,1", rows[0]["Box Coordinates"])
    check("escaped quotes", 'he said "hi"', rows[0]["Comments"])
    check("a pipe-joined label list is untouched", "a|b", rows[0]["Box Cat IDs"])

    print("\n[7] the table form is the cells with the header in front")
    text = canonical + line(*(["a"] * len(H))) + line(*(["b"] * len(H)))
    check("header row first", list(H), [list(H), *cells(text)][0])
    check("then one list per row", [["a"] * len(H), ["b"] * len(H)], cells(text))

    print("\n[8] the real file, if it is here")
    real = local_photos.metadata_csv_path()
    if real.exists():
        table = local_photos.read_metadata_table()
        rows = local_photos.read_metadata_rows()
        check("the table carries the header and every row", len(rows) + 1, len(table))
        check("the table's header", list(H), table[0])
        if rows:
            check("row and table agree", [rows[0][header] for header in H], table[1])
    else:
        print(f"  SKIP no {real}")

    print("\n[9] the manual-ref status payload reads module state only")
    from tomcat.handlers import labeler
    #Given a count it must not go looking for one: loading the catalog can pull
    #the CatDatabase sheet, and this runs while an HTTP request waits.
    real_load = labeler._load_profile_catalog

    def explode():
        raise AssertionError("the status payload loaded the profile catalog")

    labeler._load_profile_catalog = explode
    try:
        payload = labeler._manual_ref_cache_status_payload(total_hint=7)
        check("the count it was handed", 7, payload["cats"])
        check("and the total", 7, payload["total"])
        no_hint = labeler._manual_ref_cache_status_payload()
        check("with no count, what the caches hold",
              max(len(labeler._manual_metadata_ref_cache),
                  len(labeler._photo_crop_index_cache)),
              no_hint["cats"])
    finally:
        labeler._load_profile_catalog = real_load

    print("\n[10] positional _rewrite_metadata_rows survives legacy and malformed shapes")
    rw_dir = Path(tempfile.mkdtemp(prefix="photocsv_rw_"))
    try:
        rw_path = rw_dir / "metadata.csv"
        reordered = ["Serial Number", "Comments", "Discord URL", "Box Coordinates", "Box Cat IDs"]
        rw_path.write_text(
            line(*reordered)
            + "\n"
            + line("sn1", "keep", "http://u/1", "0.1 0.1 0.2 0.2", "1. Twix")
            + line("sn2", "short")
            + line("sn3", "extra", "http://u/3", "0.2 0.2 0.3 0.3", "2. Miso", "ignored-col")
            + "\n",
            encoding="utf-8",
            newline="",
        )
        visited: List[str] = []

        def mutate_sn2(row: dict) -> None:
            visited.append(row["Serial Number"])
            row["Comments"] = "updated"
            row["Box Coordinates"] = "0.5 0.5 0.1 0.1"

        local_photos._rewrite_metadata_rows(rw_path, mutate_sn2, target_serials={2})
        check("target_serials only visits matching rows", ["sn2"], visited)
        rewritten = local_photos._read_metadata_rows_locked(rw_path)
        check("rewritten row count drops blank lines", 3, len(rewritten))
        check("untouched row 1 survives reordered rewrite", "http://u/1", rewritten[0]["Discord URL"])
        check("short row 2 mutated cleanly", ("updated", "0.5 0.5 0.1 0.1"),
              (rewritten[1]["Comments"], rewritten[1]["Box Coordinates"]))
        check("extra column row 3 stays canonical width", "2. Miso", rewritten[2]["Box Cat IDs"])
    finally:
        shutil.rmtree(rw_dir, ignore_errors=True)

    print("\n[11] catsheets plain csv.reader, atomic signature snapshot, and TTL skip")
    from tomcat.services import catsheets

    cs_dir = Path(tempfile.mkdtemp(prefix="photocsv_cs_"))
    orig_meta_path_fn = local_photos.metadata_csv_path
    orig_snapshot_path = catsheets._PHOTO_METADATA_SNAPSHOT
    orig_fetch_live = catsheets._fetch_photo_metadata_rows_live
    orig_cache_state = (
        catsheets._PHOTO_METADATA_ROWS_CACHE,
        catsheets._PHOTO_METADATA_ROWS_TS,
        catsheets._PHOTO_METADATA_ROWS_SIG,
        catsheets._PHOTO_METADATA_INDEX_CACHE,
        catsheets._PHOTO_METADATA_INDEX_TS,
    )
    try:
        csv_path = cs_dir / "metadata.csv"
        snap_path = cs_dir / "snapshot.json"
        reordered_cs = ["Serial Number", "Box Cat IDs", "Discord URL", "Comments"]
        csv_path.write_text(
            line(*reordered_cs)
            + "\n"
            + line("sn10", "1. Twix|2. Miso", "http://u/10", "first")
            + line("sn11", "3. Mittens"),
            encoding="utf-8",
            newline="",
        )
        local_photos.metadata_csv_path = lambda: csv_path
        catsheets._PHOTO_METADATA_SNAPSHOT = snap_path
        catsheets._PHOTO_METADATA_ROWS_CACHE = None
        catsheets._PHOTO_METADATA_ROWS_TS = 0.0
        catsheets._PHOTO_METADATA_ROWS_SIG = None
        catsheets._reset_photo_metadata_index()

        live_calls = {"n": 0}

        def counting_live():
            live_calls["n"] += 1
            return orig_fetch_live()

        catsheets._fetch_photo_metadata_rows_live = counting_live

        rows = catsheets.get_photo_metadata_rows(ttl_sec=60)
        check("catsheets live reader parsed reordered rows", 3, len(rows))
        check("catsheets live reader mapped multi-cat labels", "1. Twix, 2. Miso", rows[1][0])
        check("catsheets live reader handled short row", "3. Mittens", rows[2][catsheets.COL_BOX_CAT_IDS])
        check("live parse ran once", 1, live_calls["n"])

        snap_data = json.loads(snap_path.read_text(encoding="utf-8"))
        expected_sig = catsheets._metadata_csv_signature()
        check("snapshot persists source CSV signature", list(expected_sig), snap_data.get("sig"))
        check("no leftover snapshot temp files", [], list(cs_dir.glob("*.tmp")))

        # Expire in-memory TTL without modifying the CSV: signature check must skip re-parse.
        catsheets._PHOTO_METADATA_ROWS_TS = 0.0
        rows_after_ttl = catsheets.get_photo_metadata_rows(ttl_sec=1)
        check("TTL expiry skips re-parse when signature is unchanged", 1, live_calls["n"])
        check("cached rows returned on unchanged signature", len(rows), len(rows_after_ttl))

        # Simulate cold start loading from disk snapshot: signature must be preserved.
        catsheets._PHOTO_METADATA_ROWS_CACHE = None
        catsheets._PHOTO_METADATA_ROWS_TS = 0.0
        catsheets._PHOTO_METADATA_ROWS_SIG = None
        loaded_rows = catsheets.get_photo_metadata_rows(ttl_sec=60)
        check("cold start loads from snapshot without live parse", 1, live_calls["n"])
        check("snapshot load preserves CSV signature", expected_sig, catsheets._PHOTO_METADATA_ROWS_SIG)
        check("snapshot rows match", len(rows), len(loaded_rows))

        # force_refresh_photo_rows_cache must short-circuit after snapshot load.
        catsheets.force_refresh_photo_rows_cache()
        check("force refresh skips unchanged CSV after snapshot load", 1, live_calls["n"])

        # Modify CSV so signature changes; snapshot must not hide the update.
        time.sleep(0.01)
        csv_path.write_text(
            line(*reordered_cs)
            + line("sn10", "1. Twix|2. Miso", "http://u/10", "first")
            + line("sn11", "3. Mittens", "http://u/11", "updated")
            + line("sn12", "4. Stove", "http://u/12", "new"),
            encoding="utf-8",
            newline="",
        )
        catsheets._PHOTO_METADATA_ROWS_CACHE = None
        catsheets._PHOTO_METADATA_ROWS_TS = 0.0
        catsheets._PHOTO_METADATA_ROWS_SIG = None
        fresh_rows = catsheets.get_photo_metadata_rows(ttl_sec=60)
        check("changed CSV bypasses stale snapshot", 2, live_calls["n"])
        check("fresh rows include new serial", 4, len(fresh_rows))

        print("\n[12] concurrent catsheets reads, refreshes, and index rebuilds")
        catsheets._fetch_photo_metadata_rows_live = orig_fetch_live
        errors: List[BaseException] = []
        stop_flag = threading.Event()

        def worker(idx: int) -> None:
            try:
                for step in range(25):
                    if stop_flag.is_set():
                        return
                    if idx % 3 == 0:
                        catsheets.force_refresh_photo_rows_cache()
                    elif idx % 3 == 1:
                        catsheets.get_photo_metadata_rows(ttl_sec=1)
                    else:
                        catsheets._get_photo_metadata_index(ttl_sec=1)
                    with catsheets._PHOTO_METADATA_CACHE_LOCK:
                        if catsheets._PHOTO_METADATA_INDEX_CACHE is not None:
                            if catsheets._PHOTO_METADATA_INDEX_TS != catsheets._PHOTO_METADATA_ROWS_TS:
                                raise AssertionError("index timestamp diverged from rows timestamp")
                    if step % 5 == 0 and idx == 0:
                        # Trigger a real signature change + atomic snapshot rewrite mid-flight.
                        os.utime(csv_path, None)
            except BaseException as exc:
                stop_flag.set()
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(worker, i) for i in range(6)]
            for fut in futs:
                fut.result()
        check("concurrent threads produced zero errors or timestamp mismatches", [], errors)
    finally:
        local_photos.metadata_csv_path = orig_meta_path_fn
        catsheets._PHOTO_METADATA_SNAPSHOT = orig_snapshot_path
        catsheets._fetch_photo_metadata_rows_live = orig_fetch_live
        (
            catsheets._PHOTO_METADATA_ROWS_CACHE,
            catsheets._PHOTO_METADATA_ROWS_TS,
            catsheets._PHOTO_METADATA_ROWS_SIG,
            catsheets._PHOTO_METADATA_INDEX_CACHE,
            catsheets._PHOTO_METADATA_INDEX_TS,
        ) = orig_cache_state
        shutil.rmtree(cs_dir, ignore_errors=True)

    print("\n[13] Discord photo lookups offload blocking work off the event loop")
    orig_local_matches = catsheets._local_photo_matches
    orig_force_refresh = catsheets.force_refresh_photo_rows_cache
    try:
        async def check_offload() -> tuple[bool, bool, bool, bool]:
            loop_tid = threading.get_ident()
            match_tids: List[int] = []
            refresh_tids: List[int] = []

            def fake_matches(_name: str):
                match_tids.append(threading.get_ident())
                return []

            def fake_refresh():
                refresh_tids.append(threading.get_ident())
                return []

            catsheets._local_photo_matches = fake_matches
            catsheets.force_refresh_photo_rows_cache = fake_refresh

            await catsheets.get_most_recent_photo("Twix")
            recent_matches_off_loop = bool(match_tids) and all(tid != loop_tid for tid in match_tids)
            recent_refresh_off_loop = bool(refresh_tids) and all(tid != loop_tid for tid in refresh_tids)

            match_tids.clear()
            refresh_tids.clear()
            await catsheets.get_recent_photo("Twix")
            random_matches_off_loop = bool(match_tids) and all(tid != loop_tid for tid in match_tids)
            random_refresh_off_loop = bool(refresh_tids) and all(tid != loop_tid for tid in refresh_tids)
            return (
                recent_matches_off_loop,
                recent_refresh_off_loop,
                random_matches_off_loop,
                random_refresh_off_loop,
            )

        r_m, r_r, rnd_m, rnd_r = asyncio.run(check_offload())
        check("get_most_recent_photo offloads _local_photo_matches", True, r_m)
        check("get_most_recent_photo offloads force_refresh_photo_rows_cache", True, r_r)
        check("get_recent_photo offloads _local_photo_matches", True, rnd_m)
        check("get_recent_photo offloads force_refresh_photo_rows_cache", True, rnd_r)
    finally:
        catsheets._local_photo_matches = orig_local_matches
        catsheets.force_refresh_photo_rows_cache = orig_force_refresh

    print("\n[14] post_save retains untouched crop index entries and schedules trailing refresh")
    orig_labeler_state = (
        labeler._PHOTO_METADATA_CACHE_REFRESH_COOLDOWN_SEC,
        labeler._photo_metadata_cache_refresh_task,
        labeler._photo_metadata_cache_refresh_next_allowed_mono,
        labeler._photo_metadata_cache_refresh_pending,
        labeler._photo_metadata_cache_refresh_pending_reason,
        labeler._photo_metadata_cache_refresh_timer_task,
        labeler.force_refresh_photo_rows_cache,
        labeler._apply_save_updates_sync,
        labeler._actor_from_request,
        labeler._photo_crop_index_cache,
        labeler._photo_crop_index_built_mono,
        labeler._manual_metadata_ref_cache,
        labeler._manual_metadata_ref_built_mono,
    )
    try:
        async def check_post_save_and_trailing() -> None:
            refreshes: List[float] = []
            refresh_gate = threading.Event()

            def fake_refresh():
                refreshes.append(time.monotonic())
                refresh_gate.wait(0.5)
                return []

            class DummyRequest:
                def __init__(self, payload: dict):
                    self._payload = payload
                    self.headers = {}

                async def json(self):
                    return self._payload

            labeler._PHOTO_METADATA_CACHE_REFRESH_COOLDOWN_SEC = 0.08
            labeler._photo_metadata_cache_refresh_task = None
            labeler._photo_metadata_cache_refresh_next_allowed_mono = 0.0
            labeler._photo_metadata_cache_refresh_pending = False
            labeler._photo_metadata_cache_refresh_pending_reason = ""
            labeler._photo_metadata_cache_refresh_timer_task = None
            labeler.force_refresh_photo_rows_cache = fake_refresh
            labeler._actor_from_request = lambda _req: ("1", "tester")
            labeler._apply_save_updates_sync = lambda updates, _actor: {
                "requested": len(updates),
                "saved": len(updates),
                "saved_serials": [int(u["serial"]) for u in updates],
                "missing_serials": [],
                "pending_unblacklist_ref_serials": [],
            }
            labeler._photo_crop_index_cache = {
                (101, 1): {"serial": 101, "crop": 1, "box": "0.1 0.1 0.2 0.2"},
                (102, 1): {"serial": 102, "crop": 1, "box": "0.2 0.2 0.2 0.2"},
                (103, 1): {"serial": 103, "crop": 1, "box": "0.3 0.3 0.2 0.2"},
            }
            labeler._photo_crop_index_built_mono = 12345.0
            labeler._manual_metadata_ref_cache = {"twix": [{"serial": 102}]}
            labeler._manual_metadata_ref_built_mono = 12345.0

            # First save hits serial 101 and starts the immediate refresh.
            resp1 = await labeler.post_save(DummyRequest({"updates": [{"serial": 101, "box_coords": "0.5 0.5 0.1 0.1"}]}))
            check("first post_save succeeds", 200, resp1.status)
            check("saved serial 101 evicted from crop index", False, (101, 1) in labeler._photo_crop_index_cache)
            check("untouched serials 102 and 103 retained", True,
                  (102, 1) in labeler._photo_crop_index_cache and (103, 1) in labeler._photo_crop_index_cache)
            check("manual metadata ref cache stays warm before refresh finishes", 12345.0,
                  labeler._manual_metadata_ref_built_mono)

            # Second save within cooldown hits serial 102 and marks trailing refresh pending.
            resp2 = await labeler.post_save(DummyRequest({"updates": [{"serial": 102, "box_coords": "0.4 0.4 0.1 0.1"}]}))
            check("second post_save succeeds", 200, resp2.status)
            check("saved serial 102 evicted from crop index", False, (102, 1) in labeler._photo_crop_index_cache)
            check("untouched serial 103 still retained", True, (103, 1) in labeler._photo_crop_index_cache)
            check("trailing refresh flagged pending", True, labeler._photo_metadata_cache_refresh_pending)

            # Let both the immediate and trailing refreshes complete.
            refresh_gate.set()
            deadline = time.monotonic() + 2.0
            while len(refreshes) < 2 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            # Wait for the trailing task itself to settle.
            while (
                (labeler._photo_metadata_cache_refresh_task is not None
                 and not labeler._photo_metadata_cache_refresh_task.done())
                or (labeler._photo_metadata_cache_refresh_timer_task is not None
                    and not labeler._photo_metadata_cache_refresh_timer_task.done())
            ) and time.monotonic() < deadline:
                await asyncio.sleep(0.01)

            check("two rapid saves run immediate + trailing refresh", 2, len(refreshes))
            check("pending flag cleared after trailing refresh", False, labeler._photo_metadata_cache_refresh_pending)
            check("reference caches marked stale after fresh rows load", (0.0, 0.0),
                  (labeler._manual_metadata_ref_built_mono, labeler._photo_crop_index_built_mono))

        asyncio.run(check_post_save_and_trailing())
    finally:
        (
            labeler._PHOTO_METADATA_CACHE_REFRESH_COOLDOWN_SEC,
            labeler._photo_metadata_cache_refresh_task,
            labeler._photo_metadata_cache_refresh_next_allowed_mono,
            labeler._photo_metadata_cache_refresh_pending,
            labeler._photo_metadata_cache_refresh_pending_reason,
            labeler._photo_metadata_cache_refresh_timer_task,
            labeler.force_refresh_photo_rows_cache,
            labeler._apply_save_updates_sync,
            labeler._actor_from_request,
            labeler._photo_crop_index_cache,
            labeler._photo_crop_index_built_mono,
            labeler._manual_metadata_ref_cache,
            labeler._manual_metadata_ref_built_mono,
        ) = orig_labeler_state

    print("\n[15] local_photos metadata CSV signature cache and write invalidation")
    import csv as _csv

    cache_dir = Path(tempfile.mkdtemp(prefix="photocsv_sigcache_"))
    orig_meta_path_fn2 = local_photos.metadata_csv_path
    orig_photo_root_fn = local_photos.photo_root
    orig_csv_reader = _csv.reader
    orig_refresh_consumers = local_photos._refresh_photo_metadata_consumers
    try:
        cached_csv = cache_dir / "metadata.csv"
        cached_csv.write_text(
            canonical + line("http://u/1", "2026-01-01T00:00:00Z", "1", "2", "3", "4", "sn1", "", "Miso", "aj", "first"),
            encoding="utf-8",
            newline="",
        )
        local_photos.metadata_csv_path = lambda: cached_csv
        local_photos.photo_root = lambda: cache_dir
        local_photos._refresh_photo_metadata_consumers = lambda: None
        with local_photos._METADATA_FILE_LOCK:
            local_photos._invalidate_metadata_cache_locked()

        parses = {"n": 0}

        def counting_reader(*args, **kwargs):
            parses["n"] += 1
            return orig_csv_reader(*args, **kwargs)

        _csv.reader = counting_reader
        rows1 = local_photos.read_metadata_rows()
        rows2 = local_photos.read_metadata_rows()
        table1 = local_photos.read_metadata_table()
        check("unchanged CSV parses once across repeated rows/table reads", 1, parses["n"])
        check("repeated reads return identical rows", rows1, rows2)
        check("table agrees with cached rows", 2, len(table1))

        # Mutating returned dicts/lists must not corrupt the in-memory cache.
        rows1[0]["Comments"] = "mutated-in-place"
        table1[1][0] = "mutated-table-cell"
        rows3 = local_photos.read_metadata_rows()
        check("cached rows are isolated from caller dict mutation", "first", rows3[0]["Comments"])
        check("cached rows are isolated from caller table mutation", "http://u/1", rows3[0]["Discord URL"])
        check("isolated reads still hit cache", 1, parses["n"])

        # Append invalidates cache immediately.
        local_photos._append_metadata_row(
            cached_csv,
            local_photos._build_metadata_row(
                discord_url="http://u/2",
                timestamp="2026-01-02T00:00:00Z",
                author_id="1",
                channel="2",
                guild_id="3",
                message_id="5",
                serial_token="sn2",
            ),
        )
        rows4 = local_photos.read_metadata_rows()
        check("append invalidates cache and triggers one re-parse", 2, parses["n"])
        check("append exposes new row", 2, len(rows4))
        check("appended serial is present", "sn2", rows4[1]["Serial Number"])

        # Same-length rewrite (rename_metadata_cat_labels -> _write_metadata_rows_locked)
        # invalidates cache immediately even if mtime tick and byte size match.
        rename_res = local_photos.rename_metadata_cat_labels({"Miso": "Twix"})
        check("rename_metadata_cat_labels updated row", 1, rename_res["rows_changed"])
        rows5 = local_photos.read_metadata_rows()
        check("rewrite invalidates cache and returns renamed label", "Twix", rows5[0]["Box Cat IDs"])
        parses_after_rename = parses["n"]
        local_photos.read_metadata_rows()
        check("subsequent read after rewrite hits cache", parses_after_rename, parses["n"])

        # _rewrite_metadata_rows invalidates cache immediately.
        def mutate_comment(row: dict) -> None:
            row["Comments"] = "second"

        local_photos._rewrite_metadata_rows(cached_csv, mutate_comment, target_serials={1})
        rows6 = local_photos.read_metadata_rows()
        check("_rewrite_metadata_rows invalidates cache", "second", rows6[0]["Comments"])
    finally:
        _csv.reader = orig_csv_reader
        local_photos.metadata_csv_path = orig_meta_path_fn2
        local_photos.photo_root = orig_photo_root_fn
        local_photos._refresh_photo_metadata_consumers = orig_refresh_consumers
        with local_photos._METADATA_FILE_LOCK:
            local_photos._invalidate_metadata_cache_locked()
        shutil.rmtree(cache_dir, ignore_errors=True)

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} failure(s).")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
