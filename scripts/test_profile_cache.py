"""Cat profile parsing regression: CatDatabase rows in, profiles out.

The live sheet read and the CSV snapshot share one parser
(profile_cache._profiles_from_rows) instead of two copies of the same
header-matching and row-unpacking. The sheet's column order and header
spellings have both changed over time, so this test pins how columns are
located, what a missing column produces, and that both entry points agree.

Run: python scripts/test_profile_cache.py
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

#Sends this process's machine log to a scratch directory, so the test does
#not write records into the corpus the real logs are analysed from.
import _test_support  # noqa: F401

from tomcat.services import profile_cache as pc

FAILURES: List[str] = []

FIELDS = [
    "actual_name", "image_url", "location", "physical_description", "behavior",
    "birthday_estimate", "tnrd", "tnr_date", "sex", "nicknames", "comments",
    "last_seen_date", "last_seen_time", "last_seen_by",
]


def check(label: str, expected, actual) -> None:
    if expected == actual:
        print(f"  PASS {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}\n       expected {expected!r}\n       got      {actual!r}")


CANONICAL_HEADER = [
    "Full Legal Name", "Image URL", "Location", "Physical Description", "Behavior",
    "Birthday Estimate", "TNRd", "TNR Date", "Sex", "Common Nicknames", "Comments",
    "Last Seen Date", "Last Seen Time", "Last Seen By",
]


def main() -> int:
    print("=" * 70)
    print("cat profile parsing regression tests")
    print("=" * 70)

    print("\n[1] the canonical layout maps every column")
    rows = [CANONICAL_HEADER, [
        "1. Microwave", "http://x/1.jpg", "West Hall", "tuxedo", "friendly",
        "2019", "Yes", "2020-01-01", "M", "Mike, Micro", "none",
        "2026-09-01", "18:00", "aj",
    ]]
    profiles = pc._profiles_from_rows(rows)
    check("keyed by normalized name", ["microwave"], list(profiles))
    check("field order preserved", FIELDS, list(profiles["microwave"]))
    check("actual_name keeps the sheet's numbering", "1. Microwave",
          profiles["microwave"]["actual_name"])
    check("nicknames read through", "Mike, Micro", profiles["microwave"]["nicknames"])

    print("\n[2] columns are found by header, not position")
    rows = [
        ["Nicknames", "Full Name", "Notes", "Mystery", "Link of Most Recent Image", "Birthday"],
        ["Panini", "3. Paquini", "a note", "?", "http://x/3.jpg", "2018"],
    ]
    profiles = pc._profiles_from_rows(rows)
    check("alternate spellings resolve",
          {"nicknames": "Panini", "comments": "a note",
           "image_url": "http://x/3.jpg", "birthday_estimate": "2018"},
          {k: profiles["paquini"][k]
           for k in ("nicknames", "comments", "image_url", "birthday_estimate")})
    check("columns with no header read as None", None, profiles["paquini"]["location"])

    print("\n[3] an unrecognizable name header falls back to the first column")
    profiles = pc._profiles_from_rows([["Whatever", "Location"], ["5. Eraser", "Lot 50"]])
    check("first column used as the name", ["eraser"], list(profiles))
    check("other columns still map", "Lot 50", profiles["eraser"]["location"])

    print("\n[4] short and empty rows")
    profiles = pc._profiles_from_rows([
        ["Full Name", "Image URL", "Location", "Sex"],
        ["7. Alaska"],
        ["8. Laufey", "http://x/8.jpg"],
        ["", "orphan", "", ""],
        ["   ", "blank name", "", ""],
    ])
    check("rows without a name are dropped", ["alaska", "laufey"], list(profiles))
    check("missing trailing cells read as None",
          [None, None, None],
          [profiles["alaska"][k] for k in ("image_url", "location", "sex")])
    check("present cells still read", "http://x/8.jpg", profiles["laufey"]["image_url"])

    print("\n[5] nothing to parse")
    check("no rows", {}, pc._profiles_from_rows([]))
    check("header only", {}, pc._profiles_from_rows([CANONICAL_HEADER]))
    check("one empty line", {}, pc._profiles_from_rows([[]]))

    print("\n[6] the CSV snapshot goes through the same parser")
    tmp = Path(tempfile.mkdtemp(prefix="tomcat-profiles-"))
    good = tmp / "cat.csv"
    with good.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CANONICAL_HEADER)
        writer.writerow(["2. Twix", "http://x/2.jpg", "HOP", "tabby", "shy",
                         "2021", "No", "", "F", "", "", "", "", ""])
    pc._readable_catabase_csv_paths = lambda: [str(tmp / "missing.csv"), str(good)]
    pc._CACHE, pc._TS = {}, 0.0
    pc._load_from_csv()
    check("a missing path is skipped for the next one", ["twix"], list(pc._CACHE))
    check("CSV matches the sheet parser",
          pc._profiles_from_rows([CANONICAL_HEADER,
                                  ["2. Twix", "http://x/2.jpg", "HOP", "tabby", "shy",
                                   "2021", "No", "", "F", "", "", "", "", ""]]),
          pc._CACHE)
    check("timestamp set", True, pc._TS > 0)

    print("\n[7] a sheet refresh populates the cache and its snapshots")
    workdir = tempfile.mkdtemp(prefix="tomcat-profiles-run-")
    os.chdir(workdir)
    sheet_rows = [CANONICAL_HEADER,
                  ["1. Microwave"] + [""] * 13,
                  ["2. Twix"] + [""] * 13]

    class FakeWorksheet:
        def get_all_values(self):
            return sheet_rows

    class FakeBook:
        def worksheet(self, _name):
            return FakeWorksheet()

    class FakeClient:
        def open_by_key(self, _key):
            return FakeBook()

    pc.sheets_client = lambda: FakeClient()
    pc.settings.sheet_catabase_id = "fake-sheet"
    pc._sync_metadata_names_from_catabase_rows = lambda rows: {}
    pc._CACHE, pc._TS, pc._COUNT = {}, 0.0, 0
    count = pc.refresh_sync()
    check("returns the profile count", 2, count)
    check("cache holds both cats", ["microwave", "twix"], sorted(pc._CACHE))
    check("json snapshot written", True, Path(pc._snapshot_path()).exists())
    check("csv snapshot written", True, Path(pc._preferred_catabase_csv_path()).exists())
    with open(pc._preferred_catabase_csv_path(), encoding="utf-8", newline="") as handle:
        check("csv snapshot keeps every column", sheet_rows, list(csv.reader(handle)))

    print("\n[8] the generation token moves only when the cache is replaced")
    before = pc.generation()
    check("a read does not move it", before, pc.generation())
    pc._set_cache({"x": {"actual_name": "x"}}, 1.0)
    check("a swap moves it", before + 1, pc.generation())
    check("and the cache changed with it", {"x": {"actual_name": "x"}}, pc._CACHE)

    print("\n[9] a sheet with no usable rows leaves the cache alone")
    sheet_rows = [CANONICAL_HEADER]
    pc._CACHE = {"kept": {"actual_name": "kept"}}
    check("header-only sheet returns 0", 0, pc.refresh_sync())
    check("cache untouched", {"kept": {"actual_name": "kept"}}, pc._CACHE)
    pc.settings.sheet_catabase_id = None
    check("no sheet id configured returns 0", 0, pc.refresh_sync())

    print("\n[10] concurrent refresh_sync calls coalesce into one Sheets RPC (singleflight)")
    sf_dir = tempfile.mkdtemp(prefix="tomcat-profiles-sf-")
    orig_cwd = os.getcwd()
    os.chdir(sf_dir)
    rpc_calls = {"n": 0}
    rpc_started = threading.Event()
    rpc_release = threading.Event()
    sf_rows = [
        CANONICAL_HEADER,
        ["1. Microwave"] + [""] * 13,
        ["2. Twix"] + [""] * 13,
    ]

    class BlockingWorksheet:
        def get_all_values(self):
            rpc_calls["n"] += 1
            rpc_started.set()
            rpc_release.wait(timeout=3.0)
            return sf_rows

    class BlockingBook:
        def worksheet(self, _name):
            return BlockingWorksheet()

    class BlockingClient:
        def open_by_key(self, _key):
            return BlockingBook()

    pc.sheets_client = lambda: BlockingClient()
    pc.settings.sheet_catabase_id = "fake-sheet"
    pc._CACHE, pc._TS, pc._COUNT, pc._LAST_REFRESH_ERROR_MONO = {}, 0.0, 0, 0.0
    results: List[int] = []
    results_lock = threading.Lock()

    def _call_refresh() -> None:
        c = pc.refresh_sync()
        with results_lock:
            results.append(c)

    threads = [threading.Thread(target=_call_refresh) for _ in range(8)]
    for t in threads:
        t.start()
    check("leader reached Sheets RPC", True, rpc_started.wait(timeout=2.0))
    # Give follower threads a moment to join the in-flight refresh.
    time.sleep(0.05)
    rpc_release.set()
    for t in threads:
        t.join(timeout=3.0)
    check("singleflight executes exactly one get_all_values RPC", 1, rpc_calls["n"])
    check("all concurrent callers receive the shared count", [2] * 8, results)
    check("cache populated after singleflight", ["microwave", "twix"], sorted(pc._CACHE))

    print("\n[11] Sheets errors preserve cache, generation, and cooldown avoids double refresh")
    err_calls = {"n": 0}

    class FailingWorksheet:
        def get_all_values(self):
            err_calls["n"] += 1
            raise RuntimeError("simulated Google Sheets outage")

    class FailingBook:
        def worksheet(self, _name):
            return FailingWorksheet()

    class FailingClient:
        def open_by_key(self, _key):
            return FailingBook()

    pc.sheets_client = lambda: FailingClient()
    pc.settings.sheet_catabase_id = "fake-sheet"
    pc._LAST_REFRESH_ERROR_MONO = 0.0
    pc._set_cache({"microwave": {"actual_name": "1. Microwave"}}, 1.0)
    gen_before = pc.generation()
    check("failed refresh_sync returns 0", 0, pc.refresh_sync())
    check("existing cache preserved on error", ["microwave"], list(pc._CACHE))
    check("generation unchanged on error", gen_before, pc.generation())
    check("failure cooldown is active", True, pc._in_failure_cooldown())
    names_after_err = pc.all_actual_names()
    check("all_actual_names still returns cached names", ["1. Microwave"], names_after_err)
    check("all_actual_names does not trigger a second refresh during cooldown", 1, err_calls["n"])

    print("\n[12] snapshot writes use atomic temp files in cache/catabase and clean up on error")
    atomic_dir = tempfile.mkdtemp(prefix="tomcat-profiles-atomic-")
    os.chdir(atomic_dir)
    pc.sheets_client = lambda: FakeClient()
    sheet_rows = [
        CANONICAL_HEADER,
        ["1. Microwave"] + [""] * 13,
        ["2. Twix"] + [""] * 13,
    ]
    pc._LAST_REFRESH_ERROR_MONO = 0.0
    replace_calls: List[tuple[str, str]] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replace_calls.append((str(src), str(dst)))
        return real_replace(src, dst)

    try:
        pc.os.replace = spy_replace
        check("atomic refresh succeeds", 2, pc.refresh_sync())
    finally:
        pc.os.replace = real_replace

    catabase_dir = Path("cache") / "catabase"
    check("os.replace called for json and csv snapshots", 2, len(replace_calls))
    check(
        "temp files created in cache/catabase with .tmp suffix",
        True,
        all(
            Path(src).parent.resolve() == catabase_dir.resolve() and src.endswith(".tmp")
            for src, _dst in replace_calls
        ),
    )
    check(
        "no leftover temp files after atomic write",
        [],
        [p.name for p in catabase_dir.glob("*.tmp")],
    )

    json_before = Path(pc._snapshot_path()).read_bytes()
    csv_before = Path(pc._preferred_catabase_csv_path()).read_bytes()

    def failing_replace(_src, _dst):
        raise OSError("simulated replace failure")

    try:
        pc.os.replace = failing_replace
        pc._save_snapshot({"broken": {"actual_name": "99. Broken"}})
        pc._save_csv_snapshot([CANONICAL_HEADER, ["99. Broken"] + [""] * 13])
    finally:
        pc.os.replace = real_replace

    check("existing json snapshot intact after replace error", json_before, Path(pc._snapshot_path()).read_bytes())
    check("existing csv snapshot intact after replace error", csv_before, Path(pc._preferred_catabase_csv_path()).read_bytes())
    check(
        "temp files cleaned up after replace error",
        [],
        [p.name for p in catabase_dir.glob("*.tmp")],
    )

    print("\n[13] labeler _load_profile_catalog serves warm cache immediately and refreshes in background")
    from tomcat.handlers import labeler

    orig_v_get_all_cats = labeler.V.get_all_cats
    orig_readable_csv = pc._readable_catabase_csv_paths
    try:
        labeler.V.get_all_cats = lambda: []
        swr_dir = tempfile.mkdtemp(prefix="tomcat-profiles-swr-")
        os.chdir(swr_dir)
        pc._readable_catabase_csv_paths = lambda: [pc._CATABASE_CSV_PATH]
        pc._LAST_REFRESH_ERROR_MONO = 0.0
        pc._set_cache({"microwave": {"actual_name": "1. Microwave"}}, 1.0)
        labeler._profile_catalog_cache = None
        labeler._profile_refresh_mono = time.monotonic() - (labeler._PROFILE_REFRESH_MIN_SEC + 10)
        labeler._profile_refresh_in_flight = False

        bg_calls = {"n": 0}
        bg_started = threading.Event()
        bg_release = threading.Event()
        bg_rows = [
            CANONICAL_HEADER,
            ["1. Microwave"] + [""] * 13,
            ["2. Twix"] + [""] * 13,
        ]

        class SwrWorksheet:
            def get_all_values(self):
                bg_calls["n"] += 1
                bg_started.set()
                bg_release.wait(timeout=3.0)
                return bg_rows

        class SwrBook:
            def worksheet(self, _name):
                return SwrWorksheet()

        class SwrClient:
            def open_by_key(self, _key):
                return SwrBook()

        pc.sheets_client = lambda: SwrClient()
        pc.settings.sheet_catabase_id = "fake-sheet"

        gen_before_swr = pc.generation()
        t0 = time.monotonic()
        swr_results: List[List[str]] = []
        swr_lock = threading.Lock()

        def _load_once() -> None:
            _alias, ordered, _by_key = labeler._load_profile_catalog()
            with swr_lock:
                swr_results.append([row["name"] for row in ordered])

        swr_threads = [threading.Thread(target=_load_once) for _ in range(6)]
        for t in swr_threads:
            t.start()
        for t in swr_threads:
            t.join(timeout=2.0)
        elapsed = time.monotonic() - t0

        check("warm concurrent _load_profile_catalog returns non-blockingly", True, elapsed < 0.5)
        check("all warm callers get cached profiles immediately", [["Microwave"]] * 6, swr_results)
        check("background refresh started", True, bg_started.wait(timeout=2.0))
        check("at most one background Sheets RPC triggered", 1, bg_calls["n"])

        bg_release.set()
        deadline = time.monotonic() + 2.0
        while (labeler._profile_refresh_in_flight or pc.generation() == gen_before_swr) and time.monotonic() < deadline:
            time.sleep(0.01)

        _alias, ordered_after, _by_key = labeler._load_profile_catalog()
        check(
            "subsequent request sees refreshed profiles",
            ["Microwave", "Twix"],
            [row["name"] for row in ordered_after],
        )
        check("no extra Sheets RPC within refresh window", 1, bg_calls["n"])

        # Simulate a Sheets error during a warm refresh window: catalog stays intact and no second RPC fires.
        err_calls["n"] = 0
        pc.sheets_client = lambda: FailingClient()
        pc._LAST_REFRESH_ERROR_MONO = 0.0
        gen_before_err_catalog = pc.generation()
        labeler._profile_refresh_mono = time.monotonic() - (labeler._PROFILE_REFRESH_MIN_SEC + 10)
        _alias, ordered_err, _by_key = labeler._load_profile_catalog()
        deadline = time.monotonic() + 2.0
        while labeler._profile_refresh_in_flight and time.monotonic() < deadline:
            time.sleep(0.01)
        _alias, ordered_err2, _by_key = labeler._load_profile_catalog()
        check("warm catalog preserved on background Sheets error", ["Microwave", "Twix"], [row["name"] for row in ordered_err])
        check("subsequent catalog read still preserved", ["Microwave", "Twix"], [row["name"] for row in ordered_err2])
        check("generation unchanged after background Sheets error", gen_before_err_catalog, pc.generation())
        check("failed background refresh does not trigger a second RPC", 1, err_calls["n"])

        # Cold start: empty memory and no disk snapshots -> wait on singleflight refresh.
        cold_dir = tempfile.mkdtemp(prefix="tomcat-profiles-cold-")
        os.chdir(cold_dir)
        pc._CACHE, pc._TS, pc._COUNT, pc._LAST_REFRESH_ERROR_MONO = {}, 0.0, 0, 0.0
        labeler._profile_catalog_cache = None
        labeler._profile_refresh_mono = 0.0
        labeler._profile_refresh_in_flight = False
        bg_calls["n"] = 0
        bg_started.clear()
        bg_release.clear()
        pc.sheets_client = lambda: SwrClient()

        cold_results: List[List[str]] = []
        cold_lock = threading.Lock()

        def _cold_load() -> None:
            _alias, ordered, _by_key = labeler._load_profile_catalog()
            with cold_lock:
                cold_results.append([row["name"] for row in ordered])

        cold_threads = [threading.Thread(target=_cold_load) for _ in range(4)]
        for t in cold_threads:
            t.start()
        check("cold start started Sheets RPC", True, bg_started.wait(timeout=2.0))
        time.sleep(0.05)
        bg_release.set()
        for t in cold_threads:
            t.join(timeout=3.0)
        check("cold start executes exactly one singleflight RPC", 1, bg_calls["n"])
        check(
            "all cold-start callers receive loaded CatDatabase profiles",
            [["Microwave", "Twix"]] * 4,
            cold_results,
        )
    finally:
        labeler.V.get_all_cats = orig_v_get_all_cats
        pc._readable_catabase_csv_paths = orig_readable_csv
        os.chdir(orig_cwd)

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} failure(s).")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
