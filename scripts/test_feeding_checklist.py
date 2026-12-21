"""Feeding checklist cache and API regression tests.

Covers the stat-cached feeding checklist store in tomcat/handlers/feeding.py
and the checklist HTTP endpoints in tomcat/main.py:

  * repeated reads hit the in-memory cache without re-reading disk
  * set_feeding_day_status updates the cache immediately without in-place
    mutation, so follow-up snapshots need zero extra disk reads
  * get_feeding_snapshot performs a direct lookup when date_from == date_to
  * external file modification or deletion reloads cleanly after the stat
    interval elapses
  * legacy JSON migration writes NDJSON and refreshes the cache stamp
  * failed writes (OSError before replace) leave the in-memory cache and
    on-disk file untouched, with no leftover .tmp file
  * GET and POST /api/feeding/checklist set Cache-Control: no-store, no-cache,
    must-revalidate and POST does not double-read disk

Run: python scripts/test_feeding_checklist.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Sends this process's machine log to a scratch directory, so the test does
# not write records into the corpus the real logs are analysed from.
import _test_support  # noqa: F401

from aiohttp.test_utils import TestClient, TestServer

from tomcat import main as tomcat_main
from tomcat.handlers import feeding

FAILURES: List[str] = []


def check(label: str, expected, actual) -> None:
    if expected == actual:
        print(f"  PASS {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}\n       expected {expected!r}\n       got      {actual!r}")


def _reset_checklist_cache() -> None:
    feeding._CHECKLIST_CACHE = None
    feeding._CHECKLIST_CACHE_STAMP = None
    feeding._CHECKLIST_CACHE_CHECKED_MONO = float("-inf")


def _write_ndjson(path: Path, stations: List[str], days: Dict[str, Dict[str, bool]], meta: Optional[dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        if stations:
            handle.write(json.dumps({"stations": stations}, separators=(",", ":")) + "\n")
        for iso in sorted(days.keys()):
            handle.write(json.dumps({"date": iso, "status": days[iso]}, separators=(",", ":")) + "\n")
        handle.write(json.dumps({"meta": meta or {}}, separators=(",", ":")) + "\n")


class _FakeBot:
    def __init__(self) -> None:
        self.guilds: List[Any] = []

    def get_channel(self, _cid):
        return None

    def get_guild(self, _gid):
        return None

    def get_user(self, _uid):
        return None


def _make_test_app():
    app = tomcat_main._build_web_app(_FakeBot())
    app.on_startup.clear()
    app.on_cleanup.clear()
    return app


async def _run_tests() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="tomcat-feeding-checklist-"))

    real_path = feeding.FEEDING_CHECKLIST_PATH
    real_legacy = feeding.FEEDING_CHECKLIST_PATH_LEGACY
    real_station_names = feeding.station_names
    real_canonical = feeding._canonical_station
    real_read_ndjson = feeding._read_checklist_ndjson
    real_req_perm = tomcat_main._require_permissions
    real_req_csrf = tomcat_main._require_csrf

    read_calls = 0

    def counting_read(path: Path) -> dict:
        nonlocal read_calls
        read_calls += 1
        return real_read_ndjson(path)

    try:
        feeding.FEEDING_CHECKLIST_PATH = tmp / "feeding_checklist.ndjson"
        feeding.FEEDING_CHECKLIST_PATH_LEGACY = tmp / "feeding_checklist.json"
        feeding.station_names = lambda _effective=None: ["Alpha", "Beta", "Gamma"]
        feeding._canonical_station = lambda s: (s or "").strip() or None
        feeding._read_checklist_ndjson = counting_read
        _reset_checklist_cache()

        print("=" * 70)
        print("feeding checklist cache and API regression tests")
        print("=" * 70)

        print("\n[1] empty store returns empty snapshot without error")
        snap = feeding.get_feeding_snapshot()
        check("stations come from authoritative list", ["Alpha", "Beta", "Gamma"], snap["stations"])
        check("no days recorded", {}, snap["days"])
        check("updated_at is None", None, snap["meta"]["updated_at"])
        check("missing file causes zero ndjson reads", 0, read_calls)

        print("\n[2] repeated reads hit the in-memory cache")
        _write_ndjson(
            feeding.FEEDING_CHECKLIST_PATH,
            ["Alpha", "Beta"],
            {
                "2026-05-01": {"Alpha": True, "Beta": False},
                "2026-05-02": {"Alpha": False, "Beta": True},
            },
            {"updated_at": "2026-05-02T08:00:00"},
        )
        _reset_checklist_cache()
        read_calls = 0
        first = feeding.get_feeding_snapshot()
        second = feeding.get_feeding_snapshot()
        third = feeding.get_feeding_snapshot("2026-05-01", "2026-05-02")
        check("initial cold read parses file once", 1, read_calls)
        check("second snapshot equals first", first, second)
        check("range snapshot has both days", ["2026-05-01", "2026-05-02"], sorted(third["days"].keys()))
        # Even after stat interval expires, unchanged (mtime, size) still avoids re-reading.
        feeding._CHECKLIST_CACHE_CHECKED_MONO = float("-inf")
        fourth = feeding.get_feeding_snapshot()
        check("unchanged stat after interval still avoids re-read", 1, read_calls)
        check("snapshot matches after stat check", first, fourth)

        print("\n[3] single-day lookup in get_feeding_snapshot")
        single = feeding.get_feeding_snapshot("2026-05-01", "2026-05-01")
        check("single-day returns only requested date", ["2026-05-01"], list(single["days"].keys()))
        check(
            "single-day normalizes all known stations",
            {"Alpha": True, "Beta": False, "Gamma": False},
            single["days"]["2026-05-01"],
        )
        missing_single = feeding.get_feeding_snapshot("2026-05-09", "2026-05-09")
        check("missing single-day returns empty days dict", {}, missing_single["days"])
        check("single-day lookups cause no disk reads", 1, read_calls)

        print("\n[4] set_feeding_day_status updates cache immediately without extra disk read")
        res = await feeding.set_feeding_day_status("2026-05-03", {"Alpha": True, "Gamma": True})
        check(
            "return shape matches expected day map",
            {"2026-05-03": {"Alpha": True, "Beta": False, "Gamma": True}},
            res,
        )
        after_write = feeding.get_feeding_snapshot("2026-05-03", "2026-05-03")
        check(
            "follow-up snapshot sees new day immediately",
            {"Alpha": True, "Beta": False, "Gamma": True},
            after_write["days"].get("2026-05-03"),
        )
        check("no disk re-read after write", 1, read_calls)

        print("\n[5] external file modification and removal reload after stat interval")
        _write_ndjson(
            feeding.FEEDING_CHECKLIST_PATH,
            ["Alpha", "Beta", "Gamma"],
            {"2026-05-04": {"Alpha": True, "Beta": True, "Gamma": True}},
            {"updated_at": "2026-05-04T09:00:00"},
        )
        # Bump mtime explicitly so fast filesystems with coarse mtime still differ.
        st = feeding.FEEDING_CHECKLIST_PATH.stat()
        os.utime(feeding.FEEDING_CHECKLIST_PATH, (st.st_atime + 5.0, st.st_mtime + 5.0))
        feeding._CHECKLIST_CACHE_CHECKED_MONO = float("-inf")
        reloaded = feeding.get_feeding_snapshot("2026-05-04", "2026-05-04")
        check("external edit triggers one reload", 2, read_calls)
        check(
            "external edit content is visible",
            {"Alpha": True, "Beta": True, "Gamma": True},
            reloaded["days"].get("2026-05-04"),
        )

        # External removal returns empty state cleanly after stat interval.
        feeding.FEEDING_CHECKLIST_PATH.unlink()
        feeding._CHECKLIST_CACHE_CHECKED_MONO = float("-inf")
        removed = feeding.get_feeding_snapshot()
        check("removed file returns empty days", {}, removed["days"])
        check("removed file clears updated_at", None, removed["meta"]["updated_at"])
        check("removed file did not call ndjson reader", 2, read_calls)

        print("\n[6] legacy JSON migration writes NDJSON and refreshes cache stamp")
        tmp_legacy = Path(tempfile.mkdtemp(prefix="tomcat-feeding-legacy-"))
        feeding.FEEDING_CHECKLIST_PATH = tmp_legacy / "feeding_checklist.ndjson"
        feeding.FEEDING_CHECKLIST_PATH_LEGACY = tmp_legacy / "feeding_checklist.json"
        feeding.FEEDING_CHECKLIST_PATH_LEGACY.write_text(
            json.dumps({
                "stations": ["Alpha", "Beta"],
                "days": {"2026-04-01": {"Alpha": True}},
                "meta": {"updated_at": "2026-04-01T10:00:00"},
            }),
            encoding="utf-8",
        )
        _reset_checklist_cache()
        read_calls = 0
        migrated = feeding.get_feeding_snapshot("2026-04-01", "2026-04-01")
        check("legacy ndjson file created", True, feeding.FEEDING_CHECKLIST_PATH.exists())
        check(
            "migrated day is readable",
            {"Alpha": True, "Beta": False, "Gamma": False},
            migrated["days"].get("2026-04-01"),
        )
        check("cache stamp matches migrated ndjson", feeding._checklist_file_stamp(feeding.FEEDING_CHECKLIST_PATH), feeding._CHECKLIST_CACHE_STAMP)
        # Next read (even after stat interval) hits cache without reading disk again.
        feeding._CHECKLIST_CACHE_CHECKED_MONO = float("-inf")
        migrated_again = feeding.get_feeding_snapshot("2026-04-01", "2026-04-01")
        check("post-migration read hits cache", 0, read_calls)
        check("post-migration snapshot identical", migrated, migrated_again)

        print("\n[7] failed write leaves cache and disk untouched")
        before_cache_days = {k: dict(v) for k, v in feeding._CHECKLIST_CACHE["days"].items()}
        before_updated_at = feeding._CHECKLIST_CACHE["meta"].get("updated_at")
        before_disk = feeding.FEEDING_CHECKLIST_PATH.read_text(encoding="utf-8")

        def fail_replace(self_path, _target):
            raise OSError("simulated disk full")

        with patch.object(Path, "replace", fail_replace):
            failed = False
            try:
                await feeding.set_feeding_day_status("2026-04-01", {"Beta": True})
            except OSError:
                failed = True
        check("OSError propagated from set_feeding_day_status", True, failed)
        check("cached days untouched after failed write", before_cache_days, feeding._CHECKLIST_CACHE["days"])
        check("cached updated_at untouched after failed write", before_updated_at, feeding._CHECKLIST_CACHE["meta"].get("updated_at"))
        check("disk file untouched after failed write", before_disk, feeding.FEEDING_CHECKLIST_PATH.read_text(encoding="utf-8"))
        tmp_file = feeding.FEEDING_CHECKLIST_PATH.with_name(feeding.FEEDING_CHECKLIST_PATH.name + ".tmp")
        check("no leftover .tmp file after failed write", False, tmp_file.exists())

        print("\n[8] HTTP endpoints set Cache-Control and POST reuses warm cache")
        session = {
            "user_id": "100",
            "username": "Officer",
            "permissions": {"is_officer": True, "can_view": True, "can_edit": True},
        }

        async def fake_require_permissions(_req, *, require_view=False, require_edit=False):
            return session, None

        def fake_require_csrf(_req, _session):
            return None

        tomcat_main._require_permissions = fake_require_permissions
        tomcat_main._require_csrf = fake_require_csrf

        read_calls = 0
        app = _make_test_app()
        async with TestClient(TestServer(app)) as client:
            get_resp = await client.get("/api/feeding/checklist?from=2026-04-01&to=2026-04-01")
            check("GET status 200", 200, get_resp.status)
            check(
                "GET Cache-Control header",
                "no-store, no-cache, must-revalidate",
                get_resp.headers.get("Cache-Control"),
            )
            get_body = await get_resp.json()
            check(
                "GET body has migrated day",
                {"Alpha": True, "Beta": False, "Gamma": False},
                get_body["days"].get("2026-04-01"),
            )
            check("GET used warm cache (0 disk reads)", 0, read_calls)

            # Force a cold POST to confirm it reads at most once, not twice.
            _reset_checklist_cache()
            read_calls = 0
            post_resp = await client.post(
                "/api/feeding/checklist",
                json={"date": "2026-04-02", "status": {"Beta": True}},
            )
            check("POST status 200", 200, post_resp.status)
            check(
                "POST Cache-Control header",
                "no-store, no-cache, must-revalidate",
                post_resp.headers.get("Cache-Control"),
            )
            post_body = await post_resp.json()
            check(
                "POST response includes saved day",
                {"Alpha": False, "Beta": True, "Gamma": False},
                post_body["days"].get("2026-04-02"),
            )
            check("cold POST reads disk once (not twice)", 1, read_calls)

            # Warm POST performs zero disk reads.
            post_resp2 = await client.post(
                "/api/feeding/checklist",
                json={"date": "2026-04-02", "status": {"Gamma": True}},
            )
            check("second POST status 200", 200, post_resp2.status)
            post_body2 = await post_resp2.json()
            check(
                "second POST merges new station status",
                {"Alpha": False, "Beta": True, "Gamma": True},
                post_body2["days"].get("2026-04-02"),
            )
            check("warm POST reads disk zero times", 1, read_calls)
    finally:
        feeding.FEEDING_CHECKLIST_PATH = real_path
        feeding.FEEDING_CHECKLIST_PATH_LEGACY = real_legacy
        feeding.station_names = real_station_names
        feeding._canonical_station = real_canonical
        feeding._read_checklist_ndjson = real_read_ndjson
        tomcat_main._require_permissions = real_req_perm
        tomcat_main._require_csrf = real_req_csrf
        _reset_checklist_cache()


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
