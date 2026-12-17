"""Web substitute endpoints persistence regression tests.

Covers the shared persistence guarantees between tomcat/main.py web endpoints
and tomcat/handlers/feeding.py:

  * submit_subrequest, delete_subrequest, and claim_subs serialize under
    _SUBS_LOCK and invalidate _SUB_FILE_CACHE via shared feeding helpers
  * delete_subrequest rewrites atomically through .tmp + os.replace(), keeps
    unparseable lines verbatim, and leaves the original file intact on failure
  * claim_subs logs and returns HTTP 500 on disk write failure instead of
    swallowing the exception and returning HTTP 200
  * claim_subs scopes _load_sub_files to only the months referenced by picks
    when dates are valid, falling back to full load only when a pick has no
    parseable date
  * list_open_subs reads with copy=False (skipping _copy_sub_rows allocations)
    and resolves missing display names concurrently with bounded concurrency
  * Discord channel notifications run outside _SUBS_LOCK

Run: python scripts/test_web_subs_persistence.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _test_support  # noqa: F401

from aiohttp.test_utils import TestClient, TestServer

import tomcat.aliases as aliases

aliases._do_dyn_alias_refresh()

from tomcat import main as tomcat_main
from tomcat.handlers import feeding
from tomcat.utils import username_cache

FAILURES: List[str] = []


def check(label: str, expected, actual) -> None:
    if expected == actual:
        print(f"  PASS {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}\n       expected {expected!r}\n       got      {actual!r}")


class FakeChannel:
    def __init__(self, lock_states: List[bool]):
        self.sent: List[str] = []
        self._lock_states = lock_states

    async def send(self, content: str, **_kwargs):
        # Record whether _SUBS_LOCK is held during Discord I/O (must be False).
        self._lock_states.append(feeding._SUBS_LOCK.locked())
        self.sent.append(content)


class FakeBot:
    def __init__(self, channel: Optional[FakeChannel] = None):
        self._channel = channel
        self.guilds: List[Any] = []

    def get_channel(self, _cid):
        return self._channel

    def get_guild(self, _gid):
        return None

    def get_user(self, _uid):
        return None


def _make_test_app(bot: FakeBot):
    app = tomcat_main._build_web_app(bot)
    # Avoid background boot cache warmups or cv temp cleanup during tests.
    app.on_startup.clear()
    app.on_cleanup.clear()
    return app


async def _run_tests() -> None:
    tmp = tempfile.mkdtemp(prefix="web_subs_persist_")
    real_root = feeding.SUBS_ROOT
    real_legacy = feeding.SUBS_LEGACY_FILE
    real_req_perm = tomcat_main._require_permissions
    real_req_csrf = tomcat_main._require_csrf
    real_ch = getattr(tomcat_main.settings, "ch_feeding_team", None)

    feeding.SUBS_ROOT = Path(tmp) / "subs"
    feeding.SUBS_ROOT.mkdir(parents=True, exist_ok=True)
    feeding.SUBS_LEGACY_FILE = feeding.SUBS_ROOT / "subs.jsonl"
    feeding._SUB_FILE_CACHE.clear()
    username_cache.clear_cache()

    current_session: Dict[str, Any] = {
        "user_id": "100",
        "username": "Alice",
        "permissions": {"is_officer": False, "can_view": True, "can_edit": True},
    }

    async def fake_require_permissions(_req, *, require_view=False, require_edit=False):
        return current_session, None

    def fake_require_csrf(_req, _session):
        return None

    tomcat_main._require_permissions = fake_require_permissions
    tomcat_main._require_csrf = fake_require_csrf
    tomcat_main.settings.ch_feeding_team = 999999

    lock_states_during_discord: List[bool] = []
    channel = FakeChannel(lock_states_during_discord)
    bot = FakeBot(channel=channel)

    try:
        app = _make_test_app(bot)
        async with TestClient(TestServer(app)) as client:
            print("\n[1] submit_subrequest uses _SUBS_LOCK, _append_sub_record, and invalidates cache")
            path_may = feeding._sub_log_path_from_key("2026-05")
            # Seed an existing entry and warm cache
            feeding._append_sub_record({
                "kind": "sub_request",
                "id": "seed-1",
                "parent_id": "seed",
                "station": "West Hall",
                "stations": ["West Hall"],
                "dates": ["2026-05-10"],
                "requester": "101",
                "requester_name": "Seed",
                "assignee": None,
                "status": "requested",
                "created_at": "2026-05-01T10:00:00",
            }, "2026-05")
            feeding._read_sub_file(path_may, "2026-05")
            check("cache warmed before submit", True, path_may in feeding._SUB_FILE_CACHE)

            # Verify submit_subrequest waits for _SUBS_LOCK
            order: List[str] = []
            async def hold_lock():
                async with feeding._SUBS_LOCK:
                    order.append("lock_acquired")
                    await asyncio.sleep(0.05)
                    order.append("lock_releasing")

            async def do_submit():
                await asyncio.sleep(0.01)
                resp = await client.post("/api/subrequest", json={
                    "date": "2026-05-20",
                    "stations": ["Lot 50"],
                })
                order.append(f"submit_done_{resp.status}")
                return resp

            _, resp = await asyncio.gather(hold_lock(), do_submit())
            check("submit returns 200", 200, resp.status)
            check("submit waited for _SUBS_LOCK",
                  ["lock_acquired", "lock_releasing", "submit_done_200"], order)
            check("cache invalidated after submit", False, path_may in feeding._SUB_FILE_CACHE)
            check("Discord notify ran outside _SUBS_LOCK", False, lock_states_during_discord[-1])

            rows_may = feeding._read_sub_file(path_may, "2026-05")
            submitted = [r for r in rows_may if r.get("station") == "Lot 50"]
            check("submitted record persisted", 1, len(submitted))
            submitted_id = submitted[0]["id"]

            print("\n[2] claim_subs scopes reads to pick months and falls back when unparseable")
            # Create an unrelated historical month that should NOT be read when claiming May
            path_old = feeding._sub_log_path_from_key("2025-01")
            feeding._append_sub_record({
                "kind": "sub_request",
                "id": "old-1",
                "parent_id": "old",
                "station": "HOP",
                "stations": ["HOP"],
                "dates": ["2025-01-15"],
                "requester": "300",
                "requester_name": "Old",
                "assignee": None,
                "status": "requested",
                "created_at": "2025-01-01T10:00:00",
            }, "2025-01")

            seen_load_args: List[Dict[str, Any]] = []
            real_load = feeding._load_sub_files
            def spy_load(month_keys=None, include_legacy=True, *, copy=True):
                seen_load_args.append({"month_keys": month_keys, "copy": copy})
                return real_load(month_keys=month_keys, include_legacy=include_legacy, copy=copy)

            # Warm May cache before claim
            feeding._read_sub_file(path_may, "2026-05")
            check("May cache warmed before claim", True, path_may in feeding._SUB_FILE_CACHE)

            current_session["user_id"] = "200"
            current_session["username"] = "Bob"
            with patch.object(feeding, "_load_sub_files", side_effect=spy_load):
                resp = await client.post("/api/subs/claim", json={
                    "user_id": "200",
                    "picks": [{
                        "id": submitted_id,
                        "station": "Lot 50",
                        "date": "2026-05-20T12:00:00",
                    }],
                })
            check("claim returns 200", 200, resp.status)
            check("claim scoped month_keys to ['2026-05']",
                  [{"month_keys": ["2026-05"], "copy": False}], seen_load_args)
            check("unrelated historical month was not read into cache", False,
                  path_old in feeding._SUB_FILE_CACHE)
            check("May cache invalidated after claim", False, path_may in feeding._SUB_FILE_CACHE)

            # Unparseable pick date falls back to month_keys=None
            seen_load_args.clear()
            with patch.object(feeding, "_load_sub_files", side_effect=spy_load):
                resp = await client.post("/api/subs/claim", json={
                    "user_id": "200",
                    "picks": [{
                        "id": submitted_id,
                        "station": "Lot 50",
                        "date": "not-a-date",
                    }],
                })
            check("unparseable pick date returns 400", 400, resp.status)
            check("unparseable pick date fell back to full load",
                  [{"month_keys": None, "copy": False}], seen_load_args)

            print("\n[3] claim_subs logs and returns HTTP 500 on disk write failure")
            # Submit a fresh request to claim
            current_session["user_id"] = "100"
            resp = await client.post("/api/subrequest", json={
                "date": "2026-05-22",
                "stations": ["Lot 50"],
            })
            check("fresh request submitted", 200, resp.status)
            rows_may = feeding._read_sub_file(path_may, "2026-05")
            fresh_req = [r for r in rows_may if r.get("dates") == ["2026-05-22"]][0]

            logged_errors: List[str] = []
            def spy_log_exc(msg, *args, **kwargs):
                logged_errors.append(str(msg))

            current_session["user_id"] = "200"
            with patch.object(feeding, "_append_sub_record", side_effect=OSError("disk full")), \
                 patch.object(logging, "exception", side_effect=spy_log_exc):
                resp = await client.post("/api/subs/claim", json={
                    "user_id": "200",
                    "picks": [{
                        "id": fresh_req["id"],
                        "station": "Lot 50",
                        "date": "2026-05-22",
                    }],
                })
            check("claim write failure returns HTTP 500 (not 200)", 500, resp.status)
            check("claim write failure logged exception", True, len(logged_errors) >= 1)

            print("\n[4] delete_subrequest uses atomic write, keeps unparseable lines, and invalidates cache")
            # Inject an unparseable line into May log
            with open(path_may, "a", encoding="utf-8") as handle:
                handle.write("corrupt-line-verbatim\n")
            feeding._read_sub_file(path_may, "2026-05")
            check("May cache warmed before delete", True, path_may in feeding._SUB_FILE_CACHE)

            # Failed atomic write leaves original file intact and returns 500
            with open(path_may, "r", encoding="utf-8") as handle:
                before_fail = handle.read()
            current_session["user_id"] = "100"
            with patch.object(os, "replace", side_effect=OSError("replace failed")):
                resp = await client.post("/api/subrequest/delete", json={
                    "id": fresh_req["id"],
                    "date": "2026-05-22",
                })
            check("failed delete write returns 500", 500, resp.status)
            with open(path_may, "r", encoding="utf-8") as handle:
                check("original file intact after failed delete", before_fail, handle.read())

            # Successful delete removes target, preserves corrupt line, invalidates cache, notifies outside lock
            lock_states_during_discord.clear()
            resp = await client.post("/api/subrequest/delete", json={
                "id": fresh_req["id"],
                "date": "2026-05-22",
            })
            check("delete returns 200", 200, resp.status)
            check("May cache invalidated after delete", False, path_may in feeding._SUB_FILE_CACHE)
            check("delete Discord notify ran outside _SUBS_LOCK", [False], lock_states_during_discord)
            with open(path_may, "r", encoding="utf-8") as handle:
                remaining_text = handle.read()
            check("deleted id gone from file", False, fresh_req["id"] in remaining_text)
            check("unparseable line preserved verbatim", True, "corrupt-line-verbatim\n" in remaining_text)

            print("\n[5] list_open_subs skips _copy_sub_rows and resolves names concurrently")
            # Add several unnamed requesters so we can observe concurrent name lookups
            for idx in range(6):
                feeding._append_sub_record({
                    "kind": "sub_request",
                    "id": f"unnamed-{idx}",
                    "parent_id": f"unnamed-{idx}",
                    "station": "HOP",
                    "stations": ["HOP"],
                    "dates": [f"2026-06-0{idx + 1}"],
                    "requester": str(5000 + idx),
                    "requester_name": "",
                    "assignee": None,
                    "status": "requested",
                    "created_at": "2026-06-01T10:00:00",
                }, "2026-06")

            active = 0
            peak_active = 0
            async def slow_get_display_name(uid, _bot, *, guild_id=None):
                nonlocal active, peak_active
                active += 1
                if active > peak_active:
                    peak_active = active
                await asyncio.sleep(0.03)
                active -= 1
                return f"User-{uid}"

            copy_calls = 0
            real_copy = feeding._copy_sub_rows
            def spy_copy(rows):
                nonlocal copy_calls
                copy_calls += 1
                return real_copy(rows)

            with patch.object(feeding, "_copy_sub_rows", side_effect=spy_copy), \
                 patch.object(username_cache, "get_display_name", side_effect=slow_get_display_name):
                resp = await client.get("/api/subs/open")
                payload = await resp.json()

            check("list_open_subs returns 200", 200, resp.status)
            check("list_open_subs skipped _copy_sub_rows", 0, copy_calls)
            check("display names resolved concurrently (peak > 1)", True, peak_active > 1)
            check("display names bounded by semaphore (<= 8)", True, peak_active <= 8)
            all_items = payload["available"] + payload["upcoming_filled"] + payload["past"]
            unnamed_item = [i for i in all_items if i["id"] == "unnamed-0"][0]
            check("resolved requester name populated", "User-5000", unnamed_item["requester_name"])

            print("\n[6] _claim_month_keys unit checks")
            check("single valid date", ["2026-05"], tomcat_main._claim_month_keys([
                {"id": "r1", "station": "Lot 50", "date": "2026-05-20T12:00:00"}
            ]))
            check("multiple distinct months deduplicated in order", ["2026-05", "2026-06"],
                  tomcat_main._claim_month_keys([
                      {"id": "r1", "date": "2026-05-31"},
                      {"id": "r2", "date": "2026-05-15"},
                      {"id": "r3", "date": "2026-06-01"},
                  ]))
            check("unparseable date falls back to None", None, tomcat_main._claim_month_keys([
                {"id": "r1", "date": "2026-05-20"},
                {"id": "r2", "date": "someday"},
            ]))
            check("non-dict pick falls back to None", None, tomcat_main._claim_month_keys(["r1"]))
    finally:
        feeding.SUBS_ROOT = real_root
        feeding.SUBS_LEGACY_FILE = real_legacy
        feeding._SUB_FILE_CACHE.clear()
        username_cache.clear_cache()
        tomcat_main._require_permissions = real_req_perm
        tomcat_main._require_csrf = real_req_csrf
        tomcat_main.settings.ch_feeding_team = real_ch


def main() -> int:
    print("=" * 70)
    print("web substitute persistence regression tests")
    print("=" * 70)
    asyncio.run(_run_tests())
    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} failure(s).")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
