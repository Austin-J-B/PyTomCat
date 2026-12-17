"""Regression tests for rate-limit middleware, fail-fast member lookups,
request-scoped JSON caching, periodic spam-alert eviction, and member reuse.

Run: python scripts/test_rate_limit_and_auth.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#Stubs optional CV/Google stacks and provides a session secret before importing tomcat.
import _test_support  # noqa: F401

import discord
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from tomcat import main as tomcat_main
from tomcat.handlers import labeler

FAILURES: List[str] = []


def check(label: str, expected, actual) -> None:
    if expected == actual:
        print(f"  PASS {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}\n       expected {expected!r}\n       got      {actual!r}")


class Body:
    """Minimal request payload stream compatible with aiohttp 3.14+."""

    def __init__(self, raw: bytes):
        self._raw = raw

    def set_read_chunk_size(self, _size: int) -> None:
        pass

    async def readany(self) -> bytes:
        raw, self._raw = self._raw, b""
        return raw

    async def read(self, _n: int = -1) -> bytes:
        return await self.readany()


def _make_discord_error(cls, status: int, message: str = "error"):
    resp = SimpleNamespace(status=status, reason=message)
    return cls(resp, message)


def _make_json_request(
    method: str,
    path: str,
    body_text: str,
    *,
    headers: dict[str, str] | None = None,
    remote: str = "198.51.100.10",
    json_counter: dict[str, int] | None = None,
) -> web.Request:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    transport = SimpleNamespace(get_extra_info=lambda k: (remote, 12345) if k == "peername" else None)
    req = make_mocked_request(
        method,
        path,
        headers=hdrs,
        payload=Body(body_text.encode("utf-8")),
        transport=transport,
    )
    if json_counter is not None:
        orig_json = req.json

        async def counted_json(*args, **kwargs):
            json_counter["calls"] += 1
            return await orig_json(*args, **kwargs)

        req.json = counted_json  # type: ignore[method-assign]
    return req


def test_evict_stale_spam_alerts_is_periodic() -> None:
    print("\n[1] _evict_stale_spam_alerts runs only on the 300s eviction interval")
    orig_evict = tomcat_main._evict_stale_spam_alerts
    orig_mono = tomcat_main.time.monotonic
    orig_last = tomcat_main._RATE_LIMIT_LAST_EVICTION
    orig_counters = dict(tomcat_main._rate_limit_counters)

    evict_calls = {"n": 0}
    fake_clock = {"t": 1000.0}

    def fake_evict() -> None:
        evict_calls["n"] += 1

    async def ok_handler(_req):
        return web.Response(status=200, text="ok")

    try:
        tomcat_main._evict_stale_spam_alerts = fake_evict
        tomcat_main.time.monotonic = lambda: fake_clock["t"]
        tomcat_main._RATE_LIMIT_LAST_EVICTION = 0.0
        tomcat_main._rate_limit_counters.clear()

        async def run() -> None:
            for _ in range(5):
                req = _make_json_request("GET", "/api/schedule", "", remote="198.51.100.20")
                await tomcat_main.rate_limit_middleware(req, ok_handler)
                fake_clock["t"] += 10.0

            check("eviction runs once across 5 requests within 300s", 1, evict_calls["n"])

            #Advance past the 300-second interval from the initial eviction at t=1000.0.
            fake_clock["t"] = 1301.0
            req = _make_json_request("GET", "/api/schedule", "", remote="198.51.100.20")
            await tomcat_main.rate_limit_middleware(req, ok_handler)
            check("eviction runs again after 300s elapses", 2, evict_calls["n"])

            #Immediate follow-up request does not trigger eviction again.
            fake_clock["t"] = 1302.0
            req = _make_json_request("GET", "/api/schedule", "", remote="198.51.100.20")
            await tomcat_main.rate_limit_middleware(req, ok_handler)
            check("no eviction on immediate follow-up request", 2, evict_calls["n"])

        asyncio.run(run())
    finally:
        tomcat_main._evict_stale_spam_alerts = orig_evict
        tomcat_main.time.monotonic = orig_mono
        tomcat_main._RATE_LIMIT_LAST_EVICTION = orig_last
        tomcat_main._rate_limit_counters.clear()
        tomcat_main._rate_limit_counters.update(orig_counters)


def test_labeler_unauth_and_failed_auth_rate_limit() -> None:
    print("\n[2] rate_limit_middleware IP-limits unauthenticated and 401/403 labeler requests")
    orig_get_live = tomcat_main._get_live_session
    orig_max = tomcat_main.RATE_LIMIT_MAX_REQUESTS
    orig_claim_max = tomcat_main.LABELER_CLAIM_RATE_LIMIT_MAX_REQUESTS
    orig_counters = dict(tomcat_main._rate_limit_counters)

    async def ok_handler(_req):
        return web.Response(status=200, text="ok")

    try:
        tomcat_main.RATE_LIMIT_MAX_REQUESTS = 3
        tomcat_main.LABELER_CLAIM_RATE_LIMIT_MAX_REQUESTS = 10
        tomcat_main._rate_limit_counters.clear()

        async def run() -> None:
            #2a. Repeated 401 unauthenticated requests -> 429 on 4th without calling _get_live_session.
            live_calls = {"n": 0}

            async def fail_401(req):
                live_calls["n"] += 1
                return None, web.Response(status=401, text="Missing or invalid session")

            tomcat_main._get_live_session = fail_401
            statuses = []
            for _ in range(5):
                req = _make_json_request("GET", "/api/labeler/queue", "", remote="203.0.113.1")
                resp = await tomcat_main.rate_limit_middleware(req, ok_handler)
                statuses.append(resp.status)
            check("401 flood transitions to 429 after IP limit", [401, 401, 401, 429, 429], statuses)
            check("_get_live_session skipped once IP is throttled (401)", 3, live_calls["n"])

            #2b. Repeated 403 revoked-member requests on another IP -> 429 on 4th without calling _get_live_session.
            live_calls["n"] = 0

            async def fail_403(req):
                live_calls["n"] += 1
                return None, web.Response(status=403, text="Guild membership required")

            tomcat_main._get_live_session = fail_403
            statuses_403 = []
            for _ in range(5):
                req = _make_json_request("POST", "/api/labeler/claim", "{}", remote="203.0.113.2")
                resp = await tomcat_main.rate_limit_middleware(req, ok_handler)
                statuses_403.append(resp.status)
            check("403 flood transitions to 429 after IP limit", [403, 403, 403, 429, 429], statuses_403)
            check("_get_live_session skipped once IP is throttled (403)", 3, live_calls["n"])

            #2c. Repeated 403 bad-CSRF requests on another IP -> 429 on 4th.
            live_calls["n"] = 0

            async def valid_labeler_session(req):
                live_calls["n"] += 1
                return {
                    "user_id": "777",
                    "username": "labeler_user",
                    "csrf": "expected-csrf",
                    "permissions": {"can_label_photos": True, "is_officer": False},
                }, None

            tomcat_main._get_live_session = valid_labeler_session
            csrf_statuses = []
            for _ in range(4):
                req = _make_json_request(
                    "POST",
                    "/api/labeler/claim",
                    "{}",
                    headers={"X-CSRF-Token": "wrong"},
                    remote="203.0.113.3",
                )
                resp = await tomcat_main.rate_limit_middleware(req, ok_handler)
                csrf_statuses.append(resp.status)
            check("403 CSRF flood transitions to 429 after IP limit", [403, 403, 403, 429], csrf_statuses)
            check("_get_live_session skipped once IP is throttled (CSRF)", 3, live_calls["n"])

            # A valid signed session behind the same saturated IP still works.
            original = tomcat_main._get_session_from_request
            try:
                tomcat_main._get_session_from_request = lambda req: {"user_id": "777"}
                req = _make_json_request("POST", "/api/labeler/claim", "{}",
                    headers={"X-CSRF-Token": "expected-csrf"}, remote="203.0.113.3")
                resp = await tomcat_main.rate_limit_middleware(req, ok_handler)
                check("signed session survives shared IP throttling", 200, resp.status)
            finally:
                tomcat_main._get_session_from_request = original

            #2d. Authenticated labeler keeps per-user bucket and exceeds IP limit without 429.
            auth_statuses = []
            for _ in range(6):
                req = _make_json_request(
                    "POST",
                    "/api/labeler/claim",
                    '{"mode": "detect", "serial": 1}',
                    headers={"X-CSRF-Token": "expected-csrf"},
                    remote="203.0.113.4",
                )
                resp = await tomcat_main.rate_limit_middleware(req, ok_handler)
                auth_statuses.append(resp.status)
            check("authenticated labeler exceeds IP limit cleanly", [200] * 6, auth_statuses)
            check(
                "authenticated labeler uses per-user split bucket",
                True,
                "labeler:777:claim" in tomcat_main._rate_limit_counters,
            )
            check(
                "authenticated labeler does not populate unauth IP bucket",
                False,
                "labeler:unauth:203.0.113.4" in tomcat_main._rate_limit_counters,
            )

        asyncio.run(run())
    finally:
        tomcat_main._get_live_session = orig_get_live
        tomcat_main.RATE_LIMIT_MAX_REQUESTS = orig_max
        tomcat_main.LABELER_CLAIM_RATE_LIMIT_MAX_REQUESTS = orig_claim_max
        tomcat_main._rate_limit_counters.clear()
        tomcat_main._rate_limit_counters.update(orig_counters)


def test_resolve_member_fail_fast_and_transient_retry() -> None:
    print("\n[3] _resolve_member fails fast on NotFound/Forbidden and retries transient HTTPException")
    orig_bot = tomcat_main.bot
    orig_guild_id = tomcat_main.UI_GUILD_ID
    orig_sleep = tomcat_main.asyncio.sleep

    sleeps: List[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    class FakeGuild:
        def __init__(self, outcomes: list[Any]):
            self._outcomes = list(outcomes)
            self.fetch_calls = 0

        def get_member(self, _user_id: int):
            return None

        async def fetch_member(self, _user_id: int):
            self.fetch_calls += 1
            outcome = self._outcomes.pop(0) if self._outcomes else None
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    class FakeBot:
        def __init__(self, guild):
            self._guild = guild

        def is_ready(self) -> bool:
            return True

        def get_guild(self, _gid: int):
            return self._guild

    try:
        tomcat_main.UI_GUILD_ID = 999
        tomcat_main.asyncio.sleep = fake_sleep

        async def run() -> None:
            #3a. discord.NotFound -> 1 fetch_member call, 0 sleeps.
            sleeps.clear()
            g_nf = FakeGuild([_make_discord_error(discord.NotFound, 404, "Unknown Member")])
            tomcat_main.bot = FakeBot(g_nf)
            guild, member = await tomcat_main._resolve_member(12345)
            check("NotFound returns (guild, None)", (g_nf, None), (guild, member))
            check("NotFound makes 1 fetch_member call", 1, g_nf.fetch_calls)
            check("NotFound does not sleep", [], sleeps)

            #3b. discord.Forbidden -> 1 fetch_member call, 0 sleeps.
            sleeps.clear()
            g_fb = FakeGuild([_make_discord_error(discord.Forbidden, 403, "Missing Access")])
            tomcat_main.bot = FakeBot(g_fb)
            guild, member = await tomcat_main._resolve_member(12345)
            check("Forbidden returns (guild, None)", (g_fb, None), (guild, member))
            check("Forbidden makes 1 fetch_member call", 1, g_fb.fetch_calls)
            check("Forbidden does not sleep", [], sleeps)

            #3c. Transient HTTPException (503) retries and succeeds on 3rd attempt.
            sleeps.clear()
            found_member = SimpleNamespace(id=12345, roles=[])
            g_ok = FakeGuild([
                _make_discord_error(discord.HTTPException, 503, "Service Unavailable"),
                _make_discord_error(discord.HTTPException, 503, "Service Unavailable"),
                found_member,
            ])
            tomcat_main.bot = FakeBot(g_ok)
            guild, member = await tomcat_main._resolve_member(12345)
            check("transient HTTPException retries to success", (g_ok, found_member), (guild, member))
            check("transient HTTPException made 3 fetch_member calls", 3, g_ok.fetch_calls)
            check("transient HTTPException slept twice", [0.4, 0.8], sleeps)

        asyncio.run(run())
    finally:
        tomcat_main.bot = orig_bot
        tomcat_main.UI_GUILD_ID = orig_guild_id
        tomcat_main.asyncio.sleep = orig_sleep


def test_labeler_single_json_decode_and_error_preservation() -> None:
    print("\n[4] labeler POST endpoints decode request.json() once and preserve 400/{} errors")
    orig_get_live = tomcat_main._get_live_session
    orig_counters = dict(tomcat_main._rate_limit_counters)
    orig_acquire = labeler._acquire_claim

    async def valid_session(_req):
        return {
            "user_id": "555",
            "username": "tester",
            "csrf": "good-csrf",
            "permissions": {"can_label_photos": True, "is_officer": True},
        }, None

    async def fake_acquire(mode, serial, user_id, username):
        return True, {"user_id": user_id, "username": username}

    try:
        tomcat_main._get_live_session = valid_session
        tomcat_main._rate_limit_counters.clear()
        labeler._acquire_claim = fake_acquire

        async def run() -> None:
            #4a. Valid JSON to post_ui_diag: decoded once.
            c1 = {"calls": 0}
            req1 = _make_json_request(
                "POST",
                "/api/labeler/ui_diag",
                json.dumps({"event": "ping", "mode": "detect", "serial": 10}),
                headers={"X-CSRF-Token": "good-csrf"},
                remote="198.51.100.31",
                json_counter=c1,
            )
            resp1 = await tomcat_main.rate_limit_middleware(req1, labeler.post_ui_diag)
            check("post_ui_diag valid JSON status", 200, resp1.status)
            check("post_ui_diag valid JSON decoded once", 1, c1["calls"])

            #4b. Malformed JSON to post_ui_diag: decoded once, {} fallback -> 200.
            c2 = {"calls": 0}
            req2 = _make_json_request(
                "POST",
                "/api/labeler/ui_diag",
                "{not-json",
                headers={"X-CSRF-Token": "good-csrf"},
                remote="198.51.100.31",
                json_counter=c2,
            )
            resp2 = await tomcat_main.rate_limit_middleware(req2, labeler.post_ui_diag)
            check("post_ui_diag malformed JSON status (fallback {})", 200, resp2.status)
            check("post_ui_diag malformed JSON decoded once", 1, c2["calls"])

            #4c. Valid JSON to post_claim: decoded once.
            c3 = {"calls": 0}
            req3 = _make_json_request(
                "POST",
                "/api/labeler/claim",
                json.dumps({"mode": "detect", "serial": 42, "action": "acquire"}),
                headers={"X-CSRF-Token": "good-csrf"},
                remote="198.51.100.31",
                json_counter=c3,
            )
            resp3 = await tomcat_main.rate_limit_middleware(req3, labeler.post_claim)
            check("post_claim valid JSON status", 200, resp3.status)
            check("post_claim valid JSON decoded once", 1, c3["calls"])

            #4d. Malformed JSON to post_claim: decoded once, {} fallback -> 400 Invalid serial.
            c4 = {"calls": 0}
            req4 = _make_json_request(
                "POST",
                "/api/labeler/claim",
                "{broken",
                headers={"X-CSRF-Token": "good-csrf"},
                remote="198.51.100.31",
                json_counter=c4,
            )
            resp4 = await tomcat_main.rate_limit_middleware(req4, labeler.post_claim)
            check("post_claim malformed JSON status", 400, resp4.status)
            check("post_claim malformed JSON body", "Invalid serial", resp4.text)
            check("post_claim malformed JSON decoded once", 1, c4["calls"])

            #4e. Malformed JSON to post_save: decoded once, returns 400 Invalid request.
            c5 = {"calls": 0}
            req5 = _make_json_request(
                "POST",
                "/api/labeler/save",
                "{broken-save",
                headers={"X-CSRF-Token": "good-csrf"},
                remote="198.51.100.31",
                json_counter=c5,
            )
            resp5 = await tomcat_main.rate_limit_middleware(req5, labeler.post_save)
            check("post_save malformed JSON status", 400, resp5.status)
            check("post_save malformed JSON body", "Invalid request", resp5.text)
            check("post_save malformed JSON decoded once", 1, c5["calls"])

            #4f. Non-dict JSON to post_save: decoded once, returns 400 Invalid request.
            c6 = {"calls": 0}
            req6 = _make_json_request(
                "POST",
                "/api/labeler/save",
                "[1, 2, 3]",
                headers={"X-CSRF-Token": "good-csrf"},
                remote="198.51.100.31",
                json_counter=c6,
            )
            resp6 = await tomcat_main.rate_limit_middleware(req6, labeler.post_save)
            check("post_save non-dict JSON status", 400, resp6.status)
            check("post_save non-dict JSON body", "Invalid request", resp6.text)
            check("post_save non-dict JSON decoded once", 1, c6["calls"])

        asyncio.run(run())
    finally:
        tomcat_main._get_live_session = orig_get_live
        tomcat_main._rate_limit_counters.clear()
        tomcat_main._rate_limit_counters.update(orig_counters)
        labeler._acquire_claim = orig_acquire


def test_leave_activity_resolves_member_once() -> None:
    print("\n[5] leave_activity reuses the resolved member and invokes _resolve_member once")
    orig_app_runner = tomcat_main.web.AppRunner
    orig_resolve = tomcat_main._resolve_member
    orig_get_session = tomcat_main._get_session_from_request

    captured_app: dict[str, web.Application] = {}

    class StopAfterRoutesRunner:
        def __init__(self, app: web.Application):
            captured_app["app"] = app

        async def setup(self) -> None:
            raise asyncio.CancelledError()

        async def cleanup(self) -> None:
            pass

    resolve_calls = {"n": 0}
    moved_to: List[Any] = []

    class FakeMember:
        def __init__(self):
            self.id = 4242
            self.name = "voice_user"
            self.global_name = "Voice User"
            self.roles = []
            self.voice = SimpleNamespace(channel="vc-1")

        async def move_to(self, target) -> None:
            moved_to.append(target)

    fake_guild = SimpleNamespace(id=123)
    fake_member = FakeMember()

    async def counted_resolve_member(user_id: int):
        resolve_calls["n"] += 1
        return fake_guild, fake_member

    def fake_session_from_request(_req):
        return {"user_id": "4242", "username": "voice_user", "csrf": "csrf-tok"}

    try:
        tomcat_main.web.AppRunner = StopAfterRoutesRunner  # type: ignore[misc]
        tomcat_main._resolve_member = counted_resolve_member
        tomcat_main._get_session_from_request = fake_session_from_request

        async def run() -> None:
            try:
                await tomcat_main.start_web_server(tomcat_main.bot)
            except asyncio.CancelledError:
                pass

            app = captured_app.get("app")
            check("captured aiohttp app", True, app is not None)
            leave_handler = None
            for route in app.router.routes():
                if route.method == "POST" and getattr(route.resource, "canonical", "") == "/api/activity/leave":
                    leave_handler = route.handler
                    break
            check("found /api/activity/leave handler", True, leave_handler is not None)

            req = _make_json_request(
                "POST",
                "/api/activity/leave",
                "{}",
                headers={"X-CSRF-Token": "csrf-tok"},
                remote="198.51.100.40",
            )
            resp = await leave_handler(req)
            check("leave_activity returned 200", 200, resp.status)
            check("_resolve_member called exactly once", 1, resolve_calls["n"])
            check("member disconnected from voice", [None], moved_to)
            check("resolved member attached to request", fake_member, req.get("tc_member"))

        asyncio.run(run())
    finally:
        tomcat_main.web.AppRunner = orig_app_runner  # type: ignore[misc]
        tomcat_main._resolve_member = orig_resolve
        tomcat_main._get_session_from_request = orig_get_session


def main() -> int:
    print("=" * 70)
    print("rate-limit middleware and auth lookup regression tests")
    print("=" * 70)
    test_evict_stale_spam_alerts_is_periodic()
    test_labeler_unauth_and_failed_auth_rate_limit()
    test_resolve_member_fail_fast_and_transient_retry()
    test_labeler_single_json_decode_and_error_preservation()
    test_leave_activity_resolves_member_once()

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} failure(s): {', '.join(FAILURES)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
