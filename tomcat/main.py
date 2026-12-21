"""Discord bot bootstrap: intents, startup tasks, and router wiring."""

from __future__ import annotations
import asyncio
import base64
import hashlib
import hmac
import signal
import time
import secrets
import socket
import threading
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from collections import deque
from datetime import date, datetime, timedelta, timezone

import os
import json
from pathlib import Path
import aiohttp
from aiohttp import web
import logging
from .config import settings
from .services import schedule_store
from .web_security import (
    oauth_redirect_is_allowed,
    origin_is_allowed,
    redact_oauth_message,
    trusted_client_ip,
)
# Discord application identifiers used by the activity UI.
CLIENT_ID = getattr(settings, 'ui_activity_app_id', None) or os.getenv("UITEST_ACTIVITY_APP_ID")
CLIENT_SECRET = os.getenv("DISCORD_CLIENT_SECRET")

SESSION_SECRET = os.getenv("UI_SESSION_SECRET")
if not SESSION_SECRET:
    raise RuntimeError("UI_SESSION_SECRET is required to issue UI session cookies (set a long random value in .env)")

SESSION_TTL_SECONDS = int(os.getenv("UI_SESSION_TTL_SECONDS", "3600"))
# Secure cookies allow cross-site UI requests when SameSite=None is used.
_COOKIE_SECURE = os.getenv("UI_COOKIE_SECURE", "true").lower() == "true"
# Local HTTP testing falls back to Lax because insecure cookies cannot use SameSite=None.
_COOKIE_SAMESITE = "None" if _COOKIE_SECURE else "Lax"

_ALLOWED_ORIGINS = {
    origin.strip()
    for origin in os.getenv("UI_ALLOWED_ORIGINS", "http://localhost:8080").split(",")
    if origin.strip()
}
CORS_MAX_AGE_SECONDS = max(0, int(os.getenv("UI_CORS_MAX_AGE_SECONDS", "7200") or "7200"))

_OAUTH_REDIRECT_URIS = {
    uri.strip()
    for uri in os.getenv("UI_OAUTH_REDIRECT_URIS", "").split(",")
    if uri.strip()
}


def _origin_is_allowed(origin: Optional[str]) -> bool:
    return origin_is_allowed(origin, _ALLOWED_ORIGINS)


def _oauth_redirect_is_allowed(redirect_uri: str) -> bool:
    return oauth_redirect_is_allowed(redirect_uri, _ALLOWED_ORIGINS, _OAUTH_REDIRECT_URIS)

_AUTH_DEBUG = os.getenv("UI_AUTH_DEBUG", "false").lower() == "true"

#Officer/guild/role IDs are configured via settings/env only (no code defaults).
OFFICER_ROLE_IDS: list[int] = []
for _rid in (getattr(settings, "officer_role_ids", []) or []):
    _rid = int(_rid or 0)
    if _rid and _rid not in OFFICER_ROLE_IDS:
        OFFICER_ROLE_IDS.append(_rid)
_OFFICER_ROLE_ID_FALLBACK = int(getattr(settings, "officer_role_id", 0) or 0)
if _OFFICER_ROLE_ID_FALLBACK and _OFFICER_ROLE_ID_FALLBACK not in OFFICER_ROLE_IDS:
    OFFICER_ROLE_IDS.append(_OFFICER_ROLE_ID_FALLBACK)
OFFICER_ROLE_IDS_SET = set(OFFICER_ROLE_IDS)
OFFICER_ROLE_ID = OFFICER_ROLE_IDS[0] if OFFICER_ROLE_IDS else 0

# Honeypot channels: an admin's pinned "post here = ban" trap already handles these,
# so the bot skips spam detection/alerting there to avoid redundant officer pings.
# Defaults to the known honeypot; override via env (comma-separated) without a code change.
HONEYPOT_CHANNEL_IDS = {
    int(c) for c in os.getenv("HONEYPOT_CHANNEL_IDS", "1523843738915442738").split(",")
    if c.strip().isdigit()
}


def _redact_sensitive_log_text(msg: str) -> str:
    """Redact common secret-bearing key/value fragments from debug text."""
    text = str(msg)
    patterns = [
        r"(?i)\b(password|passwd|pwd|secret|client_secret|access_token|refresh_token|authorization|auth|code)\b\s*[:=]\s*([^\s,&]+)",
        r"(?i)\b(password|passwd|pwd|secret|client_secret|access_token|refresh_token|authorization|auth|code)\b\s*=\s*['\"]([^'\"]+)['\"]",
    ]
    for pattern in patterns:
        text = re.sub(pattern, r"\1=<redacted>", text)
    return text


def _debug(msg: str) -> None:
    """Print lightweight auth/debug traces when enabled."""
    if _AUTH_DEBUG:
        print(f"[UI-AUTH] {_redact_sensitive_log_text(msg)}")

# The UI stores schedules in NDJSON and can still read the older JSON file.
#Versioned schedule helpers
_DEFAULT_SCHED_EFFECTIVE = schedule_store.DEFAULT_EFFECTIVE

def _week_start_iso(dt: datetime | None = None) -> str:
    d = (dt or datetime.now()).date()
    days_to_sunday = (d.weekday() + 1) % 7  #Monday=0 ->1 day back; Sunday=6 ->0
    sunday = d - timedelta(days=days_to_sunday)
    return sunday.isoformat()
#Rate limiting constants for the web API
RATE_LIMIT_MAX_REQUESTS = 200
RATE_LIMIT_WINDOW_SECONDS = 60
API_AUTH_RATE_LIMIT_MAX_REQUESTS = max(
    1, int(os.getenv("API_AUTH_RATE_LIMIT_MAX_REQUESTS", "300") or "300")
)
PREFLIGHT_RATE_LIMIT_MAX_REQUESTS = max(
    1, int(os.getenv("PREFLIGHT_RATE_LIMIT_MAX_REQUESTS", "600") or "600")
)
STATIC_RATE_LIMIT_MAX_REQUESTS = max(
    1, int(os.getenv("STATIC_RATE_LIMIT_MAX_REQUESTS", "1200") or "1200")
)
LABELER_RATE_LIMIT_MAX_REQUESTS = int(os.getenv("LABELER_RATE_LIMIT_MAX_REQUESTS", "700") or "700")
LABELER_IMAGE_RATE_LIMIT_MAX_REQUESTS = int(os.getenv("LABELER_IMAGE_RATE_LIMIT_MAX_REQUESTS", "1800") or "1800")
LABELER_CLAIM_RATE_LIMIT_MAX_REQUESTS = int(os.getenv("LABELER_CLAIM_RATE_LIMIT_MAX_REQUESTS", "2600") or "2600")
LABELER_SAVE_RATE_LIMIT_MAX_REQUESTS = int(os.getenv("LABELER_SAVE_RATE_LIMIT_MAX_REQUESTS", "1500") or "1500")
LABELER_UI_DIAG_RATE_LIMIT_MAX_REQUESTS = int(os.getenv("LABELER_UI_DIAG_RATE_LIMIT_MAX_REQUESTS", "8000") or "8000")
LABELER_HTTP_SLOW_LOG_MS = max(100, int(os.getenv("LABELER_HTTP_SLOW_LOG_MS", "1200") or "1200"))
LABELER_RATE_LIMIT_SPLIT = os.getenv("LABELER_RATE_LIMIT_SPLIT", "1").strip().lower() in {"1", "true", "yes", "on"}
#Every request the UI makes has to finish well inside Cloudflare's 100s origin
#timeout, or the browser gets a 524 with an HTML error page instead of JSON.
#These bound the two external dependencies on the login path (Discord's OAuth
#API and the gateway connection) so a slow upstream fails fast and legibly.
_DISCORD_OAUTH_TIMEOUT_SEC = float(os.getenv("UI_DISCORD_OAUTH_TIMEOUT_SEC", "10") or "10")
_BOT_READY_WAIT_TIMEOUT_SEC = float(os.getenv("UI_BOT_READY_WAIT_TIMEOUT_SEC", "5") or "5")
LABELER_PREFETCH_RETRY_FIX = os.getenv("LABELER_PREFETCH_RETRY_FIX", "1").strip().lower() in {"1", "true", "yes", "on"}
LABELER_CLASSIFY_READY_RELAX = os.getenv("LABELER_CLASSIFY_READY_RELAX", "1").strip().lower() in {"1", "true", "yes", "on"}
_rate_limit_counters: dict[str, deque] = {}
_RATE_LIMIT_LAST_EVICTION: float = 0.0
_RATE_LIMIT_EVICTION_INTERVAL_SEC = 300
_background_tasks: dict[str, asyncio.Task] = {}
_singleton_guard_socket: Optional[socket.socket] = None
_SHUTDOWN_TIMEOUT_SEC = max(
    1.0,
    min(3.0, float(os.getenv("TOMCAT_SHUTDOWN_TIMEOUT_SEC", "3") or "3")),
)
_FORCED_EXIT_CODE = 130
_FORCED_EXIT_LOCK = threading.Lock()
_FORCED_EXIT_ARMED = False


def _start_background_task(name: str, coro_factory: Callable[[], Any]) -> None:
    """Start a named background task once; restart only if previous finished/failed."""
    existing = _background_tasks.get(name)
    if existing and not existing.done():
        return
    _background_tasks[name] = asyncio.create_task(coro_factory())


def _arm_forced_exit(delay_sec: Optional[float] = None, *, exit_code: int = _FORCED_EXIT_CODE) -> None:
    """Guarantee process exit even if graceful shutdown gets stuck."""
    global _FORCED_EXIT_ARMED
    with _FORCED_EXIT_LOCK:
        if _FORCED_EXIT_ARMED:
            return
        _FORCED_EXIT_ARMED = True
    timeout_sec = max(0.0, float(_SHUTDOWN_TIMEOUT_SEC if delay_sec is None else delay_sec))

    def _worker() -> None:
        if timeout_sec > 0.0:
            time.sleep(timeout_sec)
        try:
            _shutdown_runtime_helpers()
        except Exception:
            pass
        os._exit(int(exit_code))

    threading.Thread(
        target=_worker,
        name="tomcat_forced_exit",
        daemon=True,
    ).start()


def _cancel_background_tasks_now() -> None:
    current = asyncio.current_task()
    for name, task in list(_background_tasks.items()):
        if task is None or task.done() or task is current:
            continue
        task.cancel()
    _background_tasks.clear()


async def _cancel_background_tasks(timeout_sec: float) -> None:
    del timeout_sec
    _cancel_background_tasks_now()


def _cancel_pending_asyncio_tasks_now() -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    current = asyncio.current_task(loop=loop)
    for task in list(asyncio.all_tasks(loop)):
        if task is None or task.done() or task is current:
            continue
        task.cancel()


def _shutdown_runtime_helpers() -> None:
    try:
        intent_router.shutdown(wait=False)
    except Exception:
        pass
    try:
        from .services import labeler_cache as _labeler_cache

        _labeler_cache.shutdown_cache_executor(wait=False)
    except Exception:
        pass
    global _singleton_guard_socket
    sock = _singleton_guard_socket
    _singleton_guard_socket = None
    if sock is not None:
        try:
            sock.close()
        except Exception:
            pass


def _install_shutdown_signal_handlers() -> dict[int, Any]:
    """Arm a hard exit deadline as soon as the terminal sends an interrupt."""
    previous: dict[int, Any] = {}
    signal_numbers = [signal.SIGINT]
    if hasattr(signal, "SIGTERM"):
        signal_numbers.append(signal.SIGTERM)
    if hasattr(signal, "SIGBREAK"):
        signal_numbers.append(signal.SIGBREAK)

    def _handler(signum: int, frame: Any) -> None:
        del frame
        _arm_forced_exit(float(_SHUTDOWN_TIMEOUT_SEC))
        prev = previous.get(signum, signal.default_int_handler)
        if prev in (None, signal.SIG_IGN):
            raise KeyboardInterrupt
        if prev in (signal.SIG_DFL, signal.default_int_handler):
            raise KeyboardInterrupt
        if callable(prev):
            prev(signum, None)
            return
        raise KeyboardInterrupt

    for signum in signal_numbers:
        try:
            previous[signum] = signal.getsignal(signum)
            signal.signal(signum, _handler)
        except Exception:
            continue
    return previous


def _restore_shutdown_signal_handlers(previous: dict[int, Any]) -> None:
    for signum, handler in (previous or {}).items():
        try:
            signal.signal(signum, handler)
        except Exception:
            continue

# Role IDs used by the web UI permission checks.
ROLES = {
    "FEEDING_MANAGER": int(getattr(settings, "role_feeding_manager_id", 0) or 0),
    "PHOTO_LABELER": int(getattr(settings, "role_photo_labeler_id", 0) or 0),
    "VIEWER": int(getattr(settings, "role_viewer_id", 0) or 0),
}

# Primary guild used for UI lookups and admin tasks.
YOUR_GUILD_ID = int(getattr(settings, "ui_guild_id", None) or getattr(settings, "target_guild_id", None) or 0)
# The UI can override this through environment variables when needed.
UI_GUILD_ID = YOUR_GUILD_ID


def _b64_encode(data: str) -> str:
    return base64.urlsafe_b64encode(data.encode("utf-8")).decode("utf-8").rstrip("=")


def _b64_decode(data: str) -> str:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding).decode("utf-8")


def _sign_payload(payload: dict) -> str:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    sig = hmac.new(SESSION_SECRET.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{_b64_encode(body)}.{sig}"


def _verify_session(token: str) -> Optional[dict]:
    if not token or "." not in token:
        return None
    try:
        encoded_body, sig = token.split(".", 1)
        body = _b64_decode(encoded_body)
        expected_sig = hmac.new(
            SESSION_SECRET.encode("utf-8"), body.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected_sig, sig):
            return None
        payload = json.loads(body)
        if payload.get("exp", 0) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def _get_session_from_request(request: web.Request) -> Optional[dict]:
    token = request.cookies.get("tc_session")
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header.split(" ", 1)[1]
    _debug(f"session cookie_present={bool(token)}")
    return _verify_session(token) if token else None


def _issue_session_response(user_info: dict, permissions: dict, request: web.Request) -> web.Response:
    """Sign a session payload and return a JSON response with cookie set."""
    now_ts = int(time.time())
    csrf_token = secrets.token_urlsafe(32)
    # Serialize Discord snowflakes as strings so browsers do not lose precision.
    user_id_str = str(user_info.get("id"))
    
    session_payload = {
        "user_id": user_id_str, 
        "username": user_info.get("username"),
        "global_name": user_info.get("global_name"),
        "permissions": permissions,
        "csrf": csrf_token,
        "iat": now_ts,
        "exp": now_ts + SESSION_TTL_SECONDS,
    }
    session_token = _sign_payload(session_payload)

    resp = web.json_response({
        "user": {
            "id": user_id_str,
            "username": user_info.get("username"),
            "global_name": user_info.get("global_name"),
        },
        "permissions": permissions,
        "csrf_token": csrf_token,
    })
    resp.set_cookie(
        "tc_session",
        session_token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        secure=_COOKIE_SECURE,
        samesite=_COOKIE_SAMESITE,
    )
    _debug(f"set-cookie secure={_COOKIE_SECURE} samesite={_COOKIE_SAMESITE}")
    return _with_cors(resp, request)


#--- schedule version helpers ---
def _resolve_schedule_for_date(target_iso: Optional[str]) -> dict:
    """Schedule in force on an ISO date, defaulting to the server's today."""
    target = None
    if target_iso:
        try:
            target = datetime.fromisoformat(target_iso).date()
        except ValueError:
            target = None
    return schedule_store.resolve_for_date(target or datetime.now().date())


async def _resolve_member_once(
    user_id: int,
) -> tuple[Optional[discord.Guild], Optional[discord.Member]]:
    """Find a member in the configured UI guild only."""
    guild_id = int(UI_GUILD_ID or YOUR_GUILD_ID or 0)
    guild = bot.get_guild(guild_id) if ("bot" in globals() and guild_id > 0) else None
    member = guild.get_member(user_id) if guild else None
    if not member and guild:
        try:
            member = await guild.fetch_member(user_id)
        except (discord.NotFound, discord.Forbidden):
            raise
        except Exception:
            member = None
    return guild, member


async def _resolve_member(user_id: int) -> tuple[Optional[discord.Guild], Optional[discord.Member]]:
    """Find a member with a short retry to smooth Discord cache/API lag."""
    guild: Optional[discord.Guild] = None
    member: Optional[discord.Member] = None
    for attempt in range(3):
        if "bot" in globals():
            try:
                if hasattr(bot, "is_ready") and not bot.is_ready():
                    #Bounded wait: every authenticated endpoint funnels through here,
                    #so an unbounded wait_until_ready() turns a gateway reconnect into
                    #a site-wide hang (and a Cloudflare 524 at the 100s edge timeout).
                    await asyncio.wait_for(
                        bot.wait_until_ready(),
                        timeout=_BOT_READY_WAIT_TIMEOUT_SEC,
                    )
            except Exception:
                pass
        try:
            guild, member = await _resolve_member_once(user_id)
        except (discord.NotFound, discord.Forbidden):
            guild_id = int(UI_GUILD_ID or YOUR_GUILD_ID or 0)
            guild = bot.get_guild(guild_id) if ("bot" in globals() and guild_id > 0) else None
            return guild, None
        if member:
            return guild, member
        if attempt < 2:
            await asyncio.sleep(0.4 * (attempt + 1))
    return guild, member


def _build_permissions(user_roles: list[int]) -> dict:
    """Calculate permissions based on Discord roles."""
    is_officer = any(int(role_id or 0) in OFFICER_ROLE_IDS_SET for role_id in user_roles)
    photo_labeler_role = int(ROLES.get("PHOTO_LABELER") or getattr(settings, "role_photo_labeler", 0) or 0)
    can_label_photos = is_officer or (photo_labeler_role in user_roles if photo_labeler_role else False)
    return {
        "can_edit_schedule": is_officer,
        "can_label_photos": can_label_photos,
        "can_view": True,
        "is_officer": is_officer,
    }


async def _get_live_session(
    request: web.Request,
) -> tuple[Optional[dict], Optional[web.Response]]:
    """Re-resolve the session user against Discord so role revocations take effect immediately."""
    session = request["tc_verified_session"] if "tc_verified_session" in request else _get_session_from_request(request)
    if not session:
        _debug("live-session missing session")
        return None, _with_cors(web.Response(status=401, text="Missing or invalid session"), request)

    try:
        user_id = int(session.get("user_id"))
    except Exception:
        return None, _with_cors(web.Response(status=400, text="Invalid session payload"), request)

    guild, member = await _resolve_member(user_id)
    if not guild or not member:
        return None, _with_cors(web.Response(status=403, text="Guild membership required"), request)

    request["tc_member"] = member
    live_session = dict(session)
    live_session["permissions"] = _build_permissions([r.id for r in member.roles])
    live_session["username"] = session.get("username") or getattr(member, "name", "")
    live_session["global_name"] = session.get("global_name") or getattr(member, "global_name", None)
    return live_session, None


async def _require_permissions(
    request: web.Request,
    *,
    require_view: bool = False,
    require_edit: bool = False,
) -> tuple[Optional[dict], Optional[web.Response]]:
    session, error = await _get_live_session(request)
    if error:
        _debug(f"_require_permissions denied require_view={require_view} require_edit={require_edit}")
        return None, error

    permissions = session.get("permissions", {})
    if require_view and not permissions.get("can_view"):
        return None, _with_cors(web.Response(status=403, text="Not authorized to view"), request)
    if require_edit and not permissions.get("can_edit_schedule"):
        return None, _with_cors(web.Response(status=403, text="Schedule editing not allowed"), request)
    return session, None


def _require_csrf(request: web.Request, session: dict) -> Optional[web.Response]:
    """Require CSRF token for state-changing requests."""
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return None
    expected = session.get("csrf")
    provided = request.headers.get("X-CSRF-Token") or request.headers.get("X-TC-CSRF")
    if not expected or not provided or not hmac.compare_digest(str(expected), str(provided)):
        return _with_cors(web.Response(status=403, text="Missing or invalid CSRF token"), request)
    return None

async def auth_token_exchange(request):
    """Exchanges the temporary code from frontend for a user access token."""
    origin = request.headers.get("Origin")
    if not _origin_is_allowed(origin):
        return _with_cors(web.Response(status=403, text="Origin not allowed"), request)
    _debug(f"POST /api/auth/token origin_allowed={bool(origin)}")
    try:
        data = await request.json()
    except Exception:
        return _with_cors(web.Response(status=400, text="Invalid JSON"), request)

    code = data.get("code")
    redirect_uri = data.get("redirect_uri") 
    _debug(f"payload redirect_uri_present={bool(redirect_uri)} code_present={bool(code)}")

    if not code:
        return _with_cors(web.Response(status=400, text="Missing authorization code"), request)
    if redirect_uri and not _oauth_redirect_is_allowed(str(redirect_uri)):
        return _with_cors(web.Response(status=400, text="Redirect URI not allowed"), request)
    if not CLIENT_SECRET or not CLIENT_ID:
        return _with_cors(web.Response(status=500, text="OAuth client is not configured"), request)

    #Without an explicit timeout aiohttp allows 5 minutes per request, so a
    #stalled call to Discord outlives Cloudflare's 100s origin timeout and the
    #user sees a 524 HTML page rather than a real error.
    oauth_timeout = aiohttp.ClientTimeout(total=_DISCORD_OAUTH_TIMEOUT_SEC)
    async with aiohttp.ClientSession(timeout=oauth_timeout) as session:
        token_payload = {
            'client_id': CLIENT_ID,
            'client_secret': CLIENT_SECRET,
            'grant_type': 'authorization_code',
            'code': code,
        }
        
        if redirect_uri:
            token_payload['redirect_uri'] = redirect_uri

        try:
            async with session.post(
                'https://discord.com/api/oauth2/token',
                data=token_payload,
            ) as resp:
                if resp.status != 200:
                    # Do not log Discord's raw body: upstream errors can echo
                    # authorization details that should never enter machine logs.
                    await resp.read()
                    _debug(f"discord token error status={resp.status}")
                    return _with_cors(
                        web.Response(
                            status=401,
                            text=f"Token exchange failed (discord status={resp.status})"
                        ),
                        request
                    )
            
                token_data = await resp.json()
                access_token = token_data.get('access_token')
                _debug(f"discord token ok scopes={token_data.get('scope')} expires_in={token_data.get('expires_in')}")
        except asyncio.TimeoutError:
            _debug(f"discord token timeout after {_DISCORD_OAUTH_TIMEOUT_SEC}s")
            return _with_cors(
                web.Response(status=504, text="Discord took too long to respond. Try again."),
                request,
            )
        except Exception as exc:
            _debug(f"discord token exception={exc}")
            return _with_cors(web.Response(status=502, text="Token exchange request failed"), request)

        try:
            async with session.get(
                'https://discord.com/api/users/@me',
                headers={'Authorization': f'Bearer {access_token}'}
            ) as user_resp:
                user_info = await user_resp.json()
                user_id = int(user_info['id'])
                _debug(f"discord /users/@me status={user_resp.status} user_id={user_id}")
        except asyncio.TimeoutError:
            _debug(f"/users/@me timeout after {_DISCORD_OAUTH_TIMEOUT_SEC}s")
            return _with_cors(
                web.Response(status=504, text="Discord took too long to respond. Try again."),
                request,
            )
        except Exception as exc:
            _debug(f"/users/@me exception={exc}")
            return _with_cors(web.Response(status=502, text="Failed to fetch user profile"), request)

    guild, member = await _resolve_member(user_id)
    if not guild or not member:
        guild_ids = [getattr(g, "id", None) for g in bot.guilds]
        _debug(f"guild/member missing guild={bool(guild)} member={bool(member)} bot_guilds={guild_ids}")
        return _with_cors(web.Response(status=403, text="Unable to validate guild membership"), request)

    user_roles = [r.id for r in member.roles] if member else []
    permissions = _build_permissions(user_roles)

    return _issue_session_response(user_info, permissions, request)


async def get_session(request: web.Request):
    """Validate an existing session cookie and refresh it."""
    if not _origin_is_allowed(request.headers.get("Origin")):
        return _with_cors(web.Response(status=403, text="Origin not allowed"), request)
    session = _get_session_from_request(request)
    if not session:
        return _with_cors(web.Response(status=401, text="Missing or invalid session"), request)

    try:
        user_id = int(session.get("user_id"))
    except Exception:
        return _with_cors(web.Response(status=400, text="Invalid session payload"), request)

    guild, member = await _resolve_member(user_id)
    if not guild or not member:
        return _with_cors(web.Response(status=403, text="Guild membership required"), request)

    user_roles = [r.id for r in member.roles]
    permissions = _build_permissions(user_roles)
    user_info = {
        "id": user_id,
        "username": session.get("username") or getattr(member, "name", ""),
        "global_name": session.get("global_name") or getattr(member, "global_name", None),
    }

    return _issue_session_response(user_info, permissions, request)

#A sub request may cover a month of dates at most; the form cannot ask for more.
_MAX_SUBREQUEST_DATES = 31


def _coerce_iso_date(value: Any) -> Optional[str]:
    """An ISO date string from a form value, or None if it will not parse."""
    try:
        return datetime.fromisoformat(str(value)).date().isoformat()
    except ValueError:
        return None


def _acting_identity(session: dict, data: dict) -> Tuple[Optional[str], Optional[str]]:
    """Who a sub request or claim is made for: (user_id, user_name).

    An officer may act on someone else's behalf, so the body is allowed to name
    them. Everyone else is pinned to their own session identity whatever the
    body asks for — this is the only thing between the form and impersonation.
    """
    permissions = session.get("permissions") or {}
    user_id = data.get("user_id")
    user_name = data.get("user_name")
    if not permissions.get("is_officer"):
        user_id = session.get("user_id")
        user_name = session.get("username")
    #An officer filing for themselves sends neither field.
    return user_id or session.get("user_id"), user_name or session.get("username")


def _clean_subrequest_stations(
    date_iso: str, stations: Any
) -> Tuple[Optional[List[str]], Optional[str]]:
    """Station names from a submission, checked against that date's roster.

    Returns (stations, None) or (None, error). A submission naming a station
    that does not exist on that date is refused rather than quietly trimmed, so
    a stale or tampered form cannot file a request against nothing.
    """
    submitted = list(dict.fromkeys(str(s).strip() for s in stations if str(s).strip()))
    allowed = set(station_names(date_iso))
    clean = [name for name in submitted if name in allowed]
    if len(clean) != len(submitted):
        return None, "Invalid station"
    return clean, None


def _parse_subrequest_dates(data: dict) -> Tuple[List[dict], Optional[str]]:
    """The date/station pairs a submission asks for, or an error message.

    Two body shapes are accepted: a `requests` list of {date, stations} for the
    multi-date form, and a flat {date, stations} for the single-date one. In the
    list form an entry naming no usable date or station is skipped, since the
    rest of the batch still stands; in the flat form there is nothing else being
    asked for, so it is an error.
    """
    raw = data.get("requests")
    if isinstance(raw, list) and raw:
        if len(raw) > _MAX_SUBREQUEST_DATES:
            return [], "Too many requests"
        parsed: List[dict] = []
        for entry in raw:
            if not isinstance(entry, dict):
                return [], "Invalid request entry"
            stations = entry.get("stations") or []
            date_iso = _coerce_iso_date(entry.get("date")) if entry.get("date") else None
            if not date_iso or not isinstance(stations, list) or not stations:
                continue
            clean, error = _clean_subrequest_stations(date_iso, stations)
            if error:
                return [], error
            if clean:
                parsed.append({"date": date_iso, "stations": clean})
        return parsed, None

    stations = data.get("stations") or []
    if not data.get("date") or not isinstance(stations, list) or not stations:
        return [], "Missing required fields"
    date_iso = _coerce_iso_date(data.get("date"))
    if not date_iso:
        return [], "Invalid date format"
    clean, error = _clean_subrequest_stations(date_iso, stations)
    if error:
        return [], error
    return [{"date": date_iso, "stations": clean}], None


def _may_delete_sub_record(record: dict, user_id: str, is_officer: bool) -> bool:
    """Whether this user may remove one entry from the sub log.

    Officers may remove anything. Everyone else only entries they are party to:
    the person who asked for the substitute, or the person who took it. Ids
    compare as strings because the log has carried both numbers and strings
    over its life.

    An empty user id matches nobody. Without that, a session with no user id
    would have matched any entry that recorded no requester.
    """
    if is_officer:
        return True
    if not user_id:
        return False
    return user_id in {str(record.get("requester") or ""), str(record.get("assignee") or "")}


def _remove_sub_record(
    lines: Any, target_id: Any, *, user_id: str, is_officer: bool
) -> Tuple[Optional[dict], List[str], bool]:
    """Split a sub log into the entry to remove and the lines to keep.

    Returns (removed, kept, forbidden). A line that will not parse is kept
    untouched: this removes one known entry, it does not tidy the file.
    """
    kept: List[str] = []
    removed: Optional[dict] = None
    for line in lines:
        try:
            record = json.loads(line)
        except Exception:
            kept.append(line)
            continue
        if record.get("id") != target_id:
            kept.append(line)
            continue
        if not _may_delete_sub_record(record, user_id, is_officer):
            return None, [], True
        removed = record
    return removed, kept, False


def _deletion_announcement(record: dict, date_iso: str, actor_label: str) -> str:
    """The line posted when somebody removes a sub request or a claim."""
    kind = "Request" if record.get("kind") == "sub_request" else "Claim"
    station = record.get("station") or "Unknown"
    pretty_date = _format_date_for_notification(date_iso)
    return f"**{kind} Deleted**: {actor_label} removed the item for **{station}** on {pretty_date}."


def _join_stations(names: List[str]) -> str:
    """"Lot 50", "Lot 50 and HOP", "Lot 50, HOP, and West Hall"."""
    if len(names) >= 3:
        return ", ".join(names[:-1]) + f", and {names[-1]}"
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return names[0] if names else ""


def _requester_mention(requester: Any, requester_name: str) -> str:
    """A mention for whoever asked for the substitute, or a readable stand-in."""
    if requester and str(requester).isdigit():
        return f"<@{requester}>"
    return requester_name or "someone"


def _claim_announcement(claimer_id: Any, claims_by_date: Dict[str, List[tuple]]) -> str:
    """The single line posted to the feeding channel for a batch of claims.

    One line per batch rather than one per shift: a volunteer picking up four
    days of a request should not produce four pings.
    """
    mentions: List[str] = []
    date_bits: List[str] = []
    for date_iso, items in claims_by_date.items():
        for _station, requester, requester_name in items:
            mention = _requester_mention(requester, requester_name)
            #First-seen order. This was a set, so with two requesters the line
            #read differently from one run to the next.
            if mention not in mentions:
                mentions.append(mention)
        stations_text = _join_stations([station for station, _req, _name in items])
        try:
            when = datetime.fromisoformat(date_iso)
            day_prefix = f"{when.strftime('%A')}, "
            pretty_date = when.strftime("%m/%d/%Y")
        except (TypeError, ValueError):
            day_prefix = ""
            pretty_date = date_iso
        date_bits.append(f"{stations_text} on {day_prefix}{pretty_date}")

    whose = " and ".join(mentions) if mentions else "someone"
    return (
        f"<@{claimer_id}> picked up {whose}'s substitute request for "
        + " and ".join(date_bits)
    )


def _display_name_for(names: Dict[int, str], raw: Any) -> str:
    """Resolved display name for a Discord id, which may not be numeric."""
    try:
        return names.get(int(raw), "")
    except (TypeError, ValueError):
        return ""


def _collect_sub_request_items(files: Any) -> Tuple[Dict[tuple, Any], List[dict], set, set]:
    """Read the sub logs into the shape the open-requests view needs.

    Returns the claims made against each (request, station, date), one item per
    requested station, and the requester and assignee ids that still need a
    display name looked up. A row the log cannot parse is skipped rather than
    failing the whole listing.
    """
    accepted_map: Dict[tuple, Any] = {}
    items: List[dict] = []
    requester_ids: set = set()
    assignee_ids: set = set()

    for _path, rows in files:
        try:
            for record in rows:
                status = record.get("status")
                stations = record.get("stations") or (
                    [record.get("station")] if record.get("station") else []
                )
                dates = record.get("dates") or []
                date_iso = dates[0] if dates else None
                record_id = record.get("id")
                if status == "accepted":
                    assignee = record.get("assignee")
                    if assignee:
                        try:
                            assignee_ids.add(int(assignee))
                        except ValueError:
                            pass
                    for station in stations:
                        accepted_map[
                            (record.get("parent_id") or record_id, station, date_iso)
                        ] = assignee
                elif status == "requested":
                    requester = record.get("requester")
                    requester_name = record.get("requester_name") or ""
                    if requester and not requester_name:
                        try:
                            requester_ids.add(int(requester))
                        except ValueError:
                            pass
                    for station in stations:
                        items.append({
                            "id": record_id,
                            "station": station,
                            "date": date_iso,
                            #Strings, so the UI gets stable JSON rather than
                            #numbers it might round.
                            "requester_id": str(requester) if requester else "",
                            "requester_name": requester_name,
                            "assignee_id": None,
                            "assignee_name": record.get("assignee_name") or "",
                        })
        except Exception:
            #A malformed line in one month's log should not hide the others.
            continue
    #A shift posted under two request ids is covered once either is claimed,
    #so the other copy must not keep showing as open. Earliest claim wins.
    requester_of = {item["id"]: item["requester_id"] for item in items if item.get("requester_id")}
    for (parent, station, date_iso), assignee in list(accepted_map.items()):
        requester = requester_of.get(parent)
        if requester and assignee:
            accepted_map.setdefault(_shift_key(requester, station, date_iso), assignee)
    return accepted_map, items, requester_ids, assignee_ids


def _bucket_sub_requests(
    items: List[dict],
    accepted_map: Dict[tuple, Any],
    *,
    today: date,
    requester_names: Dict[int, str],
    assignee_names: Dict[int, str],
) -> Dict[str, List[dict]]:
    """Split sub requests into available, upcoming filled, and past.

    A date in the past goes to `past` whether or not anybody took it; everything
    else is `upcoming_filled` if claimed and `available` if not.
    """
    buckets: Dict[str, List[dict]] = {"available": [], "upcoming_filled": [], "past": []}
    for item in items:
        date_iso = item.get("date")
        try:
            when = datetime.fromisoformat(date_iso).date() if date_iso else None
        except (TypeError, ValueError):
            when = None
        assignee = accepted_map.get((item.get("id"), item.get("station"), date_iso))
        if not assignee and item.get("requester_id"):
            assignee = accepted_map.get(
                _shift_key(item["requester_id"], item.get("station"), date_iso)
            )

        out = dict(item)
        if item.get("requester_id") and not item.get("requester_name"):
            out["requester_name"] = _display_name_for(requester_names, item["requester_id"])
        if assignee:
            out["assignee_id"] = str(assignee)
            if not out.get("assignee_name"):
                out["assignee_name"] = _display_name_for(assignee_names, assignee)

        out["date_raw"] = date_iso
        #Anchor a bare date to noon so a browser west of UTC does not render it
        #as the day before.
        if date_iso and len(str(date_iso)) == 10 and "T" not in str(date_iso):
            out["date"] = f"{date_iso}T12:00:00"

        if when and when < today:
            buckets["past"].append(out)
        elif assignee:
            buckets["upcoming_filled"].append(out)
        else:
            buckets["available"].append(out)
    return buckets


_SUB_MONTH_KEY_RE = re.compile(r"^\d{4}-\d{2}$")


def _upcoming_sub_month_keys(all_keys: List[str], today: date) -> List[str]:
    """Return sorted YYYY-MM keys for the current month and any future months."""
    current_key = f"{today.year:04d}-{today.month:02d}"
    return sorted(
        key for key in (all_keys or [])
        if isinstance(key, str) and _SUB_MONTH_KEY_RE.match(key) and key >= current_key
    )


def _load_sub_files_for_scope(
    feed_mod: Any,
    scope: str,
    today: date,
    *,
    copy: Optional[bool] = None,
) -> List[Tuple[str, List[dict]]]:
    """Load substitute log files scoped to the requested tab ('upcoming', 'past', or all)."""
    norm_scope = (scope or "").strip().lower()
    extra_kwargs: Dict[str, Any] = {} if copy is None else {"copy": copy}
    if norm_scope == "upcoming":
        month_keys = _upcoming_sub_month_keys(feed_mod._all_sub_month_keys(), today)
        return feed_mod._load_sub_files(
            month_keys=month_keys,
            include_legacy=False,
            **extra_kwargs,
        )
    return feed_mod._load_sub_files(
        month_keys=None,
        include_legacy=feed_mod.SUBS_LEGACY_FILE.exists(),
        **extra_kwargs,
    )


def _filter_sub_buckets_for_scope(
    buckets: Dict[str, List[dict]],
    scope: str,
) -> Dict[str, List[dict]]:
    """Trim bucketed sub requests to the requested scope while preserving the 3-key shape."""
    norm_scope = (scope or "").strip().lower()
    if norm_scope == "upcoming":
        return {
            "available": buckets.get("available", []),
            "upcoming_filled": buckets.get("upcoming_filled", []),
            "past": [],
        }
    if norm_scope == "past":
        return {
            "available": [],
            "upcoming_filled": [],
            "past": buckets.get("past", []),
        }
    return buckets


async def _resolve_sub_display_names(
    user_ids: Any,
    resolver: Callable[[int], Any],
) -> Dict[int, str]:
    """Resolve missing Discord display names concurrently."""
    unique_ids = sorted({int(uid) for uid in (user_ids or [])})
    if not unique_ids:
        return {}
    results = await asyncio.gather(
        *(resolver(uid) for uid in unique_ids),
        return_exceptions=True,
    )
    resolved: Dict[int, str] = {}
    for uid, display in zip(unique_ids, results):
        if isinstance(display, str) and display:
            resolved[uid] = display
    return resolved


def _record_stations(record: dict) -> List[str]:
    return [
        str(v) for v in (
            record.get("stations")
            or ([record.get("station")] if record.get("station") else [])
        )
    ]


def _shift_key(requester: Any, station: str, date_iso: str) -> tuple:
    """The shift a claim covers: whose, which station, which day.

    Distinct from a (request id, station, date) claim key: the same shift can
    sit under two request ids when a request was posted twice, and it must
    still only be taken once.
    """
    return ("shift", str(requester), str(station), str(date_iso))


def _index_sub_records(
    files: Any,
) -> Tuple[Dict[str, dict], set]:
    """Open sub requests by id, and the claims already taken.

    Both come from the server's own logs, never from the request body: a claim
    names an id and nothing else is trusted, so a client cannot turn its own
    strings into a Discord mention. Taken claims are keyed by
    (request id, station, date), which is the granularity a claim covers, and
    also by _shift_key, so a shift posted under two request ids is still only
    taken once. A claim whose request has since been deleted covers no shift.
    """
    requested: Dict[str, dict] = {}
    accepted = set()
    claims: List[tuple] = []
    for _path, rows in files:
        for record in rows:
            record_id = str(record.get("id") or "")
            dates = record.get("dates") or []
            date_iso = str(dates[0]) if dates else ""
            if record.get("status") == "requested" and record_id:
                requested[record_id] = record
            elif record.get("status") == "accepted":
                parent = str(record.get("parent_id") or record_id)
                for station in _record_stations(record):
                    accepted.add((parent, station, date_iso))
                    claims.append((parent, station, date_iso))
    for parent, station, date_iso in claims:
        source = requested.get(parent)
        if source and source.get("requester"):
            accepted.add(_shift_key(source.get("requester"), station, date_iso))
    return requested, accepted


def _drop_duplicate_requests(
    parsed_requests: List[dict],
    requester: Any,
    files: Any,
) -> Tuple[List[dict], List[dict]]:
    """Split a submission into what is new and what this requester already asked.

    Returns (kept, skipped), each a list of {date, stations}. Asking twice for
    the same station on the same day used to file a second request that could
    be claimed by a second volunteer, after which the morning and 8pm posts
    named different people for the one shift.
    """
    already = set()
    for _path, rows in files:
        for record in rows:
            if record.get("status") != "requested":
                continue
            if str(record.get("requester")) != str(requester):
                continue
            for date_iso in record.get("dates") or []:
                for station in _record_stations(record):
                    already.add((str(station), str(date_iso)))
    kept: List[dict] = []
    skipped: List[dict] = []
    for req in parsed_requests:
        date_iso = str(req["date"])
        new = [st for st in req["stations"] if (str(st), date_iso) not in already]
        old = [st for st in req["stations"] if (str(st), date_iso) in already]
        if new:
            kept.append({**req, "stations": new})
        if old:
            skipped.append({"date": date_iso, "stations": old})
    return kept, skipped


def _claim_month_keys(picks: Any) -> Optional[List[str]]:
    """Distinct month keys referenced by submitted claim picks.

    Returns None (triggering a full load) if any pick is malformed or has no
    parseable date so validation sees the complete log and reports the exact
    expected error.
    """
    if not isinstance(picks, list) or not picks:
        return None
    keys: List[str] = []
    for pick in picks:
        if not isinstance(pick, dict):
            return None
        date_iso = _coerce_iso_date(pick.get("date") or "")
        if not date_iso:
            return None
        key = _feed._sub_month_key_from_date(date_iso)
        if not key:
            return None
        if key not in keys:
            keys.append(key)
    return keys or None


async def _resolve_display_names(
    uids: Any,
    bot_obj: Any,
    *,
    guild_id: Optional[int] = None,
    max_concurrency: int = 8,
) -> Dict[int, str]:
    """Resolve missing Discord display names concurrently with bounded concurrency."""
    unique_ids = list(dict.fromkeys(uids))
    if not unique_ids or bot_obj is None:
        return {}
    from .utils.username_cache import get_display_name as _get_display_name

    sem = asyncio.Semaphore(max(1, int(max_concurrency)))

    async def _lookup(uid: int) -> Tuple[int, str]:
        async with sem:
            display = await _get_display_name(uid, bot_obj, guild_id=guild_id)
            return uid, display or ""

    results = await asyncio.gather(*(_lookup(uid) for uid in unique_ids))
    return {uid: display for uid, display in results if display}


def _validate_sub_claims(
    picks: Any,
    requested: Dict[str, dict],
    accepted: set,
) -> Tuple[List[tuple], Optional[Tuple[int, str]]]:
    """Check every claim before any of them is written.

    Returns (validated, None) or ([], (status, message)). All-or-nothing on
    purpose: a malformed later pick must not leave an earlier one half-applied
    in the log. Each validated entry carries the station, date, requester and
    requester name read off the stored request rather than off the body.
    """
    if not isinstance(picks, list) or len(picks) > _MAX_SUBREQUEST_DATES:
        return [], (400, "Invalid picks")

    validated: List[tuple] = []
    pending = set()
    for pick in picks:
        if not isinstance(pick, dict):
            return [], (400, "Invalid claim")
        parent_id = str(pick.get("id") or "")
        source = requested.get(parent_id)
        if not source:
            return [], (404, "Substitute request not found")
        station = str(pick.get("station") or "").strip()
        date_iso = _coerce_iso_date(pick.get("date") or "")
        if not date_iso:
            return [], (400, "Invalid date")
        source_dates = [str(v) for v in (source.get("dates") or [])]
        source_stations = _record_stations(source)
        #The claim has to name a station and date the request actually asked
        #for, not just a request id that exists.
        if date_iso not in source_dates or station not in source_stations:
            return [], (400, "Claim does not match request")
        claim_key = (parent_id, station, date_iso)
        if claim_key in accepted or claim_key in pending:
            return [], (409, "Request already claimed")
        shift = _shift_key(source.get("requester"), station, date_iso)
        if shift in accepted or shift in pending:
            return [], (409, "That shift is already covered")
        pending.add(claim_key)
        pending.add(shift)
        validated.append((
            parent_id, station, date_iso,
            source.get("requester"), source.get("requester_name") or "",
        ))
    return validated, None


async def _authorized(
    request: web.Request,
    *,
    require_view: bool = False,
    require_edit: bool = False,
) -> Tuple[Optional[dict], Optional[web.Response]]:
    """Authorize a request that changes something: permissions, then CSRF.

    Returns (session, None) or (None, response). Having this in one place is
    the point: a CSRF token only means anything once the session is known good,
    and a new write endpoint cannot quietly skip the check by forgetting to
    copy it in.
    """
    session, error = await _require_permissions(
        request, require_view=require_view, require_edit=require_edit
    )
    if error:
        return None, error
    csrf_error = _require_csrf(request, session)
    if csrf_error:
        return None, csrf_error
    return session, None


async def _authorized_json(
    request: web.Request,
    *,
    require_view: bool = False,
    require_edit: bool = False,
) -> Tuple[Optional[dict], Optional[dict], Optional[web.Response]]:
    """_authorized, plus the request's parsed JSON body.

    Returns (session, payload, None), or (None, None, response) as soon as a
    step fails. Only a body that will not parse is refused here; handlers still
    check the shape of what they were given.
    """
    session, error = await _authorized(
        request, require_view=require_view, require_edit=require_edit
    )
    if error:
        return None, None, error
    try:
        return session, await request.json(), None
    except Exception:
        return None, None, _with_cors(web.Response(status=400, text="Invalid JSON"), request)


#--- The Secure Save Endpoint ---
async def save_schedule(request):
    """Persist the feeding schedule to a local JSON file."""
    _session, data, error = await _authorized_json(
        request, require_view=True, require_edit=True
    )
    if error:
        return error

    schedule = data.get("schedule", {})
    meta = data.get("meta", {})
    effective_from = data.get("effective_from") or data.get("week")
    if not isinstance(schedule, dict):
        return _with_cors(web.Response(status=400, text="Schedule must be an object"), request)
    if not effective_from:
        return _with_cors(web.Response(status=400, text="effective_from is required"), request)

    try:
        meta_out = {**meta, "saved_at": int(time.time())}
        schedule_store.upsert_version(schedule, effective_from, meta_out)
    except Exception:
        logging.exception("Unexpected error when saving schedule")
        return _with_cors(web.Response(status=500, text="Failed to save schedule."), request)

    return _with_cors(web.json_response({"status": "ok"}), request)


async def get_schedule(request):
    """Load the last saved schedule if it exists; otherwise return empty slots."""
    _, error = await _require_permissions(request, require_view=True)
    if error:
        return error
    _debug(f"GET /api/schedule session_ok")
    
    #Helper to force all IDs to strings
    def stringify_schedule(sched):
        new_sched = {}
        for station, row in sched.items():
            #Cast each ID to string, handling None/0 as empty string
            new_sched[station] = [str(uid) if uid else "" for uid in row]
        return new_sched

    week_param = request.query.get("week")
    resolved = _resolve_schedule_for_date(week_param)
    sched = stringify_schedule(resolved.get("schedule", {}))
    stations = station_names(week_param)
    versions = schedule_store.load_versions()
    weeks = sorted([v.get("effective_from") for v in versions if v.get("effective_from") and v.get("effective_from") != _DEFAULT_SCHED_EFFECTIVE], reverse=True)
    if not weeks:
        weeks = [_week_start_iso()]

    #Every saved week, not just the one open in the editor. The substitute
    #calendar has to know which roster is in force on each future date.
    version_payload = []
    for version in versions:
        effective = str(version.get("effective_from") or "").strip()
        if not effective:
            continue
        raw_schedule = version.get("schedule") or {}
        if not isinstance(raw_schedule, dict):
            raw_schedule = {}
        allowed_stations = set(station_names(effective))
        version_payload.append({
            "effective_from": effective,
            "schedule": stringify_schedule({
                name: row for name, row in raw_schedule.items() if name in allowed_stations
            }),
        })

    payload = {
        "schedule": sched,
        "stations": stations,
        "effective_from": resolved.get("effective_from") if resolved.get("effective_from") != _DEFAULT_SCHED_EFFECTIVE else (week_param or _week_start_iso()),
        "weeks": weeks,
        "versions": version_payload,
        "meta": resolved.get("meta") or {}
    }
    _debug(f"/api/schedule returning stations={list(sched.keys())} effective_from={payload.get('effective_from')}")

    resp = web.json_response(payload)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return _with_cors(resp, request)

import discord
from discord.ext import commands


def _allowed_user_mentions(*user_ids: Any) -> discord.AllowedMentions:
    users = []
    for raw in user_ids:
        try:
            uid = int(raw)
        except (TypeError, ValueError):
            continue
        if uid > 0:
            users.append(discord.Object(id=uid))
    return discord.AllowedMentions(
        everyone=False,
        roles=False,
        users=users,
        replied_user=False,
    )


def _sanitize_spam_alert_content(content: str) -> str:
    """Prevent copied mass-mention text from being interpreted as a ping."""
    return re.sub(
        r"@(everyone|here)\b",
        lambda match: "@\u200b" + match.group(1),
        content or "",
        flags=re.IGNORECASE,
    )


def _allowed_spam_alert_mentions(officer_role_id: Any) -> discord.AllowedMentions:
    """Allow only the intentional officer-role ping in a spam alert."""
    try:
        role_id = int(officer_role_id or 0)
    except (TypeError, ValueError):
        role_id = 0
    roles = [discord.Object(id=role_id)] if role_id > 0 else []
    return discord.AllowedMentions(
        everyone=False,
        roles=roles,
        users=False,
        replied_user=False,
    )


from .config import settings
from .logger import (
    bind_log_context,
    log_event,
    log_action,
    reset_log_context,
)  #noqa: F401  #imported for shared use
from .intent_router import IntentRouter, Intent
from .handlers.misc import start_profile_scheduler, start_google_api_health_scheduler
from .services.local_photos import (
    ingest_message_images as _ingest_message_images,
    intake_target_for_message as _intake_target_for_message,
    is_intake_message as _is_intake_message,
    sync_missing_local_photos as _sync_missing_local_photos,
    start_photo_metadata_sheet_sync_scheduler,
)
from .services.catabase_sheet_sync import start_catabase_photo_sync_scheduler
from .services.profile_cache import start_profile_cache_scheduler
from .handlers import feeding as _feed
from .stations import station_names, station_definitions, save_stations_version, station_versions
from UserInterface.sub_request_linker import build_open_sub_requests_view


intent_router = IntentRouter()

SPAM_ALERTS: Dict[int, Dict[str, Any]] = {}
_SPAM_ALERT_TTL_SEC = 86400

# Emoji that trigger CV identify feedback persistence. Must stay a superset of
# the symbols accepted by vision_feedback._canonical_feedback_symbol so the
# emoji gate in on_raw_reaction_add never drops a real ✅/❌ vote. Gating here
# keeps the ~90% of non-feedback reactions off the thread pool.
_CV_FEEDBACK_EMOJIS = {"✅", "✔", "✔️", "❌", "❎", "✖", "✖️"}


def _evict_stale_spam_alerts() -> None:
    """Remove spam alert entries that moderators never acted on within the TTL."""
    now = time.time()
    stale = [mid for mid, data in SPAM_ALERTS.items()
             if (now - data.get("timestamp", now)) > _SPAM_ALERT_TTL_SEC]
    for mid in stale:
        SPAM_ALERTS.pop(mid, None)

#------- Discord intents & bot -------
intents = discord.Intents.default()
intents.message_content = True
intents.members = True
intents.guilds = True
intents.reactions = True


class TomCatBot(commands.Bot):
    async def close(self) -> None:
        if getattr(self, "_tomcat_shutdown_started", False):
            _arm_forced_exit(float(_SHUTDOWN_TIMEOUT_SEC))
            await super().close()
            return
        self._tomcat_shutdown_started = True
        _arm_forced_exit(float(_SHUTDOWN_TIMEOUT_SEC))
        log_action("shutdown_start", "bot", f"timeout_sec={_SHUTDOWN_TIMEOUT_SEC:.1f}")
        try:
            _cancel_background_tasks_now()
        except Exception as e:
            log_action("shutdown_cancel_error", "background_tasks", f"{type(e).__name__}: {e!r}")
        try:
            _cancel_pending_asyncio_tasks_now()
        except Exception as e:
            log_action("shutdown_cancel_error", "asyncio_tasks", f"{type(e).__name__}: {e!r}")
        try:
            await super().close()
        finally:
            _shutdown_runtime_helpers()


bot = TomCatBot(command_prefix=settings.command_prefix, intents=intents)

#------- Import real handlers -------
#Cats / Feeding and Dues handlers already use the (intent, ctx) signature
from .handlers.cats import handle_cat_show as _handle_cat_show, handle_cat_photo as _handle_cat_photo
from .handlers.feeding import start_feeding_scheduler, start_morning_scheduler, handle_feeding_inquiry as _handle_feeding_status
#Dues: no background scheduler; admin-only Gmail test is routed directly from the router
from .handlers.dues import start_dues_scheduler
from .handlers.gmail import start_gmail_logging_scheduler
from .services.gallery_retrain import start_gallery_retrain_scheduler, set_gallery_retrain_notifier

from .handlers.admin import handle_silent_mode as _handle_silent_mode_raw
from .handlers.misc import handle_misc as _handle_misc_raw

from .handlers.vision import handle_cv_detect, handle_cv_crop, handle_cv_identify
from .handlers.labeler import get_labeler_routes, kickoff_boot_cache_warm_startup
from .utils.permissions import is_officer


#--- Muted wrappers: run handlers but drop outbound sends ---
class _MuteChannel:
    """Proxy channel object that records outbound messages without sending them."""
    def __init__(self, real, label_fn):
        self._real = real
        self._label_fn = label_fn
        self.id = getattr(real, "id", None)
        self.name = getattr(real, "name", None)

    async def send(self, content=None, **kwargs):
        #Log what would have been sent; don’t actually send.
        from .logger import log_action  #local import to avoid cycles
        #Prefer a short preview of content or note an embed
        preview = ""
        if content:
            preview = str(content)
        elif "embed" in kwargs and kwargs["embed"] is not None:
            preview = "embed"
        else:
            preview = "(no content)"
        log_action(
            "muted_send",
            f"channel={self._label_fn(self._real)}",
            preview[:120],
        )
        return None  #mimic coroutine

    def __getattr__(self, name):
        #Delegate unknown attributes/methods to the real channel
        return getattr(self._real, name)

class _MuteMessage:
    """Lightweight message proxy used when silent mode blocks replies."""
    def __init__(self, real_msg, muted_channel):
        #Keep attributes handlers touch; forward everything else if needed
        self._real = real_msg
        self.channel = muted_channel
        self.author = real_msg.author
        #Preserve common identifiers used by router/handlers
        self.id = getattr(real_msg, "id", None)
        self.guild = getattr(real_msg, "guild", None)
        self.content = real_msg.content
        self.clean_content = getattr(real_msg, "clean_content", self.content)
        self.attachments = getattr(real_msg, "attachments", [])

    def __getattr__(self, name):
        #Delegate any other attributes to the real discord.Message
        return getattr(self._real, name)


async def _handle_misc_adapter(intent: Intent, ctx: Dict[str, Any]) -> None:
    """Bridge router intent signature into the legacy misc handler."""
    message: discord.Message = ctx["message"]
    await _handle_misc_raw(message, now_ts=time.time(), allow_in_channels=None)


def _user_label(u: Union[discord.Member, discord.User]) -> str:
    """Return a human readable label for logging/alerts."""
    return getattr(u, "name", "unknown")



def _channel_label(ch: discord.abc.Messageable) -> str:
    """Pretty-print channels/threads for logs and muted output."""
    #Guild text channel
    if isinstance(ch, discord.TextChannel):
        return f"#{ch.name}"
    #Thread inside a parent channel; parent can be None so guard it
    if isinstance(ch, discord.Thread):
        parent = getattr(ch, "parent", None)
        parent_prefix = f"#{parent.name}/" if parent and getattr(parent, "name", None) else ""
        return f"{parent_prefix}{ch.name}"
    #1:1 DM (recipient is Optional[User])
    if isinstance(ch, discord.DMChannel):
        return "DM"
    #Group DM, Stage, Voice, PartialMessageable, whatever else
    name = getattr(ch, "name", None)
    return f"#{name}" if isinstance(name, str) and name else ch.__class__.__name__.lower()


def _format_date_for_notification(date_iso: str) -> str:
    """Formats an ISO date string into 'Weekday, MM/DD/YYYY'."""
    try:
        #Handles both 'YYYY-MM-DD' and 'YYYY-MM-DDTHH:MM:SS'
        dt = datetime.fromisoformat(date_iso.split('T')[0])
        dow = dt.strftime("%A")
        date_pretty = dt.strftime("%m/%d/%Y")
        return f"{dow}, {date_pretty}"
    except (ValueError, TypeError):
        return date_iso #Fallback to original string if something is wrong




#------- Adapters to unify handler signatures -------
async def handle_cat_show(intent: Intent, ctx: Dict[str, Any]) -> None:
    await _handle_cat_show(intent, ctx)

async def handle_feeding_status(intent: Intent, ctx: Dict[str, Any]) -> None:
    await _handle_feeding_status(intent, ctx)

#Admin handler expects (args, ctx) where args == intent.data
async def handle_silent_mode(intent: Intent, ctx: Dict[str, Any]) -> None:
    await _handle_silent_mode_raw(intent.data, ctx)

#Misc handler expects (message, *, now_ts, allow_in_channels)
async def handle_misc(intent: Intent, ctx: Dict[str, Any]) -> None:
    message: discord.Message = ctx["message"]
    await _handle_misc_raw(message, now_ts=time.time(), allow_in_channels=None)

async def handle_cat_profile(intent: Intent, ctx: Dict[str, Any]) -> None:
    await _handle_cat_show(intent, ctx)

async def handle_cat_photo(intent: Intent, ctx: Dict[str, Any]) -> None:
    await _handle_cat_photo(intent, ctx)



#invites_cache
message_cache: dict[int, str] = {}
invites_cache: dict[int, dict[str, int]] = {}
_invite_refresh_locks: dict[int, asyncio.Lock] = {}
_invite_refresh_ts: dict[int, float] = {}
INVITE_REFRESH_COOLDOWN_SEC = int(os.getenv("INVITE_REFRESH_COOLDOWN_SEC", "10") or "10")

#Maps user_id -> invite code they joined with, populated on member join. Used to
#annotate spam alerts so officers can spot a compromised invite. Cleared on restart,
#so _lookup_join_invite_code falls back to scanning the ndjson join logs on disk.
member_invite_codes: dict[int, str] = {}


def _lookup_join_invite_code(user_id: int) -> Optional[str]:
    """Return the invite code a user joined with, from memory or the ndjson logs."""
    uid = int(user_id or 0)
    if not uid:
        return None
    cached = member_invite_codes.get(uid)
    if cached:
        return cached
    #Fall back to disk: scan newest join logs first (the bot restarts daily).
    try:
        from .logger import LOG_DIR_MACHINE
        files = sorted(Path(LOG_DIR_MACHINE).glob("*/*.ndjson"), reverse=True)
    except Exception:
        return None
    for path in files[:120]:
        found = None
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or '"member_join"' not in line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    if rec.get("event") == "member_join" and int(rec.get("user_id", 0) or 0) == uid:
                        code = rec.get("invite_code")
                        if code:
                            found = code  #keep last (most recent) match in this day's file
        except Exception:
            continue
        if found:
            return found
    return None


#Persistent tally of officer-confirmed bot bans per invite code. A high count means
#that invite is being scraped/leaked, so future spam alerts can surface "joined via an
#invite that's already produced N bots" without adding any friction for real members.
INVITE_FLAGS_PATH = Path("logs/invite_flags.json")
invite_flags: dict[str, dict] = {}


def _load_invite_flags() -> None:
    """Load the invite-flag tally from disk (best-effort; survives daily restart)."""
    global invite_flags
    try:
        if INVITE_FLAGS_PATH.exists():
            invite_flags = json.loads(INVITE_FLAGS_PATH.read_text(encoding="utf-8")) or {}
    except Exception:
        invite_flags = {}


def _save_invite_flags() -> None:
    """Persist the tally atomically so a crash mid-write can't corrupt it."""
    try:
        INVITE_FLAGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = INVITE_FLAGS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(invite_flags, ensure_ascii=False), encoding="utf-8")
        tmp.replace(INVITE_FLAGS_PATH)
    except Exception:
        pass


def _invite_bot_ban_count(code: Optional[str]) -> int:
    """Return how many confirmed bots have previously come through this invite."""
    if not code:
        return 0
    return int((invite_flags.get(code) or {}).get("bot_bans", 0))


def _flag_invite_bot_ban(code: Optional[str], inviter_id: Optional[int] = None) -> int:
    """Record one officer-confirmed bot ban against an invite; return the new total."""
    if not code:
        return 0
    rec = invite_flags.get(code) or {"bot_bans": 0}
    rec["bot_bans"] = int(rec.get("bot_bans", 0)) + 1
    rec["last_ts"] = time.time()
    if inviter_id:
        rec["inviter_id"] = int(inviter_id)
    invite_flags[code] = rec
    _save_invite_flags()
    return rec["bot_bans"]


_load_invite_flags()


async def _fetch_invites(guild: discord.Guild, *, force: bool = False) -> Optional[list[discord.Invite]]:
    """Fetch invites with a per-guild cooldown to avoid rate limits."""
    if not guild.me.guild_permissions.manage_guild:
        print(f"Warning: Missing 'Manage Server' permission in '{guild.name}' to track invites.")
        return None
    gid = int(getattr(guild, "id", 0) or 0)
    if not gid:
        return None
    lock = _invite_refresh_locks.setdefault(gid, asyncio.Lock())
    async with lock:
        now = time.time()
        last = _invite_refresh_ts.get(gid, 0.0)
        if not force and (now - last) < INVITE_REFRESH_COOLDOWN_SEC:
            return None
        _invite_refresh_ts[gid] = now
        try:
            return await guild.invites()
        except Exception:
            return None

async def _refresh_invites(guild: discord.Guild, *, force: bool = False) -> None:
    """Refreshes the invite cache for a given guild."""
    invites = await _fetch_invites(guild, force=force)
    if not invites:
        return
    invites_cache[guild.id] = {inv.code: inv.uses or 0 for inv in invites}

#TomCatUI

def _cors_headers(request: web.Request) -> Dict[str, str]:
    origin = request.headers.get("Origin")
    allow_origin = origin if origin and _origin_is_allowed(origin) else None

    headers = {
        "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization, X-CSRF-Token, X-TC-CSRF",
        "Vary": "Origin",
    }
    _debug(f"CORS origin={origin!r} allow_origin={allow_origin!r}")
    if allow_origin:
        headers["Access-Control-Allow-Origin"] = allow_origin
        headers["Access-Control-Allow-Credentials"] = "true"
        headers["Access-Control-Max-Age"] = str(CORS_MAX_AGE_SECONDS)
    return headers


def _with_cors(resp: web.StreamResponse, request: web.Request) -> web.StreamResponse:
    resp.headers.update(_cors_headers(request))
    return resp


#Static assets are read from disk only when the file changes. They were being
#read and decoded inside the request handler on every hit, and labeler.js alone
#is ~340KB -- enough synchronous work to stall the event loop on each page load.
#Bytes are cached rather than text so responses skip the encode as well.
#(filename, prefix) -> (file stamp, response body, ETag). The prefix is part of
#the key because it is part of the payload: labeler.js is served with its
#feature flags prepended.
_static_asset_cache: Dict[tuple[str, bytes], tuple[tuple[float, int], bytes, str]] = {}


def _static_asset(filename: str, prefix: bytes = b"") -> tuple[bytes, str]:
    """Repo-root asset as response-ready bytes plus its ETag.

    Cached against the file's mtime and size, so a deploy is picked up without a
    request costing a read.
    """
    stat = os.stat(filename)
    stamp = (stat.st_mtime, stat.st_size)
    key = (filename, prefix)
    cached = _static_asset_cache.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1], cached[2]
    #Text mode on purpose: labeler.js is stored with CRLF endings and has always
    #gone out with them translated. Reading it as bytes would change the payload.
    with open(filename, "r", encoding="utf-8") as handle:
        body = prefix + handle.read().encode("utf-8")
    etag = f'"{hashlib.sha256(body).hexdigest()[:32]}"'
    _static_asset_cache[key] = (stamp, body, etag)
    return body, etag


def _if_none_match_has(request: web.Request, etag: str) -> bool:
    """Whether the client already holds this exact version."""
    header = request.headers.get("If-None-Match", "")
    if not header:
        return False
    if header.strip() == "*":
        return True
    #A browser may send several, and may weaken them with a W/ prefix.
    return any(
        candidate.strip().removeprefix("W/") == etag
        for candidate in header.split(",")
    )


def _static_asset_route(
    filename: str,
    content_type: str,
    *,
    prefix: bytes = b"",
    missing_text: Optional[str] = None,
):
    """Build a static asset handler that serves one repo-root file.

    When requested with a ``?v=`` query parameter matching the first 12
    characters of the asset's ETag (as stamped into index.html), the response
    is marked publicly cacheable and immutable so browsers and CDNs avoid
    revalidation round trips. Unversioned or stale-version requests keep
    ``Cache-Control: no-cache`` with ETag / 304 validation.
    """
    not_found = missing_text or f"{filename} not found"

    async def handler(request: web.Request) -> web.Response:
        try:
            body, etag = _static_asset(filename, prefix)
        except OSError:
            return web.Response(text=not_found, status=404)
        if _if_none_match_has(request, etag):
            resp = web.Response(status=304)
        else:
            resp = web.Response(body=body, content_type=content_type, charset="utf-8")
        asset_hash = etag.strip('"')[:12]
        if request.query.get("v") == asset_hash:
            cache_control = "public, max-age=31536000, immutable"
        else:
            cache_control = "no-cache"
        resp.headers["ETag"] = etag
        resp.headers["Cache-Control"] = cache_control
        return resp

    handler.__name__ = "get_" + filename.replace("-", "_").replace(".", "_")
    return handler


_LOCAL_ASSET_TAG_RE = re.compile(
    r'(<(?:link|script|meta)\b[^>]*?\b(?:href|src|data-asset)=)(["\'])'
    r'(/?[A-Za-z0-9._-]+\.(?:css|js))'
    r'(?:\?[^"\']*)?'
    r'\2',
    re.IGNORECASE,
)

#Rendered HTML cache keyed by (filename, sorted asset prefixes) ->
#(html stamp, referenced local assets, asset stamps, rendered bytes, ETag).
_stamped_html_cache: Dict[
    tuple[str, tuple[tuple[str, bytes], ...]],
    tuple[
        tuple[float, int],
        tuple[str, ...],
        tuple[Optional[tuple[float, int]], ...],
        bytes,
        str,
    ],
] = {}


def _file_stamp(filename: str) -> Optional[tuple[float, int]]:
    try:
        stat = os.stat(filename)
        return (stat.st_mtime, stat.st_size)
    except OSError:
        return None


def _stamped_html_asset(
    filename: str,
    asset_prefixes: Optional[Dict[str, bytes]] = None,
) -> tuple[bytes, str]:
    """Repo-root HTML with ?v=<sha256> stamped onto local stylesheet/script tags.

    Cached against the mtime and size of both the HTML file and every local
    asset it references, so edits to any CSS/JS asset automatically bust caches
    on the next request without restarting the server or editing index.html.
    """
    html_stat = os.stat(filename)
    html_stamp = (html_stat.st_mtime, html_stat.st_size)
    prefixes = asset_prefixes or {}
    key = (filename, tuple(sorted(prefixes.items())))
    cached = _stamped_html_cache.get(key)
    if cached is not None and cached[0] == html_stamp:
        current_stamps = tuple(_file_stamp(name) for name in cached[1])
        if current_stamps == cached[2]:
            return cached[3], cached[4]

    with open(filename, "r", encoding="utf-8") as handle:
        html_text = handle.read()

    referenced: list[str] = []
    stamps_by_name: Dict[str, Optional[tuple[float, int]]] = {}
    hashes_by_name: Dict[str, Optional[str]] = {}

    def _stamp_tag(match: re.Match[str]) -> str:
        lead, quote, raw_path = match.group(1), match.group(2), match.group(3)
        asset_name = raw_path.lstrip("/")
        if asset_name not in stamps_by_name:
            referenced.append(asset_name)
            try:
                asset_stat = os.stat(asset_name)
                _, asset_etag = _static_asset(asset_name, prefixes.get(asset_name, b""))
                stamps_by_name[asset_name] = (asset_stat.st_mtime, asset_stat.st_size)
                hashes_by_name[asset_name] = asset_etag.strip('"')[:12]
            except OSError:
                stamps_by_name[asset_name] = None
                hashes_by_name[asset_name] = None
        short_hash = hashes_by_name[asset_name]
        if short_hash is None:
            return match.group(0)
        return f"{lead}{quote}{raw_path}?v={short_hash}{quote}"

    stamped = _LOCAL_ASSET_TAG_RE.sub(_stamp_tag, html_text)
    body = stamped.encode("utf-8")
    etag = f'"{hashlib.sha256(body).hexdigest()[:32]}"'
    ref_tuple = tuple(referenced)
    stamp_tuple = tuple(stamps_by_name[name] for name in ref_tuple)
    _stamped_html_cache[key] = (html_stamp, ref_tuple, stamp_tuple, body, etag)
    return body, etag


def _stamped_html_route(
    filename: str,
    asset_prefixes: Optional[Dict[str, bytes]] = None,
    *,
    missing_text: Optional[str] = None,
):
    """Build a revalidating HTML handler that stamps local asset content hashes."""
    not_found = missing_text or f"{filename} not found"
    prefixes = dict(asset_prefixes) if asset_prefixes else None

    async def handler(request: web.Request) -> web.Response:
        try:
            body, etag = _stamped_html_asset(filename, prefixes)
        except OSError:
            return web.Response(text=not_found, status=404)
        if _if_none_match_has(request, etag):
            resp = web.Response(status=304)
        else:
            resp = web.Response(body=body, content_type="text/html", charset="utf-8")
        resp.headers["ETag"] = etag
        resp.headers["Cache-Control"] = "no-cache"
        return _with_cors(resp, request)

    handler.__name__ = "get_" + filename.replace("-", "_").replace(".", "_")
    return handler


def _labeler_feature_prefix() -> bytes:
    """Frontend feature flags, so rollouts can be toggled without editing JS."""
    flags = {
        "prefetchRetryFix": bool(LABELER_PREFETCH_RETRY_FIX),
        "classifyReadyRelax": bool(LABELER_CLASSIFY_READY_RELAX),
    }
    return (
        "globalThis.__LABELER_FEATURES = Object.assign({}, globalThis.__LABELER_FEATURES || {}, "
        f"{json.dumps(flags, separators=(',', ':'))});\n"
    ).encode("utf-8")


_CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "base-uri 'self'",
    "object-src 'none'",
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com data:",
    "img-src 'self' data: blob: https:",
    "connect-src 'self' https://ui.catsofuta.org https://discord.com https://*.discord.com",
    "form-action 'self' https://discord.com",
    "frame-ancestors https://discord.com https://*.discord.com https://*.discordsays.com",
])


def _apply_security_headers(response: web.StreamResponse, request: web.Request) -> web.StreamResponse:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), geolocation=(), microphone=()")
    response.headers.setdefault("Content-Security-Policy", _CONTENT_SECURITY_POLICY)
    forwarded_proto = (request.headers.get("X-Forwarded-Proto") or "").split(",", 1)[0].strip().lower()
    if request.secure or forwarded_proto == "https":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
    return response


@web.middleware
async def security_headers_middleware(request: web.Request, handler):
    try:
        response = await handler(request)
    except web.HTTPException as exc:
        response = exc
    return _apply_security_headers(response, request)


def _trusted_client_ip(request: web.Request) -> str:
    return trusted_client_ip(request.remote, request.headers.get("CF-Connecting-IP"))


@web.middleware
async def rate_limit_middleware(request: web.Request, handler):
    """Limit requests per client to reduce abuse of the web API."""
    #Periodically prune stale rate-limit buckets to prevent unbounded growth.
    global _RATE_LIMIT_LAST_EVICTION
    now_mono = time.monotonic()
    if now_mono - _RATE_LIMIT_LAST_EVICTION > _RATE_LIMIT_EVICTION_INTERVAL_SEC:
        _RATE_LIMIT_LAST_EVICTION = now_mono
        now_wall = time.time()
        stale_keys = [
            k for k, dq in _rate_limit_counters.items()
            if not dq or (now_wall - dq[-1]) > RATE_LIMIT_WINDOW_SECONDS
        ]
        for k in stale_keys:
            _rate_limit_counters.pop(k, None)
        #Evict expired spam alerts while we are already doing periodic work.
        _evict_stale_spam_alerts()
    client_ip = _trusted_client_ip(request)
    if client_ip == "unknown":
        peername = request.transport.get_extra_info("peername") if request.transport else None
        if isinstance(peername, (tuple, list)) and peername:
            client_ip = peername[0]
        elif isinstance(peername, str):
            client_ip = peername
    client_id = client_ip or "unknown"
    is_labeler_api = request.path.startswith("/api/labeler") and request.method != "OPTIONS"
    labeler_session: dict | None = None
    if is_labeler_api:
        # A signed session gets its own failure bucket even on shared campus Wi-Fi.
        # Live membership, permissions and CSRF are still checked below.
        signed = _get_session_from_request(request)
        request["tc_verified_session"] = signed
        signed_id = (signed or {}).get("user_id")
        unauth_key = (f"labeler:failed-user:{signed_id}" if signed_id
                      else f"labeler:unauth:{client_id}")
        now_auth = time.time()
        unauth_bucket = _rate_limit_counters.get(unauth_key)
        if unauth_bucket is not None:
            while unauth_bucket and now_auth - unauth_bucket[0] > RATE_LIMIT_WINDOW_SECONDS:
                unauth_bucket.popleft()
            if len(unauth_bucket) >= RATE_LIMIT_MAX_REQUESTS:
                route_resource = getattr(getattr(request.match_info, "route", None), "resource", None)
                route = str(getattr(route_resource, "canonical", "") or request.path)
                log_action(
                    "labeler_http_rate_limited",
                    f"{request.method} {route}; uid=; session=",
                    f"status=429; limit={RATE_LIMIT_MAX_REQUESTS}",
                )
                return _with_cors(web.Response(status=429, text="Too many requests"), request)
        session, error = await _get_live_session(request)
        if error:
            _rate_limit_counters.setdefault(unauth_key, deque()).append(time.time())
            return error
        request["tc_session"] = session
        labeler_session = session
        perms = session.get("permissions", {}) or {}
        if not (perms.get("is_officer") or perms.get("can_label_photos")):
            _rate_limit_counters.setdefault(unauth_key, deque()).append(time.time())
            return _with_cors(web.Response(status=403, text="Not authorized for labeler"), request)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            expected = str(session.get("csrf") or "")
            provided = request.headers.get("X-CSRF-Token") or request.headers.get("X-TC-CSRF") or ""
            if not expected or not provided or not hmac.compare_digest(expected, str(provided)):
                _rate_limit_counters.setdefault(unauth_key, deque()).append(time.time())
                return _with_cors(web.Response(status=403, text="Missing or invalid CSRF token"), request)

    labeler_payload: dict = {}
    labeler_session_id = ""
    if is_labeler_api:
        labeler_session_id = str(request.query.get("labeler_session_id") or "").strip()
        if request.method not in {"GET", "HEAD"} and request.content_type == "application/json":
            try:
                payload = await request.json()
                request["labeler_json_parsed"] = True
                request["labeler_json_body"] = payload
                request["labeler_json_error"] = None
                if isinstance(payload, dict):
                    labeler_payload = payload
                    labeler_session_id = str(
                        payload.get("labeler_session_id") or labeler_session_id
                    ).strip()
            except Exception as exc:
                #The endpoint keeps ownership of malformed request handling.
                request["labeler_json_parsed"] = True
                request["labeler_json_body"] = None
                request["labeler_json_error"] = exc
        if not re.fullmatch(r"[A-Za-z0-9_-]{12,64}", labeler_session_id):
            labeler_session_id = ""

    max_requests = RATE_LIMIT_MAX_REQUESTS
    if is_labeler_api:
        user_id = str((labeler_session or {}).get("user_id") or "").strip() or client_id
        bucket_suffix = "general"
        client_id = f"labeler:{user_id}"
        if request.path.startswith("/api/labeler/cached_image/"):
            bucket_suffix = "image"
            max_requests = LABELER_IMAGE_RATE_LIMIT_MAX_REQUESTS
        elif request.path.startswith("/api/labeler/claim"):
            bucket_suffix = "claim"
            max_requests = LABELER_CLAIM_RATE_LIMIT_MAX_REQUESTS
        elif request.path.startswith("/api/labeler/save"):
            bucket_suffix = "save"
            max_requests = LABELER_SAVE_RATE_LIMIT_MAX_REQUESTS
        elif request.path.startswith("/api/labeler/ui_diag"):
            bucket_suffix = "diag"
            max_requests = LABELER_UI_DIAG_RATE_LIMIT_MAX_REQUESTS
        else:
            max_requests = LABELER_RATE_LIMIT_MAX_REQUESTS
        if LABELER_RATE_LIMIT_SPLIT:
            client_id = f"{client_id}:{bucket_suffix}"
    elif request.method == "OPTIONS":
        client_id = f"preflight:{client_id}"
        max_requests = PREFLIGHT_RATE_LIMIT_MAX_REQUESTS
    elif not request.path.startswith("/api/") and request.method in {"GET", "HEAD"}:
        client_id = f"static:{client_id}"
        max_requests = STATIC_RATE_LIMIT_MAX_REQUESTS
    elif request.path.startswith("/api/"):
        signed = _get_session_from_request(request)
        request["tc_verified_session"] = signed
        signed_id = str((signed or {}).get("user_id") or "").strip()
        if signed_id:
            client_id = f"api:user:{signed_id}"
            max_requests = API_AUTH_RATE_LIMIT_MAX_REQUESTS
        else:
            client_id = f"api:unauth:{client_id}"
            max_requests = RATE_LIMIT_MAX_REQUESTS
    else:
        client_id = f"api:unauth:{client_id}"
        max_requests = RATE_LIMIT_MAX_REQUESTS
    now = time.time()
    bucket = _rate_limit_counters.setdefault(client_id, deque())
    while bucket and now - bucket[0] > RATE_LIMIT_WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= max_requests:
        if is_labeler_api:
            route_resource = getattr(getattr(request.match_info, "route", None), "resource", None)
            route = str(getattr(route_resource, "canonical", "") or request.path)
            log_action(
                "labeler_http_rate_limited",
                f"{request.method} {route}; uid={str((labeler_session or {}).get('user_id') or '').strip()}; session={labeler_session_id}",
                f"status=429; limit={max_requests}",
            )
        return _with_cors(web.Response(status=429, text="Too many requests"), request)
    bucket.append(now)
    if not is_labeler_api:
        return await handler(request)

    route_resource = getattr(getattr(request.match_info, "route", None), "resource", None)
    route = str(getattr(route_resource, "canonical", "") or request.path)
    serial = str(
        labeler_payload.get("serial")
        or request.match_info.get("sn")
        or ""
    ).strip()
    request_id = secrets.token_hex(6)
    request["labeler_session_id"] = labeler_session_id
    request["labeler_request_id"] = request_id
    context_token = bind_log_context(
        labeler_session_id=labeler_session_id or None,
        labeler_request_id=request_id,
        labeler_route=route,
        labeler_user_id=str((labeler_session or {}).get("user_id") or "").strip() or None,
    )
    started = time.perf_counter()
    status = 500
    try:
        response = await handler(request)
        status = int(getattr(response, "status", 200) or 200)
        return response
    except web.HTTPException as exc:
        status = int(exc.status)
        raise
    except Exception:
        status = 500
        raise
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        try:
            trigger = f"{request.method} {route}; serial={serial or ''}"
            details = [f"status={status}", f"total_ms={int(round(elapsed_ms))}"]
            for key in ("mode", "action", "prefetch", "fast", "passes", "force"):
                if key in labeler_payload:
                    value = labeler_payload.get(key)
                    details.append(f"{key}={int(value) if isinstance(value, bool) else str(value)[:32]}")
            boxes = labeler_payload.get("boxes")
            if isinstance(boxes, list):
                details.append(f"boxes={len(boxes)}")

            summary_routes = {
                "/api/labeler/manual/candidates",
            }
            request_action = str(labeler_payload.get("action") or "").strip().lower()
            is_foreground = not bool(labeler_payload.get("prefetch"))
            is_user_action = (
                (route in summary_routes and is_foreground)
                or (route == "/api/labeler/claim" and request_action == "acquire")
            )
            if is_user_action:
                log_action("labeler_http_request_summary", trigger, "; ".join(details))
            if status >= 400 or elapsed_ms >= LABELER_HTTP_SLOW_LOG_MS:
                log_action(
                    "labeler_http_request_error" if status >= 400 else "labeler_http_request_slow",
                    trigger,
                    "; ".join(details + [f"slow_threshold_ms={LABELER_HTTP_SLOW_LOG_MS}"]),
                )
        finally:
            reset_log_context(context_token)


def _build_web_app(bot) -> web.Application:
    """Build the aiohttp Application serving the UI and API routes."""
    app = web.Application(middlewares=[security_headers_middleware, rate_limit_middleware])

    async def _cleanup_cv_temp_dir_startup(_app: web.Application) -> None:
        """Delete stale temp vision files from the configured temp directory on startup."""
        try:
            temp_dir = Path(str(getattr(settings, "cv_temp_dir", "") or "")).expanduser()
            if not str(temp_dir).strip():
                return
            temp_dir.mkdir(parents=True, exist_ok=True)
            removed = 0
            for entry in temp_dir.iterdir():
                if not entry.is_file():
                    continue
                try:
                    entry.unlink(missing_ok=True)
                    removed += 1
                except Exception:
                    continue
            if removed > 0:
                log_action("cv_temp_startup_cleanup", str(temp_dir), f"removed={removed}")
        except Exception:
            pass

    async def _cleanup_labeler_cache_http(_app: web.Application) -> None:
        """Release labeler cache helpers on web server shutdown."""
        try:
            from .services import labeler_cache as _labeler_cache
            _labeler_cache.shutdown_cache_executor(wait=False)
        except Exception:
            pass

    async def _startup_labeler_cache_warm(_app: web.Application) -> None:
        """Kick off boot cache warm in the background."""
        try:
            await kickoff_boot_cache_warm_startup()
        except Exception:
            pass

    app.on_startup.append(_cleanup_cv_temp_dir_startup)
    app.on_startup.append(_startup_labeler_cache_warm)
    app.on_cleanup.append(_cleanup_labeler_cache_http)

    #Hostnames whose ROOT serves the app description instead of the labeler UI.
    #Google's branding review judges the whole site behind a home page URL, and
    #ui.catsofuta.org/ is the Discord-gated feeding schedule app -- which reads
    #as "your home page is behind a login page" no matter how public /about is.
    #A dedicated hostname gives reviewers a site with no login anywhere near it.
    _APP_INFO_HOSTS = {
        h.strip().lower()
        for h in (os.getenv("APP_INFO_HOSTS", "tomcatbot.catsofuta.org") or "").split(",")
        if h.strip()
    }

    _labeler_prefix = _labeler_feature_prefix()
    _serve_index = _stamped_html_route(
        "index.html",
        asset_prefixes={"labeler.js": _labeler_prefix},
        missing_text="index.html not found. Please upload it to the bot root.",
    )

    async def get_index(request):
        """Serve the labeler UI, or the app description on an info hostname."""
        host = (request.headers.get("Host") or "").split(":")[0].strip().lower()
        if host in _APP_INFO_HOSTS:
            return _render_doc(request, "ABOUT.md", "TomCatBot", "About page")
        return await _serve_index(request)

    def _render_doc(request, filename: str, title: str, label: str):
        """Serve a docs/*.md file as HTML.

        Rendered from the Markdown at request time so the published pages can
        never drift from the copies reviewed alongside code changes.
        """
        try:
            from .services.markdown_page import docs_path, render_markdown_file
            page = render_markdown_file(docs_path(filename), title)
            resp = web.Response(text=page, content_type="text/html")
            resp.headers["Cache-Control"] = "public, max-age=3600"
            return _with_cors(resp, request)
        except FileNotFoundError:
            return web.Response(text=f"{label} not found.", status=404)
        except Exception as e:
            log_action("doc_page_error", filename, str(e))
            return web.Response(text=f"{label} temporarily unavailable.", status=500)

    async def get_privacy(request):
        """Privacy policy, linked from the OAuth consent screen."""
        return _render_doc(request, "PRIVACY.md", "Privacy Policy — TomCatBot",
                           "Privacy policy")

    async def get_about(request):
        """App home page. Google's branding review requires a page that names
        the app exactly as the consent screen does and states its purpose."""
        return _render_doc(request, "ABOUT.md", "TomCatBot", "About page")

    #The UI and labeler's own assets: styles, app scripts, and labeler modules.
    get_app_css = _static_asset_route("app.css", "text/css")
    get_labeler_base_css = _static_asset_route("labeler-base.css", "text/css")
    get_labeler_theme_css = _static_asset_route("labeler-theme.css", "text/css")
    get_labeler_api_js = _static_asset_route("labeler-api.js", "application/javascript")
    get_labeler_save_queue_js = _static_asset_route(
        "labeler-save-queue.js", "application/javascript"
    )
    get_labeler_js = _static_asset_route(
        "labeler.js", "application/javascript", prefix=_labeler_prefix
    )
    get_app_js = _static_asset_route("app.js", "application/javascript")
    get_app_auth_js = _static_asset_route("app-auth.js", "application/javascript")

    async def get_members(request):
        """Return JSON list of members allowed to be scheduled."""
        _, error = await _require_permissions(request, require_view=True)
        if error:
            return error
        FEEDING_TEAM_ROLE_ID = None
        DUE_PAYING_ROLE_ID = int(getattr(settings, "role_due_paying_id", 0) or 0)
        HOLIDAY_FEEDER_ROLE_ID = int(getattr(settings, "role_holiday_feeder_id", 0) or 0)
        found_members = []
        
        for guild in bot.guilds:
            for role_id in (DUE_PAYING_ROLE_ID, HOLIDAY_FEEDER_ROLE_ID):
                role = guild.get_role(role_id) if role_id else None
                if not role:
                    continue
                for member in role.members:
                    #Use display_name (nickname) if available, fallback to username
                    name = member.display_name
                    found_members.append({
                        "name": name,
                        "user": member.name,
                        "id": str(member.id),
                        "color": str(member.color) if member.color else "#000000"
                    })

        #Deduplicate by ID in case multiple guilds are involved
        unique_members = {m['id']: m for m in found_members}.values()
        #Sort alphabetically
        sorted_members = sorted(unique_members, key=lambda x: x['name'].lower())

        _debug(f"/api/members count={len(sorted_members)} roles={[DUE_PAYING_ROLE_ID, HOLIDAY_FEEDER_ROLE_ID]}")

        resp = web.json_response(list(sorted_members))
        resp.headers["Cache-Control"] = "no-store"
        return _with_cors(resp, request)


    async def _options_preflight(request):
        """Shared CORS preflight handler for all non-labeler API routes."""
        return _with_cors(web.Response(status=204), request)

    async def get_stations_api(request):
        """Return station definitions for a given date (default: today) plus available versions."""
        _, error = await _require_permissions(request, require_view=True)
        if error:
            return error
        date_param = request.query.get("date")
        versions = station_versions()
        return _with_cors(web.json_response({
            "stations": station_definitions(date_param),
            "versions": versions
        }), request)

    async def save_stations_api(request):
        """Replace station definitions for an effective date; officer only."""
        _session, data, error = await _authorized_json(
            request, require_view=True, require_edit=True
        )
        if error:
            return error
        stations_payload = data.get("stations")
        effective_from = data.get("effective_from") or data.get("date")
        if not isinstance(stations_payload, list):
            return _with_cors(web.Response(status=400, text="Stations must be a list"), request)
        if not effective_from:
            return _with_cors(web.Response(status=400, text="effective_from is required"), request)
        try:
            versions = save_stations_version(stations_payload, effective_from)
        except Exception as e:
            logging.exception("Failed to save stations")  #Logs the full stack trace
            return _with_cors(
                web.Response(status=500, text="Failed to save stations due to an internal error."), request
            )
        #Reload and return updated list
        return _with_cors(web.json_response({"stations": station_definitions(effective_from), "versions": versions}), request)


    async def get_feeding_checklist(request):
        """Officer-only: read local feeding checklist within a date range."""
        _, error = await _require_permissions(request, require_edit=True)
        if error:
            return error
        q_from = request.query.get("from")
        q_to = request.query.get("to")
        payload = _feed.get_feeding_snapshot(q_from, q_to)
        resp = web.json_response(payload)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return _with_cors(resp, request)

    async def save_feeding_checklist(request):
        """Officer-only: replace station fed/unfed state for a date."""
        _session, data, error = await _authorized_json(request, require_edit=True)
        if error:
            return error

        date_iso = data.get("date")
        status_map = data.get("status") or {}
        if not date_iso or not isinstance(status_map, dict):
            return _with_cors(web.Response(status=400, text="Missing required fields"), request)

        try:
            status_clean = {_feed._canonical_station(k) or k: bool(v) for k, v in status_map.items()}
            await _feed.set_feeding_day_status(date_iso, status_clean)
            snap = _feed.get_feeding_snapshot(date_iso, date_iso)
            resp = web.json_response(snap)
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
            return _with_cors(resp, request)
        except ValueError:
            return _with_cors(web.Response(status=400, text="Invalid date format"), request)
        except Exception as e:
            logging.exception("Error saving feeding checklist")
            return _with_cors(web.Response(status=500, text="Save failed due to an internal error"), request)

    async def submit_subrequest(request):
        """Record a manual sub request."""
        session, data, error = await _authorized_json(request, require_view=True)
        if error:
            return error

        req_user_id, req_user_name = _acting_identity(session, data)
        #No requester means nothing to file, so that is settled before the
        #payload is examined. The single-date form used to check this first and
        #the multi-date form last; there is no reason for them to differ.
        if not req_user_id:
            return _with_cors(web.Response(status=400, text="Missing required fields"), request)
        parsed_requests, parse_error = _parse_subrequest_dates(data)
        if parse_error:
            return _with_cors(web.Response(status=400, text=parse_error), request)
        if not parsed_requests:
            return _with_cors(web.Response(status=400, text="Missing required fields"), request)

        month_keys = list(dict.fromkeys(
            key for key in (_feed._sub_month_key_from_date(req["date"]) for req in parsed_requests) if key
        ))
        records_written = []
        skipped = []
        async with _feed._SUBS_LOCK:
            parsed_requests, skipped = _drop_duplicate_requests(
                parsed_requests,
                req_user_id,
                _feed._load_sub_files(
                    month_keys=month_keys or None,
                    include_legacy=_feed.SUBS_LEGACY_FILE.exists(),
                    copy=False,
                ),
            )
            if not parsed_requests:
                return _with_cors(web.Response(
                    status=409, text="You already asked for a sub for that shift",
                ), request)

            batch_id = f"sub-{int(datetime.now().timestamp()*1000)}"
            created_ts = datetime.now().isoformat()

            #Append each date as its own record so the claim UI stays simple
            try:
                for idx, req in enumerate(parsed_requests, start=1):
                    date_iso = req["date"]
                    stations = req["stations"]
                    month_key = _feed._sub_month_key_from_date(date_iso) or datetime.now().strftime("%Y-%m")

                    record = {
                        "kind": "sub_request",
                        "id": f"{batch_id}-{idx}",
                        "parent_id": batch_id,
                        "station": ", ".join(stations),
                        "stations": stations,
                        "dates": [date_iso],
                        "requester": str(req_user_id),  #Force string to future-proof
                        "requester_name": req_user_name,
                        "assignee": None,
                        "status": "requested",
                        "created_at": created_ts,
                        "trigger_phrase": "ui_sub_request",
                    }
                    _feed._append_sub_record(record, month_key)
                    records_written.append(record)
            except Exception:
                logging.exception("Exception occurred while writing sub request log")
                return _with_cors(web.Response(status=500, text="An internal error occurred"), request)

        #Notify Discord once for the batch
        try:
            channel_id = getattr(settings, "ch_feeding_team", None)
            if channel_id:
                ch = bot.get_channel(int(channel_id))
                if hasattr(ch, 'send'):
                    lines = [f"<@{req_user_id}> requested substitutes:"]
                    for rec in records_written:
                        stations_str = rec.get("station") or ", ".join(rec.get("stations") or [])
                        date_iso = (rec.get("dates") or [""])[0]
                        pretty_date = _format_date_for_notification(date_iso)
                        lines.append(f"- {pretty_date}: **{stations_str}**")
                    view = build_open_sub_requests_view()
                    await ch.send(
                        "\n".join(lines),
                        view=view,
                        allowed_mentions=_allowed_user_mentions(req_user_id),
                    )
        except Exception:
            pass

        return _with_cors(web.json_response({"status": "ok", "skipped": skipped}), request)
    
    async def delete_subrequest(request):
        """Physically remove a request from the log file."""
        session, data, error = await _authorized_json(request, require_view=True)
        if error:
            return error

        target_id = data.get("id")
        date_iso = data.get("date")

        if not target_id or not date_iso:
            return _with_cors(web.Response(status=400, text="Missing ID or Date"), request)

        try:
            date_obj = datetime.fromisoformat(str(date_iso))
            date_iso = date_obj.date().isoformat()
        except ValueError:
            return _with_cors(web.Response(status=400, text="Invalid date format"), request)

        month_key = _feed._sub_month_key_from_date(date_iso)
        path = _feed._sub_log_path_from_key(month_key)

        user_id_str = str(session.get("user_id") or "")
        is_officer = bool((session.get("permissions") or {}).get("is_officer"))

        async with _feed._SUBS_LOCK:
            if not os.path.exists(path):
                return _with_cors(web.Response(status=404, text="Record not found"), request)
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    deleted_item, new_lines, forbidden = _remove_sub_record(
                        handle, target_id, user_id=user_id_str, is_officer=is_officer
                    )
                if forbidden:
                    return _with_cors(
                        web.Response(status=403, text="You can only delete your own items."),
                        request,
                    )
                if not deleted_item:
                    return _with_cors(web.Response(status=404, text="Item ID not found in log"), request)

                _feed._write_sub_lines(path, new_lines)
            except Exception:
                logging.exception("Error deleting subrequest")
                return _with_cors(web.Response(status=500, text="An internal error has occurred."), request)

        try:
            ch_id = getattr(settings, "ch_feeding_team", None)
            if ch_id:
                ch = bot.get_channel(int(ch_id))
                if hasattr(ch, 'send'):
                    actor_id = session.get("user_id")
                    actor_label = f"<@{actor_id}>" if actor_id else session.get("username", "Unknown")
                    await ch.send(_deletion_announcement(deleted_item, date_iso, actor_label))
        except Exception:
            pass

        return _with_cors(web.json_response({"status": "ok"}), request)

    async def leave_activity(request):
        """Disconnects the requesting user from their voice channel."""
        session, error = await _authorized(request, require_view=True)
        if error:
            return error
        
        user_id = session.get("user_id")
        if not user_id:
            return _with_cors(web.Response(status=400, text="No user"), request)

        #Reuse the member already resolved by _authorized/_get_live_session.
        member = request.get("tc_member")
        if member is None:
            _, member = await _resolve_member(int(user_id))
        
        if member and member.voice:
            try:
                #This disconnects them from Voice
                await member.move_to(None)
                _debug(f"Disconnected user {user_id} from voice.")
            except Exception as e:
                print(f"[Activity] Failed to disconnect {user_id}: {e}")
                
        return _with_cors(web.json_response({"status": "ok"}), request)
    
    async def list_open_subs(request):
        """List sub requests separated into available, upcoming filled, and past (expired/fulfilled)."""
        _, error = await _require_permissions(request, require_view=True)
        if error:
            return error
        today = datetime.now().date()
        scope = (request.query.get("scope") or "").strip().lower()

        #Load using the shared feeding helpers so paths match the bot's.
        #When scope=upcoming, only current and future monthly logs are read.
        async with _feed._SUBS_LOCK:
            accepted_map, requested_items, missing_requester_ids, missing_assignee_ids = (
                _collect_sub_request_items(
                    _load_sub_files_for_scope(_feed, scope, today, copy=False)
                )
            )

        #Resolve display names via the process-wide username cache with bounded
        #concurrency so repeat lookups don't burn through Discord rate limits.
        resolved_names = await _resolve_display_names(
            missing_requester_ids | missing_assignee_ids,
            bot if "bot" in globals() else None,
            guild_id=YOUR_GUILD_ID,
        )
        buckets = _bucket_sub_requests(
            requested_items,
            accepted_map,
            today=today,
            requester_names=resolved_names,
            assignee_names=resolved_names,
        )
        buckets = _filter_sub_buckets_for_scope(buckets, scope)

        resp = web.json_response(buckets)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return _with_cors(resp, request)

    async def claim_subs(request):
        """Mark sub requests as accepted by a user."""
        session, data, error = await _authorized_json(request, require_view=True)
        if error:
            return error
        user_id, _user_name = _acting_identity(session, data)
        picks = data.get("picks") or []
        if not isinstance(picks, list) or len(picks) > _MAX_SUBREQUEST_DATES:
            return _with_cors(web.Response(status=400, text="Invalid picks"), request)
        if not user_id or not picks:
            return _with_cors(web.Response(status=400, text="Missing user_id or picks"), request)

        now_iso = datetime.now().isoformat()
        messages_by_date = {}  #date_iso -> list of (station, requester_id, requester_name)
        month_keys = _claim_month_keys(picks)

        async with _feed._SUBS_LOCK:
            requested_by_id, accepted_keys = _index_sub_records(_feed._load_sub_files(
                month_keys=month_keys,
                include_legacy=_feed.SUBS_LEGACY_FILE.exists(),
                copy=False,
            ))
            validated_picks, claim_error = _validate_sub_claims(
                picks, requested_by_id, accepted_keys
            )
            if claim_error:
                status, message = claim_error
                return _with_cors(web.Response(status=status, text=message), request)

            # Only append after every submitted claim has passed validation so a
            # malformed later item cannot leave a partially applied request.
            try:
                for pick_idx, (parent_id, station, date_iso, requester, requester_name) in enumerate(
                    validated_picks,
                    start=1,
                ):
                    key = _feed._sub_month_key_from_date(date_iso) or datetime.now().strftime("%Y-%m")
                    rec = {
                        "kind": "sub_accept",
                        "id": f"sub-accept-{int(datetime.now().timestamp()*1000)}-{pick_idx}",
                        "parent_id": parent_id,
                        "station": station,
                        "stations": [station],
                        "dates": [date_iso],
                        "requester": str(requester) if requester else "", #Ensure string
                        "assignee": str(user_id), #Ensure string
                        "status": "accepted",
                        "channel_id": 0,
                        "message_id": 0,
                        "created_at": now_iso,
                        "log_month": key,
                        "message_preview": "",
                        "trigger_phrase": "ui_sub_claim",
                        "requester_name": requester_name,
                    }
                    _feed._append_sub_record(rec, key)
                    messages_by_date.setdefault(date_iso, []).append((station, requester, requester_name))
            except Exception:
                logging.exception("Exception occurred while writing sub claim log")
                return _with_cors(web.Response(status=500, text="An internal error occurred"), request)

        #Notify the feeding team channel, once for the whole batch.
        try:
            channel_id = getattr(settings, "ch_feeding_team", None)
            if channel_id and messages_by_date:
                ch = bot.get_channel(int(channel_id))
                from discord.abc import Messageable
                if isinstance(ch, Messageable):
                    mention_ids = [user_id]
                    mention_ids.extend(
                        requester
                        for items in messages_by_date.values()
                        for _station, requester, _name in items
                    )
                    await ch.send(
                        _claim_announcement(user_id, messages_by_date),
                        allowed_mentions=_allowed_user_mentions(*mention_ids),
                    )
        except Exception:
            pass

        return _with_cors(web.json_response({"status": "ok"}), request)

    app.add_routes([
        web.get('/', get_index),
        web.get('/privacy', get_privacy),
        web.get('/about', get_about),
        web.get('/app.css', get_app_css),
        web.get('/labeler-base.css', get_labeler_base_css),
        web.get('/labeler-theme.css', get_labeler_theme_css),
        web.get('/labeler-api.js', get_labeler_api_js),
        web.get('/labeler-save-queue.js', get_labeler_save_queue_js),
        web.get('/labeler.js', get_labeler_js),
        web.get('/app.js', get_app_js),
        web.get('/app-auth.js', get_app_auth_js),
        web.get('/api/members', get_members),
        web.options('/api/members', _options_preflight),
        web.post('/api/auth/token', auth_token_exchange),
        web.get('/api/auth/session', get_session),
        web.options('/api/auth/token', _options_preflight),
        web.options('/api/auth/session', _options_preflight),
        web.post('/api/schedule/save', save_schedule),
        web.get('/api/schedule', get_schedule),
        web.options('/api/schedule', _options_preflight),
        web.options('/api/schedule/save', _options_preflight),
        web.get('/api/stations', get_stations_api),
        web.post('/api/stations', save_stations_api),
        web.options('/api/stations', _options_preflight),
        web.get('/api/feeding/checklist', get_feeding_checklist),
        web.post('/api/feeding/checklist', save_feeding_checklist),
        web.options('/api/feeding/checklist', _options_preflight),
        web.post('/api/subrequest', submit_subrequest),
        web.options('/api/subrequest', _options_preflight),
        web.get('/api/subs/open', list_open_subs),
        web.options('/api/subs/open', _options_preflight),
        web.post('/api/subs/claim', claim_subs),
        web.options('/api/subs/claim', _options_preflight),
        web.post('/api/subrequest/delete', delete_subrequest),
        web.options('/api/subrequest/delete', _options_preflight), 
        web.post('/api/activity/leave', leave_activity),
        web.options('/api/activity/leave', _options_preflight),
        #Labeler API routes
        *get_labeler_routes(),
    ])
    return app


async def start_web_server(bot):
    """Simple web server to serve the UI and API."""
    app = _build_web_app(bot)
    runner = web.AppRunner(app)
    try:
        await runner.setup()
        #Bind to localhost by default so only the Cloudflare tunnel is the public entry point.
        web_host = os.getenv("TOMCAT_WEB_HOST", "127.0.0.1") or "127.0.0.1"
        site = web.TCPSite(runner, web_host, 8080)
        print(f"[TomCat-UI] Web server starting on http://{web_host}:8080")
        await site.start()
        # Keep task alive so on_ready reconnects do not spawn duplicate servers.
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        raise
    finally:
        try:
            await runner.cleanup()
        except Exception:
            pass


#------- Lifecycle -------
@bot.event
async def on_ready():
    """Discord callback fired once the bot connects."""
    print(f"[TomCat] Logged in as {bot.user} in {len(bot.guilds)} guild(s).")
    #Machine + human “ONLINE” handled by logger.log_event
    log_event({
        "event": "online",
        "user": str(bot.user),
        "guild_count": len(bot.guilds),
    })

    #Startup health checks (file logs only)
    async def _health_checks():
        try:
            from .services.local_photos import ensure_storage_ready

            photo_root, metadata_csv = ensure_storage_ready()
            log_event({
                "event": "health",
                "component": "image_intake_local",
                "status": "ok",
                "photo_root": str(photo_root),
                "metadata_csv": str(metadata_csv),
                "watched_channels": sorted(int(ch) for ch in (settings.image_intake_channel_map or {}).keys()),
            })
        except Exception as e:
            log_event({"event":"health","component":"image_intake_local","status":"error","error": str(e)})

    _start_background_task("health_checks", lambda: _health_checks())
    try:
        _start_background_task("photo_sync_missing", lambda: _sync_missing_local_photos(bot))
    except Exception:
        pass

    #Seed invite caches for all guilds (for join attribution)
    try:
        for g in bot.guilds:
            try:
                await _refresh_invites(g)
            except Exception:
                pass
    except Exception:
        pass
    _start_background_task("web_server", lambda: start_web_server(bot))
    _start_background_task("profile_scheduler", lambda: start_profile_scheduler(bot))
    _start_background_task("google_api_health_scheduler", lambda: start_google_api_health_scheduler(bot))
    # Start schedulers only after the Discord client is fully ready.
    _start_background_task("feeding_scheduler", lambda: start_feeding_scheduler(bot))
    _start_background_task("morning_scheduler", lambda: start_morning_scheduler(bot))
    #Start Gmail logging scheduler if enabled
    try:
        if getattr(settings, "gmail_enabled", False):
            _start_background_task("gmail_scheduler", lambda: start_gmail_logging_scheduler(bot))
        if getattr(settings, "dues_enabled", True):
            _start_background_task("dues_scheduler", lambda: start_dues_scheduler(bot))
    except Exception:
        pass
    #Enforce the log retention window published in docs/PRIVACY.md.
    try:
        from .services.log_retention import start_log_retention_scheduler
        _start_background_task("log_retention", lambda: start_log_retention_scheduler())
    except Exception:
        pass
    #Restore finance dedup ids from the sheets before any email processing runs.
    #index.jsonl is a cache and was lost in the host migration; without this the
    #first bulk email scan after a move re-appends already-logged payments.
    try:
        from .handlers import finance as _finance
        _start_background_task(
            "finance_index_rebuild",
            lambda: asyncio.to_thread(_finance.reconcile_index_from_sheets),
        )
    except Exception:
        pass
    #Start catabase profile cache scheduler
    try:
        _start_background_task("profile_cache_scheduler", lambda: start_profile_cache_scheduler())
    except Exception:
        pass
    try:
        _start_background_task("photo_metadata_sheet_sync", lambda: start_photo_metadata_sheet_sync_scheduler())
    except Exception:
        pass
    try:
        _start_background_task("catabase_photo_sync", lambda: start_catabase_photo_sync_scheduler())
    except Exception:
        pass
    # Pre-warm CV state appropriate for the active backend:
    # - LocalBackend: load detector + encoder + gallery on disk.
    # - ModalBackend: load gallery locally, warm a Modal container via ping.
    async def _preload_cv_models():
        try:
            from .vision.backend import get_backend
            backend = get_backend()
            await asyncio.to_thread(backend.preload)
            log_event({
                "event": "health",
                "component": "cv_backend",
                "status": "preloaded",
                "backend": type(backend).__name__,
            })
        except Exception as e:
            log_event({
                "event": "health",
                "component": "cv_backend",
                "status": "error",
                "error": str(e),
            })

    _start_background_task("cv_model_preload", lambda: _preload_cv_models())

    # Start the event-loop responsiveness monitor at boot (not lazily on first
    # labeler request, which is how it used to start — meaning it was usually
    # NOT running). It logs `labeler_event_loop_lag` when asyncio.sleep overshoots,
    # which is the early-warning signal for the single-core starvation that makes
    # the bot go silent-but-online. Logs only; never user-visible.
    try:
        from .handlers.labeler import _ensure_loop_lag_monitor
        _ensure_loop_lag_monitor()
    except Exception as e:
        log_action("loop_lag_monitor_start_error", f"type={type(e).__name__}", str(e))

    # Modal keep-warm runs in activity-window mode by default: the pinger is
    # spawned on-demand by handlers/vision.py after each user request and
    # exits after settings.cv_modal_activity_window_sec of idle time.
    # If you set CV_MODAL_ACTIVITY_WINDOW_SEC=0, the pinger becomes
    # always-on once any CV request happens (or once a user runs identify
    # at startup). No background task is needed here for either mode.

    #Wire gallery retrain notifications into CH_LOGGING.
    async def _notify_gallery_retrain(msg: str) -> None:
        text = str(msg or "").strip()
        if not text:
            return
        ch_id = int(getattr(settings, "ch_logging", 0) or 0)
        if ch_id <= 0:
            return
        ch = bot.get_channel(ch_id)
        if ch is None:
            try:
                ch = await bot.fetch_channel(ch_id)
            except Exception as e:
                log_action("gallery_retrain_notify_error", f"fetch_ch={ch_id}", str(e))
                return
        if not hasattr(ch, "send"):
            log_action("gallery_retrain_notify_error", f"ch={ch_id}", "not_messageable")
            return
        try:
            await ch.send(text[:1900])
        except Exception as e:
            log_action("gallery_retrain_notify_error", f"ch={ch_id}", str(e))
    try:
        set_gallery_retrain_notifier(_notify_gallery_retrain)
    except Exception:
        pass
    #Start opt-in gallery retrain scheduler (runs only when explicitly scheduled via UI)
    try:
        _start_background_task("gallery_retrain_scheduler", lambda: start_gallery_retrain_scheduler())
    except Exception:
        pass


#------- Message entrypoint -------
def _message_content_for_log(message: Any) -> str:
    raw = message.clean_content if isinstance(getattr(message, "content", None), str) else ""
    return redact_oauth_message(raw)


@bot.event
async def on_message(message: discord.Message):
    """Main message hook: run anti-spam and route intents."""
    if message.author.bot:
        return

    #Human + machine log of the incoming message
    log_event({
        "event": "message",
        "author": _user_label(message.author),
        "channel": _channel_label(message.channel),
        "content": _message_content_for_log(message),
        "attachments": len(getattr(message, "attachments", []) or []),
    })

    # Honeypot channels self-handle bans; skip spam detection/alerting there.
    if int(getattr(message.channel, 'id', 0) or 0) in HONEYPOT_CHANNEL_IDS:
        return

    # Run spam checks before routing normal commands.
    from .spam import check_spam, HIGH_CONFIDENCE_SPAM_SCORE
    spam_flag, reason, score = check_spam(message, settings)
    if spam_flag:
        #Log and notify in logging channel; delete only when confident.
        try:
            #Confidence gate: a high score is unambiguous, and an invite that has
            #already produced confirmed bots upgrades a borderline hit. Low-confidence
            #hits are alerted but NOT deleted, so a false positive never removes a real
            #member's message.
            author_id = int(getattr(message.author, 'id', 0) or 0)
            join_code = _lookup_join_invite_code(author_id)
            prior_bots = _invite_bot_ban_count(join_code)
            high_confidence = score >= HIGH_CONFIDENCE_SPAM_SCORE or prior_bots > 0

            #Delete only high-confidence spam (best-effort).
            if high_confidence:
                try:
                    await message.delete()
                    decision = "deleted"
                except Exception as delete_exc:
                    decision = "kept"
                    log_action("spam_delete_error", f"ch={_channel_label(message.channel)}", str(delete_exc))
            else:
                decision = "kept_low_confidence"

            #Write log line
            log_event({
                "event": "spam",
                "user": _user_label(message.author),
                "channel": _channel_label(message.channel),
                "content": _message_content_for_log(message),
                "decision": decision,
                "reason": reason,
                "score": score,
                "confidence": "high" if high_confidence else "low",
            })

            #Notify moderators in CH_LOGGING
            log_ch_id = getattr(settings, 'ch_logging', None)
            if log_ch_id:
                ch = message.guild.get_channel(int(log_ch_id)) if message.guild else None
                if not ch:
                    ch = bot.get_channel(int(log_ch_id))
                if ch and hasattr(ch, 'send'):
                    officer_role_id = OFFICER_ROLE_ID
                    mention = f"<@&{int(officer_role_id)}>" if officer_role_id else ""
                    uname = f"@{getattr(message.author,'name','unknown-user')}"
                    if join_code:
                        plural = "" if prior_bots == 1 else "s"
                        #Bare code (no discord.gg/) so Discord doesn't unfurl an invite embed.
                        invite_line = f"Joined via {join_code}, which has {prior_bots} prior ban{plural}"
                    else:
                        invite_line = "Joined via: unknown (no join record found)"
                    body = (
                        "Spam Message Detected\n"
                        f"User: {uname} ({getattr(message.author,'id','')})\n"
                        "Message:\n"
                        f"{_sanitize_spam_alert_content(message.content or '')}\n"
                        f"{invite_line}\n\n"
                        f"{mention}\n"
                        "🔨 to ban user\n"
                        "✅ to mark as no threat"
                    ).strip()
                    alert_msg = None
                    if getattr(settings, "silent_mode", False):
                        snippet = body.replace("\n", " ")[:120]
                        log_action("send_suppressed", f"ch={getattr(ch,'id',None)}", snippet)
                    else:
                        try:
                            alert_msg = await ch.send(
                                body,
                                allowed_mentions=_allowed_spam_alert_mentions(officer_role_id),
                            )
                        except Exception as send_exc:
                            log_action("spam_alert_error", f"ch={getattr(ch,'id',None)}", str(send_exc))
                    if alert_msg:
                        try:
                            SPAM_ALERTS[alert_msg.id] = {
                                "user_id": int(getattr(message.author, 'id', 0) or 0),
                                "guild_id": int(getattr(message.guild, 'id', 0) or 0),
                                "timestamp": time.time(), # Add timestamp for TTL
                                "invite_code": join_code, # tally against this invite on ban
                                # Original message refs so a ban can remove a low-confidence
                                # spam post that wasn't auto-deleted.
                                "spam_channel_id": int(getattr(message.channel, 'id', 0) or 0),
                                "spam_message_id": int(getattr(message, 'id', 0) or 0),
                            }
                            await alert_msg.add_reaction('🔨')
                            await alert_msg.add_reaction('✅')
                        except Exception as react_exc:
                            log_action("spam_alert_react_error", "add_reaction", str(react_exc))
        except Exception:
            pass
        return
    #Channel/DM → Sheet image intake
    if _is_intake_message(message):
        async def _run_image_intake(msg: discord.Message) -> None:
            try:
                intake_target = _intake_target_for_message(msg)
                if intake_target == "photo_metadata":
                    result = await _ingest_message_images(msg)
                    if result.saved_rows or result.skipped_rows:
                        log_action(
                            "image_intake_local",
                            f"channel={getattr(msg.channel, 'id', 'dm')}",
                            f"saved={result.saved_rows}; skipped={result.skipped_rows}",
                        )
                else:
                    log_action(
                        "image_intake_unsupported_target",
                        f"channel={getattr(msg.channel, 'id', 'dm')}; target={intake_target}",
                        "no handler for this intake target",
                    )
            except Exception as e:
                log_action("image_intake_error", f"channel={getattr(msg.channel,'id','?')}", f"{type(e).__name__}: {e}" if str(e) else type(e).__name__)

        # Intake can be expensive on cold start because duplicate indexing scans the local photo corpus.
        # Keep it off the command-response path so CV requests still route immediately.
        asyncio.create_task(_run_image_intake(message))

    #TomCatGPT (language model): its call tag and reply threads come before the "TomCat," commands and the
    #fun triggers, so "TomCatGPT, meow" or "TomCatGPT, show me microwave" goes to the model alone.
    try:
        from .handlers.tomcatgpt import maybe_handle as _tomcatgpt_maybe_handle
        if await _tomcatgpt_maybe_handle(message, bot):
            return
    except Exception as e:
        log_action("tomcatgpt_error", f"ch={getattr(message.channel, 'id', '?')}", f"{type(e).__name__}: {e}")

    #Lightweight fun triggers (e.g., "meow") anywhere; safe_send respects silent mode
    try:
        await _handle_misc_raw(message, now_ts=time.time(), allow_in_channels=None)
    except Exception as e:
        # Include the exception TYPE: a bare TimeoutError has an empty str(), which
        # previously made these logs read as "" and hid Discord send timeouts.
        log_action("handle_misc_error", f"ch={getattr(message.channel, 'id', '?')}", f"{type(e).__name__}: {e}")

    #Build ctx once
    ctx: Dict[str, Any] = {
        "bot": bot,
        "message": message,
        "channel": message.channel,
        "author": message.author,
    }

    #Global mute: while silent_mode is ON, route everything through a MuteChannel/Message
    if settings.silent_mode:
        muted_ch = _MuteChannel(message.channel, _channel_label)
        muted_msg = _MuteMessage(message, muted_ch)
        ctx["channel"] = muted_ch
        ctx["message"] = muted_msg
        await intent_router.handle_message(muted_msg, ctx)
        return

    await intent_router.handle_message(message, ctx)


@bot.event
async def on_raw_reaction_add(payload: discord.RawReactionActionEvent):
    """Handle reaction-based workflows (feeding + spam ban)."""
    if payload.user_id == getattr(bot.user, 'id', None):
        return
    emoji_str = str(payload.emoji)
    # Log reactions for audit trails and moderator tooling.
    #
    # IMPORTANT: do NOT fetch_message here. on_raw_reaction_add fires for every
    # reaction in the server (300+/day). A REST fetch_message per reaction was
    # starving the single-core event loop during reaction bursts and tipping
    # Discord sends past discord.py's 30s request timeout — the bot went silent
    # while staying online (gateway is a separate socket). Use the in-memory
    # message cache only (zero REST). Preview/author are best-effort: blank when
    # the message has aged out of the cache, which is acceptable for an audit log.
    try:
        ch = bot.get_channel(int(payload.channel_id))
        preview = ""
        author_name = ""
        try:
            cached = bot._connection._get_message(int(payload.message_id))
        except Exception:
            cached = None
        if cached is not None:
            content = cached.clean_content if isinstance(getattr(cached, 'content', None), str) else ""
            preview = content[:40] + ("..." if len(content) > 40 else "")
            author_name = _user_label(getattr(cached, 'author', None))
        log_event({
            "event": "reaction_add",
            "user": _user_label(getattr(payload, 'member', None)) or str(payload.user_id),
            "channel": _channel_label(ch) if ch else str(payload.channel_id),
            "message_id": int(payload.message_id),
            "emoji": emoji_str,
            "message_preview": preview,
            "message_author": author_name,
        })
    except Exception:
        pass
    #CV identify feedback reactions (✅/❌) are persisted for gallery retrain + manual dispute queue.
    # Gate on the emoji BEFORE spawning a thread so the ~90% of reactions that
    # are ❤️/😭/etc. never touch the thread pool (more single-core headroom).
    if emoji_str in _CV_FEEDBACK_EMOJIS:
        try:
            from .services.vision_feedback import process_identify_reaction
            reactor_name = _user_label(getattr(payload, "member", None)) or str(payload.user_id)
            handled_cv_feedback = await asyncio.to_thread(
                process_identify_reaction,
                reply_message_id=int(payload.message_id),
                emoji=emoji_str,
                reactor_user_id=int(payload.user_id),
                reactor_name=reactor_name,
            )
            if handled_cv_feedback:
                return
        except Exception as e:
            log_action("viz_feedback_reaction_error", f"msg={payload.message_id}", f"{type(e).__name__}: {e}")
    # ❓ reaction expands the embed to show top-5 candidates per detected cat.
    # Dispatched via raw_reaction_add (not client.wait_for) so message-cache
    # eviction doesn't silently drop the response.
    if emoji_str == "❓":
        try:
            from .handlers.vision import handle_top5_reaction
            if await handle_top5_reaction(int(payload.message_id)):
                return
        except Exception as e:
            log_action("viz_top5_dispatch_error", f"msg={payload.message_id}", f"{type(e).__name__}: {e}")
    data = SPAM_ALERTS.get(payload.message_id)
    if not data:
        return

    #Handle checkmark = "not spam" - remove the hammer react so no one accidentally clicks it
    if emoji_str in {'✅', '✔', '✔️'}:
        try:
            ch = bot.get_channel(payload.channel_id)
            if ch:
                msg = await ch.fetch_message(payload.message_id)
                await msg.remove_reaction('🔨', bot.user)
        except Exception:
            pass
        SPAM_ALERTS.pop(payload.message_id, None)
        log_action('spam_safe', f"msg={payload.message_id}", f"by={payload.user_id}")
        return
    
    # Only hammer-style reactions trigger the ban workflow.
    if emoji_str not in {'🔨', '🛠', '🛠️'}:
        return
    guild_id = payload.guild_id or data.get('guild_id', 0)
    guild = bot.get_guild(guild_id) if guild_id else None
    if not guild:
        return
    #Prevent the accused user from banning themselves via reaction
    if payload.user_id == data.get('user_id'):
        return
    try:
        member = guild.get_member(payload.user_id) or await guild.fetch_member(payload.user_id)
    except Exception:
        member = None
    if not member:
        return
    can_ban = is_officer(member, settings)
    if not can_ban:
        log_action("spam_ban_denied", f"user={payload.user_id}", f"emoji={emoji_str}")
        return
    target_id = data.get('user_id')
    if not target_id:
        return
    try:
        target_member = guild.get_member(target_id) or await guild.fetch_member(target_id)
    except Exception:
        target_member = None
    try:
        if target_member:
            await guild.ban(target_member, reason="Spam reaction ban")
        else:
            await guild.ban(discord.Object(id=target_id), reason="Spam reaction ban")
        log_action('spam_ban', f"guild={guild_id}", f"user={target_id}")
        #Officer-confirmed bot: tally it against the invite it came through so repeat
        #offenders on the same (scraped) link stand out in future alerts.
        code = data.get('invite_code') or _lookup_join_invite_code(target_id)
        if code:
            new_count = _flag_invite_bot_ban(code)
            log_action('invite_flag', f"code={code}", f"bot_bans={new_count}")
        #Remove the original spam message if it's still up (low-confidence hits aren't
        #auto-deleted; a high-confidence one is already gone and this is a harmless no-op).
        spam_ch_id = data.get('spam_channel_id')
        spam_msg_id = data.get('spam_message_id')
        if spam_ch_id and spam_msg_id:
            try:
                spam_ch = bot.get_channel(spam_ch_id)
                if spam_ch:
                    orig = await spam_ch.fetch_message(spam_msg_id)
                    await orig.delete()
            except Exception:
                pass
        SPAM_ALERTS.pop(payload.message_id, None)
    except Exception as ban_exc:
        log_action('spam_ban_error', f"guild={guild_id}", str(ban_exc))


#------- Edit/Delete logging -------
@bot.event
async def on_message_edit(before: discord.Message, after: discord.Message):
    """Re-run router when users edit messages."""
    try:
        if before.author.bot:
            return
        log_event({
            "event": "message_edit",
            "author": _user_label(before.author),
            "channel": _channel_label(before.channel),
            "before": _message_content_for_log(before),
            "after": _message_content_for_log(after),
        })
    except Exception:
        pass

@bot.event
async def on_message_delete(message: discord.Message):
    """Log deleted messages for moderation context."""
    try:
        if message.author and message.author.bot:
            return
        log_event({
            "event": "message_delete",
            "author": _user_label(getattr(message, 'author', type('X', (), {'name':'unknown'})())),
            "channel": _channel_label(getattr(message, 'channel', type('Y', (), {'name':'unknown'})())),
            "content": _message_content_for_log(message),
        })
    except Exception:
        pass


#------- Member join/leave + invite tracking -------
#Account-shape signals captured at the moment of joining. Deliberately recorded
#and not acted on: measured against a year of confirmed spam accounts, the best
#metadata-only rule still flagged a real member every third time it fired, so
#none of this is decisive enough to gate access on. The avatar fields especially
#had no historical record at all, which is why the "default pfp means bot"
#intuition has never been possible to check against real numbers.
async def _join_profile_signals(member: discord.Member) -> dict:
    """Collect account-metadata signals for a joining member (best-effort)."""
    out: dict = {}
    try:
        #Member.avatar proxies the *global* avatar, so None means the account
        #still carries Discord's generated default rather than a real photo.
        avatar = getattr(member, 'avatar', None)
        out["default_avatar"] = avatar is None
        #The hash catches a farm reusing one stolen photo across many accounts,
        #which no per-account rule could ever see.
        out["avatar_hash"] = getattr(avatar, 'key', None)
        out["guild_avatar"] = getattr(member, 'guild_avatar', None) is not None
    except Exception:  #partial member object; leave the avatar fields absent
        pass
    try:
        out["global_name"] = getattr(member, 'global_name', None)
        out["is_bot"] = bool(getattr(member, 'bot', False))
        #True while the account still hasn't cleared membership screening.
        out["pending"] = bool(getattr(member, 'pending', False))
        out["public_flags"] = int(getattr(getattr(member, 'public_flags', None), 'value', 0) or 0)
    except Exception:  #flags/screening unavailable on this gateway payload
        pass
    try:
        created = getattr(member, 'created_at', None)
        #Explicit creation timestamp so later analysis doesn't have to decode the
        #snowflake, and so creation *hour* survives as a first-class field --
        #account_age_days rounds it away.
        out["created_at"] = created.isoformat() if created else None
    except Exception:  #missing/naive timestamp
        pass
    #Banner and accent colour never arrive in the GUILD_MEMBER_ADD payload; they
    #need a user fetch. One extra call per join (~200/year) is cheap, and a
    #failure here must not cost us the rest of the record.
    try:
        full = await bot.fetch_user(int(getattr(member, 'id', 0) or 0))
        out["has_banner"] = getattr(full, 'banner', None) is not None
        out["accent_color"] = getattr(getattr(full, 'accent_color', None), 'value', None)
    except Exception as fetch_exc:
        out["has_banner"] = None
        out["accent_color"] = None
        log_action("member_join_fetch_error", f"user={getattr(member, 'id', None)}", str(fetch_exc))
    return out


@bot.event
async def on_member_join(member: discord.Member):
    """Track invite usage and log onboarding events."""
    try:
        guild = member.guild
        #Compute account age in days
        created = getattr(member, 'created_at', None)
        from datetime import timezone
        age_days = None
        if created:
            try:
                now = datetime.now(timezone.utc)
                age_days = (now - created).days
            except Exception:
                age_days = None

        #Detect which invite increased
        code_used = None
        inviter_id = None
        try:
            before = invites_cache.get(guild.id, {})
            invites = await _fetch_invites(guild)
            if invites:
                after = {inv.code: (inv.uses or 0) for inv in invites}
                for inv in invites:
                    b = before.get(inv.code, 0)
                    a = after.get(inv.code, 0)
                    if a > b:
                        code_used = inv.code
                        inviter_id = getattr(inv.inviter, 'id', None)
                        break
                invites_cache[guild.id] = after
        except Exception:
            pass

        if code_used:
            member_invite_codes[int(getattr(member, 'id', 0) or 0)] = code_used

        log_event({
            "event": "member_join",
            "user": _user_label(member),
            "user_id": int(getattr(member, 'id', 0)),
            "guild": getattr(guild, 'name', ''),
            "guild_id": int(getattr(guild, 'id', 0)),
            "account_age_days": age_days,
            "invite_code": code_used,
            "inviter_id": inviter_id,
            **(await _join_profile_signals(member)),
        })
    except Exception:
        pass

@bot.event
async def on_member_remove(member: discord.Member):
    """Log when members leave so invite stats stay accurate."""
    try:
        log_event({
            "event": "member_leave",
            "user": _user_label(member),
            "user_id": int(getattr(member, 'id', 0)),
            "guild": getattr(member.guild, 'name', ''),
            "guild_id": int(getattr(member.guild, 'id', 0))
        })
    except Exception:
        pass

@bot.event
async def on_invite_create(invite: discord.Invite):
    """Update the invite cache when new invites appear."""
    try:
        g = invite.guild
        if g:
            await _refresh_invites(g)
    except Exception:
        pass

@bot.event
async def on_invite_delete(invite: discord.Invite):
    """Remove cached invites when Discord deletes them."""
    try:
        g = invite.guild
        if g:
            await _refresh_invites(g)
    except Exception:
        pass


@bot.event
async def on_raw_reaction_remove(payload: discord.RawReactionActionEvent):
    """Keep spam alert reactions tidy when moderators undo them."""
    try:
        ch = bot.get_channel(int(payload.channel_id))
        msg = None
        preview = ""
        author_name = ""
        if ch and hasattr(ch, 'fetch_message'):
            try:
                msg = await ch.fetch_message(int(payload.message_id))
                content = msg.clean_content if isinstance(getattr(msg, 'content', None), str) else ""
                preview = content[:40] + ("..." if len(content) > 40 else "")
                author_name = _user_label(getattr(msg, 'author', None))
            except Exception:
                pass
        log_event({
            "event": "reaction_remove",
            "user": _user_label(getattr(payload, 'member', None)) or str(payload.user_id),
            "channel": _channel_label(ch) if ch else str(payload.channel_id),
            "message_id": int(payload.message_id),
            "emoji": str(payload.emoji),
            "message_preview": preview,
            "message_author": author_name,
        })
    except Exception:
        pass

@bot.event
async def on_member_update(before: discord.Member, after: discord.Member):
    try:
        #Compare role IDs
        before_ids = {int(r.id) for r in getattr(before, 'roles', [])}
        after_ids = {int(r.id) for r in getattr(after, 'roles', [])}
        added_ids = list(after_ids - before_ids)
        removed_ids = list(before_ids - after_ids)
        if not added_ids and not removed_ids:
            return
        def _names(ids):
            out = []
            for rid in ids:
                role = after.guild.get_role(rid)
                out.append(getattr(role, 'name', str(rid)))
            return out
        log_event({
            "event": "member_update",
            "user": _user_label(after),
            "user_id": int(getattr(after,'id',0)),
            "guild": getattr(after.guild, 'name', ''),
            "roles_added": _names(added_ids),
            "roles_removed": _names(removed_ids),
        })
    except Exception:
        pass


def run():
    # Prevent multiple bot instances from connecting with the same token.
    singleton_enabled = str(
        os.getenv("TOMCAT_SINGLETON_GUARD", "1")
    ).strip().lower() in {"1", "true", "yes", "on"}
    if singleton_enabled:
        host = str(os.getenv("TOMCAT_SINGLETON_HOST", "127.0.0.1") or "127.0.0.1").strip() or "127.0.0.1"
        port = int(os.getenv("TOMCAT_SINGLETON_PORT", "58808") or "58808")
        guard = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                guard.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            guard.bind((host, int(port)))
            guard.listen(1)
            global _singleton_guard_socket
            _singleton_guard_socket = guard
        except OSError:
            try:
                guard.close()
            except Exception:
                pass
            print(f"[TomCat] Another instance is already running ({host}:{port}). Exiting.")
            return

    if os.name == "nt":
        try:
            use_selector = str(
                os.getenv("TOMCAT_WINDOWS_SELECTOR_EVENT_LOOP", "1")
            ).strip().lower() in {"1", "true", "yes", "on"}
            selector_policy_cls = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
            if use_selector and selector_policy_cls is not None:
                current_policy = asyncio.get_event_loop_policy()
                if not isinstance(current_policy, selector_policy_cls):
                    asyncio.set_event_loop_policy(selector_policy_cls())
                    print("[TomCat] Using Windows selector event loop policy for network stability.")
        except Exception:
            pass
    log_formatter = logging.Formatter(
        "[{asctime}] [{levelname}] {name}: {message}",
        "%Y-%m-%d %H:%M:%S",
        style="{",
    )
    previous_signal_handlers = _install_shutdown_signal_handlers()
    try:
        bot.run(settings.discord_token, log_formatter=log_formatter)
    finally:
        _restore_shutdown_signal_handlers(previous_signal_handlers)
        _shutdown_runtime_helpers()

if __name__ == "__main__":
    run()
