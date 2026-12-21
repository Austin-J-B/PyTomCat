"""Feeding log handlers: subs, checklist updates, and reminder workflow."""

#tomcat/feeding.py
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import discord

from ..config import settings
from ..logger import log_action
from ..utils.permissions import is_officer
from ..aliases import resolve_station_or_cat
from ..stations import station_names
from ..utils.sender import safe_send
from ..services import schedule_store

#Optional TZ support
try:
    from zoneinfo import ZoneInfo  #py>=3.9
except Exception:
    ZoneInfo = None  #type: ignore

CENTRAL_TZ = ZoneInfo("America/Chicago") if ZoneInfo else None

#------------- subs log -------------
#Substitution requests are stored in monthly JSONL files for audit/history.
#Path: logs/subs/<year>/<year-month>.jsonl
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
SUBS_ROOT = _PACKAGE_ROOT / "logs" / "subs"
SUBS_ROOT.mkdir(parents=True, exist_ok=True)
SUBS_LEGACY_FILE = SUBS_ROOT / "subs.jsonl"
MACHINE_LOG_ROOT = _PACKAGE_ROOT / "logs" / "machine"
_SUBS_LOCK = asyncio.Lock()

# Feeding schedule cache written by the UI. Older JSON data remains readable.
_DEFAULT_SCHED_EFFECTIVE = schedule_store.DEFAULT_EFFECTIVE
# Feeding checklist storage uses the same NDJSON-with-JSON-fallback layout.
FEEDING_CHECKLIST_PATH = _PACKAGE_ROOT / "cache" / "feeding_checklist.ndjson"
FEEDING_CHECKLIST_PATH_LEGACY = _PACKAGE_ROOT / "cache" / "feeding_checklist.json"
_FEEDING_CHECKLIST_LOCK = asyncio.Lock()

#------------- simple data types ----------------
#Typed records for substitution workflow state.
@dataclass
class SubRecord:
    id: str
    station: str
    dates: List[str]
    requester: int
    assignee: Optional[int]
    status: str  #"requested" | "accepted" | "declined"
    channel_id: int
    message_id: int
    created_at: str

#------------- helpers: time/date ---------------
#All timestamps use CENTRAL_TZ when available for consistency with CCC's location.
def _today_iso() -> str:
    """Return today's date string using the configured timezone."""
    now = datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now()
    return now.date().isoformat()

def _now_iso() -> str:
    """Return an ISO timestamp with timezone awareness if available."""
    now = datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now()
    return now.isoformat()

#------------- helpers: files/json --------------
#Atomic writes prevent partial file corruption on crash/power loss.
def _load_json(path: str, default):
    """Read a JSON file, returning default on error."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _save_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)

def _sub_month_key_from_datetime(dt: datetime) -> str:
    """Convert a datetime into the YYYY-MM month key."""
    return f"{dt.year}-{dt.month:02d}"


def _sub_month_key_from_date(date_iso: str) -> Optional[str]:
    """Parse an ISO date string into the subs month key."""
    try:
        dt = datetime.fromisoformat(date_iso)
        return _sub_month_key_from_datetime(dt)
    except Exception:
        return None


def _sub_log_path_from_key(key: str) -> str:
    """The jsonl log path for a month key.

    Naming a path does not create it. This used to mkdir the year folder on
    every call, including the read paths, which cost a syscall per month per
    request -- and every writer already creates the folder it is about to
    write into.
    """
    try:
        year_str, month_str = key.split("-", 1)
        year = int(year_str)
        month = int(month_str)
    except Exception:
        raise ValueError(f"Invalid sub log month key: {key}")
    return str(SUBS_ROOT / f"{year}" / f"{year}-{month:02d}.jsonl")


def _recent_month_keys(span: int = 2) -> List[str]:
    """Return month keys for the current month and previous span-1 months."""
    now = datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now()
    keys: List[str] = []
    year, month = now.year, now.month
    for offset in range(span):
        y = year
        m = month - offset
        while m <= 0:
            m += 12
            y -= 1
        keys.append(f"{y}-{m:02d}")
    return keys


def _all_sub_month_keys() -> List[str]:
    """List every month that currently has a subs log."""
    keys: set[str] = set()
    if SUBS_ROOT.exists():
        for year_path in SUBS_ROOT.iterdir():
            if not year_path.is_dir():
                continue
            for fname in year_path.iterdir():
                if fname.suffix == ".jsonl":
                    keys.add(fname.stem)
    if SUBS_LEGACY_FILE.exists():
        keys.add("legacy")
    return sorted(keys)


#Parsed sub records per file, keyed on that file's mtime and size. Parsing
#normalizes station names, dates and ids for every row, and the volunteer claim
#page asks for every month on each poll; the files change a few times a week.
_SUB_FILE_CACHE: Dict[str, Tuple[Tuple[float, int], List[dict]]] = {}


def _sub_file_stamp(path: str) -> Optional[Tuple[float, int]]:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return (stat.st_mtime, stat.st_size)


def _copy_sub_rows(rows: List[dict]) -> List[dict]:
    """A copy callers may edit without disturbing the cache.

    Sub records are flat apart from their date and station lists, and callers do
    edit those in place before writing a file back.
    """
    return [
        {key: (list(value) if isinstance(value, list) else value) for key, value in row.items()}
        for row in rows
    ]


def _forget_sub_file(path: str) -> None:
    """Drop a file's parsed rows after writing to it."""
    _SUB_FILE_CACHE.pop(str(path), None)


def _read_sub_file(path: str, month_key: Optional[str], *, copy: bool = True) -> List[dict]:
    """Parsed records from a monthly subs jsonl, re-read only when it changes."""
    stamp = _sub_file_stamp(path)
    if stamp is None:
        return []
    cached = _SUB_FILE_CACHE.get(str(path))
    if cached is not None and cached[0] == stamp:
        return _copy_sub_rows(cached[1]) if copy else cached[1]
    rows = _parse_sub_file(path, month_key)
    _SUB_FILE_CACHE[str(path)] = (stamp, rows)
    return _copy_sub_rows(rows) if copy else rows


def _parse_sub_file(path: str, month_key: Optional[str]) -> List[dict]:
    """Read a monthly subs jsonl and return parsed records."""
    out: List[dict] = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if month_key and not row.get("log_month"):
                row["log_month"] = month_key
            if row.get("station"):
                row["station"] = _canonical_station(row.get("station")) or row.get("station")
            stations_field = row.get("stations")
            if stations_field:
                if isinstance(stations_field, list):
                    cleaned: List[str] = []
                    for st in stations_field:
                        canon = _canonical_station(st) or st
                        if canon:
                            cleaned.append(canon)
                    if cleaned:
                        row["stations"] = list(dict.fromkeys(cleaned))
                elif isinstance(stations_field, str):
                    parts = [p.strip() for p in stations_field.split(",") if p.strip()]
                    cleaned = []
                    for st in parts:
                        canon = _canonical_station(st) or st
                        if canon:
                            cleaned.append(canon)
                    if cleaned:
                        row["stations"] = list(dict.fromkeys(cleaned))
            if row.get("dates"):
                row["dates"] = _normalize_dates(row.get("dates"))
            #Normalize requester/assignee ids to avoid int/str mismatches from UI logs
            if "requester" in row:
                row["requester"] = _coerce_uid(row.get("requester"))
            if "assignee" in row:
                row["assignee"] = _coerce_uid(row.get("assignee"))
            if row.get("station") and not row.get("stations"):
                if isinstance(row.get("station"), str) and "," in row.get("station"):
                    parts = [p.strip() for p in row.get("station").split(",") if p.strip()]
                    cleaned = []
                    for st in parts:
                        canon = _canonical_station(st) or st
                        if canon:
                            cleaned.append(canon)
                    if cleaned:
                        row["stations"] = list(dict.fromkeys(cleaned))
            out.append(row)
    return out


def _write_sub_file(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp_path, path)
    _forget_sub_file(path)


def _write_sub_lines(path: str, lines: Iterable[str]) -> None:
    """Atomically rewrite a monthly subs log file from pre-formatted raw lines."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.writelines(lines)
        os.replace(tmp_path, path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    _forget_sub_file(path)


def _message_preview(text: Optional[str], *, max_len: int = 200) -> str:
    if not text:
        return ""
    cleaned = str(text).replace("\n", " ").strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1] + "…"


def _append_sub_record(record: dict, month_key: Optional[str] = None) -> None:
    if not month_key:
        month_key = record.get("log_month")
    if not month_key:
        month_key = _derive_month_key(record)
    record["log_month"] = month_key
    path = _sub_log_path_from_key(month_key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    _forget_sub_file(path)


def _normalize_dates(dates: Iterable[str]) -> List[str]:
    """Normalize incoming date strings; UI should send ISO YYYY-MM-DD."""
    out: List[str] = []
    for raw in dates or []:
        if not raw:
            continue
        if isinstance(raw, str):
            iso = _parse_date_str(raw)
            if not iso:
                try:
                    iso = datetime.fromisoformat(raw.replace('Z', '+00:00')).date().isoformat()
                except Exception:
                    iso = None
        else:
            iso = None
            try:
                iso = datetime.fromisoformat(str(raw)).date().isoformat()
            except Exception:
                pass
        if iso:
            out.append(iso)
    return sorted(set(out))

def _normalize_channel_id(val: Any) -> Optional[int]:
    """Best-effort cast of a channel identifier into an int."""
    try:
        v = int(str(val).strip())
        return v if v else None
    except Exception:
        return None

def _resolve_allowed_feeding_channels(explicit: Iterable[Any], ch_feeding_team: Any, ch_sandbox: Any) -> set[int]:
    """
    Normalize the configured allowed feeding channel ids.
    If any explicit values are configured, always fold in the main feeding channel
    (and sandbox) so a missing env alias can't silently block the right channel.
    """
    allowed: set[int] = set()
    for v in explicit or []:
        norm = _normalize_channel_id(v)
        if norm:
            allowed.add(norm)
    if allowed:
        for extra in (ch_feeding_team, ch_sandbox):
            norm = _normalize_channel_id(extra)
            if norm:
                allowed.add(norm)
    return allowed

def _weekday_token(date_iso: str) -> Optional[str]:
    try:
        dt = datetime.fromisoformat(str(date_iso))
    except Exception:
        try:
            dt = datetime.fromisoformat(str(date_iso).replace('Z', '+00:00'))
        except Exception:
            return None
    return ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][dt.date().weekday()]


def _authorized_requesters_for_sub(station: str, dates: Iterable[str], files: List[Tuple[str, List[dict]]]) -> set[int]:
    normalized_dates = _normalize_dates(dates) or [_today_iso()]
    station_key = _canonical_station(station) or station
    allowed: set[int] = set()
    for iso in normalized_dates:
        weekday = _weekday_token(iso)
        if not weekday:
            continue
        try:
            tgt = datetime.fromisoformat(iso).date()
        except Exception:
            tgt = None
        sched = _read_schedule_for_weekday(weekday, tgt)
        allowed.update(sched.get(station_key, []))

    for _, rows in files:
        for record in rows:
            if record.get("status") != "accepted":
                continue
            record_station = _canonical_station(record.get("station")) or record.get("station")
            if record_station != station_key:
                continue
            record_dates = _normalize_dates(record.get("dates") or [])
            if set(record_dates) & set(normalized_dates):
                assignee = record.get("assignee")
                if isinstance(assignee, int):
                    allowed.add(assignee)
    return allowed


def _month_key_for_dates(dates: Iterable[str]) -> Optional[str]:
    for iso in _normalize_dates(dates):
        key = _sub_month_key_from_date(iso)
        if key:
            return key
    return None


def _derive_month_key(record: dict, default: Optional[str] = None) -> str:
    key = _month_key_for_dates(record.get("dates") or [])
    if key:
        return key
    for field in ("created_at", "updated_at", "ts"):
        val = record.get(field)
        if not val:
            continue
        try:
            dt = datetime.fromisoformat(str(val).replace('Z', '+00:00'))
            return _sub_month_key_from_datetime(dt)
        except Exception:
            continue
    if default:
        return default
    now = datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now()
    return _sub_month_key_from_datetime(now)


def _load_sub_files(
    month_keys: Optional[List[str]] = None,
    include_legacy: bool = True,
    *,
    copy: bool = True,
) -> List[Tuple[str, List[dict]]]:
    files: List[Tuple[str, List[dict]]] = []
    seen: set[str] = set()
    keys = _recent_month_keys() if month_keys is None else month_keys
    for key in keys:
        try:
            path = _sub_log_path_from_key(key)
        except ValueError:
            continue
        rows = _read_sub_file(path, key, copy=copy)
        files.append((path, rows))
        seen.add(str(path))
    if include_legacy and os.path.exists(SUBS_LEGACY_FILE):
        rows = _read_sub_file(SUBS_LEGACY_FILE, None, copy=copy)
        files.append((SUBS_LEGACY_FILE, rows))
        seen.add(str(SUBS_LEGACY_FILE))
    if month_keys is None:
        for extra in _all_sub_month_keys():
            if extra == "legacy":
                continue
            try:
                path = _sub_log_path_from_key(extra)
            except ValueError:
                continue
            if str(path) in seen:
                continue
            rows = _read_sub_file(path, extra, copy=copy)
            files.append((path, rows))
            seen.add(str(path))
    return files

#------------- helpers: schedule/users ----------
def _resolve_user_ids(names: List[str]) -> List[int]:
    """Resolve a list of display names to Discord user IDs via settings.user_id_map.
    Accepts either names or numeric strings.
    """
    cfg_map = {}
    try:
        cfg_map = getattr(settings, "user_id_map", {}) or {}
    except Exception:
        cfg_map = {}
    #normalize keys to simple form
    norm_map: Dict[str, int] = {}
    for k, v in cfg_map.items():
        try:
            uid = int(v)
        except (TypeError, ValueError):
            continue
        key = str(k).strip()
        if not key:
            continue
        variants = {
            key,
            key.lower(),
            key.strip("@"),
            key.strip("@").lower(),
        }
        for var in variants:
            if var:
                norm_map[var] = uid

    ids: List[int] = []
    for n in names:
        if n is None:
            continue
        n1 = str(n).strip()
        if not n1 or n1.lower() == "none":
            continue
        uid = None
        for cand in (n1, n1.lower(), n1.strip("@"), n1.strip("@").lower()):
            if cand in norm_map:
                uid = norm_map[cand]
                break
        if uid is not None:
            ids.append(uid)
            continue
        try:
            ids.append(int(n1))
        except Exception:
            continue
    return ids


def _format_user(bot: Optional[discord.Client], uid: int | str, mention: bool) -> str:
    if mention:
        return f"<@{uid}>"
    name = None
    #First, try to get the user from the bot cache
    if bot:
        user = bot.get_user(int(uid) if isinstance(uid, str) and uid.isdigit() else uid)
        if user:
            name = getattr(user, "global_name", None) or getattr(user, "display_name", None) or getattr(user, "name", None)
    #If not found, try to get from guild members (more reliable for guild members)
    if not name and bot:
        uid_int = int(uid) if isinstance(uid, str) and str(uid).isdigit() else uid
        for guild in getattr(bot, 'guilds', []):
            try:
                member = guild.get_member(uid_int)
                if member:
                    name = getattr(member, "display_name", None) or getattr(member, "global_name", None) or getattr(member, "name", None)
                    break
            except Exception:
                continue
    #Fallback to user_id_map from settings
    if not name:
        lookup = {}
        try:
            lookup = getattr(settings, "user_id_map", {}) or {}
        except Exception:
            lookup = {}
        for disp, mapped in lookup.items():
            try:
                if int(mapped) == int(uid):
                    name = disp
                    break
            except Exception:
                continue
    if not name:
        name = str(uid)
    return str(name)


def _coerce_uid(val) -> Optional[int | str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(s)
    except Exception:
        return s  #allow non-numeric IDs


def _resolve_schedule_for_date(target_date: Optional[date]) -> Dict[str, Any]:
    """Schedule in force on a date, defaulting to today in Central."""
    if not target_date:
        target_date = datetime.now(CENTRAL_TZ).date() if CENTRAL_TZ else date.today()
    return schedule_store.resolve_for_date(target_date)


def _read_schedule_for_weekday(weekday_name: str, target_date: Optional[date] = None) -> Dict[str, List[int | str]]:
    """Read schedule in station->7-day format for the version effective on target_date."""
    resolved = _resolve_schedule_for_date(target_date)
    cfg: Dict[str, List[str]] = resolved.get("schedule", {}) or {}
    wk_names = ["Sun","Mon","Tue","Wed","Thu","Fri","Sat"]
    idx = 0
    low = (weekday_name or "").lower()
    for i, w in enumerate(wk_names):
        if low.startswith(w.lower()):
            idx = i
            break
    out: Dict[str, List[int | str]] = {}
    for station, seq in cfg.items():
        station_disp = _canonical_station(station) or str(station).strip()
        if not station_disp:
            continue
        if not isinstance(seq, list) or not seq:
            out.setdefault(station_disp, [])
            continue
        if len(seq) != 7:
            log_action("schedule_warn", f"station={station}", f"len={len(seq)} != 7; cycling")
        raw_val = seq[idx % len(seq)]
        ids = []
        uid = _coerce_uid(raw_val)
        if uid is not None:
            ids = [uid]
        existing = out.get(station_disp, [])
        merged = list(dict.fromkeys(existing + ids)) if ids else existing
        out[station_disp] = merged
    return out


def _canonical_station(station: Optional[str]) -> Optional[str]:
    text = (station or "").strip()
    if not text:
        return None
    try:
        resolved = resolve_station_or_cat(text, want="station")
    except Exception:
        resolved = None
    if resolved:
        return resolved
    return text

#------------- Local feeding checklist store -------------
#Checklist state is persisted locally in NDJSON for fast reads and updates.
#Parsed checklist data is cached by (st_mtime, st_size) with a short monotonic
#stat interval so GET, POST, and Discord inquiry paths avoid repeated full-file
#synchronous disk reads on the event loop.
_CHECKLIST_CACHE: Optional[dict] = None
_CHECKLIST_CACHE_STAMP: Optional[Tuple[float, int]] = None
_CHECKLIST_CACHE_CHECKED_MONO: float = float("-inf")
_CHECKLIST_STAT_INTERVAL_SEC: float = 2.0


def _checklist_file_stamp(path: Path) -> Optional[Tuple[float, int]]:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime, stat.st_size)


def _read_checklist_ndjson(path: Path) -> dict:
    stations: list[str] = []
    days: Dict[str, Dict[str, bool]] = {}
    meta: Dict[str, Any] = {}
    if not path.exists():
        return {"stations": stations, "days": days, "meta": meta}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            if "stations" in obj and "date" not in obj and isinstance(obj.get("stations"), list):
                stations = obj.get("stations") or stations
                continue
            if "date" in obj:
                iso = str(obj.get("date") or "").strip()
                if not iso:
                    continue
                status = obj.get("status") or {}
                if isinstance(status, dict):
                    days[iso] = {k: bool(v) for k, v in status.items()}
                continue
            if "meta" in obj and isinstance(obj.get("meta"), dict):
                meta.update(obj.get("meta"))
    except Exception:
        return {"stations": stations, "days": days, "meta": meta}
    return {"stations": stations, "days": days, "meta": meta}


def _save_checklist_ndjson(stations: list[str], days: Dict[str, Dict[str, bool]], meta: Dict[str, Any]) -> None:
    global _CHECKLIST_CACHE, _CHECKLIST_CACHE_STAMP, _CHECKLIST_CACHE_CHECKED_MONO
    FEEDING_CHECKLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = FEEDING_CHECKLIST_PATH.with_name(FEEDING_CHECKLIST_PATH.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            if stations:
                f.write(json.dumps({"stations": stations}, separators=(",", ":")) + "\n")
            for iso in sorted(days.keys()):
                f.write(json.dumps({"date": iso, "status": days[iso]}, separators=(",", ":")) + "\n")
            f.write(json.dumps({"meta": meta or {}}, separators=(",", ":")) + "\n")
        tmp.replace(FEEDING_CHECKLIST_PATH)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _CHECKLIST_CACHE = {
        "stations": list(stations),
        "days": {iso: dict(day) for iso, day in days.items()},
        "meta": dict(meta or {}),
    }
    _CHECKLIST_CACHE_STAMP = _checklist_file_stamp(FEEDING_CHECKLIST_PATH)
    _CHECKLIST_CACHE_CHECKED_MONO = time.monotonic()


def _load_feeding_checklist_data() -> dict:
    """Return cached parsed checklist data, reloading only when the file changes.

    Callers must not mutate the returned structures in place.
    """
    global _CHECKLIST_CACHE, _CHECKLIST_CACHE_STAMP, _CHECKLIST_CACHE_CHECKED_MONO
    now = time.monotonic()
    if _CHECKLIST_CACHE is not None and (now - _CHECKLIST_CACHE_CHECKED_MONO) < _CHECKLIST_STAT_INTERVAL_SEC:
        return _CHECKLIST_CACHE

    stamp = _checklist_file_stamp(FEEDING_CHECKLIST_PATH)
    _CHECKLIST_CACHE_CHECKED_MONO = now
    if _CHECKLIST_CACHE is not None and _CHECKLIST_CACHE_STAMP == stamp:
        return _CHECKLIST_CACHE

    data = _read_checklist_ndjson(FEEDING_CHECKLIST_PATH) if stamp is not None else {
        "stations": [],
        "days": {},
        "meta": {},
    }
    if not data.get("stations") and not data.get("days") and FEEDING_CHECKLIST_PATH_LEGACY.exists():
        legacy = _load_json(str(FEEDING_CHECKLIST_PATH_LEGACY), {"stations": [], "days": {}, "meta": {}})
        stations = list(legacy.get("stations") or [])
        raw_days = legacy.get("days") or {}
        days: Dict[str, Dict[str, bool]] = {
            str(iso): {k: bool(v) for k, v in status.items()}
            for iso, status in raw_days.items()
            if isinstance(status, dict)
        }
        meta = dict(legacy.get("meta") or {})
        #migrate forward (_save_checklist_ndjson refreshes the cache and stamp)
        _save_checklist_ndjson(stations, days, meta)
        return _CHECKLIST_CACHE  # type: ignore[return-value]
    normalized = {
        "stations": data.get("stations") or [],
        "days": data.get("days") or {},
        "meta": data.get("meta") or {},
    }
    _CHECKLIST_CACHE = normalized
    _CHECKLIST_CACHE_STAMP = stamp
    return normalized


def _station_universe(existing: Optional[dict] = None) -> List[str]:
    data = existing or _load_feeding_checklist_data()
    names: set[str] = set()
    #Stations come from the authoritative station list
    for st in station_names():
        canon = _canonical_station(st) or st
        if canon:
            names.add(canon)
    #Retain any known stations already in the checklist that are still in the station list
    for st in data.get("stations", []):
        canon = _canonical_station(st) or st
        if canon and canon in names:
            names.add(canon)
    return sorted(names)


def get_feeding_snapshot(date_from: Optional[str] = None, date_to: Optional[str] = None) -> dict:
    """Return a slice of the checklist for the requested date range."""
    try:
        d_from = datetime.fromisoformat(date_from).date() if date_from else None
    except Exception:
        d_from = None
    try:
        d_to = datetime.fromisoformat(date_to).date() if date_to else None
    except Exception:
        d_to = None

    data = _load_feeding_checklist_data()
    stations = _station_universe(data)
    all_days = data.get("days", {})
    days: Dict[str, Dict[str, bool]] = {}
    if d_from is not None and d_to is not None and d_from == d_to:
        target_iso = d_from.isoformat()
        day = all_days.get(target_iso)
        if day is not None:
            days[target_iso] = {st: bool(day.get(st, False)) for st in stations}
    else:
        for iso, day in all_days.items():
            try:
                d = datetime.fromisoformat(iso).date()
            except Exception:
                continue
            if d_from and d < d_from:
                continue
            if d_to and d > d_to:
                continue
            #Normalize day map to known stations
            days[iso] = {st: bool(day.get(st, False)) for st in stations}

    return {
        "stations": stations,
        "days": days,
        "meta": {"updated_at": data.get("meta", {}).get("updated_at")}
    }


async def set_feeding_day_status(date_iso: str, status: Dict[str, Any]) -> dict:
    """Persist the given station status map for one date."""
    try:
        clean_date = datetime.fromisoformat(date_iso).date().isoformat()
    except Exception:
        raise ValueError("Invalid date format")

    async with _FEEDING_CHECKLIST_LOCK:
        data = _load_feeding_checklist_data()
        stations = set(_station_universe(data))
        existing_days = data.get("days", {})
        days: Dict[str, Dict[str, bool]] = dict(existing_days)
        day: Dict[str, bool] = dict(existing_days.get(clean_date, {}))
        for st, val in status.items():
            canon = _canonical_station(st) or st
            if not canon:
                continue
            stations.add(canon)
            day[canon] = bool(val)
        next_stations = sorted(stations)
        days[clean_date] = day
        meta = dict(data.get("meta", {}) or {})
        meta["updated_at"] = _now_iso()
        _save_checklist_ndjson(next_stations, days, meta)
        return {clean_date: {st: bool(day.get(st, False)) for st in next_stations}}

def _parse_date_str(s: str) -> Optional[str]:
    """Parse common date formats to ISO YYYY-MM-DD."""
    try:
        #YYYY-MM-DD
        if s and len(s) >= 8 and s[4] == '-' and s[7] == '-':
            return str(datetime.fromisoformat(s).date())
    except Exception:
        pass
    #M/D/YYYY or MM/DD/YYYY
    try:
        parts = [p for p in str(s).replace(" ", "").split("/") if p]
        if len(parts) == 3 and len(parts[2]) == 4:
            m = int(parts[0]); d = int(parts[1]); y = int(parts[2])
            return date(y, m, d).isoformat()
    except Exception:
        pass
    return None

def _sheet_station_names() -> List[str]:
    """Return canonical station names from the local checklist store or schedule."""
    return _station_universe()

async def _mark_checkbox_in_sheet(station: str, date_iso: str) -> bool:
    """Mark a station/date as fed in the local checklist store."""
    try:
        await set_feeding_day_status(date_iso, {station: True})
        log_action("sheet_mark", f"station={station} date={date_iso}", "ok")
        return True
    except Exception as e:
        log_action("sheet_mark_error", f"station={station} date={date_iso}", str(e))
        return False

async def _list_unfed_stations_today() -> List[str]:
    """Return station display names that are NOT checked for today's date."""
    try:
        today_iso = _today_iso()
        snap = get_feeding_snapshot(today_iso, today_iso)
        stations = snap.get("stations") or []
        day = (snap.get("days") or {}).get(today_iso, {}) or {}
        return [st for st in stations if not bool(day.get(st, False))]
    except Exception as e:
        log_action("unfed_list_error", "read", str(e))
        return []

async def handle_feeding_inquiry(intent, ctx: Dict[str, Any]) -> None:
    """Respond with today's feeding completions and outstanding stations."""
    ch = ctx["channel"]
    #Get today’s stations from the configured schedule (fallback to keys union if needed)
    today = datetime.now(CENTRAL_TZ).date() if CENTRAL_TZ else date.today()
    weekday = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][today.weekday()]
    today_sched = _read_schedule_for_weekday(weekday, today)  #{station: [user_ids]}
    stations = sorted(today_sched.keys())

    unfed = await _list_unfed_stations_today()  # Checklist data currently comes from the local store.
    # If the schedule is empty, derive the station universe from saved checklist data.
    if not stations:
        stations = sorted(set(_sheet_station_names() or unfed))  #fallback to sheet header or unfed list
    fed = [s for s in stations if s not in set(unfed)]

    lines = []
    lines.append("**Feeding status**")
    lines.append(f"**Fed:** {', '.join(fed) if fed else 'none'}")
    lines.append(f"**Unfed:** {', '.join(unfed) if unfed else 'none'}")
    await safe_send(ch, "\n".join(lines))


#------------- public handler entry points -------
async def handle_feed_update_event(event, ctx: Dict[str, Any]) -> None:
    """Record one feeding update for each station/date pair and add an audit log entry."""
    ch: discord.abc.MessageableChannel = ctx["channel"]
    stations_raw = event.stations if getattr(event, "stations", None) else [event.station]
    stations: List[str] = []
    for s in stations_raw or []:
        canon = _canonical_station(s) or (s or "")
        if canon:
            stations.append(canon)
    if not stations:
        stations = ["Unknown"]
    dates = _normalize_dates(event.dates or [])
    if not dates:
        dates = [_today_iso()]

    #Channel gating: only accept in allowed feeding channels if configured
    explicit_allowed: List[int] = getattr(settings, "allowed_feeding_channel_ids", []) or getattr(settings, "allowed_feeding_channels", [])
    allowed = _resolve_allowed_feeding_channels(
        explicit_allowed,
        getattr(settings, "ch_feeding_team", None),
        getattr(settings, "ch_sandbox", None),
    )
    if allowed:
        ch_id = _normalize_channel_id(getattr(ch, "id", None))
        if ch_id is None or ch_id not in allowed:
            allowed_str = ",".join(str(a) for a in sorted(allowed))
            log_action("feed_update_ignored", f"station={','.join(stations)}", f"channel_blocked:{getattr(ch, 'id', None)}; allowed={allowed_str}")
            return

    ok_any = False
    for st in stations:
        ok_all_dates = True
        for d in dates:
            ok = await _mark_checkbox_in_sheet(st, d)
            ok_all_dates = ok_all_dates and ok
        ok_any = ok_any or ok_all_dates
        status = "ok" if ok_all_dates else "partial"
        log_action("feed_update", f"station={st}; dates={','.join(dates)}", status)
    if not ok_any:
        log_action("feed_update", f"station={','.join(stations)}; dates={','.join(dates)}", "none_marked")

async def handle_sub_request_event(event, ctx: Dict[str, Any]) -> None:
    """
    Log a sub request locally and post a small accept/decline UI.
    Assumes event.station may be None and event.dates may be None.
    """
    station = _canonical_station(event.station) or (event.station or "")
    dates = _normalize_dates(event.dates or [])
    if not dates:
        dates = [_today_iso()]
    now_iso = _now_iso()
    snippet = _message_preview(event.text)
    trigger_phrase = event.trigger_phrase or ""

    async with _SUBS_LOCK:
        recent_files = _load_sub_files(_recent_month_keys(), include_legacy=os.path.exists(SUBS_LEGACY_FILE))
        all_files = _load_sub_files(_all_sub_month_keys(), include_legacy=os.path.exists(SUBS_LEGACY_FILE))

        allowed_requesters = _authorized_requesters_for_sub(station, dates, all_files)
        author = ctx.get('author')
        is_officer_user = is_officer(author, settings) if author else False
        if allowed_requesters and event.user_id not in allowed_requesters and not is_officer_user:
            allowed_str = ",".join(str(uid) for uid in sorted(allowed_requesters))
            log_action(
                "sub_request_denied",
                f"station={station}; dates={','.join(dates)}",
                f"user={event.user_id}; allowed={allowed_str}; text={snippet}",
            )
            return

        if not allowed_requesters:
            log_action(
                "sub_request_warn",
                f"station={station}; dates={','.join(dates)}",
                f"user={event.user_id}; reason=no_schedule; text={snippet}",
            )

        if _update_existing_sub_request(recent_files, station, dates, event, now_iso):
            return

        if _update_existing_sub_request(all_files, station, dates, event, now_iso):
            return

        month_key = _month_key_for_dates(dates) or _sub_month_key_from_datetime(datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now())
        rec = {
            "kind": "sub_request",
            "id": f"sub-{event.message_id}",
            "station": station,
            "dates": dates,
            "requester": event.user_id,
            "assignee": None,
            "status": "requested",
            "channel_id": event.channel_id,
            "message_id": event.message_id,
            "created_at": now_iso,
            "log_month": month_key,
            "message_preview": snippet,
            "trigger_phrase": trigger_phrase,
        }
        _append_sub_record(rec, month_key)
        log_action(
            "sub_request",
            f"station={station}; dates={','.join(dates)}",
            f"status=logged; trigger={trigger_phrase}; text={snippet}",
        )

    #No UI; subs are fully silent by design

async def handle_sub_accept_event(event, ctx: Dict[str, Any]) -> None:
    """
    Someone said 'sure/I can cover'. Assign them to the most recent open request in this channel.
    """
    desired_dates = _normalize_dates(event.dates or [])
    station_canon = _canonical_station(event.station) if event.station else None
    preview = _message_preview(event.text)
    accepted_id = await _accept_latest_open_sub_in_channel(
        event.channel_id,
        event.user_id,
        station=station_canon,
        dates=desired_dates,
        message_preview=preview,
        trigger_phrase=event.trigger_phrase or "",
    )
    if accepted_id:
        accept_record = {
            "kind": "sub_accept",
            "sub_id": accepted_id,
            "assignee": event.user_id,
            "channel_id": event.channel_id,
            "message_id": event.message_id,
            "ts": _now_iso(),
            "message_preview": preview,
            "trigger_phrase": event.trigger_phrase or "",
        }
        async with _SUBS_LOCK:
            month_key = _derive_month_key(accept_record)
            accept_record["log_month"] = month_key
            _append_sub_record(accept_record, month_key)
        log_action(
            "sub_accept",
            f"user={event.user_id}; sub_id={accepted_id}",
            f"status=ok; text={preview}",
        )
    else:
        log_action(
            "sub_accept",
            f"user={event.user_id}",
            f"no_open_request; text={preview}",
        )

#------------- persistence for subs ------------
async def _accept_latest_open_sub_in_channel(
    channel_id: int,
    assignee_id: int,
    *,
    station: Optional[str] = None,
    dates: Optional[List[str]] = None,
    message_preview: str = "",
    trigger_phrase: str = "",
) -> Optional[str]:
    """Helper that marks the newest open sub request as filled."""
    async with _SUBS_LOCK:
        files = _load_sub_files(_recent_month_keys(), include_legacy=os.path.exists(SUBS_LEGACY_FILE))
        accepted = _accept_sub_in_files(
            files,
            channel_id,
            assignee_id,
            station=station,
            dates=dates,
            message_preview=message_preview,
            trigger_phrase=trigger_phrase,
        )
        if accepted:
            return accepted
        #Fallback to full history if not found in recent months
        files = _load_sub_files(_all_sub_month_keys(), include_legacy=os.path.exists(SUBS_LEGACY_FILE))
        return _accept_sub_in_files(
            files,
            channel_id,
            assignee_id,
            station=station,
            dates=dates,
            message_preview=message_preview,
            trigger_phrase=trigger_phrase,
        )


def _accept_sub_in_files(
    files: List[Tuple[str, List[dict]]],
    channel_id: int,
    assignee_id: int,
    *,
    station: Optional[str] = None,
    dates: Optional[List[str]] = None,
    message_preview: str = "",
    trigger_phrase: str = "",
) -> Optional[str]:
    today_iso = _today_iso()
    now_iso = _now_iso()
    desired_station = _canonical_station(station) if station else None
    desired_dates = _normalize_dates(dates or [])
    for path, rows in files:
        for idx in range(len(rows) - 1, -1, -1):
            record = rows[idx]
            if record.get("channel_id") != channel_id or record.get("status") != "requested":
                continue
            record_station = _canonical_station(record.get("station")) or record.get("station")
            if desired_station and record_station != desired_station:
                continue
            record_dates = _normalize_dates(record.get("dates") or [])
            if not record_dates:
                record_dates = [today_iso]
            if desired_dates and not (set(record_dates) & set(desired_dates)):
                continue
            record["status"] = "accepted"
            record["assignee"] = assignee_id
            record["dates"] = record_dates
            record["station"] = record_station
            record["updated_at"] = now_iso
            record["log_month"] = record.get("log_month") or _derive_month_key(record)
            if message_preview:
                record["accept_message_preview"] = message_preview
            if trigger_phrase:
                record["accept_trigger_phrase"] = trigger_phrase
            rows[idx] = record
            _write_sub_file(path, rows)
            return str(record.get("id")) if record.get("id") else None
    return None


def _update_existing_sub_request(
    files: List[Tuple[str, List[dict]]],
    station: str,
    dates: List[str],
    event,
    now_iso: str,
) -> bool:
    for path, rows in files:
        for idx in range(len(rows) - 1, -1, -1):
            record = rows[idx]
            if record.get("status") != "requested":
                continue
            record_station = _canonical_station(record.get("station")) or record.get("station")
            if record_station != station:
                continue
            existing_dates = _normalize_dates(record.get("dates") or [])
            if not set(existing_dates) & set(dates):
                continue
            merged_dates = sorted(set(existing_dates) | set(dates))
            preview = _message_preview(event.text)
            record.update({
                "station": station,
                "dates": merged_dates,
                "requester": event.user_id,
                "channel_id": event.channel_id,
                "message_id": event.message_id,
                "updated_at": now_iso,
                "message_preview": preview,
                "trigger_phrase": event.trigger_phrase or record.get("trigger_phrase"),
            })
            record["log_month"] = record.get("log_month") or _derive_month_key(record)
            rows[idx] = record
            _write_sub_file(path, rows)
            log_action(
                "sub_request",
                f"station={station}; dates={','.join(merged_dates)}",
                f"status=updated; trigger={event.trigger_phrase or ''}; text={preview}",
            )
            return True
    return False

#------------- scheduler: 6:30 am ping ----------

_MORNING_SCHEDULER_LOCK = asyncio.Lock()
_MORNING_SCHEDULER_STARTED = False
_LAST_MORNING_MESSAGE_KEY: Optional[str] = None  #Tracks last sent date to prevent duplicates


def _canonical_stations(record: dict) -> List[str]:
    """The stations one sub record covers, as canonical display names."""
    raw = record.get("stations")
    if isinstance(raw, list) and raw:
        names = [(_canonical_station(name) or name) for name in raw]
    elif record.get("station"):
        single = record.get("station")
        names = [_canonical_station(single) or single]
    else:
        return []
    return list(dict.fromkeys(name for name in names if name))


def _open_request_index(subs: List[dict], today_iso: str) -> Dict[tuple, Any]:
    """(requester, station) -> the open request id covering today, if any.

    build_morning_message needs this for every station and feeder on the day's
    schedule. Looking it up by scanning the sub log each time, re-canonicalizing
    every record's stations on each pass, cost the whole log times the roster --
    and the morning message reads every month ever, so it grew without bound.
    """
    index: Dict[tuple, Any] = {}
    for record in subs:
        if record.get("status") != "requested":
            continue
        if today_iso not in _normalize_dates(record.get("dates") or []):
            continue
        requester = str(record.get("requester"))
        for station in _canonical_stations(record):
            #First match wins, as the original scan did.
            index.setdefault((requester, station), record.get("id"))
    return index


def _sub_claims_for_date(subs: List[dict], date_iso: str) -> Dict[tuple, Any]:
    """(requester, station) -> who covers that shift on date_iso.

    The one rule the morning roster, the 8pm ping and the schedule lookup all
    share, so they cannot disagree about who is feeding. A claim counts only
    against a request still in the log, and only for a station and date that
    request asked for. If a shift was claimed more than once -- the same
    request posted twice and both copies taken -- the earliest claim in the log
    wins: that volunteer saw it open first and was told it was theirs.

    A sub who later asks for their own sub hands the shift on, so each entry
    follows that chain to whoever holds the shift at the end of it.
    """
    #Not named `requests`: check_event_loop_blocking.py reads requests.get as
    #the HTTP library.
    by_id = {
        r.get("id"): r
        for r in subs
        if r.get("status") == "requested" and r.get("id") and r.get("requester")
    }
    direct: Dict[tuple, Any] = {}
    for record in subs:
        if record.get("status") != "accepted":
            continue
        assignee = record.get("assignee")
        if not assignee:
            continue
        if date_iso not in _normalize_dates(record.get("dates") or []):
            continue
        request = by_id.get(record.get("parent_id")) or by_id.get(record.get("id"))
        if request is None and not record.get("parent_id") and record.get("requester"):
            #A legacy row accepted in place: the request and its claim are the
            #same record.
            request = record
        if request is None:
            continue
        if date_iso not in _normalize_dates(request.get("dates") or []):
            continue
        asked_for = _canonical_stations(request)
        requester = str(request.get("requester"))
        for station in _canonical_stations(record):
            if station in asked_for:
                direct.setdefault((requester, station), assignee)

    claims: Dict[tuple, Any] = {}
    for (requester, station), assignee in direct.items():
        seen = {requester}
        while str(assignee) not in seen and (str(assignee), station) in direct:
            seen.add(str(assignee))
            assignee = direct[(str(assignee), station)]
        claims[(requester, station)] = assignee
    return claims


async def build_morning_message(bot: discord.Client) -> tuple[str, discord.ui.View | None]:
    """Builds the 7:45 AM 'Good Morning' message with the day's feeding schedule."""
    today = datetime.now(CENTRAL_TZ).date() if CENTRAL_TZ else date.today()
    today_iso = today.isoformat()
    #This looks odd, but is how the 8pm scheduler gets the weekday name for the schedule lookup.
    #Monday (weekday() == 0) becomes "Mon", which _read_schedule_for_weekday finds at index 1.
    #Sunday (weekday() == 6) becomes "Sun", which is at index 0. It's quirky but consistent.
    weekday_name = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][today.weekday()]
    
    sched = _read_schedule_for_weekday(weekday_name, today)
    #Include ALL stations from the schedule, even those without feeders assigned
    todays_stations = sorted(sched.keys())

    async with _SUBS_LOCK:
        files = _load_sub_files(_all_sub_month_keys(), include_legacy=True)
        subs = [item for sublist in files for item in sublist[1]]

    #Who has taken which scheduled feeder's shift today
    claims = _sub_claims_for_date(subs, today_iso)

    lines = ["Good Morning!", "Todays currently scheduled feeders are:"]
    open_request_exists = False
    open_requests = _open_request_index(subs, today_iso)

    for station in todays_stations:
        roster_parts = []
        original_feeders = sched.get(station, [])
        station_canonical = _canonical_station(station) or station

        for feeder_id in original_feeders:
            sub_assignee_id = claims.get((str(feeder_id), station_canonical))
            if sub_assignee_id:
                roster_parts.append(_format_user(bot, sub_assignee_id, False))
            elif open_requests.get((str(feeder_id), station_canonical)):
                original_feeder_name = _format_user(bot, feeder_id, False)
                roster_parts.append(f"Needs Sub (for {original_feeder_name})")
                open_request_exists = True
            else:
                roster_parts.append(_format_user(bot, feeder_id, False))

        #Handle stations with no one assigned
        if not roster_parts:
            roster_parts.append("Unassigned")
        
        lines.append(f"• **{station}**: {', '.join(roster_parts)}")

    if open_request_exists:
        lines.append("\nA station is still looking for a substitute feeder.")

    view = None
    if open_request_exists:
        view = discord.ui.View()
        view.add_item(discord.ui.Button(label="Open Sub Requests", url="https://ui.catsofuta.org/#sub"))
    
    return "\n".join(lines), view

async def start_morning_scheduler(bot: discord.Client) -> None:
    """Kick off the daily 7:40am morning message."""
    global _MORNING_SCHEDULER_STARTED, _LAST_MORNING_MESSAGE_KEY
    async with _MORNING_SCHEDULER_LOCK:
        if _MORNING_SCHEDULER_STARTED:
            return
        _MORNING_SCHEDULER_STARTED = True
        log_action("morning_scheduler", "started", "ok")

    global _LAST_MORNING_MESSAGE_KEY
    while True:
        try:
            await _sleep_until_local_time(7, 40)

            #Guard against duplicate sends for the same day
            now = datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now()
            today_key = now.date().isoformat()
            if _LAST_MORNING_MESSAGE_KEY == today_key:
                log_action("morning_scheduler", f"date={today_key}", "duplicate_skip")
                continue

            channel_id = getattr(settings, "ch_feeding_team", None)
            if not channel_id:
                log_action("morning_scheduler", "channel=None", "skipped")
                continue

            ch = bot.get_channel(int(channel_id))
            if not isinstance(ch, discord.abc.Messageable):
                log_action("morning_scheduler", f"channel={channel_id}", "not_messageable")
                continue

            message_content, view = await build_morning_message(bot)
            await ch.send(message_content, view=view)

            # Record the send only when the message succeeds.
            _LAST_MORNING_MESSAGE_KEY = today_key
            log_action("morning_scheduler", "sent", f"channel={channel_id}; date={today_key}")

        except Exception as e:
            log_action("morning_scheduler_error", "loop", str(e))
            await asyncio.sleep(60)



#------------- scheduler: 8:00 pm ping ----------

_FEEDING_SCHEDULER_LOCK = asyncio.Lock()
_FEEDING_SCHEDULER_STARTED = False
_FEEDING_8PM_LOCK = asyncio.Lock()
_LAST_FEEDING_ALERT_KEY: Optional[str] = None
_LAST_FEEDING_ALERT_TS: Optional[datetime] = None
_FEEDING_8PM_HOUR = 20
_FEEDING_8PM_MINUTE = 0
_FEEDING_8PM_CATCHUP_MINUTES = max(0, int(os.getenv("FEEDING_8PM_CATCHUP_MINUTES", "30") or "30"))
_FEEDING_8PM_VERIFIED_OUTPUTS = {"sent", "celebrated", "verified_sent"}


def _feeding_8pm_window_bounds(now: datetime) -> tuple[datetime, datetime]:
    send_start = now.replace(hour=_FEEDING_8PM_HOUR, minute=_FEEDING_8PM_MINUTE, second=0, microsecond=0)
    send_deadline = send_start + timedelta(minutes=_FEEDING_8PM_CATCHUP_MINUTES)
    return send_start, send_deadline


def _feeding_8pm_log_path_for_day(day: date) -> Path:
    return MACHINE_LOG_ROOT / f"{day:%Y-%m}" / f"{day:%Y-%m-%d}.ndjson"


def _feeding_8pm_was_verified_for_day(day: date) -> bool:
    day_key = day.isoformat()
    if _LAST_FEEDING_ALERT_KEY == day_key:
        return True

    path = _feeding_8pm_log_path_for_day(day)
    if not path.exists():
        return False

    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                if '"name": "feeding_8pm"' not in raw:
                    continue
                if (
                    '"output": "sent"' not in raw
                    and '"output": "celebrated"' not in raw
                    and '"output": "verified_sent"' not in raw
                ):
                    continue
                try:
                    row = json.loads(raw)
                except Exception:
                    continue
                if row.get("event") != "action" or row.get("name") != "feeding_8pm":
                    continue
                output = str(row.get("output") or "").strip().lower()
                if output not in _FEEDING_8PM_VERIFIED_OUTPUTS:
                    continue
                trigger = str(row.get("trigger") or "")
                if f"date={day_key}" in trigger:
                    return True
                # Backward compatibility: older success logs omitted date=... in trigger.
                return True
    except Exception:
        return False
    return False


def _next_8pm_start(now: datetime) -> datetime:
    send_start, _ = _feeding_8pm_window_bounds(now)
    return send_start if now < send_start else (send_start + timedelta(days=1))


def _next_minute_tick(now: datetime) -> datetime:
    return (now + timedelta(minutes=1)).replace(second=0, microsecond=0)

async def start_feeding_scheduler(bot: discord.Client) -> None:
    """Kick off the nightly reminder loop that pings unfed stations."""
    global _FEEDING_SCHEDULER_STARTED
    async with _FEEDING_SCHEDULER_LOCK:
        if _FEEDING_SCHEDULER_STARTED:
            log_action("feeding_scheduler", "already_started", "skipped")
            return
        _FEEDING_SCHEDULER_STARTED = True
        log_action("feeding_scheduler", "started", "ok")

    while True:
        try:
            now = datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now()
            send_start, send_deadline = _feeding_8pm_window_bounds(now)
            today_key = now.date().isoformat()

            if now < send_start:
                await _sleep_until(send_start)
                continue

            if now > send_deadline:
                if not _feeding_8pm_was_verified_for_day(now.date()):
                    log_action(
                        "feeding_8pm",
                        f"date={today_key}; now={now.isoformat(timespec='seconds')}",
                        f"give_up(deadline={send_deadline.isoformat(timespec='seconds')})",
                    )
                await _sleep_until(send_start + timedelta(days=1))
                continue

            await _run_8pm_check(bot)

            now_after = datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now()
            if _feeding_8pm_was_verified_for_day(now_after.date()):
                await _sleep_until(_next_8pm_start(now_after))
                continue

            _, live_deadline = _feeding_8pm_window_bounds(now_after)
            next_attempt = _next_minute_tick(now_after)
            if next_attempt <= live_deadline:
                await _sleep_until(next_attempt)
                continue

            log_action(
                "feeding_8pm",
                f"date={today_key}; now={now_after.isoformat(timespec='seconds')}",
                f"give_up(deadline={live_deadline.isoformat(timespec='seconds')})",
            )
            await _sleep_until(_next_8pm_start(now_after))
        except Exception as e:
            log_action("feeding_scheduler_error", "loop", str(e))
            await asyncio.sleep(10)


async def _sleep_until(target: datetime) -> None:
    now = datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now()
    wait_seconds = max(0.0, (target - now).total_seconds())
    if wait_seconds > 0:
        await asyncio.sleep(wait_seconds)


async def _sleep_until_local_time(hour: int, minute: int):
    """Suspend until the next scheduled run in the configured timezone."""
    now = datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target = target + timedelta(days=1)
    await _sleep_until(target)

async def _run_8pm_check(bot: discord.Client, *, force: bool = False) -> bool:
    """Build and send the 8PM summary of remaining feed duties."""
    global _LAST_FEEDING_ALERT_KEY, _LAST_FEEDING_ALERT_TS
    now = datetime.now(CENTRAL_TZ) if CENTRAL_TZ else datetime.now()
    send_start, send_deadline = _feeding_8pm_window_bounds(now)
    today = now.date()
    today_key = now.date().isoformat()

    if not force:
        # Outside the send window, skip routine alerts unless this is a forced run.
        if now < send_start:
            return False
        if now > send_deadline:
            log_action(
                "feeding_8pm",
                f"date={today_key}; now={now.isoformat(timespec='seconds')}",
                f"missed_window_skip(deadline={send_deadline.isoformat(timespec='seconds')})",
            )
            return False

    async with _FEEDING_8PM_LOCK:
        if not force and _LAST_FEEDING_ALERT_KEY == today_key:
            log_action("feeding_8pm", f"date={today_key}", "duplicate_skip(memory)")
            return True

        if not force and _feeding_8pm_was_verified_for_day(today):
            _LAST_FEEDING_ALERT_KEY = today_key
            _LAST_FEEDING_ALERT_TS = now
            log_action("feeding_8pm", f"date={today_key}", "duplicate_skip(log_verified)")
            return True

        #Use feeding team channel for alerts
        channel_id = getattr(settings, "ch_feeding_team", None)
        if not channel_id:
            log_action("feeding_8pm", "channel=None", "skipped (no alert channel configured)")
            return False

        from discord.abc import Messageable

        ch = bot.get_channel(int(channel_id))
        if ch is None:
            try:
                ch = await bot.fetch_channel(int(channel_id))
            except Exception as e:
                log_action("feeding_8pm_error", f"channel={channel_id}", f"fetch_failed: {e}")
                ch = None
        if not isinstance(ch, Messageable):
            ch_type = type(ch).__name__ if ch is not None else "NoneType"
            log_action("feeding_8pm", f"channel={channel_id}; type={ch_type}", "not_messageable")
            return False

        unfed = await _list_unfed_stations_today()

        #choose who to ping: subs first, else default schedule
        weekday = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][today.weekday()]
        sched = _read_schedule_for_weekday(weekday, today)

        assigned_unfed: List[str] = []
        if unfed:
            async with _SUBS_LOCK:
                files = _load_sub_files(_recent_month_keys(), include_legacy=os.path.exists(SUBS_LEGACY_FILE))
                subs: List[dict] = []
                for _, rows in files:
                    subs.extend(rows)
            today_iso = today.isoformat()
            claims = _sub_claims_for_date(subs, today_iso)
            assigned_unfed = [st for st in unfed if _assignees_for_station(st, sched, subs, today_iso, claims)]

        if not assigned_unfed:
            msg = "All stations have been fed! Yippee!!!"
            try:
                await safe_send(ch, msg)
                _LAST_FEEDING_ALERT_KEY = today_key
                _LAST_FEEDING_ALERT_TS = now
                log_action(
                    "feeding_8pm",
                    f"date={today_key}; assigned_unfed=0; total_unfed={len(unfed)}",
                    "celebrated",
                )
                return True
            except Exception as e:
                log_action("feeding_8pm_error", f"assigned_unfed=0; total_unfed={len(unfed)}", f"{type(e).__name__}: {e}")
                return False

        #Build a message that pings the right people
        lines = await build_8pm_lines(bot, unfed=unfed, sched=sched, mention=True)

        try:
            await safe_send(ch, lines)  #silent mode respected here
            _LAST_FEEDING_ALERT_KEY = today_key
            _LAST_FEEDING_ALERT_TS = now
            log_action("feeding_8pm", f"date={today_key}; unfed={len(unfed)}", "sent")
            return True
        except Exception as e:
            log_action("feeding_8pm_error", f"unfed={len(unfed)}", f"{type(e).__name__}: {e}")
            return False

def _unscheduled_claims(
    subs: List[dict],
    date_iso: str,
    sched: Dict[str, List[int | str]],
) -> Dict[str, Any]:
    """station -> who claimed it on date_iso, for stations nobody is scheduled on.

    With no scheduled feeder there is no requester to match against, so the
    claim stands on its own. Earliest in the log wins, as it does in
    _sub_claims_for_date.
    """
    found: Dict[str, Any] = {}
    for r in subs:
        if r.get("status") != "accepted":
            continue
        assignee = r.get("assignee")
        if not assignee:
            continue
        if date_iso not in _normalize_dates(r.get("dates") or []):
            continue
        for station in _canonical_stations(r):
            if sched.get(station):
                continue
            found.setdefault(station, assignee)
    return found


def _assignees_for_station(
    station: str,
    sched: Dict[str, List[int | str]],
    subs: List[dict],
    today_iso: str,
    claims: Optional[Dict[tuple, Any]] = None,
) -> List[int | str]:
    key = _canonical_station(station) or station
    scheduled_ids = sched.get(key, [])
    if not scheduled_ids:
        #Return the sub, even if no one was scheduled
        assignee_id = _unscheduled_claims(subs, today_iso, sched).get(key)
        return [assignee_id] if assignee_id else []

    if claims is None:
        claims = _sub_claims_for_date(subs, today_iso)
    final_assignees = [claims.get((str(uid), key), uid) for uid in scheduled_ids]
    return list(dict.fromkeys(final_assignees))

async def build_8pm_lines(
    bot: Optional[discord.Client],
    *,
    unfed: Optional[List[str]] = None,
    sched: Optional[Dict[str, List[int | str]]] = None,
    mention: bool = True,
    include_fed: bool = False,
) -> str:
    """Build the text for the 8pm message. mention=True uses <@id> tags; else shows @username/ID.
    If unfed/sched not provided, computes them.
    """
    if unfed is None:
        unfed = await _list_unfed_stations_today()
    today = datetime.now(CENTRAL_TZ).date() if CENTRAL_TZ else date.today()
    if sched is None:
        weekday = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][today.weekday()]
        sched = _read_schedule_for_weekday(weekday, today)
    async with _SUBS_LOCK:
        files = _load_sub_files(_recent_month_keys(), include_legacy=os.path.exists(SUBS_LEGACY_FILE))
        subs: List[dict] = []
        for _, rows in files:
            subs.extend(rows)
    today_iso = today.isoformat()

    sched = sched or {}
    claims = _sub_claims_for_date(subs, today_iso)

    def _assignees_for(station: str) -> List[int | str]:
        return _assignees_for_station(station, sched, subs, today_iso, claims)

    def _format_station_line(station: str) -> str:
        assignees = _assignees_for(station)
        if assignees:
            roster = " ".join(_format_user(bot, uid, mention) for uid in assignees)
        else:
            roster = "unassigned"
        return f"• **{station}** → {roster}"

    if not include_fed:
        lines: List[str] = ["**Currently unfed stations**"]
        #Filter out unassigned stations - don't ping for stations no one was supposed to feed
        assigned_unfed = [st for st in (unfed or []) if _assignees_for(st)]
        if not assigned_unfed:
            lines.append("none")
            return "\n".join(lines)
        for st in assigned_unfed:
            lines.append(_format_station_line(st))
        return "\n".join(lines)

    stations = list(sched.keys()) if sched else []
    unfed = unfed or []
    unfed_set = set(unfed)
    fed = [st for st in stations if st not in unfed_set]

    sections: List[str] = []

    sections.append("**Fed stations**")
    if fed:
        for st in fed:
            sections.append(_format_station_line(st))
    else:
        sections.append("none")

    sections.append("**Unfed stations**")
    if unfed:
        for st in unfed:
            sections.append(_format_station_line(st))
    else:
        sections.append("• none")

    return "\n".join(sections)


async def build_schedule_for_date(
    bot: Optional[discord.Client],
    target_date: date,
    *,
    mention: bool = False,
) -> str:
    weekday = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][target_date.weekday()]
    sched = _read_schedule_for_weekday(weekday, target_date) or {}

    target_dt = datetime.combine(target_date, datetime.min.time())
    target_key = _sub_month_key_from_datetime(target_dt)
    month_keys = list(dict.fromkeys(_recent_month_keys() + ([target_key] if target_key else [])))

    async with _SUBS_LOCK:
        files = _load_sub_files(month_keys, include_legacy=os.path.exists(SUBS_LEGACY_FILE))
        subs: List[dict] = []
        for _, rows in files:
            subs.extend(rows)

    target_iso = target_date.isoformat()
    claims = _sub_claims_for_date(subs, target_iso)
    accepted: Dict[str, Any] = {}
    for station, feeders in sched.items():
        for uid in feeders or []:
            sub_uid = claims.get((str(uid), _canonical_station(station) or station))
            if sub_uid and station not in accepted:
                accepted[station] = sub_uid
    stations: List[str] = list(sched.keys())
    #A claim on a station nobody was scheduled for still shows, as at 8pm.
    for station, assignee in _unscheduled_claims(subs, target_iso, sched).items():
        if station not in accepted:
            accepted[station] = assignee
        if station not in stations:
            stations.append(station)

    header = target_date.strftime("%A, %B %d, %Y").replace(" 0", " ")
    lines: List[str] = [f"**Feeding schedule for {header}**"]

    if not stations:
        lines.append("No schedule configured.")
        return "\n".join(lines)

    for station in stations:
        default_ids = sched.get(station, []) or []
        sub_uid = accepted.get(station)
        base_names = [_format_user(bot, uid, mention) for uid in default_ids]
        if sub_uid:
            sub_name = _format_user(bot, sub_uid, mention)
            if default_ids and sub_uid not in default_ids and base_names:
                roster_text = f"{sub_name} (covering {' '.join(base_names)})"
            elif default_ids and sub_uid in default_ids:
                roster_text = f"{sub_name}"
            else:
                roster_text = f"{sub_name} (sub)"
        else:
            if base_names:
                roster_text = " ".join(base_names)
            else:
                roster_text = "unassigned"
        lines.append(f"• **{station}** → {roster_text}")

    return "\n".join(lines)

async def handle_manual_8pm_preview(intent, ctx: Dict[str, Any]) -> None:
    """Officer-only: post a dry-run of the 8pm message to the current channel (no pings)."""
    author = ctx["author"]
    if not is_officer(author, settings):
        log_action("manual_8pm_denied", f"user={int(getattr(author, 'id', 0))}", "not_officer")
        return
    bot = ctx.get("bot")
    msg = await build_8pm_lines(bot, mention=False)
    await safe_send(ctx["channel"], msg)
    log_action("manual_8pm", f"by={int(getattr(author, 'id', 0))}", "preview_sent")


async def handle_feeding_today(intent, ctx: Dict[str, Any]) -> None:
    """Post today's unfed schedule using plain display names (no mentions)."""
    bot = ctx.get("bot")
    lines = await build_8pm_lines(bot, mention=False, include_fed=True)
    await safe_send(ctx["channel"], lines)
    author = ctx.get("author")
    uid = int(getattr(author, 'id', 0)) if author else 0
    log_action("feeding_today", f"by={uid}", "sent")


async def handle_feeding_schedule(intent, ctx: Dict[str, Any]) -> None:
    ch = ctx.get("channel")
    bot = ctx.get("bot")
    data = intent.data if intent else {}
    iso = data.get("date") or (data.get("dates") or [None])[0]
    if not iso:
        await safe_send(ch, "I couldn't understand that date.")
        return
    try:
        target_date = datetime.fromisoformat(str(iso)).date()
    except Exception:
        await safe_send(ch, "I couldn't understand that date.")
        return
    lines = await build_schedule_for_date(bot, target_date, mention=False)
    await safe_send(ch, lines)
    author = ctx.get("author")
    uid = int(getattr(author, 'id', 0)) if author else 0
    log_action("feeding_schedule", f"by={uid}", f"date={target_date.isoformat()}")
