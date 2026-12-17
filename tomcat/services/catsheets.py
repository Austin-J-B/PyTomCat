"""Typed helpers for CatDatabase + local photo metadata data sources.

Expected headers (by column index) based on the current data sources:
- CatDatabase: ["67. Microwave", ID_HELPER, LAST_SEEN_DATE, LAST_SEEN_TIME, LAST_SEEN_BY, (spacer), MOST_RECENT_IMAGE_URL,
  LOCATION, PHYSICAL_DESCRIPTION, BIRTHDAY_ESTIMATE, BEHAVIOR, TNRD?, TNR_DATE, SEX, COMMON_NICKNAMES, COMMENTS]
- Local photo metadata snapshot: [CAT_LABEL, <unused>, <unused>, <unused>, <unused>, <unused>, DISCORD_URL,
  SERIAL_NUMBER, BOX_COORDINATES, BOX_CAT_IDS, LABEL_AUTHOR, COMMENTS]
"""
from __future__ import annotations
from typing import Any
import asyncio
import csv
import json
import os
import random
import tempfile
import threading
import time
from .sheets_client import sheets_client
from . import local_photos
from .cat_age import format_age_value, age_estimate_label
from ..config import settings
try:
    from ..utils.text import norm_alnum_lower
except Exception:
    import re as _re
    def norm_alnum_lower(s: str) -> str:
        return _re.sub(r"[^a-z0-9]+", "", (s or "").lower())
import re
from pathlib import Path

#Photo metadata row columns (0-based index)
COL_LABEL = 0   #Officer ID / Name
COL_URL = 6     #Picture Link
COL_SERIAL = 7  #Serial number
COL_BOX_CAT_IDS = 9

_CAT_PREFIX_RE = re.compile(r"^\s*\d+\s*[.)\-:]?\s*")
_LABEL_SPLIT_RE = re.compile(r"[|,;/]+")

_PHOTO_METADATA_CACHE_LOCK = threading.Lock()
_PHOTO_METADATA_ROWS_CACHE: list[list[str]] | None = None
_PHOTO_METADATA_ROWS_TS: float = 0.0  # monotonic for in-memory cache
#(mtime_ns, size) of the metadata CSV the cached rows were built from, or None
#when the rows came from an older on-disk snapshot without a signature.
_PHOTO_METADATA_ROWS_SIG: tuple[int, int] | None = None
_PHOTO_METADATA_SNAPSHOT = Path("cache") / "sheets" / "photo_metadata_rows.json"
_PHOTO_METADATA_INDEX_CACHE: dict[str, list[list[str]]] | None = None
_PHOTO_METADATA_INDEX_TS: float = 0.0


def _normalize_rows(rows: Any) -> list[list[str]]:
    """Normalize raw row data into a stable list[list[str]] shape."""
    if not isinstance(rows, list):
        return []
    out: list[list[str]] = []
    for row in rows:
        if isinstance(row, list):
            out.append(["" if v is None else str(v) for v in row])
        elif isinstance(row, tuple):
            out.append(["" if v is None else str(v) for v in list(row)])
        elif row is None:
            out.append([])
        else:
            out.append([str(row)])
    return out


def _display_label(value: str) -> str:
    """Drop CatDatabase numeric prefixes while preserving the CV label text."""
    text = str(value or "").strip()
    return _CAT_PREFIX_RE.sub("", text, count=1).strip()


def _photo_query_key(value: str) -> str:
    """Normalize cat names so CatDatabase IDs and CV labels compare cleanly."""
    return norm_alnum_lower(_display_label(value))


def _photo_row_label_tokens(row: list[str]) -> list[str]:
    """Extract all candidate cat-label tokens from one local photo metadata row."""
    raw_labels = ""
    if len(row) > COL_BOX_CAT_IDS:
        raw_labels = str(row[COL_BOX_CAT_IDS] or "").strip()
    if not raw_labels and len(row) > COL_LABEL:
        raw_labels = str(row[COL_LABEL] or "").strip()
    if not raw_labels:
        return []
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in _LABEL_SPLIT_RE.split(raw_labels):
        token = _display_label(raw)
        key = norm_alnum_lower(token)
        if not token or not key or key in seen:
            continue
        seen.add(key)
        tokens.append(token)
    return tokens


def _photo_row_match_details(row: list[str], query_key: str) -> list[dict[str, Any]]:
    """Return ordered match metadata for one row's box labels."""
    raw_labels = ""
    if len(row) > COL_BOX_CAT_IDS:
        raw_labels = str(row[COL_BOX_CAT_IDS] or "").strip()
    if not raw_labels and len(row) > COL_LABEL:
        raw_labels = str(row[COL_LABEL] or "").strip()
    if not raw_labels or not query_key:
        return []
    matches: list[dict[str, Any]] = []
    for idx, raw in enumerate(_LABEL_SPLIT_RE.split(raw_labels), start=1):
        token = _display_label(raw)
        key = norm_alnum_lower(token)
        if not token or not key or key != query_key:
            continue
        matches.append({
            "label": token,
            "box_index": idx,
        })
    return matches


def _parse_serial_number(value: str) -> int:
    """Parse a serial token like sn1234 into an integer for sorting/comparison."""
    digits = re.sub(r"\D", "", str(value or ""))
    if not digits:
        return 0
    try:
        return int(digits)
    except Exception:
        return 0


def _metadata_csv_signature() -> tuple[int, int] | None:
    """Return (mtime_ns, size) for the metadata CSV, or None if it is unreadable."""
    try:
        stat = local_photos.metadata_csv_path().stat()
        return (int(stat.st_mtime_ns), int(stat.st_size))
    except Exception:
        return None


def _fetch_photo_metadata_rows_live() -> list[list[str]]:
    """Build labeler-compatible photo metadata rows from the local metadata CSV.

    Reads the CSV without taking local_photos._METADATA_FILE_LOCK. Writers there
    rewrite via a temp file plus os.replace, so a torn read is not possible, but
    a write landing mid-read can leave this cache one revision behind; the
    signature check in force_refresh_photo_rows_cache picks it up on the next call.
    """
    path = local_photos.metadata_csv_path()
    if not path.is_file():
        return []
    rows: list[list[str]] = [[
        "CatID",
        "",
        "",
        "",
        "",
        "",
        "Picture Link",
        "Serial Number",
        "Box Coordinates",
        "Box Cat IDs",
        "LabeledBy",
        "Comments",
    ]]
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            try:
                header = next(reader)
            except StopIteration:
                return rows
            col_index = {name: idx for idx, name in enumerate(header)}
            idx_labels = col_index.get("Box Cat IDs", -1)
            idx_url = col_index.get("Discord URL", -1)
            idx_serial = col_index.get("Serial Number", -1)
            idx_coords = col_index.get("Box Coordinates", -1)
            idx_author = col_index.get("Label Author", -1)
            idx_comments = col_index.get("Comments", -1)
            for record in reader:
                if not record:
                    continue
                count = len(record)
                labels = record[idx_labels].strip() if 0 <= idx_labels < count else ""
                rows.append([
                    labels.replace("|", ", "),
                    "",
                    "",
                    "",
                    "",
                    "",
                    record[idx_url] if 0 <= idx_url < count else "",
                    record[idx_serial] if 0 <= idx_serial < count else "",
                    record[idx_coords] if 0 <= idx_coords < count else "",
                    labels,
                    record[idx_author] if 0 <= idx_author < count else "",
                    record[idx_comments] if 0 <= idx_comments < count else "",
                ])
    except Exception:
        return []
    return rows

def _load_photo_metadata_snapshot() -> tuple[list[list[str]] | None, float, tuple[int, int] | None]:
    """Load the cached photo metadata snapshot from disk."""
    try:
        data = json.loads(_PHOTO_METADATA_SNAPSHOT.read_text(encoding="utf-8"))
        rows = data.get("rows")
        ts = float(data.get("ts") or 0.0)
        raw_sig = data.get("sig")
        sig: tuple[int, int] | None = None
        if isinstance(raw_sig, (list, tuple)) and len(raw_sig) == 2:
            try:
                sig = (int(raw_sig[0]), int(raw_sig[1]))
            except Exception:
                sig = None
        if isinstance(rows, list):
            return rows, ts, sig
    except Exception:
        pass
    return None, 0.0, None

def _write_photo_metadata_snapshot(
    rows: list[list[str]],
    signature: tuple[int, int] | None = None,
) -> None:
    """Atomically write the photo metadata snapshot with Unix timestamp and CSV signature."""
    tmp_path: Path | None = None
    try:
        _PHOTO_METADATA_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"ts": time.time(), "rows": rows}
        if signature is not None:
            payload["sig"] = [int(signature[0]), int(signature[1])]
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(_PHOTO_METADATA_SNAPSHOT.parent),
            prefix=f".{_PHOTO_METADATA_SNAPSHOT.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle)
        os.replace(tmp_path, _PHOTO_METADATA_SNAPSHOT)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


def _reset_photo_metadata_index_locked() -> None:
    """Invalidate the derived photo metadata lookup index while holding _PHOTO_METADATA_CACHE_LOCK."""
    global _PHOTO_METADATA_INDEX_CACHE, _PHOTO_METADATA_INDEX_TS
    _PHOTO_METADATA_INDEX_CACHE = None
    _PHOTO_METADATA_INDEX_TS = 0.0


def _reset_photo_metadata_index() -> None:
    """Invalidate the derived photo metadata lookup index."""
    with _PHOTO_METADATA_CACHE_LOCK:
        _reset_photo_metadata_index_locked()


def _build_photo_metadata_index(rows: list[list[str]]) -> dict[str, list[list[str]]]:
    """Group rows by normalized cat label for fast show-photo lookups."""
    grouped: dict[str, list[list[str]]] = {}
    for row in rows[1:] if rows else []:
        if len(row) <= COL_SERIAL:
            continue
        for token in _photo_row_label_tokens(row):
            key = norm_alnum_lower(token)
            if not key:
                continue
            grouped.setdefault(key, []).append(row)
    for match_rows in grouped.values():
        match_rows.sort(key=lambda row: _parse_serial_number(row[COL_SERIAL] if len(row) > COL_SERIAL else ""))
    return grouped


def _get_photo_metadata_index(ttl_sec: int | None = None) -> dict[str, list[list[str]]]:
    """Return the cached metadata-row index keyed by normalized cat label."""
    global _PHOTO_METADATA_INDEX_CACHE, _PHOTO_METADATA_INDEX_TS
    rows = get_photo_metadata_rows(ttl_sec)
    if not rows:
        return {}
    with _PHOTO_METADATA_CACHE_LOCK:
        cached_rows = _PHOTO_METADATA_ROWS_CACHE
        rows_ts = float(_PHOTO_METADATA_ROWS_TS)
        if (
            cached_rows is not None
            and _PHOTO_METADATA_INDEX_CACHE is not None
            and _PHOTO_METADATA_INDEX_TS == rows_ts
        ):
            return _PHOTO_METADATA_INDEX_CACHE
        target_rows = cached_rows if cached_rows is not None else rows
    index = _build_photo_metadata_index(target_rows)
    with _PHOTO_METADATA_CACHE_LOCK:
        if _PHOTO_METADATA_ROWS_CACHE is target_rows and float(_PHOTO_METADATA_ROWS_TS) == rows_ts:
            _PHOTO_METADATA_INDEX_CACHE = index
            _PHOTO_METADATA_INDEX_TS = rows_ts
    return index


def _matched_photo_rows(full_name: str, ttl_sec: int | None = None) -> list[list[str]]:
    """Return metadata rows matching a cat label via the cached index."""
    query_key = _photo_query_key(full_name)
    if not query_key:
        return []
    index = _get_photo_metadata_index(ttl_sec)
    return list(index.get(query_key, []))


def _matched_photo_entries(full_name: str, ttl_sec: int | None = None) -> list[dict[str, Any]]:
    """Return matching rows plus the matching box-label position within each row."""
    query_key = _photo_query_key(full_name)
    if not query_key:
        return []
    entries: list[dict[str, Any]] = []
    for row in _matched_photo_rows(full_name, ttl_sec):
        match_details = _photo_row_match_details(row, query_key)
        entries.append({
            "row": row,
            "matched_label": match_details[0]["label"] if match_details else None,
            "matched_box_index": match_details[0]["box_index"] if match_details else None,
            "matched_box_indices": [int(m["box_index"]) for m in match_details],
        })
    return entries

def force_refresh_photo_rows_cache() -> list[list[str]]:
    """Force refresh the local photo metadata row cache, bypassing TTL.

    Skips the work when the metadata CSV has not changed since the cached rows
    were built. Callers that refresh after writing the CSV always see a changed
    signature and still get a full rebuild; the no-op path exists for lookups
    that refresh-and-retry on a miss (a cat with no photos), which would
    otherwise re-read the CSV, rebuild the label index and rewrite the multi-MB
    snapshot on every single request while never finding anything new.
    """
    global _PHOTO_METADATA_ROWS_CACHE, _PHOTO_METADATA_ROWS_TS, _PHOTO_METADATA_ROWS_SIG
    global _PHOTO_METADATA_INDEX_TS
    signature = _metadata_csv_signature()
    with _PHOTO_METADATA_CACHE_LOCK:
        if (
            _PHOTO_METADATA_ROWS_CACHE is not None
            and _PHOTO_METADATA_ROWS_SIG is not None
            and signature is not None
            and signature == _PHOTO_METADATA_ROWS_SIG
        ):
            now_mono = time.monotonic()
            prev_ts = _PHOTO_METADATA_ROWS_TS
            _PHOTO_METADATA_ROWS_TS = now_mono
            if _PHOTO_METADATA_INDEX_CACHE is not None and _PHOTO_METADATA_INDEX_TS == prev_ts:
                _PHOTO_METADATA_INDEX_TS = now_mono
            return _PHOTO_METADATA_ROWS_CACHE
    try:
        rows = _fetch_photo_metadata_rows_live()
        if not rows:
            with _PHOTO_METADATA_CACHE_LOCK:
                return _PHOTO_METADATA_ROWS_CACHE or []
        with _PHOTO_METADATA_CACHE_LOCK:
            _PHOTO_METADATA_ROWS_CACHE = rows
            _PHOTO_METADATA_ROWS_TS = time.monotonic()
            _PHOTO_METADATA_ROWS_SIG = signature
            _reset_photo_metadata_index_locked()
        _write_photo_metadata_snapshot(rows, signature)
        return rows
    except Exception:
        with _PHOTO_METADATA_CACHE_LOCK:
            return _PHOTO_METADATA_ROWS_CACHE or []

def get_photo_metadata_rows(ttl_sec: int | None = None) -> list[list[str]]:
    """Fetch local photo metadata rows with in-memory + on-disk caching."""
    global _PHOTO_METADATA_ROWS_CACHE, _PHOTO_METADATA_ROWS_TS, _PHOTO_METADATA_ROWS_SIG
    global _PHOTO_METADATA_INDEX_TS
    ttl = int(
        ttl_sec
        if ttl_sec is not None
        else getattr(settings, "photo_metadata_cache_ttl_sec", 300) or 300
    )
    ttl = max(1, ttl)
    now_mono = time.monotonic()
    now_unix = time.time()
    # In-memory cache (uses monotonic, session-only)
    with _PHOTO_METADATA_CACHE_LOCK:
        cached_rows = _PHOTO_METADATA_ROWS_CACHE
        cached_ts = _PHOTO_METADATA_ROWS_TS
        cached_sig = _PHOTO_METADATA_ROWS_SIG
        if cached_rows is not None and (now_mono - cached_ts) < ttl:
            return cached_rows
    # On TTL expiry, verify the CSV signature before re-parsing.
    signature = _metadata_csv_signature()
    if (
        cached_rows is not None
        and cached_sig is not None
        and signature is not None
        and signature == cached_sig
    ):
        with _PHOTO_METADATA_CACHE_LOCK:
            if _PHOTO_METADATA_ROWS_CACHE is cached_rows and _PHOTO_METADATA_ROWS_SIG == signature:
                _PHOTO_METADATA_ROWS_TS = now_mono
                if _PHOTO_METADATA_INDEX_CACHE is not None and _PHOTO_METADATA_INDEX_TS == cached_ts:
                    _PHOTO_METADATA_INDEX_TS = now_mono
            return _PHOTO_METADATA_ROWS_CACHE or cached_rows
    # On-disk snapshot (uses Unix epoch, survives restarts)
    snap_rows, snap_ts, snap_sig = _load_photo_metadata_snapshot()
    if snap_rows is not None:
        sig_matches = (
            snap_sig is not None
            and signature is not None
            and snap_sig == signature
        )
        sig_mismatch = (
            snap_sig is not None
            and signature is not None
            and snap_sig != signature
        )
        if sig_matches or (not sig_mismatch and (now_unix - snap_ts) < ttl):
            with _PHOTO_METADATA_CACHE_LOCK:
                _PHOTO_METADATA_ROWS_CACHE = snap_rows
                _PHOTO_METADATA_ROWS_TS = now_mono
                _PHOTO_METADATA_ROWS_SIG = snap_sig
                _reset_photo_metadata_index_locked()
            return snap_rows
    # Fetch live photo metadata
    try:
        rows = _fetch_photo_metadata_rows_live()
        if not rows:
            with _PHOTO_METADATA_CACHE_LOCK:
                return snap_rows or _PHOTO_METADATA_ROWS_CACHE or []
        with _PHOTO_METADATA_CACHE_LOCK:
            _PHOTO_METADATA_ROWS_CACHE = rows
            _PHOTO_METADATA_ROWS_TS = time.monotonic()
            _PHOTO_METADATA_ROWS_SIG = signature
            _reset_photo_metadata_index_locked()
        _write_photo_metadata_snapshot(rows, signature)
        return rows
    except Exception:
        # Fallback to whatever snapshot we have
        if snap_rows is not None:
            with _PHOTO_METADATA_CACHE_LOCK:
                _PHOTO_METADATA_ROWS_CACHE = snap_rows
                _PHOTO_METADATA_ROWS_TS = time.monotonic()
                _PHOTO_METADATA_ROWS_SIG = snap_sig
                _reset_photo_metadata_index_locked()
            return snap_rows
        with _PHOTO_METADATA_CACHE_LOCK:
            return _PHOTO_METADATA_ROWS_CACHE or []

def _entry_serial(entry: dict) -> int:
    """Serial number of a photo row, or 0 when it has none."""
    row = entry.get("row") or []
    return _parse_serial_number(row[COL_SERIAL] if len(row) > COL_SERIAL else "")


def _entries_with_local_files(entries: list[dict]) -> list[dict]:
    """Drop rows whose image is not in the local photo cache.

    The metadata sheet outlives the files: a row whose photo was never
    downloaded, or has since been pruned, cannot be sent to Discord.
    """
    kept: list[dict] = []
    for entry in entries:
        serial = _entry_serial(entry)
        if serial > 0 and local_photos.has_local_photo(serial):
            kept.append(entry)
    return kept


def _photo_result(entry: dict, display_name: str, total: int, **extra: Any) -> dict:
    """The payload handlers/cats.py expects for one chosen photo."""
    row = entry.get("row") or []
    return {
        "actual_name": display_name,
        "url": row[COL_URL] if len(row) > COL_URL else "",
        "serial": row[COL_SERIAL],
        "total_available": total,
        **extra,
        "matched_label": entry.get("matched_label"),
        "matched_box_index": entry.get("matched_box_index"),
        "matched_box_indices": entry.get("matched_box_indices") or [],
    }


def _local_photo_matches(full_name: str) -> list[dict]:
    """Photo rows for a cat that still have a file behind them."""
    return _entries_with_local_files(_matched_photo_entries(full_name))


async def get_most_recent_photo(full_name: str, _retried: bool = False) -> dict | str:
    """The newest photo of a cat by serial number, or a message saying why not.

    Finding nothing on the first attempt may just mean the metadata cache is
    behind the sheet, so it refreshes and asks once more.
    """
    display_name = _display_label(full_name) or str(full_name or "").strip()
    try:
        matches = await asyncio.to_thread(_local_photo_matches, full_name)
    except Exception as e:
        return f"Photo metadata error: {e}"

    if not matches:
        if not _retried:
            await asyncio.to_thread(force_refresh_photo_rows_cache)
            return await get_most_recent_photo(full_name, _retried=True)
        return f"No photos found for {display_name}."

    return _photo_result(max(matches, key=_entry_serial), display_name, len(matches))


async def get_recent_photo(full_name: str, _retried: bool = False) -> dict | str:
    """A random photo from a cat's history, with where it falls in that history."""
    display_name = _display_label(full_name) or str(full_name or "").strip()
    try:
        matches = await asyncio.to_thread(_local_photo_matches, full_name)
    except Exception as e:
        return f"Photo metadata error: {e}"

    if not matches:
        if not _retried:
            await asyncio.to_thread(force_refresh_photo_rows_cache)
            return await get_recent_photo(full_name, _retried=True)
        return f"No recent photos for '{display_name}'."

    #Oldest first, so reverse_index reads as "the Nth photo we have of them".
    matches.sort(key=_entry_serial)
    pick_idx = random.randrange(len(matches))
    return _photo_result(matches[pick_idx], display_name, len(matches),
                         reverse_index=pick_idx + 1)


IDX = {
    "full_name": 0,
    "id_helper": 1,
    "last_seen_date": 2,
    "last_seen_time": 3,
    "last_seen_by": 4,
    "spacer": 5,
    "image_url": 6,
    "location": 7,
    "physical_description": 8,
    "birthday_estimate": 9,
    "behavior": 10,
    "tnrd": 11,
    "tnr_date": 12,
    "sex": 13,
    "nicknames": 14,
    "comments": 15,
}

def _read_catabase_rows() -> list[list[str]]:
    """Blocking read of the CatDatabase worksheet. Call off the event loop."""
    book = sheets_client().open_by_key(settings.sheet_catabase_id)
    return book.worksheet("CatDatabase").get_all_values()


async def get_cat_profile(query: str) -> dict | str:
    """Return a CatDatabase-backed profile dict or a friendly error string."""
    if not settings.sheet_catabase_id:
        return "Catabase sheet ID not configured. Set SHEET_CATABASE_ID in .env."
    #A gspread read is a synchronous HTTP round trip. Left on the loop it stalls
    #every other handler and the Discord heartbeat along with them, which is how
    #the bot ends up connected but silent.
    rows = await asyncio.to_thread(_read_catabase_rows)
    if not rows:
        return "Catabase is empty."

    #Build lookup by normalized key: "67. Microwave" → "67microwave" etc
    header, *data = rows
    best_row = None
    key = norm_alnum_lower(query)
    if not key:
        return "Empty query."

    for r in data:
        full_name = (r[IDX["full_name"]] if len(r) > IDX["full_name"] else "") or ""
        if norm_alnum_lower(full_name) == key:
            best_row = r
            break
        #Fallback: try without the leading "N. " index (keep digits inside the name, e.g. "Ford F-150")
        name_only = re.sub(r"^\s*\d+\.\s*", "", full_name).strip()
        if norm_alnum_lower(name_only) == key:
            best_row = r
            break

    if not best_row:
        return f"No match for '{query}'."

    birthday = best_row[IDX["birthday_estimate"]] if len(best_row) > IDX["birthday_estimate"] else ""
    last_seen = best_row[IDX["last_seen_date"]] if len(best_row) > IDX["last_seen_date"] else ""
    age = format_age_value(birthday, last_seen)

    return {
        "actual_name": best_row[IDX["full_name"]].strip() if len(best_row) > IDX["full_name"] else query.strip(),
        "image_url": best_row[IDX["image_url"]] if len(best_row) > IDX["image_url"] else None,
        "physical_description": best_row[IDX["physical_description"]] if len(best_row) > IDX["physical_description"] else None,
        "behavior": best_row[IDX["behavior"]] if len(best_row) > IDX["behavior"] else None,
        "location": best_row[IDX["location"]] if len(best_row) > IDX["location"] else None,
        "last_seen_date": best_row[IDX["last_seen_date"]] if len(best_row) > IDX["last_seen_date"] else None,
        "last_seen_time": best_row[IDX["last_seen_time"]] if len(best_row) > IDX["last_seen_time"] else None,
        "last_seen_by": best_row[IDX["last_seen_by"]] if len(best_row) > IDX["last_seen_by"] else None,
        "birthday_estimate": birthday,
        "age": age,
        "tnrd": best_row[IDX["tnrd"]] if len(best_row) > IDX["tnrd"] else None,
        "tnr_date": best_row[IDX["tnr_date"]] if len(best_row) > IDX["tnr_date"] else None,
        "sex": best_row[IDX["sex"]] if len(best_row) > IDX["sex"] else None,
        "nicknames": best_row[IDX["nicknames"]] if len(best_row) > IDX["nicknames"] else None,
        "comments": best_row[IDX["comments"]] if len(best_row) > IDX["comments"] else None,
    }



async def get_random_photo(full_name: str):
    """Pick a random photo record for variety in responses."""
    return await get_recent_photo(full_name)

async def build_profile_embed(query: str) -> dict | str:
    """Build a profile embed from CatDatabase fields and local photo metadata."""
    prof = await get_cat_profile(query)
    if isinstance(prof, str):
        return prof  #error string from get_cat_profile

    # Prefer the most recent photo from local metadata; do not use CatDatabase
    # image fields for runtime photo selection during the local migration.
    recent = await get_most_recent_photo(prof["actual_name"])
    img_url = None
    if isinstance(recent, dict) and recent.get("url"):
        img_url = recent["url"]

    # Match the compact profile card layout used in the cats-on-campus channel.
    display = re.sub(r"^\s*\d+\.\s*", "", str(prof.get("actual_name") or query)).strip()
    lines: list[str] = []

    desc = prof.get("physical_description")
    if desc:
        lines.append(f"**Description:** {desc}")
    behavior = prof.get("behavior")
    if behavior:
        lines.append(f"**Behavior:** {behavior}")
    location = prof.get("location")
    if location:
        lines.append(f"**Location:** {location}")
    age = prof.get("age")
    if age:
        label = age_estimate_label(prof.get("birthday_estimate"), prof.get("last_seen_date"))
        lines.append(f"**{label}:** {age}")
    sex = prof.get("sex")
    if sex:
        lines.append(f"**Sex:** {sex}")
    tnr = prof.get("tnrd")
    if tnr:
        lines.append(f"**TNR Status:** {tnr}")
    tnr_date = prof.get("tnr_date")
    if tnr_date:
        lines.append(f"**TNR Date:** {tnr_date}")

    last_bits = []
    if prof.get("last_seen_date"):
        last_bits.append(str(prof["last_seen_date"]))
    if prof.get("last_seen_time"):
        last_bits.append(str(prof["last_seen_time"]))
    if prof.get("last_seen_by"):
        last_bits.append(f"by {prof['last_seen_by']}")
    if last_bits:
        #Sourced from CatDatabase "Last Seen By", which sync_catabase_photo_columns
        #sets to the author of the most recent photo. Labelling that "Reported"
        #collided with the actual report flow and read as though posting a photo
        #had filed a report on the poster's behalf.
        lines.append("**Last Seen:** " + " ".join(last_bits))

    nicknames = prof.get("nicknames")
    if nicknames:
        lines.append(f"**Common Nicknames:** {nicknames}")
    comments = prof.get("comments")
    if comments:
        lines.append(f"**Comments:** {comments}")

    embed = {
        "title": f"__**{display}**__",
        "color": 0x2F3136,
        "description": "\n".join(lines),
    }
    if img_url:
        embed["image"] = {"url": img_url}
    return embed
