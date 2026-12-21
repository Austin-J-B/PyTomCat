"""Configuration and tuning knobs for TomCat."""
from __future__ import annotations
import os
import re
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv
from typing import Dict


load_dotenv()

def _get_env_list(key: str, sep: str = ",") -> list[str]:
    raw = os.getenv(key, "")
    return [s.strip() for s in raw.split(sep) if s.strip()]

def _get_env_bool(key: str, default: bool = False) -> bool:
    v = os.getenv(key)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}

def _parse_allowed_image_exts(key: str, default: str = ".jpg,.jpeg,.png,.webp") -> list[str]:
    raw = os.getenv(key, default)
    out: list[str] = []
    seen: set[str] = set()
    for tok in str(raw or "").split(","):
        ext = str(tok or "").strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = f".{ext}"
        if not re.match(r"^\.[a-z0-9]+$", ext):
            continue
        if ext not in seen:
            seen.add(ext)
            out.append(ext)
    if out:
        return out
    return [".jpg", ".jpeg", ".png", ".webp"]

def _parse_channel_list_env(key: str) -> list[int]:
    """Parse a list env like "[CH_FEEDING_TEAM, CH_TOMCAT_SANDBOX]" or "123,456" into ints.
    Each token may be an env var name whose value is a numeric ID, or a numeric string.
    """
    raw = (os.getenv(key, "") or "").strip()
    if not raw:
        return []
    #strip brackets if present
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    toks = [t.strip() for t in raw.split(",") if t.strip()]
    out: list[int] = []
    for t in toks:
        val = os.getenv(t, t)  #if token is an env var name, use its value; else the token itself
        try:
            cid = int(str(val).strip())
            if cid:
                out.append(cid)
        except Exception:
            continue
    return out

def _parse_role_id_list_env(key: str) -> list[int]:
    """Parse comma-separated role IDs from env into a deduplicated int list."""
    raw = (os.getenv(key, "") or "").strip()
    if not raw:
        return []
    out: list[int] = []
    seen: set[int] = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = os.getenv(tok, tok)
        try:
            rid = int(str(val).strip())
        except Exception:
            continue
        if rid and rid not in seen:
            seen.add(rid)
            out.append(rid)
    return out

def _parse_profile_messages() -> dict[str, int]:
    """Parse PROFILE_MESSAGES env var into {cat_id_str: discord_message_id}.

    Expected format: "1:123456789,2:987654321,..."
    """
    raw = (os.getenv("PROFILE_MESSAGES", "") or "").strip()
    if not raw:
        return {}
    out: dict[str, int] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if ":" not in pair:
            continue
        cat_id, msg_id_str = pair.split(":", 1)
        cat_id = cat_id.strip()
        try:
            out[cat_id] = int(msg_id_str.strip())
        except ValueError:
            continue
    return out

def _build_image_intake_channel_map() -> dict[int, str]:
    """
    Build image-intake channel map from env.

    In local-photo mode, the mapped values are descriptive only; runtime intake
    currently uses this as a channel allowlist.

    Supports either:
      - CHANNEL_SHEET_MAP="CH_PICTURES_OF_CATS:photo_metadata,CH_REPORT_NEW_CATS:photo_metadata,1344745306620694558:vet_bills"
        (left side can be an env var name or a raw numeric ID)
      - Or, if unset, a sane default using named channels.
    """
    raw = os.getenv("CHANNEL_SHEET_MAP", "").strip()
    out: dict[int, str] = {}
    if raw:
        for pair in (p.strip() for p in raw.split(",") if p.strip()):
            if ":" not in pair:
                continue
            k, tab = (s.strip() for s in pair.split(":", 1))
            chan = os.getenv(k) if not k.isdigit() else k
            if not chan:
                continue
            try:
                cid = int(chan)
            except Exception:
                continue
            if cid and tab:
                out[cid] = tab
        if out:
            return out
    #fallback defaults from the configured channel names
    def _id(name: str) -> int | None:
        try:
            v = int(os.getenv(name, "0"))
            return v or None
        except Exception:
            return None
    pics = _id("CH_PICTURES_OF_CATS")
    rpt  = _id("CH_REPORT_NEW_CATS")
    if pics: out[pics] = "photo_metadata"
    if rpt:  out[rpt]  = "photo_metadata"
    # Extend this map as additional intake tabs are added.
    return out


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _gallery_version_key(path: Path) -> tuple[tuple[int, ...], int] | None:
    """Sort key from a gallery filename, or None if it is not one.

    .npz is the current format and .pt the previous one; both are readable, so
    both are discoverable. The version decides first and the format only breaks
    a tie, so R6.pt still beats R5.npz while R6.npz beats R6.pt -- reading the
    .npz costs no torch. Nesting the version keeps that ordering honest: a flat
    tuple would compare the format rank of one name against a version
    component of another.
    """
    name = path.name
    match = re.match(
        r"^R(\d+(?:\.\d+)*)_cat_DINOv3_gallery\.(pt|npz)$", name, re.IGNORECASE
    )
    if not match:
        return None
    try:
        version = tuple(int(part) for part in match.group(1).split("."))
    except Exception:
        return None
    return (version, 1 if match.group(2).lower() == "npz" else 0)


def _format_repo_relative(path: Path) -> str:
    root = _project_root()
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except Exception:
        return str(path)


#Both gallery formats, newest format first. A caller that passes an explicit
#pattern gets only that one.
_GALLERY_PATTERNS = ("R*_cat_DINOv3_gallery.npz", "R*_cat_DINOv3_gallery.pt")


def _find_latest_local_gallery(pattern: str | None = None) -> str:
    weights_dir = _project_root() / "weights"
    patterns = (pattern,) if pattern else _GALLERY_PATTERNS
    candidates: list[tuple[tuple[tuple[int, ...], int], Path]] = []
    if weights_dir.is_dir():
        seen: set[Path] = set()
        for glob_pattern in patterns:
            for path in weights_dir.glob(glob_pattern):
                if not path.is_file() or path in seen:
                    continue
                seen.add(path)
                key = _gallery_version_key(path)
                if key is None:
                    continue
                candidates.append((key, path))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: (item[0], item[1].name.lower()))
    return _format_repo_relative(candidates[-1][1])


def _resolve_cv_gallery_path() -> str:
    raw = str(os.getenv("CV_GALLERY_PATH", "") or "").strip()
    fallback = os.path.join("weights", "R4.5_cat_DINOv3_gallery_tta.pt")

    if not raw or raw.lower() in {"auto", "latest", "latest_local"}:
        latest = _find_latest_local_gallery()
        return latest or fallback

    if any(ch in raw for ch in "*?[]"):
        pattern_path = Path(raw)
        pattern_name = pattern_path.name or "R*_cat_DINOv3_gallery.pt"
        latest = _find_latest_local_gallery(pattern_name)
        return latest or raw

    raw_path = Path(raw)
    if not raw_path.is_absolute():
        raw_path = _project_root() / raw_path
    if not raw_path.exists():
        latest = _find_latest_local_gallery()
        return latest or raw

    return raw


@dataclass
class Settings:
    #Discord
    discord_token: str = os.getenv("DISCORD_TOKEN", "")
    command_prefix: str = os.getenv("COMMAND_PREFIX", "!")
    bot_name: str = os.getenv("BOT_NAME", "tomcat")
    tomcat_wake: str = os.getenv("TOMCAT_WAKE", os.getenv("BOT_NAME", "tomcat"))
    #Bot IDs (fallbacks provided per user notes; override via env in prod)
    bot_user_id: int | None = int(os.getenv("BOT_USER_ID", "1341667150066225192") or "0") or None
    bot_dm_id: int | None = int(os.getenv("BOT_DM_ID", "1352882061651873863") or "0") or None
    timezone: str = os.getenv("TIMEZONE", "America/Chicago")
    image_intake_channel_map: dict[int, str] = field(default_factory=_build_image_intake_channel_map)
    #TomCatGPT demo (tomcat/handlers/tomcatgpt.py): the language model bundle, run in its own worker process
    tomcatgpt_enabled: bool = field(default_factory=lambda: _get_env_bool("TOMCATGPT_ENABLED", True))
    tomcatgpt_dir: str = os.getenv("TOMCATGPT_DIR", "cache/tomcatgpt")
    tomcatgpt_threads: int = int(os.getenv("TOMCATGPT_THREADS", "2") or "2")
    #Admins
    silent_mode: bool = field(default_factory=lambda: _get_env_bool("SILENT_MODE", False))

    #Channels
    ch_due_portal: int | None = int(os.getenv("CH_DUE_PORTAL", "0")) or None
    ch_feeding_team: int | None = int(os.getenv("CH_FEEDING_TEAM", "0")) or None
    ch_pictures_of_cats: int | None = int(os.getenv("CH_PICTURES_OF_CATS", "0")) or None
    ch_report_new_cats: int | None = int(os.getenv("CH_REPORT_NEW_CATS", "0")) or None
    ch_member_names: int | None = int(os.getenv("CH_MEMBER_NAMES", os.getenv("CH_CATS_ON_CAMPUS", "0")) or "0") or None
    ch_cats_on_campus: int | None = int(os.getenv("CH_CATS_ON_CAMPUS", "0")) or None
    ch_logging: int | None = int(os.getenv("CH_LOGGING", "0")) or None
    ch_sandbox: int | None = int(os.getenv("CH_TOMCAT_SANDBOX", "0")) or None
    #Primary guild (server) used for admin tasks
    target_guild_id: int | None = int(os.getenv("TARGET_GUILD_ID", "0") or "0") or None
    #UI/Auth: guild + roles used by the web UI permissions
    ui_guild_id: int | None = int(os.getenv("UI_GUILD_ID", "0") or "0") or None
    officer_role_id: int | None = int(os.getenv("OFFICER_ROLE_ID", "0") or "0") or None
    officer_role_ids: list[int] = field(default_factory=lambda: _parse_role_id_list_env("OFFICER_ROLE_IDS"))
    # Roles that owe no dues (consulting officers). They can still be officers
    # for commands; they are only left out of the "without dues" report.
    dues_exempt_role_ids: list[int] = field(default_factory=lambda: _parse_role_id_list_env("DUES_EXEMPT_ROLE_IDS"))
    role_feeding_manager_id: int | None = int(os.getenv("ROLE_FEEDING_MANAGER", "0") or "0") or None
    role_photo_labeler_id: int | None = int(os.getenv("ROLE_PHOTO_LABELER", "0") or "0") or None
    role_viewer_id: int | None = int(os.getenv("ROLE_VIEWER", "0") or "0") or None
    role_due_paying_id: int | None = int(os.getenv("ROLE_DUE_PAYING", "0") or "0") or None
    role_holiday_feeder_id: int | None = int(os.getenv("ROLE_HOLIDAY_FEEDER", "0") or "0") or None
    role_dues_perks_id: int | None = int(os.getenv("ROLE_DUES_PERKS", "0") or "0") or None
    # Channels allowed to mark feed updates. An empty list means no restriction.
    # Example in .env: allowed_feeding_channel_ids=[CH_FEEDING_TEAM, CH_TOMCAT_SANDBOX]
    allowed_feeding_channel_ids: list[int] = field(default_factory=lambda: _parse_channel_list_env("allowed_feeding_channel_ids"))

    #Google service account
    google_service_account_json: str = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "credentials/service_account.json")
    # Mirror the same path under both field names used elsewhere in the codebase.
    google_sa_json: str = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "credentials/service_account.json")

    # Sheet IDs are accepted under both the SHEET_* and *_SPREADSHEET_ID env names.
    sheet_catabase_id: str | None = os.getenv("SHEET_CATABASE_ID") or os.getenv("CAT_SPREADSHEET_ID")
    sheet_megasheet_id: str | None = os.getenv("SHEET_MEGASHEET_ID")

    # Mirror the same values under the alternate attribute names read elsewhere.
    cat_spreadsheet_id: str | None = os.getenv("CAT_SPREADSHEET_ID") or os.getenv("SHEET_CATABASE_ID")

    finance_sheet_throttle_sec: float = float(os.getenv("FINANCE_SHEET_THROTTLE_SEC", "0.5") or "0.5")

    #Logging
    log_dir: str = os.getenv("LOG_DIR", "./logs")

    #Channels where misc handlers like "meow" are allowed (empty set means everywhere)
    misc_channels: set[int] = field(default_factory=set)

    #======== CV CONFIG (v5.6 parity; easy to tweak) ========
    # Paths for the current CV assets.
    cv_detect_weights: str = os.getenv(
        "CV_DETECT_WEIGHTS",
        os.path.join("weights", "984_917_yolo12s.pt"),
    )
    # Encoder checkpoint path.
    cv_encoder_weights: str = os.getenv(
        "CV_ENCODER_WEIGHTS",
        os.path.join("weights", "R4.5_cat_DINOv3.pth"),
    )
    # Gallery embedding checkpoint path.
    cv_gallery_path: str = field(default_factory=_resolve_cv_gallery_path)
    #SAM2 weights for box refinement in labeling tool
    cv_sam_weights: str = os.getenv(
        "CV_SAM_WEIGHTS",
        os.path.join("weights", "sam2_s.pt"),
    )

    #Labeler reference cache (classifier UI)
    labeler_ref_per_cat: int = int(os.getenv("LABELER_REF_PER_CAT", "250") or "250")
    labeler_ref_thumb_size: int = int(os.getenv("LABELER_REF_THUMB_SIZE", "256") or "256")
    #Manual-review cache (lighter all-cat candidate view)
    labeler_manual_ref_per_cat: int = int(os.getenv("LABELER_MANUAL_REF_PER_CAT", "50") or "50")
    #Step 1 local labeler photo source
    labeler_local_photo_root: str = os.getenv("LABELER_LOCAL_PHOTO_ROOT", "./cache/PicsOfCats/Pictures")
    labeler_local_index_refresh_sec: float = float(os.getenv("LABELER_LOCAL_INDEX_REFRESH_SEC", "60") or "60")
    photo_metadata_csv: str = os.getenv("PHOTO_METADATA_CSV", "./TomCatBot Pics.csv")
    photo_dedupe_dhash_max_distance: int = int(os.getenv("PHOTO_DEDUPE_DHASH_MAX_DISTANCE", "4") or "4")
    photo_max_pixels: int = int(os.getenv("PHOTO_MAX_PIXELS", "20000000") or "20000000")
    photo_metadata_sheet_title: str = os.getenv("PHOTO_METADATA_SHEET_TITLE", "TomCatBot Pics")
    photo_metadata_sheet_sync_enabled: bool = _get_env_bool("PHOTO_METADATA_SHEET_SYNC_ENABLED", True)
    photo_metadata_sheet_sync_interval_sec: int = int(os.getenv("PHOTO_METADATA_SHEET_SYNC_INTERVAL_SEC", "300") or "300")
    photo_metadata_sheet_sync_chunk_rows: int = int(os.getenv("PHOTO_METADATA_SHEET_SYNC_CHUNK_ROWS", "500") or "500")
    #Largest fraction of rows the backup worksheet may lose in one sync before
    #it is refused as a likely local truncation. 0 disables the guard.
    photo_metadata_sheet_sync_max_shrink: float = float(os.getenv("PHOTO_METADATA_SHEET_SYNC_MAX_SHRINK", "0.05") or "0.05")
    #Ceiling for bytes we attach to a Discord message. Deliberately under the
    #10MiB floor Discord applies to unboosted guilds, so the same value is safe
    #at every boost tier without asking the guild for its limit.
    discord_attachment_max_bytes: int = int(os.getenv("DISCORD_ATTACHMENT_MAX_BYTES", str(8 * 1024 * 1024)) or (8 * 1024 * 1024))
    catabase_photo_sync_enabled: bool = _get_env_bool("CATABASE_PHOTO_SYNC_ENABLED", True)
    catabase_photo_sync_interval_sec: int = int(os.getenv("CATABASE_PHOTO_SYNC_INTERVAL_SEC", "300") or "300")
    photo_sync_missing_on_boot: bool = _get_env_bool("PHOTO_SYNC_MISSING_ON_BOOT", True)
    photo_sync_missing_max_rows: int = int(os.getenv("PHOTO_SYNC_MISSING_MAX_ROWS", "200") or "200")
    photo_sync_missing_recent_days: int = int(os.getenv("PHOTO_SYNC_MISSING_RECENT_DAYS", "90") or "90")
    photo_sync_missing_use_csv_url_fallback: bool = _get_env_bool("PHOTO_SYNC_MISSING_USE_CSV_URL_FALLBACK", True)
    #Give up restoring a photo after this many failed attempts. A deleted
    #message with an expired CDN link never comes back, and retrying it every
    #boot spends Discord API calls to relearn that. 0 disables the cap.
    photo_sync_missing_max_attempts: int = int(os.getenv("PHOTO_SYNC_MISSING_MAX_ATTEMPTS", "3") or "3")
    labeler_local_only: bool = _get_env_bool("LABELER_LOCAL_ONLY", True)
    labeler_local_allowed_exts: list[str] = field(
        default_factory=lambda: _parse_allowed_image_exts("LABELER_LOCAL_ALLOWED_EXTS")
    )

    #Core knobs
    cv_conf: float = float(os.getenv("CV_CONF", "0.552"))
    cv_detect_imgsz: int = int(os.getenv("CV_DETECT_IMGSZ", "640"))
    cv_clf_imgsz: int = int(os.getenv("CV_CLF_IMGSZ", "448")) #Set to 448 for DINOv3
    cv_sam_max_dim: int = int(os.getenv("CV_SAM_MAX_DIM", "1024") or "1024")
    cv_pad_pct: float = float(os.getenv("CV_PAD_PCT", "0.03"))

    #Safety/limits
    cv_max_image_dim: int = int(os.getenv("CV_MAX_IMAGE_DIM", "5000"))
    cv_max_download_mb: int = int(os.getenv("CV_MAX_DOWNLOAD_MB", "16"))
    #Device/precision
    cv_half: bool = os.getenv("CV_FP16", "1").strip().lower() in {"1","true","yes","on"}
    #CV backend selection: 'local' runs models in-process; 'modal' routes the
    #GPU forward passes to a remote Modal function (Phase 2 of cloud migration).
    cv_backend: str = os.getenv("CV_BACKEND", "local").strip().lower()
    #Experimental appearance descriptions are research-only and opt-in. The
    #default identify flow returns exactly its existing candidate output.
    cv_research_appearance_descriptions: bool = _get_env_bool(
        "CV_RESEARCH_APPEARANCE_DESCRIPTIONS", False
    )
    cv_research_appearance_head: str = os.getenv(
        "CV_RESEARCH_APPEARANCE_HEAD",
        "docs/research/frozen_head/automatic_descriptions/transfer_head.npz",
    )
    cv_research_appearance_policy: str = os.getenv(
        "CV_RESEARCH_APPEARANCE_POLICY",
        "docs/research/frozen_head/automatic_descriptions/trait_policy.json",
    )
    cv_research_assessability_gate: str = os.getenv(
        "CV_RESEARCH_ASSESSABILITY_GATE",
        "docs/research/frozen_head/automatic_descriptions/assessability_gate.npz",
    )
    cv_research_assessability_policy: str = os.getenv(
        "CV_RESEARCH_ASSESSABILITY_POLICY",
        "docs/research/frozen_head/automatic_descriptions/assessability_policy.json",
    )

    #Temp folder for downloads (repo-local, not hidden OS temp)
    cv_temp_dir: str = os.getenv("CV_TEMP_DIR", "./temp_images")
    #Verbose crop logging (disable during bulk cache fills)
    cv_log_crop: bool = _get_env_bool("CV_LOG_CROP", True)
    #Auto-crop for "show me" / "who is"
    auto_crop_show_photo: bool = os.getenv("AUTO_CROP_SHOW_PHOTO", "1").strip().lower() in {"1","true","yes","on"}
    #Hard budget for auto-crop work in handlers (ms). If exceeded, show original image.
    cv_timeout_ms: int = int(os.getenv("CV_TIMEOUT_MS", "6000"))
    #Timeout floor when CV_BACKEND=modal. Cold paths can include snapshot
    #restore + GPU move + first inference plus N rerank round-trips (one per
    #detected cat). R6 ViT-L cold runs ~15-23s for detect_and_embed alone,
    #so 60s leaves headroom for a 2-3 cat image on a fully cold container.
    #Warm paths still complete in well under 1s.
    cv_modal_timeout_ms: int = int(os.getenv("CV_MODAL_TIMEOUT_MS", "60000"))
    #Interval in seconds for the optional Modal keep-warm pinger. 0 disables
    #(default). Only useful if you want to extend warm time BEYOND the Modal
    #app's scaledown_window (currently 900s = 15 min) — for example, set to
    #300 during busy semester weeks to keep the container alive longer.
    #Must be < scaledown_window to actually keep the container alive.
    cv_modal_keep_warm_sec: int = int(os.getenv("CV_MODAL_KEEP_WARM_SEC", "0"))
    #Activity window: how long after the last user CV request to keep pinging
    #(only relevant when cv_modal_keep_warm_sec > 0). 0 means always-on
    #pinging — expensive, ~$425/mo on T4. Default 900s = 15 min covers a use
    #burst then exits.
    cv_modal_activity_window_sec: int = int(
        os.getenv("CV_MODAL_ACTIVITY_WINDOW_SEC", "900")
    )

    #Show-photo cache (for fast "show me" responses)
    show_cache_per_cat: int = int(os.getenv("SHOW_CACHE_PER_CAT", "5") or "5")
    show_cache_prefill_on_boot: bool = _get_env_bool("SHOW_CACHE_PREFILL_ON_BOOT", True)
    show_cache_warm_concurrency: int = int(os.getenv("SHOW_CACHE_WARM_CONCURRENCY", "2") or "2")
    show_cache_warm_limit: int = int(os.getenv("SHOW_CACHE_WARM_LIMIT", "0") or "0")  #0 = all
    #Optional: downscale/compress cached JPEGs to speed sending (0 disables)
    show_cache_resize_max_dim: int = int(os.getenv("SHOW_CACHE_RESIZE_MAX_DIM", "0") or "0")
    show_cache_jpeg_quality: int = int(os.getenv("SHOW_CACHE_JPEG_QUALITY", "88") or "88")
    # Reuse local photo metadata rows in-process to avoid repeated rescans.
    photo_metadata_cache_ttl_sec: int = int(
        os.getenv(
            "PHOTO_METADATA_CACHE_TTL_SEC",
            "300",
        ) or "300"
    )
    #Optionally skip auto-crop during cache fill to speed up
    show_cache_crop_on_fill: bool = _get_env_bool("SHOW_CACHE_CROP_ON_FILL", True)

    #CV pairing windows (tunable without code)
    cv_lookback_seconds_before: int = int(os.getenv("CV_LOOKBACK_SECONDS_BEFORE", "30"))
    cv_pending_minutes_after: int = int(os.getenv("CV_PENDING_MINUTES_AFTER", "5"))

    #Stored profile message IDs (cat ID -> Discord message ID), loaded from env.
    #Env format: PROFILE_MESSAGES="1:123456789,2:987654321,..."
    profile_messages: dict[str, int] = field(default_factory=lambda: _parse_profile_messages())

    #======== Feeding windows ========
    feed_lookback_minutes_before: int = int(os.getenv("FEED_LOOKBACK_MINUTES_BEFORE", "5"))
    feed_pending_minutes_after: int = int(os.getenv("FEED_PENDING_MINUTES_AFTER", "5"))

    #======== Spam detection config ========
    #Role names that should never be flagged as spam (case-insensitive contains match)
    trusted_role_names: list[str] = field(default_factory=lambda: [
        "due paying members", "server booster", "officers", "active feeders"
    ])
    #Minimum account age in days to skip spam checks
    spam_min_account_days: int = int(os.getenv("SPAM_MIN_ACCOUNT_DAYS", "30"))
    #======== Gmail / Email logging ========
    gmail_enabled: bool = _get_env_bool("GMAIL_ENABLED", False)
    gmail_log_manual_delay_sec: float = float(os.getenv("GMAIL_LOG_MANUAL_DELAY_SEC", "0.25"))
    gmail_log_scheduler_delay_sec: float = float(os.getenv("GMAIL_LOG_SCHEDULER_DELAY_SEC", "10.0"))
    google_api_healthcheck_enabled: bool = _get_env_bool("GOOGLE_API_HEALTHCHECK_ENABLED", True)
    google_api_healthcheck_on_boot: bool = _get_env_bool("GOOGLE_API_HEALTHCHECK_ON_BOOT", True)
    google_api_healthcheck_hour: int = int(os.getenv("GOOGLE_API_HEALTHCHECK_HOUR", "12") or "12")
    google_api_healthcheck_minute: int = int(os.getenv("GOOGLE_API_HEALTHCHECK_MINUTE", "0") or "0")

    #======== Dues matching / portal ========
    dues_enabled: bool = _get_env_bool("DUES_ENABLED", True)
    dues_email_window_days: int = int(os.getenv("DUES_EMAIL_WINDOW_DAYS", "3"))
    dues_scan_skip_oldest: int = int(os.getenv("DUES_SCAN_SKIP_OLDEST", "3"))
    dues_scan_limit: int = int(os.getenv("DUES_SCAN_LIMIT", "0"))  #0 = no limit (all)
    #Use a lighter, heuristic mapping in dues_check to avoid heavy fuzzy across all members
    dues_fast_map: bool = _get_env_bool("DUES_FAST_MAP", True)
    #Cache membership sheet reads briefly to avoid 429s on repeated runs
    dues_membership_ttl_sec: int = int(os.getenv("DUES_MEMBERSHIP_TTL_SEC", "300") or "300")
    dues_allowed_amounts: list[int] = field(default_factory=lambda: [
        int(x) for x in _get_env_list("DUES_ALLOWED_AMOUNTS") if x.strip().lstrip("-").isdigit()
    ] or [15, 20, 25])
    membership_ws_title: str = os.getenv("MEMBERSHIP_WS_TITLE", "Membership Application List")
    #Cat aliases/profile TTLs
    cat_aliases_ttl_sec: int = int(os.getenv("CAT_ALIASES_TTL_SEC", "7200") or "7200")
    cat_profile_ttl_sec: int = int(os.getenv("CAT_PROFILE_TTL_SEC", "3600") or "3600")
    #Legacy compatibility knob (kept for old envs).
    profile_update_edit_delay_sec: float = float(os.getenv("PROFILE_UPDATE_EDIT_DELAY_SEC", "4.5") or "4.5")
    #Paced profile-message edit interval to avoid Discord PATCH 429s.
    profile_update_edit_min_interval_sec: float = float(
        os.getenv("PROFILE_UPDATE_EDIT_MIN_INTERVAL_SEC", os.getenv("PROFILE_UPDATE_EDIT_DELAY_SEC", "4.5")) or "4.5"
    )
    #Max retries when Discord still responds with 429.
    profile_update_edit_max_retries: int = int(os.getenv("PROFILE_UPDATE_EDIT_MAX_RETRIES", "3") or "3")
    dues_member_max_candidates: int = int(os.getenv("DUES_MEMBER_MAX_CANDIDATES", "300"))

    #Roles & Guilds
    role_officer: int = int(os.getenv("ROLE_OFFICER", "0"))
    role_dues: int = int(os.getenv("ROLE_DUES", "0"))
    role_feeding_manager: int = int(os.getenv("ROLE_FEEDING_MANAGER", "0"))
    role_photo_labeler: int = int(os.getenv("ROLE_PHOTO_LABELER", "0"))
    role_viewer: int = int(os.getenv("ROLE_VIEWER", "0"))
    role_holiday: int = int(os.getenv("ROLE_HOLIDAY", "0"))
    main_guild_id: int = int(os.getenv("MAIN_GUILD_ID", "0"))



    #======== Feeding scheduler maps (authoritative) ========
    #Provide simple name→user_id mapping and per-station weekly assignments.
    #Station assignments are lists of 7 names ordered Sun..Sat.

    user_id_map: Dict[str, int] = field(default_factory=dict)

    feeding_schedule: Dict[str, list[str]] = field(default_factory=dict)





settings = Settings()



#Back-compat touches
if not settings.tomcat_wake:
    settings.tomcat_wake = settings.bot_name
#Ensure both sheet_* and *_spreadsheet_id are aligned
if not settings.sheet_catabase_id and settings.cat_spreadsheet_id:
    settings.sheet_catabase_id = settings.cat_spreadsheet_id
#UI defaults: fall back to target guild if a UI-specific guild ID is not provided
if not settings.ui_guild_id and settings.target_guild_id:
    settings.ui_guild_id = settings.target_guild_id
