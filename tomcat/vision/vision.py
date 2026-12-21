"""Utilities for running YOLO detection and DINOv3 ReID similarity for TomCat."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import hashlib
import os
import math
import warnings
import threading
import time
import base64
import asyncio
import contextlib
import random
import re
from pathlib import Path
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Dict, Iterator, List, Mapping, Sequence, Tuple, Optional, Any, Callable, TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

if TYPE_CHECKING:
    #Annotation only. torch is imported where a model actually runs, which is
    #the local backend alone: the gallery is scored with numpy, and on Modal
    #this process runs nothing. The import costs 358MB resident and 2.5s of
    #startup on a 4GB box that OOM-kills.
    import torch
    from torch import Tensor

#Keep Ultralytics config within the repo
os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(Path(__file__).resolve().parents[2] / ".ultra"),
)

warnings.filterwarnings("ignore", message=".*Torch was not compiled with flash attention.*")

#Ultralytics imports torch, so it is loaded on demand rather than at module
#scope. The detector and SAM run in this process only on the local backend; on
#Modal the host does neither, and paying 358MB of torch for an import it never
#calls was the single largest cost in the process.


def _ultralytics():
    """(YOLO, SAM) from ultralytics, or (None, None) if it will not import."""
    try:
        from ultralytics import YOLO, SAM

        return YOLO, SAM
    except Exception:
        return None, None

from ..config import settings, _find_latest_local_gallery
from ..logger import log_action
from ..services.station_residents import get_active_cat_station_membership

#---------- Constants ----------
_PURPLE = "#4C007F"
_DEFAULT_CONF = 0.552
_LABELER_SAM_PROMPT_PAD_PCT = max(
    0.0,
    float(os.getenv("LABELER_SAM_PROMPT_PAD_PCT", "0.03") or "0.03"),
)
_LABELER_SAM_GUARD_PAD_PCT = max(
    _LABELER_SAM_PROMPT_PAD_PCT,
    float(os.getenv("LABELER_SAM_GUARD_PAD_PCT", "0.08") or "0.08"),
)
_LABELER_SAM_MAX_OUTSIDE_GUARD_RATIO = min(
    1.0,
    max(
        0.0,
        float(os.getenv("LABELER_SAM_MAX_OUTSIDE_GUARD_RATIO", "0.08") or "0.08"),
    ),
)
_LABELER_SAM_MIN_DETECTOR_MASK_RATIO = min(
    1.0,
    max(
        0.0,
        float(os.getenv("LABELER_SAM_MIN_DETECTOR_MASK_RATIO", "0.35") or "0.35"),
    ),
)
_LABELER_SAM_MIN_DETECTOR_COVERAGE = min(
    1.0,
    max(
        0.0,
        float(os.getenv("LABELER_SAM_MIN_DETECTOR_COVERAGE", "0.30") or "0.30"),
    ),
)
_LABELER_SAM_MAX_REFINED_AREA_RATIO = max(
    1.0,
    float(os.getenv("LABELER_SAM_MAX_REFINED_AREA_RATIO", "1.09") or "1.09"),
)
_LABELER_SAM_TIGHT_OVERLAP_RATIO = min(
    1.0,
    max(
        0.0,
        float(os.getenv("LABELER_SAM_TIGHT_OVERLAP_RATIO", "0.62") or "0.62"),
    ),
)
_LABELER_SAM_MAX_EDGE_SHIFT_RATIO = min(
    1.0,
    max(
        0.0,
        float(os.getenv("LABELER_SAM_MAX_EDGE_SHIFT_RATIO", "0.06") or "0.06"),
    ),
)

@dataclass(frozen=True)
class _GallerySnapshot:
    """Immutable view of the five coupled gallery structures."""
    emb: Optional[np.ndarray] = None
    names: Tuple[str, ...] = ()
    paths: Tuple[str, ...] = ()
    records: Tuple[dict[str, Any], ...] = ()
    cat_indices: Mapping[str, np.ndarray] = field(default_factory=lambda: MappingProxyType({}))
    # References to the synchronized legacy module globals published with this
    # snapshot so lock-free readers can detect direct test monkeypatches.
    _legacy_emb: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    _legacy_names: Optional[List[str]] = field(default=None, repr=False, compare=False)
    _legacy_paths: Optional[List[str]] = field(default=None, repr=False, compare=False)
    _legacy_records: Optional[List[dict[str, Any]]] = field(default=None, repr=False, compare=False)
    _legacy_cat_indices: Optional[dict[str, np.ndarray]] = field(default=None, repr=False, compare=False)


def _make_gallery_snapshot(
    *,
    emb: Optional[np.ndarray],
    names: List[str],
    paths: List[str],
    records: List[dict[str, Any]],
    cat_indices: dict[str, np.ndarray],
) -> _GallerySnapshot:
    return _GallerySnapshot(
        emb=emb,
        names=tuple(names),
        paths=tuple(paths),
        records=tuple(records),
        cat_indices=MappingProxyType(cat_indices),
        _legacy_emb=emb,
        _legacy_names=names,
        _legacy_paths=paths,
        _legacy_records=records,
        _legacy_cat_indices=cat_indices,
    )


#---------- Internal State ----------
_yolo: Optional[Any] = None
_yolo_lock = threading.Lock()
_sam: Optional[Any] = None
_sam_lock = threading.Lock()
_sam_failed: bool = False
_clf: Optional[Any] = None  #a torch.nn.Module, once the local encoder loads
_clf_loaded_checkpoint_path: Optional[str] = None
_clf_loaded_checkpoint_sha256: Optional[str] = None
_clf_lock = threading.Lock()
_appearance_models: Optional[dict[str, Any]] = None
_appearance_models_lock = threading.Lock()
_appearance_models_load_failed = False
_gallery_lock = threading.Lock()
_gallery_publish_gen: int = 0
#numpy, not torch: see "Gallery arithmetic" below.
_gallery_emb: Optional[np.ndarray] = None
_gallery_names: List[str] = []
_gallery_paths: List[str] = []
_gallery_records: List[dict[str, Any]] = []
_gallery_cat_indices: dict[str, np.ndarray] = {}
_gallery_snapshot: _GallerySnapshot = _make_gallery_snapshot(
    emb=_gallery_emb,
    names=_gallery_names,
    paths=_gallery_paths,
    records=_gallery_records,
    cat_indices=_gallery_cat_indices,
)
_gallery_root_hints: Optional[List[Path]] = None
_gallery_version_seq: int = 0
_gallery_loaded_signature: str = ""
_device: Optional[Any] = None  #a torch.device, set only by local model paths
_half: bool = False
_font: Optional[Any] = None
_labeler_ref_cache: dict[str, dict[str, Any]] = {}
_labeler_ref_ready: bool = False
_labeler_ref_building: bool = False
_labeler_ref_task: Optional[asyncio.Task] = None
_labeler_ref_progress_total: int = 0
_labeler_ref_progress_built: int = 0
_manual_ref_cache: dict[str, dict[str, Any]] = {}
_manual_ref_ready: bool = False
_manual_ref_building: bool = False
_manual_ref_task: Optional[asyncio.Task] = None
_manual_ref_progress_total: int = 0
_manual_ref_progress_built: int = 0
_manual_ref_per_cat: int = 0
_thumb_cache: dict[tuple[str, int], str] = {}
_thumb_cache_max: int = max(200, int(os.getenv("LABELER_THUMB_CACHE_MAX", "2000") or "2000"))
_resolved_gallery_path_cache: dict[str, str] = {}
_gallery_crop_roots: Optional[List[Path]] = None

# Local photo metadata columns (0-based).
COL_SERIAL = 7
COL_BOX_COORDS = 8
COL_BOX_CAT_IDS = 9
SN_PATTERN = re.compile(r"sn(\d+)", re.IGNORECASE)
_CAT_ID_NAME_RE = re.compile(r"^\s*(\d+)\s*[.)\-:]?\s*(.+?)\s*$")
_CROP_NUM_PATTERN = re.compile(
    r"(?:crop[_\-\s]?(\d+))|(?:^|[_\-])c(\d{1,3})(?:[^0-9]|$)",
    re.IGNORECASE,
)
_RERANK_ENABLED = str(os.getenv("LABELER_RERANK_ENABLED", "1")).strip().lower() in {"1", "true", "yes", "on"}
_RERANK_TOP_N = max(1, int(os.getenv("LABELER_RERANK_TOP_N", "15") or "15"))
_RERANK_HFLIP = str(os.getenv("LABELER_RERANK_HFLIP", "0")).strip().lower() in {"1", "true", "yes", "on"}
_RERANK_EMBED_BATCH_SIZE = max(
    1,
    int(os.getenv("LABELER_RERANK_EMBED_BATCH_SIZE", "48") or "48"),
)
_LABELER_REF_SEARCH_POOL = max(5, int(os.getenv("LABELER_REF_SEARCH_POOL", "250") or "250"))
_DEFAULT_LABELER_REF_BUILD_WORKERS = max(4, min(32, int(os.cpu_count() or 8)))
_LABELER_REF_BUILD_WORKERS = max(
    1,
    int(os.getenv("LABELER_REF_BUILD_WORKERS", str(_DEFAULT_LABELER_REF_BUILD_WORKERS)) or str(_DEFAULT_LABELER_REF_BUILD_WORKERS)),
)
_LABELER_REF_CACHE_BUILD_BATCH_SIZE = max(
    1,
    int(os.getenv("LABELER_REF_CACHE_BUILD_BATCH_SIZE", "16") or "16"),
)
_IDENTIFY_STATION_PRIOR_ENABLED = str(os.getenv("IDENTIFY_STATION_PRIOR_ENABLED", "1")).strip().lower() in {"1", "true", "yes", "on"}
_IDENTIFY_STATION_PRIOR_SEED_CONF = float(os.getenv("IDENTIFY_STATION_PRIOR_SEED_CONF", "0.72") or "0.72")
_IDENTIFY_STATION_PRIOR_SEED_GAP = float(os.getenv("IDENTIFY_STATION_PRIOR_SEED_GAP", "0.04") or "0.04")
_IDENTIFY_STATION_PRIOR_MAX_DELTA = float(os.getenv("IDENTIFY_STATION_PRIOR_MAX_DELTA", "0.06") or "0.06")


def _parse_rerank_angles() -> List[float]:
    raw = str(os.getenv("LABELER_RERANK_ANGLES", "-10,0,10") or "").strip()
    if not raw:
        return [0.0]
    out: List[float] = []
    seen: set[float] = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = float(tok)
        except Exception:
            continue
        key = round(v, 4)
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
    if not out:
        out = [0.0]
    has_zero = any(abs(x) < 1e-6 for x in out)
    if not has_zero:
        out.append(0.0)
    return out


_RERANK_ANGLES = _parse_rerank_angles()

def _parse_serial(val: str) -> Optional[int]:
    m = SN_PATTERN.search(val or "")
    if m:
        return int(m.group(1))
    if str(val or "").strip().isdigit():
        return int(str(val).strip())
    return None


def _parse_serial_crop_from_path(path: str) -> Tuple[Optional[int], Optional[int]]:
    raw = str(path or "")
    if not raw:
        return None, None
    serial = _parse_serial(raw)
    crop: Optional[int] = None
    base = os.path.basename(raw)
    m = _CROP_NUM_PATTERN.search(base)
    if m:
        try:
            g1 = m.group(1)
            g2 = m.group(2)
            crop = int(g1 or g2)
        except Exception:
            crop = None
    return serial, crop


def _cat_name_from_full(full_name: str) -> str:
    s = str(full_name or "").strip()
    if not s:
        return ""
    m = _CAT_ID_NAME_RE.match(s)
    if m:
        return m.group(2).strip()
    return s


#Labels that name a review outcome rather than a cat.
_NON_CAT_PROFILE_KEYS = {"notacat", "needsreview", "rejected"}


def _cat_names_from_profiles(full_names: List[str]) -> List[str]:
    out: List[str] = []
    for full in full_names:
        name = _cat_name_from_full(str(full))
        if not name:
            continue
        if re.sub(r"[^a-z0-9]+", "", name.lower()) in _NON_CAT_PROFILE_KEYS:
            continue
        out.append(name)
    return out


def _profile_cat_names() -> List[str]:
    """Cat names from the CatDatabase, refreshing a stale cache. Off-loop only."""
    try:
        from ..services import profile_cache
        return _cat_names_from_profiles(profile_cache.all_actual_names())
    except Exception:
        return []


def _cached_profile_cat_names() -> List[str]:
    """Cat names already cached. Never reads the sheet."""
    try:
        from ..services import profile_cache
        return _cat_names_from_profiles(profile_cache.cached_actual_names())
    except Exception:
        return []


def _publish_gallery_snapshot(snapshot: _GallerySnapshot) -> None:
    """Atomically publish a complete gallery snapshot and sync legacy globals.

    Must be called while holding `_gallery_lock`.
    """
    global _gallery_snapshot, _gallery_publish_gen
    global _gallery_emb, _gallery_names, _gallery_paths, _gallery_records, _gallery_cat_indices
    _gallery_publish_gen += 1
    try:
        _gallery_emb = snapshot._legacy_emb
        _gallery_names = snapshot._legacy_names if snapshot._legacy_names is not None else list(snapshot.names)
        _gallery_paths = snapshot._legacy_paths if snapshot._legacy_paths is not None else list(snapshot.paths)
        _gallery_records = snapshot._legacy_records if snapshot._legacy_records is not None else list(snapshot.records)
        _gallery_cat_indices = (
            snapshot._legacy_cat_indices
            if snapshot._legacy_cat_indices is not None
            else dict(snapshot.cat_indices)
        )
        _gallery_snapshot = snapshot
    finally:
        _gallery_publish_gen += 1


def _snapshot_from_legacy_globals() -> _GallerySnapshot:
    names = list(_gallery_names) if _gallery_names else []
    paths = list(_gallery_paths) if _gallery_paths else []
    records = list(_gallery_records) if _gallery_records else []
    cat_indices = dict(_gallery_cat_indices) if isinstance(_gallery_cat_indices, dict) else {}
    return _GallerySnapshot(
        emb=_gallery_emb,
        names=tuple(names),
        paths=tuple(paths),
        records=tuple(records),
        cat_indices=MappingProxyType(cat_indices),
    )


def _current_gallery_snapshot() -> _GallerySnapshot:
    """Return the active immutable gallery snapshot without acquiring locks.

    Honors direct monkeypatches to legacy module globals in tests while never
    exposing torn state during a concurrent `_publish_gallery_snapshot`.
    """
    gen1 = _gallery_publish_gen
    snap = _gallery_snapshot
    if (gen1 & 1) != 0:
        return _gallery_snapshot
    if (
        _gallery_emb is snap._legacy_emb
        and _gallery_names is snap._legacy_names
        and _gallery_paths is snap._legacy_paths
        and _gallery_records is snap._legacy_records
        and _gallery_cat_indices is snap._legacy_cat_indices
        and len(_gallery_names) == len(snap.names)
        and len(_gallery_paths) == len(snap.paths)
        and len(_gallery_records) == len(snap.records)
        and len(_gallery_cat_indices) == len(snap.cat_indices)
    ):
        return snap
    if _gallery_publish_gen != gen1 or _gallery_snapshot is not snap:
        return _gallery_snapshot
    return _snapshot_from_legacy_globals()


def get_all_known_cats() -> List[str]:
    """Return union of CatDatabase names and gallery names."""
    gallery = _current_gallery_snapshot()
    names: set[str] = set()
    names.update(_profile_cat_names())
    if gallery.names:
        names.update(gallery.names)
    return sorted(names)


#---------- Gallery arithmetic ----------
#
#The gallery is scored with numpy, not torch. Nothing on this path runs a
#model: it is an L2 normalize, a matmul against (11799, 512) float32, and a
#max or a top-k per cat. Doing it in torch meant the host process imported
#torch to multiply matrices -- 358MB resident and 2.5s of startup on a 4GB box
#that OOM-kills, for arithmetic numpy already does. There is also no device to
#juggle in numpy, which is why the ..._cpu mirror of the index lookup is gone.


def _empty_cuda_cache() -> None:
    """Release cached GPU blocks, if a GPU is what we are running on.

    Only the local backend ever loads a model, so this is a no-op -- and
    crucially does not import torch -- when the work is on Modal.
    """
    if _device is None or getattr(_device, "type", "") != "cuda":
        return
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def _as_embeddings(raw: Any) -> np.ndarray:
    """Embeddings from a backend as a 2-D float32 numpy array.

    The one place that converts. LocalBackend runs the encoder and has torch
    tensors in hand, possibly on the GPU; ModalBackend gets lists of floats
    over the wire. Everything downstream of here is numpy.
    """
    if hasattr(raw, "detach"):  #a torch tensor
        raw = raw.detach().cpu().numpy()
    out = np.asarray(raw, dtype=np.float32)
    if out.ndim == 1:
        out = out.reshape(1, -1)
    return out


def _l2_normalize(rows: np.ndarray) -> np.ndarray:
    """Unit-length rows, matching torch.nn.functional.normalize(p=2, dim=1).

    The clip is what torch does with its eps: a zero row stays zero instead of
    turning into nan and poisoning every similarity computed against it.
    """
    norms = np.linalg.norm(rows, axis=-1, keepdims=True)
    return rows / np.clip(norms, 1e-12, None)


def _topk_desc(values: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """The k largest values and their indices, best first.

    Ties break toward the lower index. torch.topk left tie order to whatever
    the BLAS accumulation produced, so two near-identical crops of one cat
    could swap places between runs and the labeler would show a different
    reference image for no reason.
    """
    if k <= 0 or values.size == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.int64)
    k = min(int(k), int(values.size))
    order = np.argsort(-values, kind="stable")[:k]
    return values[order], order.astype(np.int64, copy=False)


def _build_gallery_cat_indices(
    emb: Optional[np.ndarray],
    names: Sequence[str],
) -> dict[str, np.ndarray]:
    """Build name -> embedding-index lookup without mutating module globals."""
    if emb is None or not names:
        return {}
    by_cat: dict[str, List[int]] = {}
    for idx, name in enumerate(names):
        by_cat.setdefault(str(name), []).append(int(idx))
    return {
        name: np.asarray(idxs, dtype=np.int64)
        for name, idxs in by_cat.items()
        if idxs
    }


def _rebuild_gallery_cat_indices() -> None:
    """Build name -> embedding-index lookup for fast per-cat rerank scoring."""
    global _gallery_cat_indices
    _gallery_cat_indices = _build_gallery_cat_indices(_gallery_emb, _gallery_names)


def _sort_candidate_rows(rows: List[Tuple[str, float, float]]) -> List[Tuple[str, float, float]]:
    rows.sort(key=lambda item: (-float(item[1]), -float(item[2]), str(item[0] or "").lower()))
    return rows


def _clamp_confidence_score(score: Any) -> float:
    """Keep displayed/stored confidence-like scores within percentage bounds."""
    try:
        value = float(score)
    except Exception:
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _rank_unique_candidates_for_similarity(
    sims: np.ndarray,
    *,
    crop: Optional[Image.Image] = None,
    rerank: bool = True,
    rerank_embs: Optional[np.ndarray] = None,
    gallery: Optional[_GallerySnapshot] = None,
) -> List[Tuple[str, float, float]]:
    """Return one scored row per cat, optionally reranked, sorted best-first."""
    snap = gallery if gallery is not None else _current_gallery_snapshot()
    if not snap.names:
        return []
    rows: List[Tuple[str, float, float]] = []
    sims = np.asarray(sims).reshape(-1)
    if snap.cat_indices:
        for cat_name, idxs in snap.cat_indices.items():
            label = str(cat_name or "").strip()
            if not label:
                continue
            try:
                cat_sims = sims[idxs]
            except Exception:
                continue
            if cat_sims.size <= 0:
                continue
            try:
                base_conf = float(cat_sims.max())
            except Exception:
                continue
            if not math.isfinite(base_conf):
                continue
            rows.append((label, base_conf, base_conf))
    else:
        #No per-cat index, so walk the whole gallery best-first and take each
        #cat the first time it appears.
        vals, idxs = _topk_desc(sims, int(sims.size))
        seen: set[str] = set()
        for j in range(int(idxs.size)):
            cat_idx = int(idxs[j])
            if cat_idx < 0 or cat_idx >= len(snap.names):
                continue
            cat_name = str(snap.names[cat_idx] or "").strip()
            if not cat_name or cat_name in seen:
                continue
            base_conf = float(vals[j])
            if not math.isfinite(base_conf):
                continue
            rows.append((cat_name, base_conf, base_conf))
            seen.add(cat_name)

    if bool(rerank) and bool(_RERANK_ENABLED) and rows and (rerank_embs is not None or crop is not None):
        rerank_pool = [name for name, _, _ in rows[: min(len(rows), int(_RERANK_TOP_N))]]
        if rerank_embs is not None:
            base_scores = {name: base_conf for name, _, base_conf in rows}
            reranked = _rerank_scores_from_embeddings(
                rerank_embs,
                rerank_pool,
                base_scores=base_scores,
                gallery=snap,
            )
        else:
            assert crop is not None
            reranked = _rerank_scores_for_crop(crop, rerank_pool, gallery=snap)
        if reranked:
            updated: List[Tuple[str, float, float]] = []
            for name, _, base_conf in rows:
                score = float(reranked.get(name, base_conf))
                updated.append((name, score, base_conf))
            rows = updated

    return _sort_candidate_rows(rows)


def _hungarian_min_cost(cost_rows: List[List[float]]) -> List[int]:
    """Solve a rectangular min-cost assignment with rows <= cols."""
    if not cost_rows:
        return []
    n = len(cost_rows)
    m = max((len(row) for row in cost_rows), default=0)
    if n <= 0 or m <= 0:
        return [-1] * n
    if n > m:
        raise ValueError("Hungarian assignment requires columns >= rows")

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = float(cost_rows[i0 - 1][j - 1]) - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1
    return assignment


def _assign_unique_cat_names(
    candidate_rows_by_crop: List[List[Tuple[str, float, float]]],
) -> List[Optional[str]]:
    """Choose one unique cat per crop that maximizes total confidence."""
    if not candidate_rows_by_crop:
        return []

    label_names: List[str] = []
    label_to_idx: Dict[str, int] = {}
    max_score = float("-inf")
    min_score = float("inf")
    for rows in candidate_rows_by_crop:
        for name, score, _ in rows:
            cat_name = str(name or "").strip()
            if not cat_name:
                continue
            if cat_name not in label_to_idx:
                label_to_idx[cat_name] = len(label_names)
                label_names.append(cat_name)
            max_score = max(max_score, float(score))
            min_score = min(min_score, float(score))

    if not label_names:
        return [None] * len(candidate_rows_by_crop)

    if not math.isfinite(max_score):
        max_score = 0.0
    if not math.isfinite(min_score):
        min_score = 0.0
    missing_score = float(min_score) - max(1.0, abs(min_score) + abs(max_score) + 1.0)

    if len(label_names) < len(candidate_rows_by_crop):
        for idx in range(len(candidate_rows_by_crop) - len(label_names)):
            dummy_name = f"__dummy__{idx + 1}"
            label_to_idx[dummy_name] = len(label_names)
            label_names.append(dummy_name)

    score_rows: List[List[float]] = []
    for rows in candidate_rows_by_crop:
        score_row = [missing_score] * len(label_names)
        for name, score, _ in rows:
            cat_name = str(name or "").strip()
            if not cat_name:
                continue
            col = label_to_idx.get(cat_name)
            if col is None:
                continue
            score_row[col] = float(score)
        score_rows.append(score_row)

    score_ceiling = max(max(row) for row in score_rows) if score_rows else 0.0
    cost_rows = [
        [float(score_ceiling) - float(score) for score in row]
        for row in score_rows
    ]
    assignment = _hungarian_min_cost(cost_rows)

    out: List[Optional[str]] = []
    for row_idx, col_idx in enumerate(assignment):
        if 0 <= col_idx < len(label_names):
            assigned = str(label_names[col_idx] or "").strip()
            if assigned and not assigned.startswith("__dummy__"):
                out.append(assigned)
                continue
        fallback = next((str(name or "").strip() for name, _, _ in candidate_rows_by_crop[row_idx] if str(name or "").strip()), None)
        out.append(fallback or None)
    return out


def _visible_unique_candidate_rows(
    rows: List[Tuple[str, float, float]],
    *,
    assigned_name: Optional[str],
    taken_elsewhere: set[str],
) -> List[Tuple[str, float, float]]:
    """Filter out names reserved by other crops while keeping this crop's assignment first."""
    if not rows:
        return []
    assigned = str(assigned_name or "").strip()
    visible = [
        row
        for row in rows
        if str(row[0] or "").strip() and (str(row[0] or "").strip() == assigned or str(row[0] or "").strip() not in taken_elsewhere)
    ]
    if not assigned:
        return visible
    chosen = next((row for row in visible if str(row[0] or "").strip() == assigned), None)
    if chosen is None:
        return visible
    return [chosen] + [row for row in visible if str(row[0] or "").strip() != assigned]


def _collect_station_votes(
    candidate_rows_by_crop: List[List[Tuple[str, float, float]]],
    active_membership: Dict[str, List[str]],
) -> tuple[Dict[str, float], int]:
    station_votes: Dict[str, float] = {}
    contributing_crops = 0
    for rows in candidate_rows_by_crop:
        if not rows:
            continue
        top_name = str(rows[0][0] or "").strip()
        stations = list(active_membership.get(top_name) or [])
        if not stations:
            continue
        top_score = float(rows[0][1])
        second_score = float(rows[1][1]) if len(rows) > 1 else 0.0
        margin = max(0.0, top_score - second_score)
        if top_score < _IDENTIFY_STATION_PRIOR_SEED_CONF and margin < _IDENTIFY_STATION_PRIOR_SEED_GAP:
            continue
        weight = max(0.0, top_score - _IDENTIFY_STATION_PRIOR_SEED_CONF)
        weight += margin * 1.5
        if top_score >= _IDENTIFY_STATION_PRIOR_SEED_CONF and margin >= _IDENTIFY_STATION_PRIOR_SEED_GAP:
            weight += 0.2
        if weight <= 0.0:
            continue
        contributing_crops += 1
        per_station = float(weight) / max(1, len(stations))
        for station in stations:
            station_votes[station] = float(station_votes.get(station, 0.0)) + per_station
    return station_votes, contributing_crops


def _apply_identify_station_prior(
    candidate_rows_by_crop: List[List[Tuple[str, float, float]]],
) -> List[List[Tuple[str, float, float]]]:
    if not _IDENTIFY_STATION_PRIOR_ENABLED or len(candidate_rows_by_crop) < 2:
        return candidate_rows_by_crop
    active_membership = get_active_cat_station_membership()
    if not active_membership:
        return candidate_rows_by_crop
    station_votes, contributing_crops = _collect_station_votes(candidate_rows_by_crop, active_membership)
    if contributing_crops < 2 or not station_votes:
        return candidate_rows_by_crop
    best_vote = max(float(v) for v in station_votes.values())
    total_vote = sum(float(v) for v in station_votes.values())
    if best_vote <= 0.0 or total_vote <= 0.0:
        return candidate_rows_by_crop
    consensus = max(0.0, min(1.0, ((best_vote / total_vote) - 0.5) / 0.5))
    if consensus <= 0.0:
        return candidate_rows_by_crop
    support_strength = min(1.0, max(0.0, float(contributing_crops - 1) / 4.0))
    confidence_strength = min(1.0, best_vote / 1.2)
    prior_strength = support_strength * confidence_strength * consensus
    if prior_strength <= 0.0:
        return candidate_rows_by_crop

    adjusted_rows: List[List[Tuple[str, float, float]]] = []
    for rows in candidate_rows_by_crop:
        updated: List[Tuple[str, float, float]] = []
        for name, score, base_score in rows:
            stations = list(active_membership.get(str(name or "").strip()) or [])
            if not stations:
                updated.append((name, float(score), float(base_score)))
                continue
            candidate_support = max(float(station_votes.get(station, 0.0)) for station in stations)
            normalized_support = min(1.0, candidate_support / best_vote) if best_vote > 0.0 else 0.0
            delta = _IDENTIFY_STATION_PRIOR_MAX_DELTA * prior_strength * ((2.0 * normalized_support) - 1.0)
            updated.append((name, float(score) + float(delta), float(base_score)))
        adjusted_rows.append(_sort_candidate_rows(updated))
    return adjusted_rows

@dataclass
class IdentifyResult:
    boxed_jpeg: bytes
    results: List[dict]
    crops: List[bytes] = field(default_factory=list)
    image_size: Tuple[int, int] = (0, 0)
    # Positive appearance phrases only; raw backbone features and scores stay
    # inside the vision pipeline and never enter the Discord result payload.
    appearance_descriptions: List[dict] = field(default_factory=list)

@dataclass
class Det:
    xyxy: Tuple[float, float, float, float]
    conf: float

#---------- Architecture Wrapper ----------
#Built on demand rather than at import. Subclassing torch.nn.Module at module
#scope would pull torch into every process that so much as imports this file,
#and only the local backend ever instantiates an encoder.
_dinov3_wrapper_cls: Optional[type] = None


def _dinov3_wrapper_class() -> type:
    """The encoder architecture class, defined on first use.

    Matches the R6 encoder checkpoint: ViT-L/16 backbone (1024 features) -> 512
    emb head. Earlier checkpoints (R4.5, R5) used vit_base_patch16_dinov3 (768
    features) with Linear(768, 512). R6 upgraded to ViT-L for ~2 pp R@1
    improvement. Loading an older checkpoint into this wrapper will fail at
    load_state_dict with a shape mismatch on backbone.* and head.0.weight.
    """
    global _dinov3_wrapper_cls
    if _dinov3_wrapper_cls is not None:
        return _dinov3_wrapper_cls

    import torch

    class DINOv3Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            import timm
            # 1. Base Model (1024 features for ViT-L)
            self.backbone = timm.create_model(
                'vit_large_patch16_dinov3',
                pretrained=True,
                num_classes=0
            )

            # 2. Head Structure (Linear -> BN -> PReLU); input dim matches backbone.num_features
            self.head = torch.nn.Sequential(
                torch.nn.Linear(1024, 512, bias=True),
                torch.nn.BatchNorm1d(512),
                torch.nn.PReLU()
            )

        def forward(self, x):
            feat = self.forward_backbone_features(x)
            emb = self.head(feat)
            return torch.nn.functional.normalize(emb, p=2, dim=1)

        def forward_backbone_features(self, x):
            """Return the pooled 1024-D final backbone output before the ID head."""
            # Silence flash attention warning for Windows.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*Torch was not compiled with flash attention.*")
                return self.backbone(x)

        def forward_with_backbone_features(self, x):
            """Return the normal 512-D embedding and its source 1024-D feature."""
            feat = self.forward_backbone_features(x)
            emb = self.head(feat)
            return torch.nn.functional.normalize(emb, p=2, dim=1), feat

    _dinov3_wrapper_cls = DINOv3Wrapper
    return _dinov3_wrapper_cls

#---------- Device & Loader Helpers ----------
def _pick_device():
    import torch

    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")

def _ensure_device_only() -> None:
    """Pick the torch device, for the paths that are about to run a model.

    Asking torch whether CUDA is available means importing torch, so this is
    no longer called from the gallery and scoring paths -- those are numpy and
    have no device. Every remaining caller is a local-backend path on its way
    into an encoder forward pass.
    """
    global _device, _half
    if _device is None:
        _device = _pick_device()
        _half = bool(settings.cv_half) and _device.type == "cuda"

def _ensure_detector() -> None:
    global _yolo
    _ensure_device_only()
    if _yolo is not None: return
    with _yolo_lock:
        if _yolo is not None: return
        yolo_cls, _sam_cls = _ultralytics()
        if yolo_cls is None: raise RuntimeError("ultralytics not installed")
        y: Any = yolo_cls(settings.cv_detect_weights)
        _yolo = y

def _ensure_sam() -> None:
    """Load SAM2 model for box refinement."""
    global _sam
    _ensure_device_only()
    global _sam_failed
    if _sam is not None or _sam_failed:
        return
    with _sam_lock:
        if _sam is not None or _sam_failed:
            return
        try:
            _yolo_cls, sam_cls = _ultralytics()
            if sam_cls is None:
                raise RuntimeError("ultralytics SAM not available")
            _sam = sam_cls(settings.cv_sam_weights)
            # Ultralytics 8.3.249 calls predictor.model.warmup() unconditionally,
            # but SAM2Model does not implement it. Patch in a no-op so prompted
            # segmentation does not fail on first use.
            try:
                sam_model = getattr(_sam, "model", None)
                if sam_model is not None and not hasattr(sam_model, "warmup"):
                    setattr(sam_model, "warmup", lambda *args, **kwargs: None)
            except Exception:
                pass
            log_action("viz_sam_load", "sam_ready", settings.cv_sam_weights)
        except Exception as e:
            _sam_failed = True
            log_action("viz_sam_load_error", "error", str(e))
            _sam = None

def _ensure_encoder() -> None:
    """Load the DINOv3 encoder (.pth) into the host process.

    Used by LocalBackend. ModalBackend has no encoder locally — the host
    process only needs the gallery in that case.
    """
    global _clf, _clf_loaded_checkpoint_path, _clf_loaded_checkpoint_sha256
    _ensure_device_only()
    if _clf is not None:
        return
    with _clf_lock:
        if _clf is not None:
            return
        try:
            import torch

            checkpoint_path = Path(settings.cv_encoder_weights).resolve()
            hasher = hashlib.sha256()
            with checkpoint_path.open("rb") as checkpoint_stream:
                for block in iter(lambda: checkpoint_stream.read(1024 * 1024), b""):
                    hasher.update(block)
            encoder = _dinov3_wrapper_class()()
            try:
                state = torch.load(checkpoint_path, map_location=_device, weights_only=True)
            except Exception:
                state = torch.load(checkpoint_path, map_location=_device)
            encoder.load_state_dict(state, strict=True)
            encoder.to(_device).eval()
            _clf = encoder
            _clf_loaded_checkpoint_path = str(checkpoint_path)
            _clf_loaded_checkpoint_sha256 = hasher.hexdigest()
            log_action("viz_encoder_load_info", "encoder_ready", str(settings.cv_encoder_weights))
        except Exception as e:
            log_action("viz_encoder_load_error", f"type={type(e).__name__}", str(e))
            _clf = None
            _clf_loaded_checkpoint_path = None
            _clf_loaded_checkpoint_sha256 = None


def _compute_gallery_file_signature(path_str: str) -> str:
    """Return a cheap path+mtime+size signature for a gallery file on disk."""
    target = str(path_str or "").strip()
    if not target:
        return ""
    try:
        st = Path(target).stat()
        return f"{target}:{int(st.st_mtime_ns)}:{int(st.st_size)}"
    except Exception:
        return target


def gallery_version_token() -> str:
    """Return a cheap in-memory version token for the active gallery."""
    target = str(getattr(settings, "cv_gallery_path", "") or "").strip()
    snap = _current_gallery_snapshot()
    return f"v{int(_gallery_version_seq)}:{target}:{_gallery_loaded_signature}:{len(snap.names)}"


def _load_gallery_snapshot(path: Optional[str] = None) -> Tuple[_GallerySnapshot, str]:
    """Read and build a complete immutable gallery snapshot without acquiring locks."""
    target = str(path if path else (settings.cv_gallery_path or "")).strip()
    target_path = Path(target)
    if target and (not target_path.exists() or target_path.stat().st_size == 0):
        fallback = _find_latest_local_gallery()
        if fallback and str(fallback) != target:
            target = str(fallback)
            target_path = Path(target)
    if not target_path.exists() or target_path.stat().st_size == 0:
        raise RuntimeError(f"Gallery file is missing or empty: {target}. Please run a gallery retrain.")
    from . import gallery_file

    gal_data = gallery_file.read_gallery(target)
    emb = _l2_normalize(gal_data["emb"])
    idx_to_class = gal_data.get("idx_to_class") or {v: k for k, v in gal_data["class_to_idx"].items()}
    names = [idx_to_class[int(i)] for i in gal_data["label"]]
    raw_paths = gal_data.get("path") or []
    raw_records = gal_data.get("records") or []
    records, paths = _build_gallery_runtime_metadata(names, raw_paths, raw_records)
    cat_indices = _build_gallery_cat_indices(emb, names)
    snapshot = _make_gallery_snapshot(
        emb=emb,
        names=names,
        paths=paths,
        records=records,
        cat_indices=cat_indices,
    )
    return snapshot, str(target)


def _ensure_gallery() -> None:
    """Load the DINOv3 gallery (.pt) into the host process.

    Always local regardless of CV backend. The matmul against this gallery is
    cheap CPU work and the data is what gets re-published by gallery retrain.
    """
    global _gallery_version_seq, _gallery_loaded_signature
    #No device needed: the gallery and its scoring are numpy. Local
    #model paths set the device themselves, in _ensure_encoder.
    if _current_gallery_snapshot().emb is not None:
        return
    with _gallery_lock:
        if _current_gallery_snapshot().emb is not None:
            return
        try:
            snapshot, gallery_target = _load_gallery_snapshot()
            settings.cv_gallery_path = str(gallery_target)
            _publish_gallery_snapshot(snapshot)
            _gallery_version_seq += 1
            _gallery_loaded_signature = _compute_gallery_file_signature(gallery_target)
            log_action("viz_gallery_load_info", "gallery_ready", f"cats={len(set(snapshot.names))}; gallery={gallery_target}")
        except Exception as e:
            log_action("viz_gallery_load_error", f"type={type(e).__name__}", str(e))


def _ensure_classifier() -> None:
    """Load encoder + gallery. Back-compat composite for existing callers."""
    _ensure_encoder()
    _ensure_gallery()

#---------- Image Processing Helpers ----------
def _max_dim_target(w: int, h: int, m: int) -> Optional[Tuple[int, int]]:
    """Target size for an image whose long edge exceeds m, else None."""
    if not m or (w <= m and h <= m):
        return None
    if w > h:
        return (int(m), max(1, int(h * (m / w))))
    return (max(1, int(w * (m / h))), int(m))


def _enforce_max_dim(img: Image.Image) -> Image.Image:
    """Scale an oversized image down to cv_max_image_dim.

    This used to call img.draft() on an image _open_rgb_image had already
    decoded, and draft() does nothing once the pixels are loaded -- so the limit
    never applied to anything. 1433 of our photos exceed it, the largest being
    16320x12240, which decodes to 764MB in one allocation. Resizing here is the
    fallback that always works; _open_rgb_image drafts first so the full decode
    never happens for JPEGs in the first place.
    """
    m = int(settings.cv_max_image_dim or 0)
    target = _max_dim_target(int(img.size[0]), int(img.size[1]), m)
    if target is None:
        return img
    return img.resize(target, resample=Image.Resampling.BILINEAR)

def _expand_box(x1: float, y1: float, x2: float, y2: float, pad_pct: float, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    w, h = x2 - x1, y2 - y1
    pw, ph = w * pad_pct, h * pad_pct
    return (
        max(0, x1 - pw),
        max(0, y1 - ph),
        min(img_w, x2 + pw),
        min(img_h, y2 + ph)
    )

def _prep_tensor(pil: Image.Image) -> "Tensor":
    #torchvision pulls torch in, which is correct here: this only runs when the
    #local backend is about to do an encoder forward pass.
    from torchvision.transforms import Compose, Resize, ToTensor, Normalize
    size = settings.cv_clf_imgsz
    tfm = Compose([
        Resize((size, size)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return tfm(pil)


def _rerank_variant_crops(
    crop: Image.Image,
    *,
    include_base: bool = True,
) -> List[Image.Image]:
    """Build rotation + optional mirror variants of a crop as PIL images.

    Returning PIL (not tensors) lets the backend own preprocessing — required
    so ModalBackend can ship JPEG bytes rather than raw normalized tensors.
    When ``include_base`` is False, the unmirrored 0-degree crop is omitted so
    callers that already embedded the base crop do not encode and send it twice.
    """
    variants: List[Image.Image] = []
    for angle in _RERANK_ANGLES:
        is_zero = abs(float(angle)) < 1e-6
        if is_zero:
            rotated = crop
        else:
            try:
                rotated = crop.rotate(
                    float(angle),
                    resample=Image.Resampling.BICUBIC,
                    expand=False,
                    fillcolor=(0, 0, 0),
                )
            except Exception:
                rotated = crop.rotate(float(angle), expand=False)
        if include_base or not is_zero:
            variants.append(rotated)
        if _RERANK_HFLIP:
            variants.append(ImageOps.mirror(rotated))
    return variants


def _embed_crops_batched(
    crops: List[Image.Image],
    *,
    batch_size: Optional[int] = None,
) -> np.ndarray:
    """Embed PIL crops in one backend RPC, chunking only above the GPU batch cap."""
    from .backend import get_backend

    if not crops:
        return np.zeros((0, 512), dtype=np.float32)

    backend = get_backend()
    limit = max(1, int(batch_size if batch_size is not None else _RERANK_EMBED_BATCH_SIZE))
    if len(crops) <= limit:
        return _as_embeddings(backend.embed_crops(crops))

    out: List[np.ndarray] = []
    for i in range(0, len(crops), limit):
        chunk = crops[i:i + limit]
        try:
            out.append(_as_embeddings(backend.embed_crops(chunk)))
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            _empty_cuda_cache()
            for c in chunk:
                out.append(_as_embeddings(backend.embed_crops([c])))
    return np.concatenate(out, axis=0) if out else np.zeros((0, 512), dtype=np.float32)


def _rerank_scores_from_embeddings(
    rerank_embs: np.ndarray,
    candidate_names: List[str],
    base_scores: Optional[dict[str, float]] = None,
    *,
    gallery: Optional[_GallerySnapshot] = None,
) -> dict[str, float]:
    """Return max similarity per candidate cat across base_conf and precomputed variant embeddings."""
    if not candidate_names:
        return {}
    snap = gallery if gallery is not None else _current_gallery_snapshot()
    if snap.emb is None:
        return {}

    q = _as_embeddings(rerank_embs)
    has_variants = q.ndim == 2 and q.shape[0] > 0

    out: dict[str, float] = {}
    for name in candidate_names:
        best: Optional[float] = None
        if base_scores is not None and name in base_scores:
            best = float(base_scores[name])
        if has_variants:
            idxs = snap.cat_indices.get(name)
            if idxs is not None and idxs.size > 0:
                sim = q @ snap.emb[idxs].T
                variant_max = float(sim.max())
                best = variant_max if best is None else max(best, variant_max)
        if best is not None:
            out[name] = best
    return out


def _rerank_scores_for_crop(
    crop: Image.Image,
    candidate_names: List[str],
    *,
    gallery: Optional[_GallerySnapshot] = None,
) -> dict[str, float]:
    """Return max similarity per candidate cat across rotation variants."""
    if not candidate_names:
        return {}
    snap = gallery if gallery is not None else _current_gallery_snapshot()
    if snap.emb is None:
        return {}

    variants = _rerank_variant_crops(crop)
    if not variants:
        return {}

    from .backend import get_backend
    q = _as_embeddings(get_backend().embed_crops(variants))

    out: dict[str, float] = {}
    for name in candidate_names:
        idxs = snap.cat_indices.get(name)
        if idxs is None or idxs.size == 0:
            continue
        sim = q @ snap.emb[idxs].T
        out[name] = float(sim.max())
    return out

def _get_gallery_root_hints() -> List[Path]:
    """Return cached local roots to resolve gallery paths from training runs."""
    global _gallery_root_hints
    if _gallery_root_hints is not None:
        return _gallery_root_hints
    roots: List[Path] = []
    env_root = os.getenv("CV_GALLERY_LOCAL_ROOT", "").strip()
    if env_root:
        p = Path(env_root)
        if p.exists():
            roots.append(p)
    # Common local training data location used by the legacy classifier tool
    docs_root = (
        Path.home()
        / "Documents"
        / "TomCat VI Training"
        / "ClassifierModelTraining"
        / "ClassifierTrainingData"
        / "sortedPics"
        / "HITL_Crops"
    )
    if docs_root.exists():
        roots.append(docs_root)
    _gallery_root_hints = roots
    return roots

def _slug_text(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(text or "").lower()).strip("-")
    return s or "cat"

def _parse_gallery_crop_uri(path: str) -> Tuple[str, str]:
    raw = str(path or "").strip()
    lower = raw.lower()
    if not (lower.startswith("sheet://") or lower.startswith("crop://")):
        return "", ""
    body = raw.split("://", 1)[1]
    if ":" in body:
        crop_id, cat_name = body.split(":", 1)
    else:
        crop_id, cat_name = body, ""
    return str(crop_id).strip(), str(cat_name).strip()


def _coerce_gallery_int(value: Any) -> Optional[int]:
    try:
        parsed = int(value)
    except Exception:
        return None
    return parsed if parsed > 0 else None


def _gallery_record_from_legacy_path(cat_name: str, path: str) -> dict[str, Any]:
    raw_path = str(path or "").strip()
    crop_id, cat_from_uri = _parse_gallery_crop_uri(raw_path)
    serial, crop_num = _parse_serial_crop_from_path(raw_path)
    name = str(cat_name or cat_from_uri or "").strip()
    if not raw_path and crop_id and name:
        raw_path = f"crop://{crop_id}:{name}"
    return {
        "cat_name": name,
        "serial": serial,
        "crop": crop_num,
        "crop_id": str(crop_id or "").strip(),
        "path": raw_path,
        "source": "legacy_path",
    }


def _normalize_gallery_record(
    raw_record: Any,
    *,
    fallback_name: str = "",
    fallback_path: str = "",
) -> dict[str, Any]:
    record = _gallery_record_from_legacy_path(str(fallback_name or ""), str(fallback_path or ""))
    if not isinstance(raw_record, dict):
        return record

    cat_name = str(
        raw_record.get("cat_name")
        or raw_record.get("name")
        or record.get("cat_name")
        or ""
    ).strip()
    crop_id = str(
        raw_record.get("crop_id")
        or raw_record.get("id")
        or record.get("crop_id")
        or ""
    ).strip()
    path = str(
        raw_record.get("path")
        or raw_record.get("gallery_path")
        or raw_record.get("crop_uri")
        or record.get("path")
        or ""
    ).strip()
    if not path and crop_id and cat_name:
        path = f"crop://{crop_id}:{cat_name}"

    serial = _coerce_gallery_int(raw_record.get("serial"))
    crop_num = _coerce_gallery_int(raw_record.get("crop"))
    if serial is None or crop_num is None:
        legacy = _gallery_record_from_legacy_path(cat_name, path)
        if serial is None:
            serial = _coerce_gallery_int(legacy.get("serial"))
        if crop_num is None:
            crop_num = _coerce_gallery_int(legacy.get("crop"))
        if not crop_id:
            crop_id = str(legacy.get("crop_id") or "").strip()

    source = str(raw_record.get("source") or record.get("source") or "").strip()
    return {
        "cat_name": cat_name,
        "serial": serial,
        "crop": crop_num,
        "crop_id": crop_id,
        "path": path,
        "source": source,
    }


def _build_gallery_runtime_metadata(
    names: List[str],
    raw_paths: Any,
    raw_records: Any,
) -> Tuple[List[dict[str, Any]], List[str]]:
    paths_in: List[str] = []
    if isinstance(raw_paths, (list, tuple)):
        paths_in = [str(p or "") for p in raw_paths]

    records_in: List[Any] = list(raw_records) if isinstance(raw_records, (list, tuple)) else []
    use_records = len(records_in) == len(names)

    records: List[dict[str, Any]] = []
    paths: List[str] = []
    for idx, name in enumerate(names):
        fallback_path = paths_in[idx] if idx < len(paths_in) else ""
        raw_record = records_in[idx] if use_records else None
        record = _normalize_gallery_record(
            raw_record,
            fallback_name=str(name or ""),
            fallback_path=fallback_path,
        )
        records.append(record)
        paths.append(str(record.get("path") or fallback_path or ""))
    return records, paths


def _gallery_record_for_index(
    abs_idx: int,
    *,
    gallery: Optional[_GallerySnapshot] = None,
) -> dict[str, Any]:
    snap = gallery if gallery is not None else _current_gallery_snapshot()
    if 0 <= int(abs_idx) < len(snap.records):
        rec = snap.records[int(abs_idx)]
        if isinstance(rec, dict):
            return rec
    fallback_path = snap.paths[int(abs_idx)] if 0 <= int(abs_idx) < len(snap.paths) else ""
    fallback_name = snap.names[int(abs_idx)] if 0 <= int(abs_idx) < len(snap.names) else ""
    return _normalize_gallery_record(None, fallback_name=fallback_name, fallback_path=fallback_path)

def _get_gallery_crop_roots() -> List[Path]:
    """Return candidate local crop roots for resolving gallery crop URIs."""
    global _gallery_crop_roots
    if _gallery_crop_roots is not None:
        return _gallery_crop_roots
    roots: List[Path] = []
    active = Path("cache") / "gallery_retrain" / "active_crops"
    if active.exists():
        roots.append(active)
    work = Path("cache") / "gallery_retrain" / "work"
    if work.exists():
        runs = sorted(
            [p for p in work.iterdir() if p.is_dir()],
            key=lambda p: p.name,
            reverse=True,
        )
        for run in runs[:4]:
            crops = run / "crops"
            if crops.exists():
                roots.append(crops)
    _gallery_crop_roots = roots
    return roots

def _resolve_gallery_path(path: str) -> str:
    """Map gallery paths saved in training to local filesystem paths."""
    if not path:
        return path
    cached = _resolved_gallery_path_cache.get(path)
    if cached:
        return cached
    resolved = path
    crop_id, cat_name = _parse_gallery_crop_uri(path)
    if crop_id:
        slug = _slug_text(cat_name)
        for root in _get_gallery_crop_roots():
            # Current updater layout: <root>/<cat_slug>/<crop_id>.jpg
            candidate = root / slug / f"{crop_id}.jpg"
            if candidate.exists():
                resolved = str(candidate)
                _resolved_gallery_path_cache[path] = resolved
                return resolved
            # Back-compat for non-slugged cat folders.
            if cat_name:
                legacy = root / cat_name / f"{crop_id}.jpg"
                if legacy.exists():
                    resolved = str(legacy)
                    _resolved_gallery_path_cache[path] = resolved
                    return resolved
    try:
        if os.path.exists(path):
            resolved = path
            _resolved_gallery_path_cache[path] = resolved
            return resolved
    except Exception:
        pass
    # Typical Colab root
    if path.startswith("/content/"):
        if "/content/reid_data/" in path:
            suffix = path.split("/content/reid_data/", 1)[1]
        else:
            suffix = path.split("/content/", 1)[1]
        for root in _get_gallery_root_hints():
            candidate = root / suffix.replace("/", os.sep)
            if candidate.exists():
                resolved = str(candidate)
                _resolved_gallery_path_cache[path] = resolved
                return resolved
    _resolved_gallery_path_cache[path] = resolved
    return resolved

def _thumb_b64(path: str, size: int = 96) -> Optional[str]:
    """Load an image, generate a small JPEG thumbnail, and return base64."""
    cache_key = (str(path), int(size))
    cached = _thumb_cache.get(cache_key)
    if cached:
        return cached
    try:
        resolved = _resolve_gallery_path(path)
        img = _open_rgb_image(resolved)
        img.thumbnail((size, size))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        out = base64.b64encode(buf.getvalue()).decode("ascii")
        _thumb_cache[cache_key] = out
        if len(_thumb_cache) > _thumb_cache_max:
            # Drop the oldest inserted key (dict preserves insertion order in Py3.7+).
            old_key = next(iter(_thumb_cache))
            _thumb_cache.pop(old_key, None)
        return out
    except Exception:
        return None

def _thumb_b64_from_pil(img: Image.Image, size: int = 96) -> Optional[str]:
    """Generate a small JPEG thumbnail from a PIL image and return base64."""
    try:
        thumb = img.copy()
        thumb.thumbnail((size, size))
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


_PIL_MAX_PIXELS = 500_000_000
#Set once, process-wide: this is a global, and mutating it per-open raced
#every other thread that was decoding at the same time.
Image.MAX_IMAGE_PIXELS = _PIL_MAX_PIXELS

#---------- Identify profiling ----------
#
#This log line is the only measurement of where identify time goes. It used to
#fire only when a call took five seconds or more, which answers "how bad is the
#bad case" and nothing else: with no record of the ordinary calls there is no
#median to compare against, and no way to tell a fix from a quiet afternoon.
#
#So slow calls are still always logged, and a fixed fraction of the rest is
#logged too. The sample is every Nth call rather than a coin flip, so a slow
#hour and a quiet one are represented in proportion and the rate is exact at
#low volume -- a 1-in-10 coin flip can easily produce nothing across thirty
#calls, which is a normal day here.
_PROFILE_SLOW_MS = max(0.0, float(os.getenv("LABELER_PROFILE_SLOW_MS", "5000") or "5000"))
_PROFILE_REFS_SLOW_MS = max(0.0, float(os.getenv("LABELER_PROFILE_REFS_SLOW_MS", "1500") or "1500"))
#1 logs everything, 10 logs a tenth, 0 disables sampling and keeps slow-only.
_PROFILE_SAMPLE_EVERY = max(0, int(os.getenv("LABELER_PROFILE_SAMPLE_EVERY", "10") or "10"))
_profile_counter = 0
_profile_counter_lock = threading.Lock()


def _profile_reason(
    total_ms: float,
    ref_gallery_ms: float,
    trace_tag: Optional[str],
) -> str:
    """Why this call should be profiled, or "" to skip it.

    The reason goes in the log line: a median over "slow calls only" means
    something quite different from a median over a fair sample, and six months
    from now nobody will remember which this was.
    """
    global _profile_counter
    if trace_tag:
        return "traced"
    if _PROFILE_SLOW_MS and total_ms >= _PROFILE_SLOW_MS:
        return "slow"
    if _PROFILE_REFS_SLOW_MS and ref_gallery_ms >= _PROFILE_REFS_SLOW_MS:
        return "slow_refs"
    if _PROFILE_SAMPLE_EVERY <= 0:
        return ""
    #identify runs in a worker thread, so the counter needs the lock for
    #"every Nth" to mean that.
    with _profile_counter_lock:
        _profile_counter += 1
        due = (_profile_counter % _PROFILE_SAMPLE_EVERY) == 0
    return "sampled" if due else ""


#EXIF tag 0x0112. 1 means "already upright"; absent means the same.
_EXIF_ORIENTATION_TAG = 0x0112


def _has_exif_orientation(img: Image.Image) -> bool:
    """Whether this image carries a rotation ImageOps.exif_transpose would apply.

    exif_transpose copies the image whatever the answer, so asking first is
    what makes skipping it worthwhile.
    """
    try:
        value = int(img.getexif().get(_EXIF_ORIENTATION_TAG, 1) or 1)
    except Exception:
        return False
    return value in (2, 3, 4, 5, 6, 7, 8)


def _open_rgb_image(source: Any) -> Image.Image:
    """Open an image and normalize EXIF orientation before RGB conversion.

    Image.MAX_IMAGE_PIXELS is process-global. Raising and restoring it around the
    open, from worker threads, meant the decompression-bomb guard was effectively
    off for whatever else happened to be decoding at the same time -- and back on
    at the wrong moment for this one. Set it once at import instead.
    """
    img = Image.open(source)
    #Ask the JPEG decoder for a reduced DCT scale before anything loads. draft()
    #picks the smallest scale that still covers the target, so this bounds the
    #decode; _enforce_max_dim finishes the job exactly for callers that need it.
    try:
        target = _max_dim_target(int(img.size[0]), int(img.size[1]), int(settings.cv_max_image_dim or 0))
        if target is not None:
            img.draft(None, target)
    except Exception:
        pass
    #Both of the next two return a new image even when they change nothing, and
    #the club's photos are 12 megapixels -- 36MB copied, twice, for a rotation
    #that is not there and a mode that is already RGB. Measured across ten real
    #photos this is 91.5ms -> 63.2ms per decode, and two fewer full-size
    #allocations on a box that OOM-kills.
    if _has_exif_orientation(img):
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass
    if img.mode != "RGB":
        return img.convert("RGB")
    #convert() would have decoded as a side effect; nothing else here does.
    img.load()
    return img


@contextlib.contextmanager
def _budgeted_rgb_image(
    image_bytes: bytes,
    *,
    enforce_max_dim: bool = True,
    include_numpy_copy: bool = False,
    crop_boxes=None,
) -> Iterator[Image.Image]:
    """Reserve decoded-image memory from image_budget.BUDGET, open RGB frame, and close on exit."""
    from ..services import image_budget

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            src_w, src_h = probe.size
            can_draft = probe.format == "JPEG"
    except Exception:
        src_w, src_h = 0, 0
        can_draft = False
    max_edge = int(getattr(settings, "cv_max_image_dim", 0) or 0)
    cost = image_budget.estimate_decode_bytes(src_w, src_h, max_edge=max_edge if can_draft else 0)
    # Admit the frame and all padded crops together, before allocating pixels.
    # Allow rounding at both edges and either EXIF orientation.
    if crop_boxes:
        width, height = _max_dim_target(src_w, src_h, max_edge) or (src_w, src_h)
        scale = 1 + 2 * max(0.0, float(settings.cv_pad_pct))
        for box in crop_boxes:
            try:
                _, _, bw, bh = map(float, box)
            except (ValueError, TypeError):
                continue
            if bw > 0 and bh > 0:
                cost += max(image_budget.estimate_decode_bytes(
                    math.ceil(min(1.0, bw * scale) * w) + 2,
                    math.ceil(min(1.0, bh * scale) * h) + 2,
                ) for w, h in ((width, height), (height, width)))
    if include_numpy_copy:
        #Account for both the PIL frame and the full RGB numpy array copy in one
        #reservation so concurrent workers cannot deadlock waiting on a second reserve().
        cost = int(cost * 2)

    img: Optional[Image.Image] = None
    with image_budget.BUDGET.reserve(cost):
        try:
            opened = _open_rgb_image(io.BytesIO(image_bytes))
            img = opened
            if enforce_max_dim:
                resized = _enforce_max_dim(opened)
                if resized is not opened:
                    try:
                        opened.close()
                    except Exception:
                        pass
                    img = resized
            yield img
        finally:
            if img is not None:
                try:
                    img.close()
                except Exception:
                    pass

def _make_collage(crops: List[Image.Image]) -> Image.Image:
    """Combine multiple crops into a single grid image."""
    if not crops: return Image.new('RGB', (100, 100), color='gray')
    if len(crops) == 1: return crops[0]
    
    count = len(crops)
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    
    w, h = crops[0].size
    grid = Image.new('RGB', (cols * w, rows * h), color='white')
    
    for i, c in enumerate(crops):
        c_resized = c.resize((w, h))
        x = (i % cols) * w
        y = (i // cols) * h
        grid.paste(c_resized, (x, y))
        
    return grid

#---------- Core Logic ----------
def _run_yolo(img: Image.Image, *, raw_bytes: Optional[bytes] = None) -> List[Det]:
    from .backend import ModalBackend, get_backend

    backend = get_backend()
    if raw_bytes is not None and isinstance(backend, ModalBackend):
        return backend.detect(img, raw_bytes=raw_bytes)
    return backend.detect(img)


def _embed_batch(batch: "Tensor") -> "Tensor":
    """Run DINOv3 encoder forward on a preprocessed batch via the active backend."""
    from .backend import get_backend
    return get_backend().embed_tensors(batch)

def detect(image_bytes: bytes, *, include_boxed_image: bool = True) -> IdentifyResult:
    """Run detection only and return the boxed image."""
    with _budgeted_rgb_image(image_bytes) as img:
        image_size = (int(img.size[0]), int(img.size[1]))
        dets = _run_yolo(img, raw_bytes=image_bytes)
        boxed_jpeg = b""
        if include_boxed_image:
            annotated = _draw_boxes(img.copy(), dets)
            try:
                buf = io.BytesIO()
                annotated.save(buf, format="JPEG")
                boxed_jpeg = buf.getvalue()
            finally:
                try:
                    annotated.close()
                except Exception:
                    pass
    results = [{"box": d.xyxy, "conf": d.conf} for d in dets]
    return IdentifyResult(boxed_jpeg=boxed_jpeg, results=results, image_size=image_size)

def crop(image_bytes: bytes) -> IdentifyResult:
    """Run detection and return individual cropped cats plus a collage summary."""
    img = _open_rgb_image(io.BytesIO(image_bytes))
    img = _enforce_max_dim(img)
    dets = _run_yolo(img)
    
    crops = []
    results = []
    crop_jpegs: List[bytes] = []
    if dets:
        for d in dets:
            x1, y1, x2, y2 = d.xyxy
            cx1, cy1, cx2, cy2 = _expand_box(x1, y1, x2, y2, settings.cv_pad_pct, *img.size)
            crop_img = img.crop((cx1, cy1, cx2, cy2))
            crops.append(crop_img)
            results.append({"box": d.xyxy})
            buf = io.BytesIO()
            crop_img.save(buf, format="JPEG")
            crop_jpegs.append(buf.getvalue())
        final_img = _make_collage(crops)
    else:
        final_img = img

    buf = io.BytesIO()
    final_img.save(buf, format="JPEG")
    return IdentifyResult(boxed_jpeg=buf.getvalue(), results=results, crops=crop_jpegs)

def identify(image_bytes: bytes) -> IdentifyResult:
    """Run detection then 512D similarity search for identification."""
    from .backend import get_backend
    backend = get_backend()

    img = _open_rgb_image(io.BytesIO(image_bytes))
    img = _enforce_max_dim(img)

    # Gallery always stays local; encoder loads in LocalBackend.detect_and_embed.
    _ensure_gallery()
    gallery = _current_gallery_snapshot()

    # Re-encode the (possibly resized) image so the backend boundary is bytes,
    # not a PIL handle. JPEG quality 92 keeps detection/embedding fidelity high.
    enc_buf = io.BytesIO()
    img.save(enc_buf, format="JPEG", quality=92)
    backend_image_bytes = enc_buf.getvalue()

    backend_kwargs = dict(
        conf=float(settings.cv_conf or _DEFAULT_CONF),
        detect_imgsz=int(settings.cv_detect_imgsz),
        pad_pct=float(settings.cv_pad_pct),
    )
    if settings.cv_research_appearance_descriptions:
        try:
            backend_result = backend.detect_and_embed(
                backend_image_bytes,
                **backend_kwargs,
                include_backbone_features=True,
            )
        except TypeError as exc:
            # A custom/older backend may not implement the optional research
            # feature field. Retry its original call and omit descriptions.
            if "include_backbone_features" not in str(exc):
                raise
            backend_result = backend.detect_and_embed(backend_image_bytes, **backend_kwargs)
    else:
        backend_result = backend.detect_and_embed(backend_image_bytes, **backend_kwargs)
    detections = list(backend_result.get("detections") or [])
    appearance_descriptions: List[dict] = []

    if settings.cv_research_appearance_descriptions:
        feature_contract = backend_result.get("feature_contract")
        if isinstance(feature_contract, dict):
            models = _get_research_appearance_models()
            if models is not None:
                from .appearance_description import describe_backbone_features

                for i, detection in enumerate(detections):
                    features = detection.get("backbone_features")
                    if features is None:
                        continue
                    try:
                        scored = describe_backbone_features(
                            features,
                            models,
                            encoder_revision=feature_contract.get("encoder_revision"),
                            weight_sha256=feature_contract.get("weight_sha256"),
                            feature_space=feature_contract.get("feature_space"),
                            feature_stage=feature_contract.get("feature_stage"),
                            input_region=feature_contract.get("input_region"),
                            preprocessing=feature_contract.get("preprocessing"),
                        )
                    except Exception as exc:
                        # Feature-stage or checkpoint mismatch abstains from
                        # descriptions while leaving identity results intact.
                        log_action(
                            "appearance_description_abstain",
                            f"detection={i + 1} type={type(exc).__name__}",
                            str(exc)[:300],
                        )
                        continue
                    if scored.get("description"):
                        appearance_descriptions.append({
                            "index": i + 1,
                            "description": str(scored["description"]),
                            "experimental": True,
                            "research_only": True,
                            "actual_ID_explanation": False,
                        })

    # Reconstruct Det objects for annotation drawing.
    dets = [Det(tuple(d["box"]), float(d["conf"])) for d in detections]
    annotated = _draw_boxes(img.copy(), dets)
    results = []

    if gallery.emb is not None and detections:
        tile_crops: List[Image.Image] = []
        boxes: List[Tuple[int, int, int, int]] = []
        emb_list: List[List[float]] = []
        for d in detections:
            cx1, cy1, cx2, cy2 = d["crop_box"]
            tile_crops.append(img.crop((cx1, cy1, cx2, cy2)))
            boxes.append((int(cx1), int(cy1), int(cx2), int(cy2)))
            emb_list.append(d["embedding"])

        query_embs = _as_embeddings(emb_list)
        similarities = query_embs @ gallery.emb.T

        # Batch all non-zero (and mirrored, if enabled) rerank variants across
        # detections into at most one embed_crops RPC instead of N sequential calls.
        variant_crops: List[Image.Image] = []
        variant_slices: List[Tuple[int, int]] = []
        try:
            if bool(_RERANK_ENABLED):
                for crop in tile_crops:
                    variants = _rerank_variant_crops(crop, include_base=False)
                    start = len(variant_crops)
                    variant_crops.extend(variants)
                    variant_slices.append((start, len(variant_crops)))
                emb_dim = int(query_embs.shape[1]) if query_embs.ndim == 2 else 512
                all_variant_embs = (
                    _embed_crops_batched(variant_crops)
                    if variant_crops
                    else np.zeros((0, emb_dim), dtype=np.float32)
                )
            else:
                all_variant_embs = None

            candidate_rows_by_crop = [
                _rank_unique_candidates_for_similarity(
                    similarities[i],
                    crop=None,
                    rerank=True,
                    rerank_embs=(
                        all_variant_embs[variant_slices[i][0]:variant_slices[i][1]]
                        if all_variant_embs is not None and i < len(variant_slices)
                        else None
                    ),
                    gallery=gallery,
                )
                for i in range(len(detections))
            ]
        finally:
            for crop in variant_crops:
                try:
                    crop.close()
                except Exception:
                    pass
            variant_crops.clear()
            for crop in tile_crops:
                try:
                    crop.close()
                except Exception:
                    pass
            tile_crops.clear()
        candidate_rows_by_crop = _apply_identify_station_prior(candidate_rows_by_crop)
        assigned_names = _assign_unique_cat_names(candidate_rows_by_crop)

        for i in range(len(detections)):
            taken_elsewhere = {
                str(name).strip()
                for idx, name in enumerate(assigned_names)
                if idx != i and str(name or "").strip()
            }
            visible_rows = _visible_unique_candidate_rows(
                candidate_rows_by_crop[i],
                assigned_name=assigned_names[i] if i < len(assigned_names) else None,
                taken_elsewhere=taken_elsewhere,
            )
            top_candidates = [
                (name, _clamp_confidence_score(score))
                for name, score, _ in visible_rows[:5]
                if str(name or "").strip()
            ]
            if not top_candidates:
                continue
            best_name, best_conf = top_candidates[0]
            results.append({
                "index": i + 1,
                "name": best_name,
                "conf": best_conf,
                "box": boxes[i],
                "top5": top_candidates,
            })

    buf = io.BytesIO()
    annotated.save(buf, format="JPEG")
    return IdentifyResult(
        boxed_jpeg=buf.getvalue(),
        results=results,
        appearance_descriptions=appearance_descriptions,
    )


def _get_research_appearance_models() -> Optional[dict[str, Any]]:
    """Load the frozen research heads lazily; disabled by default in config."""
    global _appearance_models, _appearance_models_load_failed
    if _appearance_models is not None or _appearance_models_load_failed:
        return _appearance_models
    with _appearance_models_lock:
        if _appearance_models is not None or _appearance_models_load_failed:
            return _appearance_models
        try:
            from .appearance_description import load_appearance_description_models

            repo_root = Path(__file__).resolve().parents[2]

            def configured_path(value: str) -> Path:
                path = Path(value).expanduser()
                return path if path.is_absolute() else repo_root / path

            _appearance_models = load_appearance_description_models(
                configured_path(settings.cv_research_appearance_head),
                configured_path(settings.cv_research_appearance_policy),
                configured_path(settings.cv_research_assessability_gate),
                configured_path(settings.cv_research_assessability_policy),
            )
        except Exception as exc:
            _appearance_models_load_failed = True
            log_action(
                "appearance_description_unavailable",
                f"type={type(exc).__name__}",
                str(exc)[:300],
            )
        return _appearance_models

def _gallery_refs_for_candidate(
    *,
    cat_name: str,
    sims: np.ndarray,
    refs_per: int,
    thumb_size: int,
    include_thumb: bool = True,
    search_pool: Optional[int] = None,
    gallery: Optional[_GallerySnapshot] = None,
) -> List[dict]:
    """Return top-k gallery refs (serial/crop metadata, optionally with thumbs)."""
    snap = gallery if gallery is not None else _current_gallery_snapshot()
    idxs = snap.cat_indices.get(cat_name)
    if idxs is None or idxs.size == 0:
        return []
    k_target = max(0, int(refs_per or 0))
    if k_target <= 0:
        return []
    try:
        sims = np.asarray(sims).reshape(-1)
        cat_sims = sims[idxs]
        pool_target = max(k_target, int(search_pool or _LABELER_REF_SEARCH_POOL))
        pool_k = min(pool_target, int(cat_sims.size))
        if pool_k <= 0:
            return []
        top_values_arr, top_indices_arr = _topk_desc(cat_sims, pool_k)
    except Exception:
        return []

    out: List[dict] = []
    seen_sc: set[Tuple[Optional[int], Optional[int]]] = set()
    seen_thumb: set[str] = set()
    seen_path: set[str] = set()
    top_indices = [int(x) for x in top_indices_arr.tolist()]
    top_values = [float(x) for x in top_values_arr.tolist()]
    for pos, rel in enumerate(top_indices):
        try:
            abs_idx = int(idxs[rel].item())
        except Exception:
            continue
        if abs_idx < 0:
            continue
        rec = _gallery_record_for_index(abs_idx, gallery=snap)
        gpath = str(rec.get("path") or "")
        serial = _coerce_gallery_int(rec.get("serial"))
        crop_num = _coerce_gallery_int(rec.get("crop"))
        thumb = ""
        if include_thumb:
            thumb = (_thumb_b64(gpath, size=thumb_size) or "") if gpath else ""
            # If local thumb extraction fails but serial/crop metadata is known,
            # still keep this ref so downstream can serve it via ref_crop URL.
            if not thumb and (serial is None or crop_num is None):
                continue
        sc_key = (serial, crop_num)
        if serial is not None and crop_num is not None and sc_key in seen_sc:
            continue
        if include_thumb and thumb in seen_thumb:
            continue
        if (serial is None or crop_num is None) and gpath in seen_path:
            continue
        seen_sc.add(sc_key)
        if include_thumb and thumb:
            seen_thumb.add(thumb)
        if serial is None or crop_num is None:
            seen_path.add(gpath)
        row = {"serial": serial, "crop": crop_num}
        if pos < len(top_values):
            row["sim"] = float(top_values[pos])
        if include_thumb and thumb:
            row["img"] = thumb
        out.append(row)
        if len(out) >= k_target:
            break
    return out


def _merge_query_specific_refs(
    gallery_refs: List[dict],
    local_thumb_refs: List[dict],
    refs_per: int,
) -> List[dict]:
    """Keep DINO-ranked refs, but hydrate them with warmed local thumbs when possible."""
    target = max(0, int(refs_per or 0))
    if target <= 0:
        return []

    thumb_by_sc: dict[Tuple[int, int], dict] = {}
    for ref in local_thumb_refs or []:
        if not isinstance(ref, dict):
            continue
        try:
            serial = int(ref.get("serial"))
            crop_num = int(ref.get("crop"))
        except Exception:
            continue
        if serial <= 0 or crop_num <= 0:
            continue
        thumb_by_sc[(serial, crop_num)] = ref

    merged: List[dict] = []
    seen_sc: set[Tuple[int, int]] = set()
    seen_thumb: set[str] = set()

    def _append_ref(raw_ref: Any) -> None:
        if len(merged) >= target or not isinstance(raw_ref, dict):
            return
        row = dict(raw_ref)
        sc_key: Optional[Tuple[int, int]] = None
        try:
            serial = int(row.get("serial"))
            crop_num = int(row.get("crop"))
            if serial > 0 and crop_num > 0:
                sc_key = (serial, crop_num)
        except Exception:
            sc_key = None
        if sc_key is not None and sc_key in seen_sc:
            return
        thumb = str(row.get("img") or "").strip()
        if not thumb and sc_key is not None:
            thumb = str((thumb_by_sc.get(sc_key) or {}).get("img") or "").strip()
            if thumb:
                row["img"] = thumb
        if thumb and thumb in seen_thumb:
            return
        if sc_key is not None:
            seen_sc.add(sc_key)
        if thumb:
            seen_thumb.add(thumb)
        merged.append(row)

    for ref in gallery_refs or []:
        _append_ref(ref)
        if len(merged) >= target:
            return merged
    for ref in local_thumb_refs or []:
        _append_ref(ref)
        if len(merged) >= target:
            return merged
    return merged


def identify_boxes(
    image_bytes: bytes,
    boxes: List[Tuple[float, float, float, float]],
    *,
    top_k: int = 9,
    refs_per: int = 5,
    thumb_size: int = 128,
    rerank: bool = True,
    include_ref_thumbs: bool = True,
    enforce_unique_across_crops: bool = False,
    focus_crop_idx: Optional[int] = None,
    trace_tag: Optional[str] = None,
) -> IdentifyResult:
    """Run DINOv3 identification on specific normalized boxes (cx, cy, w, h)."""
    from ..services import image_budget

    t0_total = time.perf_counter()
    _ensure_gallery()
    gallery = _current_gallery_snapshot()
    if gallery.emb is None or not boxes:
        return IdentifyResult(boxed_jpeg=b"", results=[])

    tile_crops: List[Image.Image] = []
    valid_boxes: List[Tuple[int, int, int, int]] = []
    with _budgeted_rgb_image(image_bytes, crop_boxes=boxes) as img:
        preprocess_ms = (time.perf_counter() - t0_total) * 1000.0
        img_w, img_h = img.size
        tile_prep_t0 = time.perf_counter()

        for box in boxes:
            try:
                cx, cy, w, h = [float(x) for x in box]
            except Exception:
                continue
            if w <= 0 or h <= 0:
                continue
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            cx1, cy1, cx2, cy2 = _expand_box(x1, y1, x2, y2, settings.cv_pad_pct, img_w, img_h)
            tile_crops.append(img.crop((cx1, cy1, cx2, cy2)))
            valid_boxes.append((int(cx1), int(cy1), int(cx2), int(cy2)))
        # Transfer accounting while the combined reservation is still held.
        # Never wait on space occupied by this same batch.
        for tile in tile_crops:
            image_budget.BUDGET.hold_for(
                tile, image_budget.estimate_decode_bytes(*tile.size), wait=False
            )
        tile_prep_ms = (time.perf_counter() - tile_prep_t0) * 1000.0

    if not tile_crops:
        return IdentifyResult(boxed_jpeg=b"", results=[])

    extra_variants: List[Image.Image] = []
    try:
        embed_t0 = time.perf_counter()
        do_rerank = bool(rerank) and bool(_RERANK_ENABLED)
        all_crops: List[Image.Image] = list(tile_crops)
        variant_slices: List[Tuple[int, int]] = []
        if do_rerank:
            for crop in tile_crops:
                variants = _rerank_variant_crops(crop, include_base=False)
                start = len(all_crops)
                all_crops.extend(variants)
                extra_variants.extend(variants)
                variant_slices.append((start, len(all_crops)))

        all_embs = _embed_crops_batched(all_crops)
        query_embs = all_embs[:len(tile_crops)]
        #The scoring is numpy on the CPU, so there is no device to come back from.
        #This used to matmul on the GPU and then copy the result down, because each
        #.item() in the ranking loop below blocked on pending GPU work.
        similarities_cpu = query_embs @ gallery.emb.T
        embed_ms = (time.perf_counter() - embed_t0) * 1000.0

        rank_t0 = time.perf_counter()
        candidate_rows_by_crop = [
            _rank_unique_candidates_for_similarity(
                similarities_cpu[i],
                crop=None,
                rerank=do_rerank,
                rerank_embs=(
                    all_embs[variant_slices[i][0]:variant_slices[i][1]]
                    if do_rerank and i < len(variant_slices)
                    else None
                ),
                gallery=gallery,
            )
            for i in range(similarities_cpu.shape[0])
        ]
        assigned_names = (
            _assign_unique_cat_names(candidate_rows_by_crop)
            if bool(enforce_unique_across_crops)
            else []
        )
        rank_ms = (time.perf_counter() - rank_t0) * 1000.0
    finally:
        for crop in extra_variants:
            try:
                crop.close()
            except Exception:
                pass
        extra_variants.clear()
        for crop in tile_crops:
            try:
                crop.close()
            except Exception:
                pass
        tile_crops.clear()

    results: List[dict] = []
    focus_idx: Optional[int] = None
    try:
        if focus_crop_idx is not None:
            parsed_focus = int(focus_crop_idx)
            if 0 <= parsed_focus < int(similarities_cpu.shape[0]):
                focus_idx = parsed_focus
    except Exception:
        focus_idx = None
    ref_gallery_ms = 0.0
    ref_query_ms = 0.0
    result_build_t0 = time.perf_counter()
    ref_calls = 0
    candidate_name_total = 0
    returned_ref_total = 0
    for i in range(similarities_cpu.shape[0]):
        sims = similarities_cpu[i]
        if bool(enforce_unique_across_crops):
            taken_elsewhere = {
                str(name).strip()
                for idx, name in enumerate(assigned_names)
                if idx != i and str(name or "").strip()
            }
            visible_rows = _visible_unique_candidate_rows(
                candidate_rows_by_crop[i],
                assigned_name=assigned_names[i] if i < len(assigned_names) else None,
                taken_elsewhere=taken_elsewhere,
            )
            trimmed_rows = visible_rows[: int(top_k)]
        else:
            trimmed_rows = candidate_rows_by_crop[i][: int(top_k)]
        candidate_names = [name for name, _, _ in trimmed_rows]
        candidate_scores = [float(score) for _, score, _ in trimmed_rows]
        base_score_map = {name: float(base_score) for name, _, base_score in trimmed_rows}
        candidate_name_total += len(candidate_names)
        refs_per_i = max(0, int(refs_per or 0))
        ref_lists: dict[str, List[dict]] = {n: [] for n in candidate_names}
        for name in candidate_names:
            refs: List[dict] = []
            if refs_per_i > 0:
                ref_calls += 1
                t_gallery_refs = time.perf_counter()
                refs = _gallery_refs_for_candidate(
                    cat_name=name,
                    sims=sims,
                    refs_per=refs_per_i,
                    thumb_size=thumb_size,
                    include_thumb=bool(include_ref_thumbs),
                    search_pool=_LABELER_REF_SEARCH_POOL,
                    gallery=gallery,
                )
                ref_gallery_ms += (time.perf_counter() - t_gallery_refs) * 1000.0
                if _labeler_ref_ready:
                    t_query_refs = time.perf_counter()
                    extra = _get_labeler_refs_for_cat(name, query_embs[i], refs_per_i)
                    ref_query_ms += (time.perf_counter() - t_query_refs) * 1000.0
                    if extra:
                        refs = _merge_query_specific_refs(refs, list(extra), refs_per_i)
            ref_lists[name] = refs
            returned_ref_total += len(refs)

        candidates = []
        for name, conf in zip(candidate_names, candidate_scores):
            candidates.append({
                "name": name,
                "conf": _clamp_confidence_score(conf),
                "conf_base": _clamp_confidence_score(base_score_map.get(name, conf)),
                "refs": ref_lists.get(name, []),
            })

        results.append({
            "index": i + 1,
            "box": valid_boxes[i] if i < len(valid_boxes) else None,
            "candidates": candidates,
        })

    result_build_ms = (time.perf_counter() - result_build_t0) * 1000.0
    total_ms = (time.perf_counter() - t0_total) * 1000.0
    profile_reason = _profile_reason(total_ms, ref_gallery_ms, trace_tag)
    if profile_reason:
        log_action(
            "labeler_identify_boxes_profile",
            str(trace_tag or f"trace={profile_reason}"),
            (
                #Which calls are in the log decides what its median means, so
                #the line says why it was written.
                f"why={profile_reason}; "
                f"total_ms={int(round(total_ms))}; preprocess_ms={int(round(preprocess_ms))}; "
                f"tile_prep_ms={int(round(tile_prep_ms))}; embed_ms={int(round(embed_ms))}; "
                f"rank_ms={int(round(rank_ms))}; gallery_refs_ms={int(round(ref_gallery_ms))}; "
                f"query_refs_ms={int(round(ref_query_ms))}; result_build_ms={int(round(result_build_ms))}; "
                f"crops={int(similarities_cpu.shape[0])}; candidate_names={int(candidate_name_total)}; "
                f"ref_calls={int(ref_calls)}; returned_refs={int(returned_ref_total)}; "
                f"thumbs={int(bool(include_ref_thumbs))}; rerank={int(bool(rerank))}; "
                f"focus_idx={focus_idx if focus_idx is not None else -1}; "
                f"labeler_ref_ready={int(bool(_labeler_ref_ready))}"
            ),
        )

    return IdentifyResult(boxed_jpeg=b"", results=results)

def _normalize_cat_label(label: str, cat_map: dict[str, str]) -> Optional[str]:
    lbl = (label or "").strip()
    if not lbl:
        return None
    low = lbl.lower()
    if low in {"needsreview", "rejected"}:
        return None
    if low in cat_map:
        return cat_map[low]
    # Strip numeric prefix like "1. Twix"
    if "." in lbl:
        prefix, rest = lbl.split(".", 1)
        if prefix.strip().isdigit():
            cand = rest.strip()
            cand_low = cand.lower()
            if cand_low in cat_map:
                return cat_map[cand_low]
    return None

def _parse_yolo_box_str(box_str: str) -> Optional[Tuple[float, float, float, float]]:
    try:
        parts = [float(p) for p in box_str.strip().split()]
    except Exception:
        return None
    if len(parts) != 4:
        return None
    return parts[0], parts[1], parts[2], parts[3]

def _embed_crops(crops: List[Image.Image]) -> np.ndarray:
    """Batch-embed PIL crops via the active backend.

    Chunks at LABELER_REF_EMBED_BATCH_SIZE; on local OOM falls back to 1-at-a-
    time. ModalBackend handles its own concurrency, so OOM is unlikely there.
    """
    from .backend import get_backend

    if not crops:
        return np.zeros((0, 512), dtype=np.float32)
    backend = get_backend()
    batch_size = max(1, int(os.getenv("LABELER_REF_EMBED_BATCH_SIZE", "8") or "8"))
    out: List[np.ndarray] = []
    for i in range(0, len(crops), batch_size):
        chunk = crops[i:i + batch_size]
        try:
            out.append(_as_embeddings(backend.embed_crops(chunk)))
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            _empty_cuda_cache()
            for c in chunk:
                out.append(_as_embeddings(backend.embed_crops([c])))
    return np.concatenate(out, axis=0) if out else np.zeros((0, 512), dtype=np.float32)


def _prepare_labeler_ref_entry(
    sn: int,
    coord_str: str,
    crop_idx: int,
    thumb_size: int,
) -> Optional[Tuple[Image.Image, dict[str, Any]]]:
    from ..services import image_budget, local_photos

    coord = _parse_yolo_box_str(coord_str)
    if coord is None:
        return None
    data = local_photos.read_local_photo_bytes(int(sn))
    if not data:
        return None

    #Same ceiling as the labeler's crop path: the reservation is held for as long
    #as the decoded image and its crop are alive, so total resident image memory
    #stays bounded no matter how many of these run at once.
    try:
        with Image.open(io.BytesIO(data)) as probe:
            src_w, src_h = probe.size
    except Exception:
        src_w, src_h = 0, 0
    cost = image_budget.estimate_decode_bytes(
        src_w, src_h, max_edge=int(getattr(settings, "cv_max_image_dim", 0) or 0)
    )
    reservation = image_budget.BUDGET.reserve(cost)
    img: Optional[Image.Image] = None
    try:
        reservation.__enter__()
        img = _open_rgb_image(io.BytesIO(data))
        img_w, img_h = img.size
        cx, cy, w, h = coord
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        cx1, cy1, cx2, cy2 = _expand_box(x1, y1, x2, y2, settings.cv_pad_pct, img_w, img_h)
        crop = img.crop((cx1, cy1, cx2, cy2)).copy()
        #The crop outlives this function -- callers hold a batch of them across an
        #embed that can take tens of seconds on a cold container. Charge it to the
        #budget for as long as it actually exists.
        try:
            image_budget.BUDGET.hold_for(
                crop, image_budget.estimate_decode_bytes(*crop.size)
            )
        except Exception:
            pass
        thumb_b64 = _thumb_b64_from_pil(crop, size=thumb_size)
        if not thumb_b64:
            crop.close()
            return None
        return crop, {"img": thumb_b64, "serial": sn, "crop": crop_idx}
    except Exception:
        return None
    finally:
        if img is not None:
            try:
                img.close()
            except Exception:
                pass
        #The returned crop stays alive past this point, but it is a fraction of
        #the frame; releasing here keeps the ceiling on the expensive part.
        try:
            reservation.__exit__(None, None, None)
        except Exception:
            pass


def _collect_labeler_ref_entries(
    entries: List[Tuple[int, str, int]],
    *,
    thumb_size: int,
) -> Tuple[List[Image.Image], List[dict[str, Any]]]:
    from ..services import local_photos

    if not entries:
        return [], []
    try:
        local_photos.local_serials(force_refresh=False)
    except Exception:
        pass

    crops: List[Image.Image] = []
    refs: List[dict[str, Any]] = []
    worker_count = min(max(1, int(_LABELER_REF_BUILD_WORKERS or 1)), len(entries))
    if worker_count <= 1:
        for sn, coord_str, crop_idx in entries:
            result = _prepare_labeler_ref_entry(sn, coord_str, crop_idx, thumb_size)
            if result is None:
                continue
            crop, ref = result
            crops.append(crop)
            refs.append(ref)
        return crops, refs

    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="labeler_ref_build") as pool:
        futures = [
            pool.submit(_prepare_labeler_ref_entry, sn, coord_str, crop_idx, thumb_size)
            for sn, coord_str, crop_idx in entries
        ]
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception:
                continue
            if result is None:
                continue
            crop, ref = result
            crops.append(crop)
            refs.append(ref)
    return crops, refs

async def _build_ref_cache(
    *,
    max_per_cat: int,
    thumb_size: int,
    progress_hook: Optional[Callable[[int, int], None]] = None,
) -> dict[str, dict[str, Any]]:
    """Build a per-cat embedding+thumbnail cache from labeled local metadata rows."""
    # Gallery only — embeddings route through backend.embed_crops, so the
    # local DINOv3 encoder is unnecessary on CV_BACKEND=modal (it'd add
    # ~600-900 MiB resident for nothing). LocalBackend lazy-loads its own
    # encoder on first embed call.
    await asyncio.to_thread(_ensure_gallery)
    cat_list = await asyncio.to_thread(get_all_cats)
    cat_map = {c.lower(): c for c in cat_list}

    from ..services.catsheets import get_photo_metadata_rows

    rows = await asyncio.to_thread(get_photo_metadata_rows, ttl_sec=60)
    samples: dict[str, List[Tuple[int, str, str, int]]] = {c: [] for c in cat_list}
    counts: dict[str, int] = {c: 0 for c in cat_list}

    for row in rows[1:]:
        if len(row) <= COL_SERIAL:
            continue
        sn = _parse_serial(row[COL_SERIAL] if len(row) > COL_SERIAL else "")
        if sn is None:
            continue
        box_coords = row[COL_BOX_COORDS] if len(row) > COL_BOX_COORDS else ""
        box_cat_ids = row[COL_BOX_CAT_IDS] if len(row) > COL_BOX_CAT_IDS else ""
        if not box_coords or not box_cat_ids:
            continue
        if str(box_coords).strip().lower() == "rejected":
            continue
        coords = [c for c in str(box_coords).split("|") if c.strip()]
        labels = [l for l in str(box_cat_ids).split("|") if l.strip()]
        if not coords or not labels:
            continue
        limit = min(len(coords), len(labels))
        for i in range(limit):
            cat = _normalize_cat_label(labels[i], cat_map)
            if not cat:
                continue
            counts[cat] += 1
            entry = (sn, coords[i], i + 1)
            bucket = samples[cat]
            if len(bucket) < max_per_cat:
                bucket.append(entry)
            else:
                j = random.randint(1, counts[cat])
                if j <= max_per_cat:
                    replace_idx = random.randrange(max_per_cat)
                    bucket[replace_idx] = entry

    new_cache: dict[str, dict[str, Any]] = {}
    total = len(samples)
    built = 0
    for cat, entries in samples.items():
        if not entries:
            built += 1
            if progress_hook:
                try:
                    progress_hook(built, total)
                except Exception:
                    pass
            continue

        emb_parts: List[np.ndarray] = []
        cat_refs: List[dict[str, Any]] = []
        # The full cap may be 250 crops per cat. Keep only a small batch alive
        # while Modal embeds it so a long ref-cache warm cannot fill RAM/swap.
        batch_size = max(1, int(_LABELER_REF_CACHE_BUILD_BATCH_SIZE))
        for offset in range(0, len(entries), batch_size):
            batch_entries = entries[offset:offset + batch_size]
            crops, refs = await asyncio.to_thread(
                _collect_labeler_ref_entries,
                batch_entries,
                thumb_size=thumb_size,
            )
            if not crops:
                continue
            try:
                emb = _as_embeddings(await asyncio.to_thread(_embed_crops, crops))
                if emb.size > 0:
                    emb_parts.append(emb)
                    cat_refs.extend(refs[:int(emb.shape[0])])
            finally:
                for crop in crops:
                    try:
                        crop.close()
                    except Exception:
                        pass
                del crop
                crops.clear()
        if emb_parts:
            new_cache[cat] = {
                "emb": np.concatenate(emb_parts, axis=0),
                "refs": cat_refs,
            }
        built += 1
        if progress_hook:
            try:
                progress_hook(built, total)
            except Exception:
                pass

    return new_cache


async def warm_labeler_refs(force: bool = False) -> dict:
    """Warm per-cat reference cache from local photo metadata rows."""
    global _labeler_ref_ready, _labeler_ref_building, _labeler_ref_task, _labeler_ref_cache
    global _labeler_ref_progress_total, _labeler_ref_progress_built
    if _labeler_ref_building:
        return labeler_ref_status()
    if _labeler_ref_ready and not force:
        needs_upgrade = False
        has_serial_crop_meta = False
        try:
            for pack in _labeler_ref_cache.values():
                if not isinstance(pack, dict):
                    needs_upgrade = True
                    break
                if "refs" not in pack:
                    needs_upgrade = True
                    break
                refs = pack.get("refs") or []
                if refs and isinstance(refs[0], str):
                    needs_upgrade = True
                    break
                for ref in refs:
                    if not isinstance(ref, dict):
                        continue
                    if ref.get("serial") is not None or ref.get("crop") is not None:
                        has_serial_crop_meta = True
                        break
                if has_serial_crop_meta:
                    break
            if not needs_upgrade and _labeler_ref_cache and not has_serial_crop_meta:
                needs_upgrade = True
        except Exception:
            needs_upgrade = True
        if not needs_upgrade:
            if _labeler_ref_progress_total <= 0:
                snap_names = _current_gallery_snapshot().names
                _labeler_ref_progress_total = max(
                    len(_labeler_ref_cache),
                    len(set(snap_names)) if snap_names else 0,
                )
            _labeler_ref_progress_built = max(
                int(_labeler_ref_progress_built or 0),
                int(_labeler_ref_progress_total or 0),
            )
            return labeler_ref_status()

    # Set building flag BEFORE creating the task to close the race window
    # where multiple callers see building=False and each spawn a build.
    _labeler_ref_building = True
    _labeler_ref_progress_total = 0
    _labeler_ref_progress_built = 0

    async def _build() -> None:
        global _labeler_ref_ready, _labeler_ref_building, _labeler_ref_cache
        global _labeler_ref_progress_total, _labeler_ref_progress_built
        try:
            max_per_cat = int(getattr(settings, "labeler_ref_per_cat", 250) or 250)
            thumb_size = int(getattr(settings, "labeler_ref_thumb_size", 128) or 128)

            def _on_progress(built: int, total: int) -> None:
                global _labeler_ref_progress_total, _labeler_ref_progress_built
                t = max(0, int(total or 0))
                b = max(0, int(built or 0))
                if t > 0:
                    _labeler_ref_progress_total = t
                    _labeler_ref_progress_built = min(b, t)
                else:
                    _labeler_ref_progress_built = b

            _labeler_ref_cache = await _build_ref_cache(
                max_per_cat=max_per_cat,
                thumb_size=thumb_size,
                progress_hook=_on_progress,
            )
            if _labeler_ref_progress_total <= 0:
                snap_names = _current_gallery_snapshot().names
                _labeler_ref_progress_total = max(
                    len(_labeler_ref_cache),
                    len(set(snap_names)) if snap_names else 0,
                )
            _labeler_ref_progress_built = int(_labeler_ref_progress_total)
            _labeler_ref_ready = True
        except Exception as e:
            log_action("labeler_ref_build_error", "error", str(e))
            _labeler_ref_ready = False
        finally:
            _labeler_ref_building = False

    _labeler_ref_task = asyncio.create_task(_build())
    return labeler_ref_status()


def labeler_ref_status() -> dict:
    total = int(_labeler_ref_progress_total or 0)
    if total <= 0:
        snap_names = _current_gallery_snapshot().names
        total = max(
            len(_labeler_ref_cache),
            len(set(snap_names)) if snap_names else 0,
        )
    built = int(_labeler_ref_progress_built or 0)
    if _labeler_ref_ready and built < total:
        built = total
    return {
        "ready": _labeler_ref_ready,
        "building": _labeler_ref_building,
        "cats": len(_labeler_ref_cache),
        "built": built,
        "total": total,
    }


async def warm_labeler_manual_refs(force: bool = False) -> dict:
    """Warm lightweight manual-review state without heavy per-cat image builds."""
    global _manual_ref_ready, _manual_ref_building, _manual_ref_task
    global _manual_ref_cache, _manual_ref_progress_total, _manual_ref_progress_built, _manual_ref_per_cat
    target_per_cat = max(1, int(getattr(settings, "labeler_manual_ref_per_cat", 50) or 50))
    if _manual_ref_building:
        return labeler_manual_ref_status()
    if _manual_ref_ready and not force and int(_manual_ref_per_cat or 0) == target_per_cat:
        return labeler_manual_ref_status()

    _manual_ref_building = True
    _manual_ref_ready = False
    _manual_ref_progress_total = max(0, int(_manual_ref_progress_total or 0))
    _manual_ref_progress_built = max(0, int(_manual_ref_progress_built or 0))

    async def _build() -> None:
        global _manual_ref_ready, _manual_ref_building, _manual_ref_cache
        global _manual_ref_progress_total, _manual_ref_progress_built, _manual_ref_per_cat
        _manual_ref_progress_total = 0
        _manual_ref_progress_built = 0
        try:
            known = await asyncio.to_thread(get_all_known_cats)
            total = len(known)
            _manual_ref_progress_total = int(total)
            _manual_ref_progress_built = 0
            # Manual-ref state only needs the gallery; no encoder forward
            # passes happen here. Skipping _ensure_classifier avoids loading
            # the DINOv3 encoder into the host process on CV_BACKEND=modal.
            await asyncio.to_thread(_ensure_gallery)
            _manual_ref_cache = {}
            _manual_ref_progress_built = int(total)
            _manual_ref_per_cat = target_per_cat
            _manual_ref_ready = True
        except Exception as e:
            log_action("labeler_manual_ref_build_error", "error", str(e))
            _manual_ref_ready = False
        finally:
            _manual_ref_building = False

    _manual_ref_task = asyncio.create_task(_build())
    return labeler_manual_ref_status()


def labeler_manual_ref_status() -> dict:
    total = int(_manual_ref_progress_total or 0)
    if total <= 0:
        try:
            #Whatever the cache knows. This reports progress and is called from
            #the event loop, so it must not go to the sheet for a denominator.
            total = len(_cached_profile_cat_names())
        except Exception:
            total = 0
    built = int(_manual_ref_progress_built or 0)
    if _manual_ref_ready and built < total:
        built = total
    return {
        "ready": _manual_ref_ready,
        "building": _manual_ref_building,
        "cats": max(len(_manual_ref_cache), total),
        "built": built,
        "total": total,
        "per_cat": int(_manual_ref_per_cat or 0),
    }


def _get_labeler_refs_for_cat(cat: str, query_emb: np.ndarray, refs_per: int) -> List[dict]:
    pack = _labeler_ref_cache.get(cat)
    if not pack:
        return []
    emb = pack.get("emb")
    refs: List[dict] = pack.get("refs", []) or []
    if not refs:
        thumbs: List[str] = pack.get("thumb", []) or []
        if thumbs:
            refs = [{"img": t, "serial": None, "crop": None} for t in thumbs]
    if emb is None or not refs or getattr(emb, "size", 0) == 0:
        return []
    try:
        q = _as_embeddings(query_emb).reshape(-1)
        sims = np.asarray(emb) @ q
        k = min(refs_per, int(sims.size), len(refs))
        if k <= 0:
            return []
        _values, indices = _topk_desc(sims, k)
        return [refs[i] for i in indices.tolist() if i < len(refs)]
    except Exception:
        return []


def _embed_query_from_box(
    image_bytes: bytes,
    box: Tuple[float, float, float, float],
) -> Optional[np.ndarray]:
    from ..services import image_budget

    try:
        cx, cy, w, h = [float(x) for x in box]
    except Exception:
        return None
    if w <= 0 or h <= 0:
        return None

    crop: Optional[Image.Image] = None
    try:
        with _budgeted_rgb_image(image_bytes) as img:
            img_w, img_h = img.size
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            cx1, cy1, cx2, cy2 = _expand_box(x1, y1, x2, y2, settings.cv_pad_pct, img_w, img_h)
            crop = img.crop((cx1, cy1, cx2, cy2)).copy()
    except Exception:
        return None

    if crop is None:
        return None
    try:
        try:
            image_budget.BUDGET.hold_for(
                crop, image_budget.estimate_decode_bytes(*crop.size)
            )
        except Exception:
            pass
        emb = _embed_crops([crop])
    finally:
        try:
            crop.close()
        except Exception:
            pass
        crop = None
    if emb.size == 0:
        return None
    return emb[0]


def manual_review_candidates(
    image_bytes: bytes,
    box: Tuple[float, float, float, float],
    *,
    refs_per: int = 1,
    thumb_size: int = 96,
    query_ref_cat_limit: int = 0,
    gallery_ref_search_pool: Optional[int] = None,
    rerank: bool = False,
) -> List[dict]:
    """Return one ranked candidate row per gallery cat for manual review."""
    _ensure_gallery()
    gallery = _current_gallery_snapshot()
    if gallery.emb is None:
        return []
    query = _embed_query_from_box(image_bytes, box)
    if query is None:
        return []
    if not gallery.names:
        return []
    q = _as_embeddings(query).reshape(-1)
    sims = gallery.emb @ q
    refs_per_i = max(0, int(refs_per or 0))
    query_ref_limit = max(0, int(query_ref_cat_limit or 0))
    rows = _rank_unique_candidates_for_similarity(
        sims,
        crop=None,
        rerank=bool(rerank),
        gallery=gallery,
    )
    out: List[dict] = []
    for rank, (cat_name, score, _base_score) in enumerate(rows):
        refs: List[dict] = []
        if refs_per_i > 0 and rank < query_ref_limit:
            try:
                refs = _gallery_refs_for_candidate(
                    cat_name=str(cat_name or ""),
                    sims=sims,
                    refs_per=refs_per_i,
                    thumb_size=max(48, int(thumb_size or 96)),
                    include_thumb=False,
                    search_pool=gallery_ref_search_pool,
                    gallery=gallery,
                )
            except Exception:
                refs = []
        out.append({
            "name": str(cat_name or ""),
            "conf": _clamp_confidence_score(score),
            "refs": refs,
        })
    return out

#---------- Visualization Helpers ----------
def _get_font(size: int) -> Any:
    global _font
    if _font: return _font
    try:
        _font = ImageFont.truetype("arial.ttf", size)
    except:
        _font = ImageFont.load_default()
    return _font

def _draw_boxes(img: Image.Image, dets: List[Det]) -> Image.Image:
    draw = ImageDraw.Draw(img)
    fnt = _get_font(max(12, int(img.size[0] * 0.02)))
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = d.xyxy
        draw.rectangle([x1, y1, x2, y2], outline=_PURPLE, width=3)
        text = f"#{i+1}"
        tw, th = draw.textbbox((0, 0), text, font=fnt)[2:]
        draw.rectangle([x1, y1 - th, x1 + tw + 4, y1], fill=_PURPLE)
        draw.text((x1 + 2, y1 - th), text, fill="white", font=fnt)
    return img

#---------- Labeler API Functions ----------
@dataclass
class DetectWithSamResult:
    """Result of YOLO+SAM detection for the labeling tool."""
    boxed_jpeg: bytes
    boxes: List[Tuple[float, float, float, float]]  #YOLO-refined boxes (x1,y1,x2,y2)

@dataclass
class RefineBoxesResult:
    """Detector-guided SAM refinement output for the labeler."""
    boxes: List[Tuple[float, float, float, float]]
    summary: Dict[str, Any]
    polygons: List[List[Tuple[float, float]]] = field(default_factory=list)
    mask_tiles: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class DetectAndRefineResult:
    """Single-pass YOLO detection + optional inline SAM refinement output."""
    boxed_jpeg: bytes
    results: List[dict]
    image_size: Tuple[int, int] = (0, 0)
    detect_ms: float = 0.0
    sam_ms: float = 0.0
    refine: Optional[RefineBoxesResult] = None


class InlineSamRefineError(RuntimeError):
    """Wraps a failure during the inline SAM refinement stage of detect_and_refine."""

    def __init__(self, cause: Exception, *, timed_out: bool = False) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.timed_out = bool(timed_out)


def _box_area(box: Tuple[float, float, float, float] | List[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _clip_box_xyxy(
    box: Tuple[float, float, float, float] | List[float],
    img_w: int,
    img_h: int,
) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(0.0, min(float(img_w), x2))
    y2 = max(0.0, min(float(img_h), y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def _int_box_bounds(
    box: Tuple[float, float, float, float] | List[float],
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = _clip_box_xyxy(box, img_w, img_h)
    ix1 = max(0, min(int(img_w), int(math.floor(x1))))
    iy1 = max(0, min(int(img_h), int(math.floor(y1))))
    ix2 = max(ix1, min(int(img_w), int(math.ceil(x2))))
    iy2 = max(iy1, min(int(img_h), int(math.ceil(y2))))
    return (ix1, iy1, ix2, iy2)


def _round_metric(value: Any, digits: int = 3) -> float:
    try:
        return round(float(value), digits)
    except Exception:
        return 0.0


def _fallback_sam_box_diag(
    count: int,
    reason: str,
    *,
    passes: int = 1,
) -> Dict[str, Any]:
    return {
        "passes": int(max(1, passes)),
        "boxes": int(max(0, count)),
        "accepted_boxes": 0,
        "fallback_boxes": int(max(0, count)),
        "clipped_boxes": 0,
        "guard_reject_boxes": 0,
        "candidate_masks": 0,
        "accepted_masks": 0,
        "selected": {"tight": 0, "iou": 0, "fallback": int(max(0, count))},
        "max_outside_guard_ratio": 0.0,
        "max_detector_mask_ratio": 0.0,
        "max_detector_coverage": 0.0,
        "max_area_ratio": 1.0,
        "max_edge_shift_ratio": 0.0,
        "samples": [
            {
                "box_index": 0,
                "selected": "fallback",
                "reason": str(reason or "fallback"),
            }
        ] if count > 0 else [],
    }


def _choose_guarded_sam_box(
    detector_box: Tuple[float, float, float, float],
    guard_box: Tuple[float, float, float, float],
    candidates: List[Dict[str, Any]],
    *,
    overlap_threshold: float = _LABELER_SAM_TIGHT_OVERLAP_RATIO,
) -> Tuple[Optional[Tuple[float, float, float, float]], Dict[str, Any]]:
    detector_area = _box_area(detector_box)
    detector_w = max(1.0, abs(float(detector_box[2]) - float(detector_box[0])))
    detector_h = max(1.0, abs(float(detector_box[3]) - float(detector_box[1])))
    detector_max_dim = max(detector_w, detector_h)
    detector_cx = (float(detector_box[0]) + float(detector_box[2])) / 2.0
    detector_cy = (float(detector_box[1]) + float(detector_box[3])) / 2.0
    best_tight: Optional[Tuple[float, float, float, float]] = None
    best_tight_area = float("inf")
    best_tight_diag: Optional[Dict[str, Any]] = None
    best_iou = -1.0
    best_iou_box: Optional[Tuple[float, float, float, float]] = None
    best_iou_diag: Optional[Dict[str, Any]] = None
    best_preview_iou = -1.0
    best_preview_diag: Optional[Dict[str, Any]] = None
    accepted_masks = 0
    guard_rejections = 0

    for cand in candidates:
        cand_box = tuple(float(v) for v in (cand.get("box") or detector_box))
        cand_area = _box_area(cand_box)
        outside_guard_ratio = float(cand.get("outside_guard_ratio", 0.0) or 0.0)
        detector_mask_ratio = float(cand.get("detector_mask_ratio", 0.0) or 0.0)
        detector_coverage = float(cand.get("detector_coverage", 0.0) or 0.0)
        area_ratio = (
            float(cand.get("area_ratio", 0.0) or 0.0)
            if detector_area > 0
            else 0.0
        )
        cand_cx = (float(cand_box[0]) + float(cand_box[2])) / 2.0
        cand_cy = (float(cand_box[1]) + float(cand_box[3])) / 2.0
        center_shift_px = ((cand_cx - detector_cx) ** 2 + (cand_cy - detector_cy) ** 2) ** 0.5
        edge_shift_px = max(
            abs(float(cand_box[0]) - float(detector_box[0])),
            abs(float(cand_box[1]) - float(detector_box[1])),
            abs(float(cand_box[2]) - float(detector_box[2])),
            abs(float(cand_box[3]) - float(detector_box[3])),
        )
        edge_shift_ratio = edge_shift_px / detector_max_dim if detector_max_dim > 0 else 0.0
        cand["center_shift_px"] = center_shift_px
        cand["edge_shift_px"] = edge_shift_px
        cand["edge_shift_ratio"] = edge_shift_ratio
        ix1 = max(float(cand_box[0]), float(detector_box[0]))
        iy1 = max(float(cand_box[1]), float(detector_box[1]))
        ix2 = min(float(cand_box[2]), float(detector_box[2]))
        iy2 = min(float(cand_box[3]), float(detector_box[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        overlap_ratio = inter / detector_area if detector_area > 0 else 0.0
        union = cand_area + detector_area - inter
        iou = inter / union if union > 0 else 0.0
        if iou > best_preview_iou:
            best_preview_iou = iou
            best_preview_diag = cand

        allowed = (
            outside_guard_ratio <= float(_LABELER_SAM_MAX_OUTSIDE_GUARD_RATIO)
            and detector_mask_ratio >= float(_LABELER_SAM_MIN_DETECTOR_MASK_RATIO)
            and detector_coverage >= float(_LABELER_SAM_MIN_DETECTOR_COVERAGE)
            and area_ratio <= float(_LABELER_SAM_MAX_REFINED_AREA_RATIO)
            and edge_shift_ratio <= float(_LABELER_SAM_MAX_EDGE_SHIFT_RATIO)
        )
        if not allowed:
            guard_rejections += 1
            continue

        accepted_masks += 1

        if overlap_ratio >= overlap_threshold and cand_area < best_tight_area:
            best_tight = cand_box
            best_tight_area = cand_area
            best_tight_diag = cand

        if iou > best_iou:
            best_iou = iou
            best_iou_box = cand_box
            best_iou_diag = cand

    chosen_box = best_tight if best_tight is not None else best_iou_box
    chosen_diag = best_tight_diag if best_tight_diag is not None else best_iou_diag
    if chosen_box is None or chosen_diag is None:
        preview_diag = best_preview_diag if best_preview_diag is not None else {}
        return None, {
            "candidate_masks": int(len(candidates)),
            "accepted_masks": int(accepted_masks),
            "guard_rejections": int(guard_rejections),
            "selected_source": "fallback",
            "fallback_reason": "no_accepted_masks" if candidates else "no_masks",
            "clipped": False,
            # Do not surface a rejected preview mask as the accepted overlay.
            "polygon": [],
            "mask_tile": {},
            "preview_box": tuple(float(v) for v in (preview_diag.get("box") or detector_box))
            if preview_diag.get("box") is not None else None,
            "preview_polygon": list(preview_diag.get("polygon") or []),
            "preview_mask_tile": dict(preview_diag.get("mask_tile") or {}),
            "preview_iou": _round_metric(best_preview_iou if best_preview_iou >= 0.0 else 0.0),
            "outside_guard_ratio": 0.0,
            "detector_mask_ratio": 0.0,
            "detector_coverage": 0.0,
            "area_ratio": 1.0,
            "center_shift_px": 0.0,
            "edge_shift_px": 0.0,
            "edge_shift_ratio": 0.0,
            "preview_outside_guard_ratio": _round_metric(preview_diag.get("outside_guard_ratio", 0.0)),
            "preview_detector_mask_ratio": _round_metric(preview_diag.get("detector_mask_ratio", 0.0)),
            "preview_detector_coverage": _round_metric(preview_diag.get("detector_coverage", 0.0)),
            "preview_area_ratio": _round_metric(preview_diag.get("area_ratio", 1.0)),
            "preview_edge_shift_ratio": _round_metric(preview_diag.get("edge_shift_ratio", 0.0)),
        }

    return chosen_box, {
        "candidate_masks": int(len(candidates)),
        "accepted_masks": int(accepted_masks),
        "guard_rejections": int(guard_rejections),
        "selected_source": "tight" if best_tight is not None else "iou",
        "fallback_reason": "",
        "clipped": bool(chosen_diag.get("clipped")),
        "polygon": list(chosen_diag.get("polygon") or []),
        "mask_tile": dict(chosen_diag.get("mask_tile") or {}),
        "outside_guard_ratio": _round_metric(chosen_diag.get("outside_guard_ratio", 0.0)),
        "detector_mask_ratio": _round_metric(chosen_diag.get("detector_mask_ratio", 0.0)),
        "detector_coverage": _round_metric(chosen_diag.get("detector_coverage", 0.0)),
        "area_ratio": _round_metric(chosen_diag.get("area_ratio", 1.0)),
        "center_shift_px": _round_metric(chosen_diag.get("center_shift_px", 0.0), digits=2),
        "edge_shift_px": _round_metric(chosen_diag.get("edge_shift_px", 0.0), digits=2),
        "edge_shift_ratio": _round_metric(chosen_diag.get("edge_shift_ratio", 0.0)),
    }


def _split_sam_masks_by_prompt(results: List[Any], num_prompts: int) -> List[Any]:
    import numpy as np
    prompt_masks: List[Any] = []
    valid_results = [r for r in list(results or []) if getattr(r, "masks", None) is not None]
    if not valid_results:
        return [np.empty((0, 0, 0), dtype=bool) for _ in range(max(0, num_prompts))]

    if len(valid_results) == num_prompts:
        for r in valid_results:
            masks = getattr(getattr(r, "masks", None), "data", None)
            if masks is None:
                prompt_masks.append(np.empty((0, 0, 0), dtype=bool))
                continue
            prompt_masks.append(masks.detach().cpu().numpy())
        return prompt_masks

    all_mask_batches = []
    for r in valid_results:
        masks = getattr(getattr(r, "masks", None), "data", None)
        if masks is None:
            continue
        all_mask_batches.append(masks.detach().cpu().numpy())
    if not all_mask_batches:
        return [np.empty((0, 0, 0), dtype=bool) for _ in range(max(0, num_prompts))]

    all_masks = (
        all_mask_batches[0]
        if len(all_mask_batches) == 1
        else np.concatenate(all_mask_batches, axis=0)
    )
    total_masks = int(all_masks.shape[0]) if getattr(all_masks, "ndim", 0) >= 1 else 0
    if total_masks <= 0:
        return [np.empty((0, 0, 0), dtype=bool) for _ in range(max(0, num_prompts))]

    masks_per_prompt = max(1, total_masks // max(1, num_prompts))
    for i in range(max(0, num_prompts)):
        start_idx = i * masks_per_prompt
        if start_idx >= total_masks:
            prompt_masks.append(np.empty((0, *all_masks.shape[-2:]), dtype=bool))
            continue
        if i == (num_prompts - 1):
            end_idx = total_masks
        else:
            end_idx = min(total_masks, (i + 1) * masks_per_prompt)
        prompt_masks.append(all_masks[start_idx:end_idx])
    return prompt_masks


def _summarize_sam_refine_diags(diags: List[Dict[str, Any]], *, passes: int) -> Dict[str, Any]:
    total = len(diags)
    selected_tight = sum(1 for d in diags if str(d.get("selected_source") or "") == "tight")
    selected_iou = sum(1 for d in diags if str(d.get("selected_source") or "") == "iou")
    fallback = sum(1 for d in diags if str(d.get("selected_source") or "") == "fallback")
    clipped = sum(1 for d in diags if bool(d.get("clipped")))
    guard_reject_boxes = sum(1 for d in diags if int(d.get("guard_rejections") or 0) > 0)
    candidate_masks = sum(int(d.get("candidate_masks") or 0) for d in diags)
    accepted_masks = sum(int(d.get("accepted_masks") or 0) for d in diags)
    max_outside = max((_round_metric(d.get("outside_guard_ratio", 0.0)) for d in diags), default=0.0)
    max_detector_mask = max((_round_metric(d.get("detector_mask_ratio", 0.0)) for d in diags), default=0.0)
    max_detector_coverage = max((_round_metric(d.get("detector_coverage", 0.0)) for d in diags), default=0.0)
    max_area_ratio = max((_round_metric(d.get("area_ratio", 1.0)) for d in diags), default=1.0)
    max_edge_shift_ratio = max((_round_metric(d.get("edge_shift_ratio", 0.0)) for d in diags), default=0.0)

    samples: List[Dict[str, Any]] = []
    for d in diags:
        if len(samples) >= 3:
            break
        if (
            str(d.get("selected_source") or "") == "fallback"
            or bool(d.get("clipped"))
            or int(d.get("guard_rejections") or 0) > 0
        ):
            sample = {
                "box_index": int(d.get("box_index") or 0),
                "selected": str(d.get("selected_source") or "fallback"),
                "reason": str(d.get("fallback_reason") or ""),
                "candidate_masks": int(d.get("candidate_masks") or 0),
                "accepted_masks": int(d.get("accepted_masks") or 0),
                "guard_rejections": int(d.get("guard_rejections") or 0),
                "clipped": bool(d.get("clipped")),
                "outside_guard_ratio": _round_metric(d.get("outside_guard_ratio", 0.0)),
                "detector_mask_ratio": _round_metric(d.get("detector_mask_ratio", 0.0)),
                "detector_coverage": _round_metric(d.get("detector_coverage", 0.0)),
                "area_ratio": _round_metric(d.get("area_ratio", 1.0)),
                "edge_shift_ratio": _round_metric(d.get("edge_shift_ratio", 0.0)),
            }
            if str(d.get("selected_source") or "") == "fallback":
                sample["preview_iou"] = _round_metric(d.get("preview_iou", 0.0))
                sample["preview_detector_mask_ratio"] = _round_metric(d.get("preview_detector_mask_ratio", 0.0))
                sample["preview_detector_coverage"] = _round_metric(d.get("preview_detector_coverage", 0.0))
                sample["preview_area_ratio"] = _round_metric(d.get("preview_area_ratio", 1.0))
                sample["preview_edge_shift_ratio"] = _round_metric(d.get("preview_edge_shift_ratio", 0.0))
            samples.append(sample)

    return {
        "passes": int(max(1, passes)),
        "boxes": int(total),
        "accepted_boxes": int(total - fallback),
        "fallback_boxes": int(fallback),
        "clipped_boxes": int(clipped),
        "guard_reject_boxes": int(guard_reject_boxes),
        "candidate_masks": int(candidate_masks),
        "accepted_masks": int(accepted_masks),
        "selected": {
            "tight": int(selected_tight),
            "iou": int(selected_iou),
            "fallback": int(fallback),
        },
        "max_outside_guard_ratio": _round_metric(max_outside),
        "max_detector_mask_ratio": _round_metric(max_detector_mask),
        "max_detector_coverage": _round_metric(max_detector_coverage),
        "max_area_ratio": _round_metric(max_area_ratio),
        "max_edge_shift_ratio": _round_metric(max_edge_shift_ratio),
        "samples": samples,
    }


def _expand_box_with_guard(
    box: Tuple[float, float, float, float] | List[float],
    pad_pct: float,
    guard_box: Tuple[float, float, float, float] | List[float],
    img_w: int,
    img_h: int,
) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = _expand_box(
        float(box[0]),
        float(box[1]),
        float(box[2]),
        float(box[3]),
        float(pad_pct),
        int(img_w),
        int(img_h),
    )
    gx1, gy1, gx2, gy2 = _clip_box_xyxy(guard_box, img_w, img_h)
    out = (
        max(float(gx1), float(x1)),
        max(float(gy1), float(y1)),
        min(float(gx2), float(x2)),
        min(float(gy2), float(y2)),
    )
    if out[2] <= out[0] or out[3] <= out[1]:
        return _clip_box_xyxy(guard_box, img_w, img_h)
    return out


def _extract_sam_masks(results: Any) -> Any:
    import numpy as np
    valid_results = [r for r in list(results or []) if getattr(r, "masks", None) is not None]
    if not valid_results:
        return np.empty((0, 0, 0), dtype=bool)
    first = valid_results[0]
    masks = getattr(getattr(first, "masks", None), "data", None)
    if masks is None:
        return np.empty((0, 0, 0), dtype=bool)
    return masks.detach().cpu().numpy()


def _mask_to_abs_polygon(
    mask: Any,
    *,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    max_points: int = 96,
) -> List[Tuple[float, float]]:
    import numpy as np

    if getattr(mask, "size", 0) == 0:
        return []

    points_raw: List[Tuple[float, float]] = []
    try:
        import cv2  # type: ignore

        mask_u8 = np.asarray(mask, dtype=np.uint8)
        if mask_u8.ndim != 2:
            return []
        if int(mask_u8.max() or 0) <= 1:
            mask_u8 = mask_u8 * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour = max(contours, key=cv2.contourArea)
            approx = contour
            peri = float(cv2.arcLength(contour, True) or 0.0)
            if peri > 0.0:
                maybe = cv2.approxPolyDP(contour, max(1.0, peri * 0.003), True)
                if maybe is not None and len(maybe) >= 3:
                    approx = maybe
            pts = approx.reshape(-1, 2).tolist()
            points_raw = [(float(x), float(y)) for x, y in pts]
    except Exception:
        points_raw = []

    if len(points_raw) < 3:
        coords = np.argwhere(np.asarray(mask, dtype=bool))
        if coords.size <= 0:
            return []
        min_y, min_x = coords.min(axis=0)
        max_y, max_x = coords.max(axis=0)
        points_raw = [
            (float(min_x), float(min_y)),
            (float(max_x + 1), float(min_y)),
            (float(max_x + 1), float(max_y + 1)),
            (float(min_x), float(max_y + 1)),
        ]

    if len(points_raw) > int(max_points):
        step = max(1, int(math.ceil(len(points_raw) / float(max_points))))
        points_raw = points_raw[::step]
    return [
        (
            float(offset_x) + float(x) * float(scale_x),
            float(offset_y) + float(y) * float(scale_y),
        )
        for x, y in points_raw
    ]


def _mask_crop_to_overlay_tile(
    mask: Any,
    *,
    local_box: Tuple[float, float, float, float],
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> Dict[str, Any]:
    import numpy as np

    if getattr(mask, "size", 0) == 0:
        return {}
    try:
        from PIL import Image

        x1, y1, x2, y2 = [int(round(float(v))) for v in local_box]
        mask_u8 = np.asarray(mask, dtype=np.uint8)
        if mask_u8.ndim != 2:
            return {}
        if int(mask_u8.max() or 0) <= 1:
            mask_u8 = mask_u8 * 255
        crop = mask_u8[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if getattr(crop, "size", 0) <= 0:
            return {}

        rgba = np.zeros((crop.shape[0], crop.shape[1], 4), dtype=np.uint8)
        rgba[..., 0] = 74
        rgba[..., 1] = 158
        rgba[..., 2] = 255
        rgba[..., 3] = np.where(crop > 0, 50, 0).astype(np.uint8)
        img = Image.fromarray(rgba, mode="RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return {
            "x1": float(offset_x) + float(x1) * float(scale_x),
            "y1": float(offset_y) + float(y1) * float(scale_y),
            "x2": float(offset_x) + float(x2) * float(scale_x),
            "y2": float(offset_y) + float(y2) * float(scale_y),
            "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }
    except Exception:
        return {}


def _sam_box_fallback_diag(reason: str) -> Dict[str, Any]:
    return {
        "candidate_masks": 0,
        "accepted_masks": 0,
        "guard_rejections": 0,
        "selected_source": "fallback",
        "fallback_reason": reason,
        "clipped": False,
        "outside_guard_ratio": 0.0,
        "detector_mask_ratio": 0.0,
        "detector_coverage": 0.0,
        "area_ratio": 1.0,
    }


def _select_sam_box_from_masks(
    masks_data: Any,
    *,
    detector_box: Tuple[float, float, float, float],
    guard_box: Tuple[float, float, float, float],
    rel_detector: Tuple[float, float, float, float],
    gx1: int,
    gy1: int,
    crop_w: int,
    crop_h: int,
    img_w: int,
    img_h: int,
    scaled_w: Optional[int] = None,
    scaled_h: Optional[int] = None,
    rel_detector_scaled: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[Tuple[float, float, float, float], Dict[str, Any]]:
    import numpy as np

    if getattr(masks_data, "size", 0) == 0:
        return detector_box, _sam_box_fallback_diag("no_masks")

    eff_w = int(scaled_w) if scaled_w is not None else int(crop_w)
    eff_h = int(scaled_h) if scaled_h is not None else int(crop_h)
    eff_rel_detector = rel_detector_scaled if rel_detector_scaled is not None else rel_detector
    dx1, dy1, dx2, dy2 = _int_box_bounds(eff_rel_detector, eff_w, eff_h)
    detector_area = max(1.0, _box_area(eff_rel_detector))
    scale_x = (float(crop_w) / float(eff_w)) if eff_w > 0 else 1.0
    scale_y = (float(crop_h) / float(eff_h)) if eff_h > 0 else 1.0
    candidates: List[Dict[str, Any]] = []
    for mask_idx in range(int(masks_data.shape[0])):
        mask = masks_data[mask_idx].astype(bool)
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if not (np.any(rows) and np.any(cols)):
            continue

        detector_pixels = int(np.count_nonzero(mask[dy1:dy2, dx1:dx2]))
        mask_area = int(np.count_nonzero(mask))
        if mask_area <= 0:
            continue

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        local_box = (
            float(cmin),
            float(rmin),
            float(cmax + 1),
            float(rmax + 1),
        )
        abs_box = (
            float(gx1) + local_box[0] * scale_x,
            float(gy1) + local_box[1] * scale_y,
            float(gx1) + local_box[2] * scale_x,
            float(gy1) + local_box[3] * scale_y,
        )
        area_ratio = _box_area(local_box) / detector_area if detector_area > 0 else 0.0
        detector_mask_ratio = float(detector_pixels) / float(mask_area)
        detector_coverage = float(detector_pixels) / float(detector_area)
        candidates.append({
            "box": abs_box,
            "polygon": _mask_to_abs_polygon(
                mask,
                offset_x=float(gx1),
                offset_y=float(gy1),
                scale_x=scale_x,
                scale_y=scale_y,
            ),
            "mask_tile": _mask_crop_to_overlay_tile(
                mask,
                local_box=local_box,
                offset_x=float(gx1),
                offset_y=float(gy1),
                scale_x=scale_x,
                scale_y=scale_y,
            ),
            "outside_guard_ratio": 0.0,
            "detector_mask_ratio": detector_mask_ratio,
            "detector_coverage": detector_coverage,
            "area_ratio": area_ratio,
            "clipped": False,
        })

    chosen_box, chosen_diag = _choose_guarded_sam_box(
        detector_box,
        guard_box,
        candidates,
        overlap_threshold=float(_LABELER_SAM_TIGHT_OVERLAP_RATIO),
    )
    if chosen_box is None:
        return detector_box, chosen_diag
    return _clip_box_xyxy(chosen_box, img_w, img_h), chosen_diag


def _sam_refine_one_box(
    img_array: Any,
    prompt_box: Tuple[float, float, float, float],
    *,
    detector_box: Tuple[float, float, float, float],
    guard_box: Tuple[float, float, float, float],
) -> Tuple[Tuple[float, float, float, float], Dict[str, Any]]:
    img_h = int(getattr(img_array, "shape", [0, 0])[0] or 0)
    img_w = int(getattr(img_array, "shape", [0, 0])[1] or 0)
    gx1, gy1, gx2, gy2 = _int_box_bounds(guard_box, img_w, img_h)
    if gx2 <= gx1 or gy2 <= gy1:
        return detector_box, _sam_box_fallback_diag("invalid_guard_crop")

    crop = img_array[gy1:gy2, gx1:gx2]
    if getattr(crop, "size", 0) == 0:
        return detector_box, _sam_box_fallback_diag("empty_guard_crop")

    rel_prompt = (
        float(prompt_box[0]) - float(gx1),
        float(prompt_box[1]) - float(gy1),
        float(prompt_box[2]) - float(gx1),
        float(prompt_box[3]) - float(gy1),
    )
    rel_detector = (
        float(detector_box[0]) - float(gx1),
        float(detector_box[1]) - float(gy1),
        float(detector_box[2]) - float(gx1),
        float(detector_box[3]) - float(gy1),
    )
    crop_h = int(getattr(crop, "shape", [0, 0])[0] or 0)
    crop_w = int(getattr(crop, "shape", [0, 0])[1] or 0)
    rel_prompt = _clip_box_xyxy(rel_prompt, crop_w, crop_h)
    rel_detector = _clip_box_xyxy(rel_detector, crop_w, crop_h)

    scaled_w, scaled_h = crop_w, crop_h
    rel_prompt_scaled = rel_prompt
    rel_detector_scaled = rel_detector
    try:
        from .backend import LocalBackend, get_backend
        # Encode the numpy crop as JPEG bytes for the backend boundary. SAM is
        # robust to JPEG q=92; bandwidth savings vs PNG matter on ModalBackend.
        from PIL import Image as _PILImage
        backend = get_backend()
        sam_max_dim = int(getattr(settings, "cv_sam_max_dim", 1024) or 0)
        if (
            not isinstance(backend, LocalBackend)
            and sam_max_dim > 0
            and max(crop_w, crop_h) > sam_max_dim
        ):
            down_scale = float(sam_max_dim) / float(max(crop_w, crop_h))
            scaled_w = max(1, min(sam_max_dim, int(round(crop_w * down_scale))))
            scaled_h = max(1, min(sam_max_dim, int(round(crop_h * down_scale))))
            down_x = float(scaled_w) / float(crop_w)
            down_y = float(scaled_h) / float(crop_h)
            rel_prompt_scaled = _clip_box_xyxy(
                (
                    rel_prompt[0] * down_x,
                    rel_prompt[1] * down_y,
                    rel_prompt[2] * down_x,
                    rel_prompt[3] * down_y,
                ),
                scaled_w,
                scaled_h,
            )
            rel_detector_scaled = _clip_box_xyxy(
                (
                    rel_detector[0] * down_x,
                    rel_detector[1] * down_y,
                    rel_detector[2] * down_x,
                    rel_detector[3] * down_y,
                ),
                scaled_w,
                scaled_h,
            )
        crop_pil = _PILImage.fromarray(crop)
        resized_pil = None
        try:
            out_pil = crop_pil
            if (scaled_w, scaled_h) != (crop_w, crop_h):
                resized_pil = crop_pil.resize((scaled_w, scaled_h), _PILImage.Resampling.BILINEAR)
                out_pil = resized_pil
            _buf = io.BytesIO()
            out_pil.save(_buf, format="JPEG", quality=92)
            crop_bytes = _buf.getvalue()
        finally:
            if resized_pil is not None:
                resized_pil.close()
            crop_pil.close()
        masks_data = backend.sam_refine_crop(crop_bytes, list(rel_prompt_scaled))
    except TimeoutError:
        raise
    except Exception as e:
        log_action("viz_sam_box_error", "error", str(e))
        return detector_box, _sam_box_fallback_diag("sam_error")

    return _select_sam_box_from_masks(
        masks_data,
        detector_box=detector_box,
        guard_box=guard_box,
        rel_detector=rel_detector,
        gx1=gx1,
        gy1=gy1,
        crop_w=crop_w,
        crop_h=crop_h,
        img_w=img_w,
        img_h=img_h,
        scaled_w=scaled_w,
        scaled_h=scaled_h,
        rel_detector_scaled=rel_detector_scaled,
    )


def _sam_refine_boxes_batch(
    img_array: Any,
    prompt_boxes: List[List[float]],
    *,
    detector_boxes: Optional[List[List[float]]] = None,
    guard_boxes: Optional[List[List[float]]] = None,
    img: Optional[Image.Image] = None,
    raw_bytes: Optional[bytes] = None,
) -> Tuple[
    List[Tuple[float, float, float, float]],
    List[Dict[str, Any]],
    List[List[Tuple[float, float]]],
    List[Dict[str, Any]],
]:
    """Use SAM to refine detector boxes while keeping outputs inside guard rails."""
    from .backend import get_backend, ModalBackend

    sam_max_dim = int(getattr(settings, "cv_sam_max_dim", 1024) or 0)

    det_boxes = [
        [float(v) for v in (detector_boxes[i] if detector_boxes and i < len(detector_boxes) else prompt_boxes[i])]
        for i in range(len(prompt_boxes))
    ]
    grd_boxes = [
        [float(v) for v in (guard_boxes[i] if guard_boxes and i < len(guard_boxes) else det_boxes[i])]
        for i in range(len(prompt_boxes))
    ]

    backend = get_backend()
    sam_avail_fn = getattr(backend, "is_sam_available", None)
    if callable(sam_avail_fn):
        sam_available = bool(sam_avail_fn())
    else:
        # Backward compatibility for minimal test stubs that do not inherit CVBackend.
        sam_available = hasattr(backend, "sam_refine_crops_batch") or hasattr(backend, "sam_refine_crop")

    if not sam_available:
        diags = [
            {
                "box_index": int(i),
                "candidate_masks": 0,
                "accepted_masks": 0,
                "guard_rejections": 0,
                "selected_source": "fallback",
                "fallback_reason": "sam_unavailable",
                "clipped": False,
                "polygon": [],
                "outside_guard_ratio": 0.0,
                "detector_mask_ratio": 0.0,
                "detector_coverage": 0.0,
                "area_ratio": 1.0,
            }
            for i in range(len(det_boxes))
        ]
        return [tuple(pb) for pb in det_boxes], diags, [[] for _ in range(len(det_boxes))], [{} for _ in range(len(det_boxes))]

    img_h = int(getattr(img_array, "shape", [0, 0])[0] or 0)
    img_w = int(getattr(img_array, "shape", [0, 0])[1] or 0)
    n_boxes = len(prompt_boxes)

    per_box_results: List[Optional[Tuple[Tuple[float, float, float, float], Dict[str, Any]]]] = [None] * n_boxes
    valid_entries: List[Dict[str, Any]] = []

    for i, prompt_box in enumerate(prompt_boxes):
        detector_box = _clip_box_xyxy(det_boxes[i], img_w, img_h)
        guard_box = _clip_box_xyxy(grd_boxes[i], img_w, img_h)
        gx1, gy1, gx2, gy2 = _int_box_bounds(guard_box, img_w, img_h)
        if gx2 <= gx1 or gy2 <= gy1:
            per_box_results[i] = (detector_box, _sam_box_fallback_diag("invalid_guard_crop"))
            continue

        crop = img_array[gy1:gy2, gx1:gx2]
        if getattr(crop, "size", 0) == 0:
            per_box_results[i] = (detector_box, _sam_box_fallback_diag("empty_guard_crop"))
            continue

        crop_h = int(getattr(crop, "shape", [0, 0])[0] or 0)
        crop_w = int(getattr(crop, "shape", [0, 0])[1] or 0)
        # The batch RPC slices full-resolution crops. Preserve the configured
        # per-crop bound and inverse coordinate transform for oversized inputs.
        if isinstance(backend, ModalBackend) and 0 < sam_max_dim < max(crop_w, crop_h):
            per_box_results[i] = _sam_refine_one_box(
                img_array, prompt_box, detector_box=detector_box, guard_box=guard_box,
            )
            continue
        rel_prompt = _clip_box_xyxy(
            (
                float(prompt_box[0]) - float(gx1),
                float(prompt_box[1]) - float(gy1),
                float(prompt_box[2]) - float(gx1),
                float(prompt_box[3]) - float(gy1),
            ),
            crop_w,
            crop_h,
        )
        rel_detector = _clip_box_xyxy(
            (
                float(detector_box[0]) - float(gx1),
                float(detector_box[1]) - float(gy1),
                float(detector_box[2]) - float(gx1),
                float(detector_box[3]) - float(gy1),
            ),
            crop_w,
            crop_h,
        )
        valid_entries.append({
            "box_idx": i,
            "prompt_box": tuple(float(v) for v in prompt_box),
            "detector_box": detector_box,
            "guard_box": guard_box,
            "guard_bounds": (gx1, gy1, gx2, gy2),
            "crop_w": crop_w,
            "crop_h": crop_h,
            "rel_prompt": rel_prompt,
            "rel_detector": rel_detector,
        })

    if valid_entries:
        batch_fn = getattr(backend, "sam_refine_crops_batch", None)
        if callable(batch_fn):
            crop_prompts = [
                (entry["guard_bounds"], list(entry["rel_prompt"]))
                for entry in valid_entries
            ]
            try:
                batch_masks = batch_fn(
                    img if img is not None else img_array,
                    crop_prompts,
                    raw_bytes=raw_bytes,
                )
            except TimeoutError:
                raise
            except Exception as e:
                log_action("viz_sam_box_error", "error", str(e))
                batch_masks = None

            if batch_masks is None:
                for entry in valid_entries:
                    per_box_results[entry["box_idx"]] = (
                        entry["detector_box"],
                        _sam_box_fallback_diag("sam_error"),
                    )
            else:
                for entry_idx, entry in enumerate(valid_entries):
                    masks_data = batch_masks[entry_idx] if entry_idx < len(batch_masks) else None
                    gx1, gy1, _gx2, _gy2 = entry["guard_bounds"]
                    per_box_results[entry["box_idx"]] = _select_sam_box_from_masks(
                        masks_data,
                        detector_box=entry["detector_box"],
                        guard_box=entry["guard_box"],
                        rel_detector=entry["rel_detector"],
                        gx1=gx1,
                        gy1=gy1,
                        crop_w=entry["crop_w"],
                        crop_h=entry["crop_h"],
                        img_w=img_w,
                        img_h=img_h,
                    )
        else:
            # Compatibility path for minimal test stubs that only implement sam_refine_crop.
            for entry in valid_entries:
                per_box_results[entry["box_idx"]] = _sam_refine_one_box(
                    img_array,
                    entry["prompt_box"],
                    detector_box=entry["detector_box"],
                    guard_box=entry["guard_box"],
                )

    refined_boxes: List[Tuple[float, float, float, float]] = []
    polygons: List[List[Tuple[float, float]]] = []
    mask_tiles: List[Dict[str, Any]] = []
    diags: List[Dict[str, Any]] = []
    for i in range(n_boxes):
        chosen_box, chosen_diag = per_box_results[i]
        refined_boxes.append(chosen_box)
        polygons.append([
            (float(x), float(y))
            for x, y in list(chosen_diag.get("polygon") or [])
        ])
        mask_tiles.append(dict(chosen_diag.get("mask_tile") or {}))
        chosen_diag["box_index"] = int(i)
        diags.append(chosen_diag)

    _empty_cuda_cache()

    return refined_boxes, diags, polygons, mask_tiles


def _refine_absolute_boxes_with_diagnostics(
    img: Image.Image,
    img_array: Any,
    boxes: List[Tuple[float, float, float, float]],
    *,
    passes: int = 1,
    raw_bytes: Optional[bytes] = None,
) -> RefineBoxesResult:
    img_w, img_h = img.size
    detector_boxes = [
        _clip_box_xyxy(box, img_w, img_h)
        for box in list(boxes or [])
        if _box_area(box) > 0
    ]
    if not detector_boxes:
        return RefineBoxesResult(boxes=[], summary=_fallback_sam_box_diag(0, "no_boxes", passes=passes))

    guard_boxes = [
        _expand_box(
            box[0],
            box[1],
            box[2],
            box[3],
            float(_LABELER_SAM_GUARD_PAD_PCT),
            img_w,
            img_h,
        )
        for box in detector_boxes
    ]
    current_prompt_boxes = [
        _expand_box_with_guard(
            box,
            float(_LABELER_SAM_PROMPT_PAD_PCT),
            guard_boxes[i],
            img_w,
            img_h,
        )
        for i, box in enumerate(detector_boxes)
    ]

    last_diags: List[Dict[str, Any]] = []
    last_polygons: List[List[Tuple[float, float]]] = [[] for _ in range(len(detector_boxes))]
    last_mask_tiles: List[Dict[str, Any]] = [{} for _ in range(len(detector_boxes))]
    current_boxes = list(detector_boxes)
    pass_count = max(1, int(passes or 1))
    for pass_idx in range(pass_count):
        current_boxes, diags, polygons, mask_tiles = _sam_refine_boxes_batch(
            img_array,
            [list(b) for b in current_prompt_boxes],
            detector_boxes=[list(b) for b in detector_boxes],
            guard_boxes=[list(b) for b in guard_boxes],
            img=img,
            raw_bytes=raw_bytes,
        )
        for diag in diags:
            diag["pass"] = int(pass_idx + 1)
        last_diags = diags
        last_polygons = polygons
        last_mask_tiles = mask_tiles
        current_prompt_boxes = [
            _expand_box_with_guard(
                current_boxes[i],
                float(_LABELER_SAM_PROMPT_PAD_PCT),
                guard_boxes[i],
                img_w,
                img_h,
            )
            for i in range(len(current_boxes))
        ]

    return RefineBoxesResult(
        boxes=[_clip_box_xyxy(box, img_w, img_h) for box in current_boxes],
        summary=_summarize_sam_refine_diags(last_diags, passes=pass_count),
        polygons=list(last_polygons or []),
        mask_tiles=list(last_mask_tiles or []),
    )

def detect_with_sam(image_bytes: bytes) -> DetectWithSamResult:
    """Run YOLO detection then refine all boxes in a batched SAM call."""
    import numpy as np
    img = _open_rgb_image(io.BytesIO(image_bytes))
    img = _enforce_max_dim(img)
    img_array = np.array(img)
    
    dets = _run_yolo(img)
    if not dets:
        return DetectWithSamResult(boxed_jpeg=image_bytes, boxes=[])

    refine_result = _refine_absolute_boxes_with_diagnostics(
        img,
        img_array,
        [d.xyxy for d in dets],
        passes=1,
        raw_bytes=image_bytes,
    )
    refined_boxes = refine_result.boxes

    #Draw refined boxes
    refined_dets = [Det(xyxy=b, conf=d.conf) for b, d in zip(refined_boxes, dets)]
    annotated = _draw_boxes(img.copy(), refined_dets)
    
    buf = io.BytesIO()
    annotated.save(buf, format="JPEG")
    return DetectWithSamResult(boxed_jpeg=buf.getvalue(), boxes=refined_boxes)

def refine_boxes(
    image_bytes: bytes,
    boxes: List[Tuple[float, float, float, float]],
    *,
    passes: int = 1,
) -> List[Tuple[float, float, float, float]]:
    """Refine provided YOLO-normalized boxes with SAM in batches; returns absolute xyxy boxes."""
    return refine_boxes_with_diagnostics(image_bytes, boxes, passes=passes).boxes


def refine_boxes_with_diagnostics(
    image_bytes: bytes,
    boxes: List[Tuple[float, float, float, float]],
    *,
    passes: int = 1,
) -> RefineBoxesResult:
    """Refine YOLO-normalized boxes with detector-guided SAM and return diagnostics."""
    if not boxes:
        return RefineBoxesResult(boxes=[], summary=_fallback_sam_box_diag(0, "no_boxes", passes=passes))

    import numpy as np
    with _budgeted_rgb_image(image_bytes, include_numpy_copy=True) as img:
        img_array = np.array(img)
        try:
            img_w, img_h = img.size

            absolute_boxes: List[Tuple[float, float, float, float]] = []
            for box in boxes:
                try:
                    cx, cy, w, h = [float(x) for x in box]
                except Exception:
                    continue
                if w <= 0 or h <= 0:
                    continue
                x1 = (cx - w / 2) * img_w
                y1 = (cy - h / 2) * img_h
                x2 = (cx + w / 2) * img_w
                y2 = (cy + h / 2) * img_h
                absolute_boxes.append((x1, y1, x2, y2))

            if not absolute_boxes:
                return RefineBoxesResult(boxes=[], summary=_fallback_sam_box_diag(0, "invalid_boxes", passes=passes))

            return _refine_absolute_boxes_with_diagnostics(
                img,
                img_array,
                absolute_boxes,
                passes=passes,
                raw_bytes=image_bytes,
            )
        finally:
            del img_array


def detect_and_refine_with_diagnostics(
    image_bytes: bytes,
    *,
    passes: int = 1,
    include_boxed_image: bool = False,
    detect_deadline: Optional[float] = None,
    sam_timeout_sec: Optional[float] = None,
    on_detect_done: Optional[Callable[[], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> DetectAndRefineResult:
    """Decode once under image_budget.BUDGET, run YOLO detection, then inline SAM refine."""
    import numpy as np
    from .backend import remote_call_deadline

    with _budgeted_rgb_image(image_bytes, include_numpy_copy=True) as img:
        image_size = (int(img.size[0]), int(img.size[1]))
        t_detect = time.perf_counter()
        detect_ctx = (
            remote_call_deadline(detect_deadline)
            if detect_deadline is not None
            else contextlib.nullcontext()
        )
        with detect_ctx:
            dets = _run_yolo(img, raw_bytes=image_bytes)
        detect_ms = (time.perf_counter() - t_detect) * 1000.0

        boxed_jpeg = b""
        if include_boxed_image:
            annotated = _draw_boxes(img.copy(), dets)
            try:
                buf = io.BytesIO()
                annotated.save(buf, format="JPEG")
                boxed_jpeg = buf.getvalue()
            finally:
                try:
                    annotated.close()
                except Exception:
                    pass

        results = [{"box": d.xyxy, "conf": d.conf} for d in dets]
        if on_detect_done is not None:
            try:
                on_detect_done()
            except Exception:
                pass

        raw_boxes_abs: List[Tuple[float, float, float, float]] = []
        for d in dets:
            try:
                x1, y1, x2, y2 = [float(v) for v in d.xyxy]
            except Exception:
                continue
            raw_boxes_abs.append((x1, y1, x2, y2))

        if not raw_boxes_abs or (cancel_event is not None and cancel_event.is_set()):
            return DetectAndRefineResult(
                boxed_jpeg=boxed_jpeg,
                results=results,
                image_size=image_size,
                detect_ms=detect_ms,
                sam_ms=0.0,
                refine=None,
            )

        sam_started = time.monotonic()
        t_sam = time.perf_counter()
        img_array = np.array(img)
        try:
            sam_ctx = (
                remote_call_deadline(sam_started + max(0.0, float(sam_timeout_sec)))
                if sam_timeout_sec is not None
                else contextlib.nullcontext()
            )
            with sam_ctx:
                refine_result = _refine_absolute_boxes_with_diagnostics(
                    img,
                    img_array,
                    raw_boxes_abs,
                    passes=passes,
                    raw_bytes=image_bytes,
                )
        except Exception as e:
            raise InlineSamRefineError(
                e,
                timed_out=isinstance(e, (TimeoutError, asyncio.TimeoutError)),
            ) from e
        finally:
            del img_array
        sam_ms = (time.perf_counter() - t_sam) * 1000.0

        return DetectAndRefineResult(
            boxed_jpeg=boxed_jpeg,
            results=results,
            image_size=image_size,
            detect_ms=detect_ms,
            sam_ms=sam_ms,
            refine=refine_result,
        )


def warm_labeler_detector() -> dict:
    """Preload detector/SAM and run one tiny pass to avoid first-request cold start."""
    t0 = time.perf_counter()
    try:
        img = Image.new("RGB", (384, 384), color=(32, 32, 32))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        detect_with_sam(buf.getvalue())
        return {
            "ready": True,
            "sec": round(time.perf_counter() - t0, 3),
        }
    except Exception as e:
        log_action("labeler_detector_warm_error", f"type={type(e).__name__}", str(e))
        return {
            "ready": False,
            "sec": round(time.perf_counter() - t0, 3),
            "error": str(e),
        }

def get_all_cats() -> List[str]:
    """Return sorted list of all unique cat names from the gallery."""
    _ensure_gallery()
    gallery = _current_gallery_snapshot()
    if not gallery.names:
        return []
    return sorted(set(gallery.names))


def refresh_gallery(path: Optional[str] = None) -> dict:
    """Reload gallery tensors from disk without waiting for process restart."""
    global _labeler_ref_cache, _labeler_ref_ready, _labeler_ref_task
    global _gallery_version_seq, _gallery_loaded_signature
    global _labeler_ref_progress_total, _labeler_ref_progress_built
    global _manual_ref_cache, _manual_ref_ready, _manual_ref_task, _manual_ref_progress_total, _manual_ref_progress_built, _manual_ref_per_cat
    global _thumb_cache, _resolved_gallery_path_cache, _gallery_crop_roots
    try:
        snapshot, target = _load_gallery_snapshot(path)

        with _gallery_lock:
            settings.cv_gallery_path = str(target)
            _publish_gallery_snapshot(snapshot)
            _gallery_version_seq += 1
            _gallery_loaded_signature = _compute_gallery_file_signature(target)
            # Force ref cache rebuild against newest gallery.
            _labeler_ref_cache = {}
            _labeler_ref_ready = False
            _labeler_ref_task = None
            _labeler_ref_progress_total = 0
            _labeler_ref_progress_built = 0
            _manual_ref_cache = {}
            _manual_ref_ready = False
            _manual_ref_task = None
            _manual_ref_progress_total = 0
            _manual_ref_progress_built = 0
            _manual_ref_per_cat = 0
            _thumb_cache = {}
            _resolved_gallery_path_cache = {}
            _gallery_crop_roots = None

        return {
            "ok": True,
            "path": str(target),
            "embeddings": int(snapshot.emb.shape[0]) if snapshot.emb is not None else 0,
            "cats": int(len(set(snapshot.names))),
            "records": int(len(snapshot.records)),
        }
    except Exception as e:
        log_action("viz_gallery_refresh_error", "error", str(e))
        return {"ok": False, "error": str(e)}
