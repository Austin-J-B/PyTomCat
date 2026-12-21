"""Concurrency regression tests for immutable gallery snapshots and SAM locking.

Covers:
1. Cold-start _ensure_gallery under concurrent threads loads once without _clf_lock.
2. Concurrent refresh_gallery with identify_boxes, identify_cats, and
   manual_review_candidates produces zero IndexErrors and zero cross-generation
   cat name or reference mismatches.
3. refresh_gallery performs disk I/O outside _gallery_lock and without _clf_lock,
   and safely resets reference caches under _gallery_lock.
4. Direct monkeypatches to legacy gallery globals are honored and cleanly restored.
5. Concurrent LocalBackend.sam_refine_crop calls serialize via V._sam_lock.

Run:
    python scripts/test_vision_concurrency.py
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import _test_support  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image

from tomcat.config import settings
from tomcat.vision import backend as B
from tomcat.vision import gallery_file
from tomcat.vision import vision as V

FAILURES: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  PASS {label}")
    else:
        msg = f"  FAIL {label}" + (f": {detail}" if detail else "")
        print(msg)
        FAILURES.append(msg)


def _make_jpeg_bytes(w: int = 64, h: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=(120, 90, 60)).save(buf, format="JPEG")
    return buf.getvalue()


def _write_generation(
    path: Path,
    *,
    cat_specs: list[tuple[str, list[float], list[int]]],
) -> Path:
    """Write a synthetic .npz gallery with deterministic embeddings and serials."""
    embs: list[list[float]] = []
    labels: list[int] = []
    paths: list[str] = []
    records: list[dict] = []
    class_to_idx: dict[str, int] = {}

    for class_idx, (cat_name, vec, serials) in enumerate(cat_specs):
        class_to_idx[cat_name] = class_idx
        for crop_num, serial in enumerate(serials, start=1):
            embs.append(list(vec))
            labels.append(class_idx)
            p = f"crop://sn{serial}_c{crop_num}:{cat_name}"
            paths.append(p)
            records.append(
                {
                    "cat_name": cat_name,
                    "serial": serial,
                    "crop": crop_num,
                    "crop_id": f"sn{serial}_c{crop_num}",
                    "path": p,
                    "source": "test",
                }
            )

    written = gallery_file.save_npz(
        path,
        {
            "emb": np.asarray(embs, dtype=np.float32),
            "label": np.asarray(labels, dtype=np.int64),
            "class_to_idx": class_to_idx,
            "path": paths,
            "records": records,
        },
    )
    return Path(written)


def _reset_gallery_empty() -> None:
    with V._gallery_lock:
        V._publish_gallery_snapshot(
            V._make_gallery_snapshot(
                emb=None,
                names=[],
                paths=[],
                records=[],
                cat_indices={},
            )
        )


def test_cold_start_ensure_gallery_concurrency() -> None:
    print("\n[1] concurrent _ensure_gallery loads once and does not acquire _clf_lock")
    orig_path = settings.cv_gallery_path
    orig_snap = V._gallery_snapshot
    with tempfile.TemporaryDirectory() as tmp:
        gal_path = _write_generation(
            Path(tmp) / "gen_cold.npz",
            cat_specs=[
                ("Miso", [1.0, 0.0, 0.0, 0.0], [101, 102]),
                ("Twix", [0.0, 1.0, 0.0, 0.0], [103, 104]),
            ],
        )
        _reset_gallery_empty()
        settings.cv_gallery_path = str(gal_path)

        real_read = gallery_file.read_gallery
        read_calls = 0
        read_lock = threading.Lock()

        def slow_read(p):
            nonlocal read_calls
            with read_lock:
                read_calls += 1
            time.sleep(0.03)
            return real_read(p)

        n_threads = 8
        barrier = threading.Barrier(n_threads)
        observed: list[tuple] = []
        errors: list[Exception] = []

        def worker():
            try:
                barrier.wait(timeout=5.0)
                V._ensure_gallery()
                snap = V._current_gallery_snapshot()
                observed.append(
                    (
                        snap.emb is not None and snap.emb.shape == (4, 4),
                        len(snap.names),
                        len(snap.paths),
                        len(snap.records),
                        sorted(snap.cat_indices.keys()),
                    )
                )
            except Exception as exc:
                errors.append(exc)

        try:
            # Hold _clf_lock on main thread to prove _ensure_gallery uses _gallery_lock.
            with V._clf_lock, mock.patch.object(gallery_file, "read_gallery", slow_read):
                threads = [threading.Thread(target=worker) for _ in range(n_threads)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5.0)
                still_alive = [t for t in threads if t.is_alive()]

            check("all cold-start threads finished while _clf_lock held", len(still_alive) == 0)
            check("no exceptions during cold-start", len(errors) == 0, str(errors))
            check("read_gallery called exactly once", read_calls == 1, f"calls={read_calls}")
            expected = (True, 4, 4, 4, ["Miso", "Twix"])
            check(
                "all threads observed complete consistent snapshot",
                len(observed) == n_threads and all(row == expected for row in observed),
                str(observed[:2]),
            )
            check(
                "legacy globals synchronized with snapshot",
                V._gallery_emb is V._gallery_snapshot.emb
                and list(V._gallery_names) == list(V._gallery_snapshot.names)
                and list(V._gallery_paths) == list(V._gallery_snapshot.paths)
                and list(V._gallery_records) == list(V._gallery_snapshot.records)
                and sorted(V._gallery_cat_indices.keys()) == ["Miso", "Twix"],
            )
        finally:
            settings.cv_gallery_path = orig_path
            with V._gallery_lock:
                V._publish_gallery_snapshot(orig_snap)


def test_concurrent_refresh_and_identify() -> None:
    print("\n[2] concurrent refresh_gallery with identify_boxes, identify_cats, and manual_review_candidates")
    orig_path = settings.cv_gallery_path
    orig_snap = V._gallery_snapshot
    jpeg_bytes = _make_jpeg_bytes(64, 64)

    gen_a_cats = {"AlphaA", "BetaA"}
    gen_a_serials = {"AlphaA": {1001, 1002}, "BetaA": {1003, 1004}}
    gen_b_cats = {"GammaB", "DeltaB"}
    gen_b_serials = {
        "GammaB": {2001, 2002, 2003, 2004, 2005},
        "DeltaB": {2006, 2007, 2008, 2009, 2010},
    }

    with tempfile.TemporaryDirectory() as tmp:
        path_a = _write_generation(
            Path(tmp) / "gen_a.npz",
            cat_specs=[
                ("AlphaA", [1.0, 0.0, 0.0, 0.0], [1001, 1002]),
                ("BetaA", [0.0, 1.0, 0.0, 0.0], [1003, 1004]),
            ],
        )
        path_b = _write_generation(
            Path(tmp) / "gen_b.npz",
            cat_specs=[
                ("GammaB", [1.0, 0.0, 0.0, 0.0], [2001, 2002, 2003, 2004, 2005]),
                ("DeltaB", [0.0, 1.0, 0.0, 0.0], [2006, 2007, 2008, 2009, 2010]),
            ],
        )

        class YieldingStubBackend:
            supports_local_tensor_embed = False

            def detect_and_embed(self, image_bytes, *, conf, detect_imgsz, pad_pct):
                time.sleep(0.0005)
                return {
                    "image_size": (64, 64),
                    "detections": [
                        {
                            "box": (8.0, 8.0, 56.0, 56.0),
                            "crop_box": (8.0, 8.0, 56.0, 56.0),
                            "conf": 0.95,
                            "embedding": [1.0, 0.0, 0.0, 0.0],
                        }
                    ],
                }

            def embed_crops(self, crops):
                time.sleep(0.0005)
                return np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(crops), 1))

        stop = threading.Event()
        errors: list[str] = []
        seen_gens: set[str] = set()
        seen_lock = threading.Lock()
        counts = {"boxes": 0, "cats": 0, "manual": 0, "refreshes": 0}

        def record_gen(g: str) -> None:
            with seen_lock:
                seen_gens.add(g)

        def validate_candidates(source: str, candidates: list[dict], check_refs: bool) -> None:
            names = {c["name"] for c in candidates}
            if names == gen_a_cats:
                gen = "A"
                expected_top = "AlphaA"
                serial_map = gen_a_serials
            elif names == gen_b_cats:
                gen = "B"
                expected_top = "GammaB"
                serial_map = gen_b_serials
            else:
                errors.append(f"{source}: cross-generation names {names}")
                return
            record_gen(gen)
            if candidates[0]["name"] != expected_top:
                errors.append(f"{source}: expected top {expected_top}, got {candidates[0]['name']}")
            if check_refs:
                for c in candidates:
                    allowed = serial_map[c["name"]]
                    refs = c.get("refs") or []
                    if not refs:
                        errors.append(f"{source}: missing refs for {c['name']}")
                    for ref in refs:
                        if ref.get("serial") not in allowed:
                            errors.append(
                                f"{source}: ref serial {ref.get('serial')} does not belong to {c['name']} ({allowed})"
                            )

        def writer():
            try:
                for i in range(40):
                    res = V.refresh_gallery(str(path_b if i % 2 == 0 else path_a))
                    if not res.get("ok"):
                        errors.append(f"refresh_gallery failed: {res}")
                    counts["refreshes"] += 1
            except Exception as exc:
                errors.append(f"writer exception: {type(exc).__name__}: {exc}")
            finally:
                stop.set()

        def reader_boxes():
            try:
                while not stop.is_set():
                    res = V.identify_boxes(
                        jpeg_bytes,
                        [(0.5, 0.5, 0.5, 0.5)],
                        top_k=5,
                        refs_per=2,
                        rerank=True,
                        include_ref_thumbs=False,
                    )
                    if not res.results:
                        errors.append("identify_boxes returned empty results")
                        continue
                    validate_candidates("identify_boxes", res.results[0]["candidates"], check_refs=True)
                    counts["boxes"] += 1
            except Exception as exc:
                errors.append(f"reader_boxes exception: {type(exc).__name__}: {exc}")

        def reader_cats():
            try:
                while not stop.is_set():
                    res = V.identify(jpeg_bytes)
                    if not res.results:
                        errors.append("identify returned empty results")
                        continue
                    top5 = res.results[0]["top5"]
                    cands = [{"name": n, "conf": c} for n, c in top5]
                    validate_candidates("identify", cands, check_refs=False)
                    counts["cats"] += 1
            except Exception as exc:
                errors.append(f"reader_cats exception: {type(exc).__name__}: {exc}")

        def reader_manual():
            try:
                while not stop.is_set():
                    rows = V.manual_review_candidates(
                        jpeg_bytes,
                        (0.5, 0.5, 0.5, 0.5),
                        refs_per=2,
                        query_ref_cat_limit=2,
                        rerank=False,
                    )
                    if not rows:
                        errors.append("manual_review_candidates returned empty rows")
                        continue
                    validate_candidates("manual_review_candidates", rows, check_refs=True)
                    counts["manual"] += 1
            except Exception as exc:
                errors.append(f"reader_manual exception: {type(exc).__name__}: {exc}")

        try:
            init_res = V.refresh_gallery(str(path_a))
            check("initial refresh_gallery succeeded", init_res.get("ok") is True, str(init_res))
            stub = YieldingStubBackend()
            with mock.patch.object(B, "get_backend", lambda: stub):
                threads = [
                    threading.Thread(target=writer),
                    threading.Thread(target=reader_boxes),
                    threading.Thread(target=reader_cats),
                    threading.Thread(target=reader_manual),
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=15.0)
                still_alive = [t for t in threads if t.is_alive()]

            check("all reader/writer threads finished", len(still_alive) == 0)
            check("zero errors or cross-generation mismatches", len(errors) == 0, "; ".join(errors[:5]))
            check(
                "all three identify paths ran concurrently with refreshes",
                counts["refreshes"] == 40
                and counts["boxes"] > 0
                and counts["cats"] > 0
                and counts["manual"] > 0,
                str(counts),
            )
            check("readers observed both generations", seen_gens == {"A", "B"}, str(seen_gens))
        finally:
            settings.cv_gallery_path = orig_path
            with V._gallery_lock:
                V._publish_gallery_snapshot(orig_snap)


def test_refresh_gallery_locking_and_cache_reset() -> None:
    print("\n[3] refresh_gallery reads disk outside _gallery_lock and without _clf_lock, resets caches")
    orig_path = settings.cv_gallery_path
    orig_snap = V._gallery_snapshot
    with tempfile.TemporaryDirectory() as tmp:
        gal_path = _write_generation(
            Path(tmp) / "gen_lock.npz",
            cat_specs=[("Pesto", [1.0, 0.0, 0.0, 0.0], [301, 302])],
        )
        real_read = gallery_file.read_gallery
        io_lock_states: dict[str, bool] = {}

        def observing_read(p):
            io_lock_states["gallery_lock_held"] = V._gallery_lock.locked()
            io_lock_states["clf_lock_held_by_main"] = V._clf_lock.locked()
            return real_read(p)

        V._labeler_ref_cache = {"OldCat": {"emb": None, "refs": []}}
        V._labeler_ref_ready = True
        V._manual_ref_ready = True
        V._thumb_cache = {("old", 64): "abc"}
        V._resolved_gallery_path_cache = {"old": "/tmp/old"}

        result_box: dict = {}

        def run_refresh():
            result_box["res"] = V.refresh_gallery(str(gal_path))

        try:
            with V._clf_lock, mock.patch.object(gallery_file, "read_gallery", observing_read):
                t = threading.Thread(target=run_refresh)
                t.start()
                t.join(timeout=5.0)
                finished = not t.is_alive()

            res = result_box.get("res") or {}
            check("refresh_gallery completed while _clf_lock was held", finished)
            check("disk I/O ran without holding _gallery_lock", io_lock_states.get("gallery_lock_held") is False, str(io_lock_states))
            check("disk I/O ran while _clf_lock was held externally", io_lock_states.get("clf_lock_held_by_main") is True, str(io_lock_states))
            check(
                "refresh_gallery returned expected shape",
                res.get("ok") is True
                and res.get("embeddings") == 2
                and res.get("cats") == 1
                and res.get("records") == 2
                and res.get("path") == str(gal_path),
                str(res),
            )
            check(
                "reference and thumbnail caches were reset",
                V._labeler_ref_cache == {}
                and V._labeler_ref_ready is False
                and V._manual_ref_ready is False
                and V._thumb_cache == {}
                and V._resolved_gallery_path_cache == {},
            )
        finally:
            settings.cv_gallery_path = orig_path
            with V._gallery_lock:
                V._publish_gallery_snapshot(orig_snap)


def test_legacy_monkeypatch_compatibility() -> None:
    print("\n[4] direct monkeypatches to legacy globals are honored and cleanly restored")
    orig_snap = V._gallery_snapshot
    with V._gallery_lock:
        pub = V._make_gallery_snapshot(
            emb=V._l2_normalize(np.array([[1.0, 0.0]], dtype=np.float32)),
            names=["PublishedCat"],
            paths=["crop://sn1_c1:PublishedCat"],
            records=[{"cat_name": "PublishedCat", "serial": 1, "crop": 1, "crop_id": "sn1_c1", "path": "crop://sn1_c1:PublishedCat", "source": "test"}],
            cat_indices={"PublishedCat": np.asarray([0], dtype=np.int64)},
        )
        V._publish_gallery_snapshot(pub)

    real_emb, real_names, real_idx = V._gallery_emb, V._gallery_names, V._gallery_cat_indices
    try:
        V._gallery_emb = V._l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        V._gallery_names = ["PatchedA", "PatchedB"]
        V._rebuild_gallery_cat_indices()

        snap = V._current_gallery_snapshot()
        check("monkeypatched names visible in snapshot", list(snap.names) == ["PatchedA", "PatchedB"], str(snap.names))
        check("get_all_cats sees monkeypatched names", V.get_all_cats() == ["PatchedA", "PatchedB"])
        rows = V._rank_unique_candidates_for_similarity(
            V._gallery_emb @ np.array([0.0, 1.0], dtype=np.float32),
            rerank=False,
        )
        check("ranking uses monkeypatched gallery", [r[0] for r in rows] == ["PatchedB", "PatchedA"], str(rows))
    finally:
        V._gallery_emb, V._gallery_names, V._gallery_cat_indices = real_emb, real_names, real_idx

    try:
        restored = V._current_gallery_snapshot()
        check("restored legacy globals return original published snapshot", restored is pub)
    finally:
        with V._gallery_lock:
            V._publish_gallery_snapshot(orig_snap)


def test_local_sam_refine_crop_locking() -> None:
    print("\n[5] concurrent LocalBackend.sam_refine_crop serializes V._sam with V._sam_lock")
    crop_bytes = _make_jpeg_bytes(32, 32)
    backend = B.LocalBackend()

    in_flight = 0
    max_in_flight = 0
    lock_held_every_call = True
    state_lock = threading.Lock()

    def fake_sam(crop, *, bboxes, verbose, half):
        nonlocal in_flight, max_in_flight, lock_held_every_call
        held = V._sam_lock.locked()
        with state_lock:
            if not held:
                lock_held_every_call = False
            in_flight += 1
            if in_flight > max_in_flight:
                max_in_flight = in_flight
        try:
            time.sleep(0.025)
        finally:
            with state_lock:
                in_flight -= 1
        return ["dummy-sam-result"]

    def fake_extract(results):
        mask = np.zeros((1, 32, 32), dtype=bool)
        mask[0, 4:20, 4:20] = True
        return mask

    # Ensure torch.inference_mode is a real context manager when torch is stubbed.
    import torch

    orig_inf_mode = getattr(torch, "inference_mode", None)
    n_threads = 4
    barrier = threading.Barrier(n_threads)
    results_out: list = []
    errors: list[Exception] = []

    def worker():
        try:
            barrier.wait(timeout=5.0)
            out = backend.sam_refine_crop(crop_bytes, [4.0, 4.0, 20.0, 20.0])
            results_out.append(out)
        except Exception as exc:
            errors.append(exc)

    try:
        if isinstance(torch, mock.MagicMock):
            torch.inference_mode = contextlib.nullcontext
        with mock.patch.object(V, "_ensure_sam", lambda: None), \
                mock.patch.object(V, "_sam", fake_sam), \
                mock.patch.object(V, "_extract_sam_masks", fake_extract):
            threads = [threading.Thread(target=worker) for _ in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            still_alive = [t for t in threads if t.is_alive()]

        check("all concurrent SAM threads completed", len(still_alive) == 0)
        check("zero SAM exceptions", len(errors) == 0, str(errors))
        check("all SAM calls returned masks", len(results_out) == n_threads and all(m.shape == (1, 32, 32) for m in results_out))
        check("V._sam calls never overlapped", max_in_flight == 1, f"max_in_flight={max_in_flight}")
        check("V._sam_lock held on every V._sam invocation", lock_held_every_call)
    finally:
        if isinstance(torch, mock.MagicMock) and orig_inf_mode is not None:
            torch.inference_mode = orig_inf_mode


def main() -> int:
    print("=" * 70)
    print("vision concurrency tests (gallery snapshots + SAM lock)")
    print("=" * 70)

    test_cold_start_ensure_gallery_concurrency()
    test_concurrent_refresh_and_identify()
    test_refresh_gallery_locking_and_cache_reset()
    test_legacy_monkeypatch_compatibility()
    test_local_sam_refine_crop_locking()

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} failure(s).")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
