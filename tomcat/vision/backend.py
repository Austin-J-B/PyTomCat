"""Pluggable CV inference backends.

Abstracts WHERE heavy CV models run. The host process always owns the gallery
state and post-processing; only the GPU forward passes are routed.

Backends:
- LocalBackend: in-process, GPU on the host machine.
- ModalBackend: remote GPU via a deployed Modal app (see cloud/modal/cv_inference.py).

The boundary is the `detect_and_embed` method: one image in, boxes + DINOv3
embeddings out. That's the only thing the hot Discord identify path needs and
it travels as a single round-trip for Modal.

The older `detect` / `embed_tensors` methods are kept for in-process paths
that aren't worth refactoring yet (rerank, batch retrain, labeler). They only
work on LocalBackend; ModalBackend raises NotImplementedError on them. When
CV_BACKEND=modal, the main identify call works but rerank silently degrades.

Selected by settings.cv_backend (env CV_BACKEND). Default 'local'.
"""

from __future__ import annotations

import asyncio
import io
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    import numpy as np

    #Annotation only. Importing torch here would defeat the point: the host
    #process needs no model when CV_BACKEND=modal, and the import costs 358MB
    #resident and 2.5s on a box that OOM-kills. Every method that actually
    #uses torch imports it itself.
    from torch import Tensor

    from .vision import Det


# Modal app and class names. Match what cloud/modal/cv_inference.py deploys.
MODAL_APP_NAME = "tomcat-cv"
MODAL_CLASS_NAME = "CVInference"

_RESEARCH_FEATURE_CONTRACT = {
    "encoder_revision": "R6",
    "feature_space": "backbone_output",
    "feature_stage": "final_backbone_pooled_before_identity_projection",
    "input_region": "whole_cat",
    "preprocessing": "source photo EXIF-transposed RGB max-edge-limited by CV_MAX_IMAGE_DIM (default 5000) then JPEG quality92 transport, worker decode, padded detector crop, square448 ImageNet normalization",
}


_remote_call_state = threading.local()


@contextmanager
def remote_call_deadline(deadline: float):
    """Share one Discord request's time budget across its blocking GPU calls."""
    previous = getattr(_remote_call_state, "deadline", None)
    _remote_call_state.deadline = deadline
    try:
        yield
    finally:
        _remote_call_state.deadline = previous


def _can_passthrough_jpeg(
    raw_bytes: Optional[bytes],
    img: Image.Image,
    max_dim: int,
) -> bool:
    """True when raw_bytes can be sent to Modal without JPEG re-encoding."""
    if not raw_bytes:
        return False
    from . import vision as V

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            if (probe.format or "").upper() != "JPEG":
                return False
            # Never forward embedded photo location or author metadata.
            if probe.mode != "RGB" or any(tag != "APP0" for tag, _ in probe.applist):
                return False
            if V._has_exif_orientation(probe):
                return False
            w, h = int(probe.size[0]), int(probe.size[1])
            if w <= 0 or h <= 0:
                return False
            if max_dim > 0 and max(w, h) > max_dim:
                return False
            if (w, h) != (int(img.size[0]), int(img.size[1])):
                return False
            return True
    except Exception:
        return False


def _decode_sam_mask_pngs(mask_pngs: Any) -> "np.ndarray":
    """Decode a list of single-channel PNG mask payloads into a [N, H, W] bool array."""
    import numpy as np

    if not mask_pngs:
        return np.zeros((0, 0, 0), dtype=bool)
    masks = []
    for png in mask_pngs:
        try:
            with Image.open(io.BytesIO(png)) as im:
                m = np.asarray(im.convert("L"))
            masks.append(m > 127)
        except Exception:
            continue
    if not masks:
        return np.zeros((0, 0, 0), dtype=bool)
    return np.stack(masks, axis=0)


class CVBackend(ABC):
    @property
    def supports_local_tensor_embed(self) -> bool:
        """True if embed_tensors works in-process without a network round-trip.

        Hot-path code uses this to decide whether to enable rerank (which is
        chatty and only sensible against a local encoder).
        """
        return False

    def preload(self) -> None:
        """Load any local state this backend needs. Called at bot startup.

        Default: load the gallery (always local). Subclasses extend.
        """
        from . import vision as V

        V._ensure_gallery()

    @abstractmethod
    def detect_and_embed(
        self,
        image_bytes: bytes,
        *,
        conf: float,
        detect_imgsz: int,
        pad_pct: float,
        include_backbone_features: bool = False,
    ) -> Dict[str, Any]:
        """One-shot YOLO12 + crop + DINOv3 embed. The hot identify path.

        Returns:
            {
                'image_size': (w, h),
                'detections': [
                    {
                        'box': (x1, y1, x2, y2),        # detector box
                        'crop_box': (cx1, cy1, cx2, cy2),  # padded crop box used
                        'conf': float,
                        'embedding': list[float],         # length 512
                        # Only present when include_backbone_features=True.
                        'backbone_features': list[float], # length 1024
                    },
                    ...
                ],
            }
        """

    @abstractmethod
    def detect(self, img: Image.Image) -> List["Det"]:
        """Run YOLO detection only. Used by non-identify paths."""

    @abstractmethod
    def embed_tensors(self, batch: Tensor) -> Tensor:
        """DINOv3 forward on a preprocessed [N, 3, H, W] tensor.

        Local-only convenience for paths that haven't been refactored to
        embed_crops yet (gallery retrain). ModalBackend raises here so misuse
        is loud — sending raw tensors over the wire would be wasteful.
        """

    @abstractmethod
    def embed_crops(self, crops: List[Image.Image]) -> "Tensor | np.ndarray":
        """DINOv3 forward on a list of PIL crops. Returns [N, D] embeddings.

        Preferred over embed_tensors for any path that has PIL crops in hand:
        the backend owns preprocessing (resize/normalize) so ModalBackend can
        ship compact JPEG bytes instead of multi-megabyte raw tensors.

        Either a torch tensor or a numpy array. LocalBackend has just run the
        encoder and holds tensors; ModalBackend receives lists of floats over
        the wire and has no reason to import torch to wrap them. Callers pass
        the result through vision._as_embeddings, which is the one place that
        converts, and everything downstream is numpy.
        """

    @abstractmethod
    def is_sam_available(self) -> bool:
        """True when SAM2 refinement is available on this backend.

        LocalBackend ensures local SAM2 weights are loaded; ModalBackend
        returns True without importing torch or loading local weights.
        """

    @abstractmethod
    def sam_refine_crop(self, crop_bytes: bytes, prompt_box: List[float]) -> Any:
        """Run SAM2 on one crop with one box prompt.

        Returns a numpy [N, H, W] uint8/bool array of candidate masks. The
        caller applies guard-rail selection logic locally so this interface
        stays narrow (raw masks only).
        """

    @abstractmethod
    def sam_refine_crops_batch(
        self,
        img: Any,
        crop_prompts: List[Tuple[Tuple[int, int, int, int], List[float]]],
        *,
        raw_bytes: Optional[bytes] = None,
    ) -> List[Any]:
        """Run SAM2 on multiple guard crops from one working image.

        `img` may be a PIL Image or an RGB numpy array. `crop_prompts` is a
        list of `(guard_box_xyxy_int, rel_prompt_box_xyxy_float)` items.
        Returns one numpy [N, H, W] bool array of candidate masks per item.
        """


class LocalBackend(CVBackend):
    """Runs models in-process using the loaders defined in vision.py."""

    def __init__(self) -> None:
        pass

    def _research_feature_contract(self) -> Optional[Dict[str, str]]:
        """Return worker-measured model metadata for the opt-in research path."""
        from pathlib import Path
        from . import vision as V

        path = str(Path(V.settings.cv_encoder_weights).resolve())
        if (path != V._clf_loaded_checkpoint_path
                or not V._clf_loaded_checkpoint_sha256):
            return None
        return {
            **_RESEARCH_FEATURE_CONTRACT,
            "weight_sha256": V._clf_loaded_checkpoint_sha256,
        }

    @property
    def supports_local_tensor_embed(self) -> bool:
        return True

    def preload(self) -> None:
        from . import vision as V

        V._ensure_detector()
        V._ensure_encoder()
        V._ensure_gallery()

    def detect(self, img: Image.Image) -> List["Det"]:
        from . import vision as V

        V._ensure_detector()
        with V._yolo_lock:
            res = V._yolo.predict(
                img,
                conf=V.settings.cv_conf or V._DEFAULT_CONF,
                imgsz=V.settings.cv_detect_imgsz,
                verbose=False,
            )
        dets: List["Det"] = []
        for r in res:
            boxes = r.boxes.xyxy.detach().cpu().numpy()
            confs = r.boxes.conf.detach().cpu().numpy()
            for b, c in zip(boxes, confs):
                dets.append(
                    V.Det(
                        (float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        float(c),
                    )
                )
        return dets

    def embed_tensors(self, batch: Tensor) -> Tensor:
        import torch

        from . import vision as V

        V._ensure_encoder()
        if V._clf is None:
            raise RuntimeError(
                "DINOv3 encoder failed to load; see prior vision logs"
            )
        with torch.inference_mode():
            with V._clf_lock:
                return V._clf(batch)

    def embed_crops(self, crops: List[Image.Image]) -> Tensor:
        import contextlib

        import torch

        from . import vision as V

        if not crops:
            return torch.empty((0, 512))
        V._ensure_encoder()
        V._ensure_device_only()
        if V._clf is None:
            raise RuntimeError(
                "DINOv3 encoder failed to load; see prior vision logs"
            )
        batch = torch.stack([V._prep_tensor(c) for c in crops]).to(V._device)
        # fp16 autocast when the encoder is on CUDA — matches the speed the
        # gallery retrain used to get from its own _load_encoder + autocast loop.
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if (V._half and V._device is not None and V._device.type == "cuda")
            else contextlib.nullcontext()
        )
        with torch.inference_mode():
            with V._clf_lock:
                with autocast_ctx:
                    return V._clf(batch)

    def is_sam_available(self) -> bool:
        from . import vision as V

        V._ensure_sam()
        return V._sam is not None

    def sam_refine_crop(self, crop_bytes: bytes, prompt_box: List[float]) -> Any:
        import numpy as np
        import torch
        from PIL import Image

        from . import vision as V

        V._ensure_sam()
        if V._sam is None:
            return np.zeros((0, 0, 0), dtype=bool)
        crop = np.asarray(Image.open(io.BytesIO(crop_bytes)).convert("RGB"))
        use_half = bool(
            V._half and V._device is not None and V._device.type == "cuda"
        )
        with torch.inference_mode():
            with V._sam_lock:
                results = V._sam(
                    crop,
                    bboxes=[list(prompt_box)],
                    verbose=False,
                    half=use_half,
                )
        return V._extract_sam_masks(results)

    def sam_refine_crops_batch(
        self,
        img: Any,
        crop_prompts: List[Tuple[Tuple[int, int, int, int], List[float]]],
        *,
        raw_bytes: Optional[bytes] = None,
    ) -> List[Any]:
        import numpy as np
        import torch

        from . import vision as V

        if not crop_prompts:
            return []
        V._ensure_sam()
        if V._sam is None:
            return [np.zeros((0, 0, 0), dtype=bool) for _ in crop_prompts]

        img_array = (
            img
            if isinstance(img, np.ndarray)
            else np.asarray(img.convert("RGB"))
        )
        img_h = int(img_array.shape[0])
        img_w = int(img_array.shape[1])
        use_half = bool(
            V._half and V._device is not None and V._device.type == "cuda"
        )
        out: List[Any] = []
        with torch.inference_mode():
            for guard_box, rel_prompt in crop_prompts:
                gx1 = max(0, min(img_w, int(guard_box[0])))
                gy1 = max(0, min(img_h, int(guard_box[1])))
                gx2 = max(0, min(img_w, int(guard_box[2])))
                gy2 = max(0, min(img_h, int(guard_box[3])))
                if gx2 <= gx1 or gy2 <= gy1:
                    out.append(np.zeros((0, 0, 0), dtype=bool))
                    continue
                crop = img_array[gy1:gy2, gx1:gx2]
                if getattr(crop, "size", 0) == 0:
                    out.append(np.zeros((0, 0, 0), dtype=bool))
                    continue
                with V._sam_lock:
                    results = V._sam(
                        crop,
                        bboxes=[list(rel_prompt)],
                        verbose=False,
                        half=use_half,
                    )
                out.append(V._extract_sam_masks(results))
        return out

    def detect_and_embed(
        self,
        image_bytes: bytes,
        *,
        conf: float,
        detect_imgsz: int,
        pad_pct: float,
        include_backbone_features: bool = False,
    ) -> Dict[str, Any]:
        import torch

        from . import vision as V

        V._ensure_encoder()
        img = V._open_rgb_image(io.BytesIO(image_bytes))
        img_w, img_h = img.size

        V._ensure_detector()
        with V._yolo_lock:
            yres = V._yolo.predict(
                img, conf=conf, imgsz=detect_imgsz, verbose=False
            )

        det_records: List[Dict[str, Any]] = []
        crops: List[Image.Image] = []
        for r in yres:
            boxes = r.boxes.xyxy.detach().cpu().numpy()
            confs = r.boxes.conf.detach().cpu().numpy()
            for b, c in zip(boxes, confs):
                x1, y1, x2, y2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                cx1, cy1, cx2, cy2 = V._expand_box(x1, y1, x2, y2, pad_pct, img_w, img_h)
                crops.append(img.crop((cx1, cy1, cx2, cy2)))
                det_records.append(
                    {
                        "box": (x1, y1, x2, y2),
                        "crop_box": (cx1, cy1, cx2, cy2),
                        "conf": float(c),
                    }
                )

        if not crops:
            return {"image_size": (img_w, img_h), "detections": []}

        batch = torch.stack([V._prep_tensor(c) for c in crops]).to(V._device)
        backbone_features = None
        with torch.inference_mode():
            with V._clf_lock:
                if include_backbone_features:
                    try:
                        emb_tensor, feature_tensor = V._clf.forward_with_backbone_features(batch)
                        backbone_features = feature_tensor.detach().cpu().tolist()
                    except Exception:
                        # Preserve identification if a local encoder wrapper
                        # cannot expose the optional research feature vector.
                        emb_tensor = V._clf(batch)
                else:
                    emb_tensor = V._clf(batch)
                embs = emb_tensor.detach().cpu().tolist()
        for index, (rec, emb) in enumerate(zip(det_records, embs)):
            rec["embedding"] = emb
            if backbone_features is not None:
                rec["backbone_features"] = backbone_features[index]

        result = {"image_size": (img_w, img_h), "detections": det_records}
        if include_backbone_features and backbone_features is not None:
            contract = self._research_feature_contract()
            if contract is not None:
                result["feature_contract"] = contract
            else:
                for rec in det_records:
                    rec.pop("backbone_features", None)
        return result


class ModalBackend(CVBackend):
    """Calls a deployed Modal app for CV inference.

    Lazy connection: the modal.Cls handle is resolved on first use, not at
    construction. That keeps `import` cheap and lets the bot start even if
    Modal credentials aren't configured (LocalBackend would still work after
    a CV_BACKEND flip).
    """

    def __init__(self) -> None:
        self._cls = None
        self._instance = None
        self._connect_lock = threading.Lock()

    def preload(self) -> None:
        # Gallery only; encoder/detector live on Modal.
        from . import vision as V

        V._ensure_gallery()
        # Warm a container at startup so the first user call hits a hot path.
        # Failures here are non-fatal — the bot can still run, the first
        # identify just pays the cold-start cost.
        try:
            self._ensure_connected()
            self.ping()
        except Exception:
            pass

    def _ensure_connected(self) -> None:
        if self._instance is not None:
            return
        with self._connect_lock:
            if self._instance is not None:
                return
            import modal

            self._cls = modal.Cls.from_name(MODAL_APP_NAME, MODAL_CLASS_NAME)
            self._instance = self._cls()

    def _invoke(self, method_name: str, *args, **kwargs):
        method = getattr(self._instance, method_name)
        deadline = getattr(_remote_call_state, "deadline", None)
        if deadline is None:
            #Batch retraining and other callers keep their existing behavior.
            return method.remote(*args, **kwargs)
        if time.monotonic() >= deadline:
            raise TimeoutError("CV request time budget exhausted")

        from modal.exception import TimeoutError as ModalTimeoutError

        #wait_for() around an executor future cannot stop its worker thread.
        #Bound Modal's result wait itself so a stalled RPC releases that worker
        #and the next Discord request can run without restarting the bot.
        call = method.spawn(*args, **kwargs)
        try:
            return call.get(timeout=max(0.0, deadline - time.monotonic()))
        except ModalTimeoutError as e:
            from ..logger import log_action

            log_action("modal_cv_timeout", method_name, f"call_id={call.object_id}")
            raise TimeoutError(f"Modal {method_name} exceeded the CV request budget") from e

    def _invoke_with_half(self, method_name: str, *args, **kwargs):
        from ..config import settings

        try:
            return self._invoke(
                method_name,
                *args,
                half=bool(settings.cv_half),
                **kwargs,
            )
        except Exception as e:
            # A bot can briefly be newer than the deployed Modal class.
            # Retry only when the old method rejects the new optional flag.
            message = str(e).lower()
            unsupported_half = "half" in message and any(
                marker in message
                for marker in ("unexpected keyword", "unexpected argument", "got an unexpected")
            )
            if not unsupported_half:
                raise
            return self._invoke(method_name, *args, **kwargs)

    def detect_and_embed(
        self,
        image_bytes: bytes,
        *,
        conf: float,
        detect_imgsz: int,
        pad_pct: float,
        include_backbone_features: bool = False,
    ) -> Dict[str, Any]:
        self._ensure_connected()
        kwargs = dict(conf=conf, detect_imgsz=detect_imgsz, pad_pct=pad_pct)
        if include_backbone_features:
            try:
                return self._invoke_with_half(
                    "detect_and_embed", image_bytes,
                    **kwargs, include_backbone_features=True,
                )
            except Exception as exc:
                message = str(exc).lower()
                unsupported = "include_backbone_features" in message and any(
                    token in message for token in ("unexpected", "keyword", "argument", "unsupported")
                )
                if not unsupported:
                    raise
                # Existing deployed Modal workers may not expose the opt-in
                # feature field yet. Keep the standard identity path usable.
        return self._invoke_with_half("detect_and_embed", image_bytes, **kwargs)

    def detect(self, img: Image.Image, *, raw_bytes: Optional[bytes] = None) -> List["Det"]:
        from . import vision as V
        from ..config import settings

        orig_w, orig_h = int(img.size[0]), int(img.size[1])
        conf = float(settings.cv_conf or V._DEFAULT_CONF)
        detect_imgsz = int(settings.cv_detect_imgsz or 0)
        max_dim = int(settings.cv_max_image_dim or 0)
        if detect_imgsz > 0 and max_dim > 0:
            passthrough_max_dim = min(max_dim, detect_imgsz)
        elif detect_imgsz > 0:
            passthrough_max_dim = detect_imgsz
        else:
            passthrough_max_dim = max_dim

        scaled_w, scaled_h = orig_w, orig_h
        if _can_passthrough_jpeg(raw_bytes, img, passthrough_max_dim):
            image_bytes = bytes(raw_bytes)
        else:
            if detect_imgsz > 0 and max(orig_w, orig_h) > detect_imgsz:
                scale = float(detect_imgsz) / float(max(orig_w, orig_h))
                scaled_w = max(1, min(detect_imgsz, int(round(orig_w * scale))))
                scaled_h = max(1, min(detect_imgsz, int(round(orig_h * scale))))
            buf = io.BytesIO()
            rgb = img.convert("RGB")
            resized = None
            try:
                out_img = rgb
                if (scaled_w, scaled_h) != (orig_w, orig_h):
                    resized = rgb.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)
                    out_img = resized
                out_img.save(buf, format="JPEG", quality=92)
            finally:
                if resized is not None:
                    resized.close()
                if rgb is not img:
                    rgb.close()
            image_bytes = buf.getvalue()

        self._ensure_connected()
        # Newer Modal deployments expose a YOLO-only method. Keep compatibility
        # with an older deployed app while it is being rolled out.
        detect_only = getattr(self._instance, "detect_only", None)
        if detect_only is not None:
            try:
                result = self._invoke_with_half(
                    "detect_only",
                    image_bytes, conf=conf, detect_imgsz=detect_imgsz
                )
            except Exception as e:
                message = str(e).lower()
                missing_method = isinstance(e, (AttributeError, NotImplementedError)) or (
                    "detect_only" in message
                    and any(token in message for token in ("not found", "does not exist", "no such method"))
                )
                if not missing_method:
                    raise
                result = None
        else:
            result = None
        if result is None:
            result = self.detect_and_embed(
                image_bytes,
                conf=conf,
                detect_imgsz=detect_imgsz,
                pad_pct=float(settings.cv_pad_pct),
            )
        scale_x = (float(orig_w) / float(scaled_w)) if scaled_w > 0 else 1.0
        scale_y = (float(orig_h) / float(scaled_h)) if scaled_h > 0 else 1.0
        dets: List["Det"] = []
        for d in (result.get("detections") or []):
            bx1, by1, bx2, by2 = d["box"]
            box = (
                min(float(orig_w), max(0.0, float(bx1) * scale_x)),
                min(float(orig_h), max(0.0, float(by1) * scale_y)),
                min(float(orig_w), max(0.0, float(bx2) * scale_x)),
                min(float(orig_h), max(0.0, float(by2) * scale_y)),
            )
            dets.append(V.Det(box, float(d["conf"])))
        return dets

    def embed_tensors(self, batch: Tensor) -> Tensor:
        raise NotImplementedError(
            "ModalBackend.embed_tensors is not implemented — sending raw "
            "tensors over the wire is wasteful. Use embed_crops(PIL images) "
            "instead. Gallery retrain still routes through here and needs "
            "Phase 3c work to switch."
        )

    def embed_crops(self, crops: List[Image.Image]) -> "np.ndarray":
        #numpy, not torch: the gallery math this feeds is numpy, and on Modal
        #nothing in this process runs a model, so there is no reason to pay for
        #the torch import to hold a list of floats.
        import numpy as np
        from ..config import settings

        if not crops:
            return np.zeros((0, 512), dtype=np.float32)
        self._ensure_connected()
        clf_imgsz = int(getattr(settings, "cv_clf_imgsz", 448) or 448)
        target_size = (clf_imgsz, clf_imgsz) if clf_imgsz > 0 else None
        crop_bytes: List[bytes] = []
        for c in crops:
            buf = io.BytesIO()
            rgb = c.convert("RGB")
            resized = None
            try:
                out_img = rgb
                if target_size is not None and rgb.size != target_size:
                    resized = rgb.resize(target_size, Image.Resampling.BILINEAR)
                    out_img = resized
                # JPEG quality 92 matches detect_and_embed; small bandwidth cost,
                # negligible quality cost for DINOv3 embedding.
                out_img.save(buf, format="JPEG", quality=92)
            finally:
                if resized is not None:
                    resized.close()
                if rgb is not c:
                    rgb.close()
            crop_bytes.append(buf.getvalue())
        embs = self._invoke_with_half("embed_crops", crop_bytes)
        return np.asarray(embs, dtype=np.float32)

    def is_sam_available(self) -> bool:
        # SAM2 runs on Modal; never import torch or load local weights here.
        return True

    def sam_refine_crop(self, crop_bytes: bytes, prompt_box: List[float]) -> Any:
        self._ensure_connected()
        mask_pngs = self._invoke_with_half(
            "sam_refine_crop",
            crop_bytes,
            list(prompt_box),
        )
        return _decode_sam_mask_pngs(mask_pngs)

    def sam_refine_crops_batch(
        self,
        img: Any,
        crop_prompts: List[Tuple[Tuple[int, int, int, int], List[float]]],
        *,
        raw_bytes: Optional[bytes] = None,
    ) -> List[Any]:
        import numpy as np
        from ..config import settings

        if not crop_prompts:
            return []

        created_pil = not isinstance(img, Image.Image)
        pil_img = Image.fromarray(img) if created_pil else img
        try:
            max_dim = int(settings.cv_max_image_dim or 0)
            if _can_passthrough_jpeg(raw_bytes, pil_img, max_dim):
                image_bytes = bytes(raw_bytes)
            else:
                buf = io.BytesIO()
                rgb = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
                try:
                    rgb.save(buf, format="JPEG", quality=92)
                finally:
                    if rgb is not pil_img:
                        try:
                            rgb.close()
                        except Exception:
                            pass
                image_bytes = buf.getvalue()

            wire_prompts = [
                ([int(v) for v in guard_box], [float(v) for v in rel_prompt])
                for guard_box, rel_prompt in crop_prompts
            ]

            self._ensure_connected()
            batch_method = getattr(self._instance, "sam_refine_crops_batch", None)
            mask_groups = None
            if batch_method is not None:
                try:
                    mask_groups = self._invoke(
                        "sam_refine_crops_batch",
                        image_bytes,
                        wire_prompts,
                        half=bool(settings.cv_half),
                    )
                except Exception as e:
                    message = str(e).lower()
                    missing_method = isinstance(e, (AttributeError, NotImplementedError)) or (
                        "sam_refine_crops_batch" in message
                        and any(
                            token in message
                            for token in ("not found", "does not exist", "no such method")
                        )
                    )
                    if not missing_method:
                        raise
                    mask_groups = None

            if mask_groups is None:
                # Rolling-deploy fallback: older Modal container without sam_refine_crops_batch.
                fallback_out: List[Any] = []
                rgb = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
                try:
                    for guard_box, rel_prompt in crop_prompts:
                        gx1, gy1, gx2, gy2 = (
                            int(guard_box[0]),
                            int(guard_box[1]),
                            int(guard_box[2]),
                            int(guard_box[3]),
                        )
                        crop = rgb.crop((gx1, gy1, gx2, gy2))
                        try:
                            cbuf = io.BytesIO()
                            crop.save(cbuf, format="JPEG", quality=92)
                            fallback_out.append(
                                self.sam_refine_crop(cbuf.getvalue(), list(rel_prompt))
                            )
                        finally:
                            try:
                                crop.close()
                            except Exception:
                                pass
                finally:
                    if rgb is not pil_img:
                        try:
                            rgb.close()
                        except Exception:
                            pass
                return fallback_out

            return [
                _decode_sam_mask_pngs(mask_groups[i])
                if i < len(mask_groups)
                else np.zeros((0, 0, 0), dtype=bool)
                for i in range(len(crop_prompts))
            ]
        finally:
            if created_pil:
                try:
                    pil_img.close()
                except Exception:
                    pass

    def ping(self) -> Dict[str, Any]:
        """Hit the deployed app's ping endpoint to keep a container warm."""
        self._ensure_connected()
        return self._instance.ping.remote()


_backend: Optional[CVBackend] = None
_backend_lock = threading.Lock()


def get_backend() -> CVBackend:
    global _backend
    if _backend is not None:
        return _backend
    with _backend_lock:
        if _backend is not None:
            return _backend
        from ..config import settings

        name = str(settings.cv_backend or "local").strip().lower()
        if name == "local":
            _backend = LocalBackend()
        elif name == "modal":
            _backend = ModalBackend()
        else:
            raise ValueError(
                f"Unknown CV_BACKEND={name!r}. Use 'local' or 'modal'."
            )
        return _backend


def reset_backend() -> None:
    """Clear the cached backend so the next get_backend() re-reads settings."""
    global _backend
    with _backend_lock:
        _backend = None


# ---------- Activity-window keep-warm for ModalBackend ----------
#
# After each user CV request, callers invoke notify_modal_activity(). That
# resets a monotonic "last_active" timestamp and (if not already running)
# spawns a background coroutine that pings Modal every keep_warm_sec until
# the activity window expires. The container stays warm during bursts of
# use and dies on its own afterward (Modal scaledown_window applies once we
# stop pinging), so cost scales with active session time, not 24/7.

_keep_warm_last_active: float = 0.0
_keep_warm_task: Optional["asyncio.Task[None]"] = None
_keep_warm_async_lock: Optional[asyncio.Lock] = None


async def notify_modal_activity() -> None:
    """Mark a CV request as just-happened. Starts/extends the keep-warm window.

    Safe to call regardless of backend or settings — no-ops when not Modal or
    when keep-warm is disabled.
    """
    global _keep_warm_last_active, _keep_warm_task, _keep_warm_async_lock

    from ..config import settings

    interval = int(getattr(settings, "cv_modal_keep_warm_sec", 0) or 0)
    if interval <= 0:
        return
    backend = get_backend()
    if not isinstance(backend, ModalBackend):
        return

    _keep_warm_last_active = time.monotonic()

    if _keep_warm_async_lock is None:
        _keep_warm_async_lock = asyncio.Lock()

    async with _keep_warm_async_lock:
        if _keep_warm_task is not None and not _keep_warm_task.done():
            return
        window = int(getattr(settings, "cv_modal_activity_window_sec", 0) or 0)
        _keep_warm_task = asyncio.create_task(
            _keep_warm_loop(backend, interval, window)
        )


async def _keep_warm_loop(
    backend: "ModalBackend", interval_sec: int, window_sec: int
) -> None:
    """Ping Modal every interval_sec until the activity window expires.

    window_sec=0 means always-on (never expire). The first iteration sleeps
    before pinging so a single request doesn't immediately cause an extra
    ping on top of the request itself.
    """
    from ..logger import log_action

    try:
        log_action(
            "modal_keep_warm_started",
            f"interval={interval_sec}s; window={window_sec or 'always'}",
            "ok",
        )
        while True:
            await asyncio.sleep(interval_sec)
            if window_sec > 0:
                elapsed = time.monotonic() - _keep_warm_last_active
                if elapsed >= window_sec:
                    break
            try:
                await asyncio.to_thread(backend.ping)
            except Exception as e:
                log_action(
                    "modal_keep_warm_error", f"err={type(e).__name__}", str(e)
                )
    except asyncio.CancelledError:
        raise
    finally:
        log_action("modal_keep_warm_stopped", "", "ok")
