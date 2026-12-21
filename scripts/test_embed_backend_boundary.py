"""Every consumer of a backend's embeddings must accept what it actually returns.

The two backends return different things, for good reason: LocalBackend has just
run the encoder and holds torch tensors, while ModalBackend receives lists of
floats over the wire and has no reason to import torch to wrap them -- that
import costs 358MB in a process that runs no model.

That makes the boundary a trap, and it caught me: when ModalBackend switched to
numpy, two callers kept calling torch methods on the result and would have
raised AttributeError the first time they ran.

  * gallery_updater ran torch.nn.functional.normalize on it, so a retrain on
    the Modal backend died -- and retrains are scheduled with
    required_backend="modal".
  * vision._embed_query_from_box called .numel() and .detach(), which is the
    labeler's manual-review path.

Neither is reachable from the test suite without a GPU or a network, so this
drives the same code with a stub backend instead.

Run: python scripts/test_embed_backend_boundary.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _test_support

import numpy as np

#A MagicMock stands in for torch on a bare checkout, and it answers every call,
#so `import torch` succeeding proves nothing. The parts of this that need real
#tensors ask _test_support what it had to fake.
HAVE_TORCH = "torch" not in _test_support.STUBBED

FAILURES: List[str] = []


def check(label: str, expected, actual) -> None:
    if expected == actual:
        print(f"  PASS {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}\n       expected {expected!r}\n       got      {actual!r}")


def ok(label: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  PASS {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL {label}{('  -> ' + detail) if detail else ''}")


def test_modal_fast_paths() -> None:
    """Box-only detection avoids DINO, while SAM precision stays configurable."""
    from PIL import Image

    from tomcat.config import settings
    from tomcat.vision.backend import ModalBackend

    class RemoteMethod:
        def __init__(self, fn):
            self.remote = fn

    class Instance:
        pass

    backend = ModalBackend()
    backend._instance = Instance()
    calls = {}
    backend._instance.detect_only = RemoteMethod(
        lambda image_bytes, **kwargs: {
            "detections": [{"box": (1.0, 2.0, 30.0, 40.0), "conf": 0.9}]
        }
    )
    backend._instance.detect_and_embed = RemoteMethod(
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("DINO should be skipped"))
    )
    image = Image.new("RGB", (64, 48))
    detections = backend.detect(image)
    check("Modal detect uses YOLO-only boxes", [((1.0, 2.0, 30.0, 40.0), 0.9)],
          [(d.xyxy, d.conf) for d in detections])

    previous_half = settings.cv_half
    try:
        settings.cv_half = True

        def new_sam_api(crop_bytes, prompt_box, **kwargs):
            calls["half"] = kwargs.get("half")
            return []

        backend._instance.sam_refine_crop = RemoteMethod(
            new_sam_api
        )
        empty = backend.sam_refine_crop(b"", [0.0, 0.0, 1.0, 1.0])
        check("Modal SAM receives configured fp16 mode", True, calls.get("half"))
        check("empty remote masks stay empty", (0, 0, 0), empty.shape)

        old_api_calls = []

        def old_sam_api(crop_bytes, prompt_box, **kwargs):
            old_api_calls.append(dict(kwargs))
            if "half" in kwargs:
                raise TypeError("got an unexpected keyword argument 'half'")
            return []

        backend._instance.sam_refine_crop = RemoteMethod(old_sam_api)
        backend.sam_refine_crop(b"", [0.0, 0.0, 1.0, 1.0])
        check("older Modal SAM signatures retry without the optional flag", [{"half": True}, {}], old_api_calls)
    finally:
        settings.cv_half = previous_half

    legacy = Instance()
    legacy_calls = []
    legacy.detect_only = RemoteMethod(
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("remote method detect_only not found in deployed app")
        )
    )
    legacy.detect_and_embed = RemoteMethod(
        lambda image_bytes, **kwargs: legacy_calls.append(kwargs) or {"detections": []}
    )
    backend._instance = legacy
    check("older Modal apps retain the detect fallback", [], backend.detect(image))
    ok("legacy detect fallback keeps its settings", bool(legacy_calls))


def test_modal_sam_invoke_and_errors() -> None:
    """ModalBackend.sam_refine_crop routes through _invoke, honors deadlines, and propagates errors."""
    import time
    from types import SimpleNamespace
    from unittest.mock import patch

    from tomcat.config import settings
    from tomcat.vision.backend import ModalBackend, remote_call_deadline

    class ModalTimeout(Exception):
        pass

    backend = ModalBackend()
    invoked: list[tuple[str, dict]] = []
    orig_invoke = backend._invoke

    def recording_invoke(method_name, *args, **kwargs):
        invoked.append((method_name, dict(kwargs)))
        return orig_invoke(method_name, *args, **kwargs)

    class SpawnableMethod:
        def __init__(self, *, remote_fn=None, spawn_fn=None):
            self.remote = remote_fn
            self.spawn = spawn_fn

    previous_half = settings.cv_half
    try:
        settings.cv_half = True
        backend._invoke = recording_invoke

        # 1. Honors remote_call_deadline via spawn + call.get(timeout=...) and raises TimeoutError.
        spawn_calls: list[dict] = []

        class SlowCall:
            object_id = "fc-sam-timeout"

            def get(self, timeout=None):
                spawn_calls.append({"timeout": timeout})
                raise ModalTimeout("sam timed out")

        backend._instance = SimpleNamespace(
            sam_refine_crop=SpawnableMethod(
                remote_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should use spawn under deadline")),
                spawn_fn=lambda *a, **kw: SlowCall(),
            )
        )
        with patch.dict(sys.modules, {"modal.exception": SimpleNamespace(TimeoutError=ModalTimeout)}):
            raised_timeout = False
            try:
                with remote_call_deadline(time.monotonic() + 2.0):
                    backend.sam_refine_crop(b"crop", [0.0, 0.0, 10.0, 10.0])
            except TimeoutError:
                raised_timeout = True
        ok("Modal SAM honors remote_call_deadline via _invoke and raises TimeoutError", raised_timeout)
        ok("Modal SAM called _invoke('sam_refine_crop', ...)",
           bool(invoked) and invoked[-1][0] == "sam_refine_crop")
        ok("Modal SAM passed bounded timeout to call.get",
           len(spawn_calls) == 1 and spawn_calls[0]["timeout"] is not None and 0.0 < spawn_calls[0]["timeout"] <= 2.0)

        # 2. Expired deadline aborts immediately before spawning.
        expired_raised = False
        try:
            with remote_call_deadline(time.monotonic() - 1.0):
                backend.sam_refine_crop(b"crop", [0.0, 0.0, 10.0, 10.0])
        except TimeoutError:
            expired_raised = True
        ok("expired remote_call_deadline fails fast before spawning SAM", expired_raised)

        # 3. Legacy half retry also routes through _invoke under remote_call_deadline.
        legacy_spawn_kwargs: list[dict] = []

        class OkCall:
            object_id = "fc-sam-legacy"

            def get(self, timeout=None):
                return []

        def legacy_spawn(crop_bytes, prompt_box, **kwargs):
            legacy_spawn_kwargs.append(dict(kwargs))
            if "half" in kwargs:
                raise TypeError("got an unexpected keyword argument 'half'")
            return OkCall()

        backend._instance = SimpleNamespace(
            sam_refine_crop=SpawnableMethod(spawn_fn=legacy_spawn)
        )
        with patch.dict(sys.modules, {"modal.exception": SimpleNamespace(TimeoutError=ModalTimeout)}):
            with remote_call_deadline(time.monotonic() + 2.0):
                empty = backend.sam_refine_crop(b"crop", [0.0, 0.0, 10.0, 10.0])
        check("legacy half retry works through _invoke under deadline", [{"half": True}, {}], legacy_spawn_kwargs)
        check("legacy half retry empty result stays empty array", (0, 0, 0), empty.shape)

        # 4. Non-timeout remote errors propagate instead of returning an empty mask array.
        backend._instance = SimpleNamespace(
            sam_refine_crop=SpawnableMethod(
                remote_fn=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Modal GPU OOM"))
            )
        )
        propagated_err = None
        try:
            backend.sam_refine_crop(b"crop", [0.0, 0.0, 10.0, 10.0])
        except RuntimeError as e:
            propagated_err = str(e)
        check("Modal SAM remote errors propagate instead of returning empty masks",
              "Modal GPU OOM", propagated_err)
    finally:
        settings.cv_half = previous_half


def test_sam_refine_error_and_timeout_propagation() -> None:
    """_sam_refine_one_box records sam_error on RPC errors and re-raises TimeoutError."""
    from unittest.mock import patch
    from tomcat.vision import vision as V

    img_array = np.zeros((64, 64, 3), dtype=np.uint8)
    box = (8.0, 8.0, 40.0, 40.0)

    class FailingBackend:
        def __init__(self, exc):
            self._exc = exc
            self.calls = 0

        def sam_refine_crop(self, crop_bytes, prompt_box):
            self.calls += 1
            raise self._exc

    rpc_backend = FailingBackend(RuntimeError("remote SAM failure"))
    with patch("tomcat.vision.backend.get_backend", return_value=rpc_backend):
        chosen_box, diag = V._sam_refine_one_box(
            img_array, box, detector_box=box, guard_box=(0.0, 0.0, 64.0, 64.0)
        )
    check("non-timeout SAM exception falls back to detector box", box, chosen_box)
    check("non-timeout SAM exception records fallback_reason='sam_error'", "sam_error", diag.get("fallback_reason"))

    timeout_backend = FailingBackend(TimeoutError("SAM budget exhausted"))
    aborted = False
    orig_sam = V._sam
    orig_ensure_sam = V._ensure_sam
    try:
        V._sam = object()
        V._ensure_sam = lambda: None
        with patch("tomcat.vision.backend.get_backend", return_value=timeout_backend):
            try:
                V._sam_refine_boxes_batch(
                    img_array,
                    [[8.0, 8.0, 40.0, 40.0], [16.0, 16.0, 56.0, 56.0]],
                    detector_boxes=[[8.0, 8.0, 40.0, 40.0], [16.0, 16.0, 56.0, 56.0]],
                    guard_boxes=[[0.0, 0.0, 64.0, 64.0], [0.0, 0.0, 64.0, 64.0]],
                )
            except TimeoutError:
                aborted = True
    finally:
        V._sam = orig_sam
        V._ensure_sam = orig_ensure_sam

    ok("_sam_refine_one_box re-raises TimeoutError to abort batch", aborted)
    check("batch refinement stops after first timed-out box", 1, timeout_backend.calls)


def test_modal_cv_half_forwarding_retry_and_deadlines() -> None:
    """ModalBackend forwards settings.cv_half, retries legacy signatures, and honors deadlines."""
    import time
    from types import SimpleNamespace
    from unittest.mock import patch

    from PIL import Image

    from tomcat.config import settings
    from tomcat.vision.backend import ModalBackend, remote_call_deadline

    class ModalTimeout(Exception):
        pass

    class RemoteMethod:
        def __init__(self, *, remote_fn=None, spawn_fn=None):
            self.remote = remote_fn
            self.spawn = spawn_fn

    image = Image.new("RGB", (64, 48))
    crop = Image.new("RGB", (32, 32))
    previous_half = settings.cv_half
    try:
        # 1. Forwarding settings.cv_half (True and False) on detect, detect_and_embed, embed_crops.
        for half_setting in (True, False):
            settings.cv_half = half_setting
            backend = ModalBackend()
            seen = {}
            backend._instance = SimpleNamespace(
                detect_only=RemoteMethod(
                    remote_fn=lambda image_bytes, **kw: seen.setdefault("detect_only", dict(kw))
                    and {"detections": [{"box": (1.0, 2.0, 10.0, 20.0), "conf": 0.8}]}
                ),
                detect_and_embed=RemoteMethod(
                    remote_fn=lambda image_bytes, **kw: seen.setdefault("detect_and_embed", dict(kw))
                    and {"image_size": (64, 48), "detections": []}
                ),
                embed_crops=RemoteMethod(
                    remote_fn=lambda crops_bytes, **kw: seen.setdefault("embed_crops", dict(kw))
                    and [[0.5] * 4]
                ),
            )
            backend.detect(image)
            backend.detect_and_embed(b"img", conf=0.5, detect_imgsz=640, pad_pct=0.03)
            embs = backend.embed_crops([crop])
            check(f"Modal detect_only forwards half={half_setting}", half_setting, seen["detect_only"].get("half"))
            check(
                f"Modal detect_and_embed forwards half={half_setting}",
                half_setting,
                seen["detect_and_embed"].get("half"),
            )
            check(f"Modal embed_crops forwards half={half_setting}", half_setting, seen["embed_crops"].get("half"))
            check(f"Modal embed_crops returns float32 array (half={half_setting})", (1, 4), embs.shape)

        # 2. Legacy deployments rejecting 'half' retry once without 'half'.
        settings.cv_half = True
        backend = ModalBackend()
        legacy_calls: dict[str, list[dict]] = {
            "detect_only": [],
            "detect_and_embed": [],
            "embed_crops": [],
        }

        def make_legacy(name, result):
            def _fn(*args, **kw):
                legacy_calls[name].append(dict(kw))
                if "half" in kw:
                    raise TypeError(f"{name}() got an unexpected keyword argument 'half'")
                return result

            return RemoteMethod(remote_fn=_fn)

        backend._instance = SimpleNamespace(
            detect_only=make_legacy("detect_only", {"detections": [{"box": (0.0, 0.0, 8.0, 8.0), "conf": 0.9}]}),
            detect_and_embed=make_legacy("detect_and_embed", {"image_size": (64, 48), "detections": []}),
            embed_crops=make_legacy("embed_crops", [[1.0, 0.0]]),
        )
        dets = backend.detect(image)
        dae = backend.detect_and_embed(b"img", conf=0.5, detect_imgsz=640, pad_pct=0.03)
        embs = backend.embed_crops([crop])
        check("legacy detect_only retries without half", 2, len(legacy_calls["detect_only"]))
        ok("legacy detect_only first call had half, retry omitted half",
           "half" in legacy_calls["detect_only"][0] and "half" not in legacy_calls["detect_only"][1])
        check("legacy detect_only returns detections", 1, len(dets))
        check("legacy detect_and_embed retries without half", 2, len(legacy_calls["detect_and_embed"]))
        ok("legacy detect_and_embed first call had half, retry omitted half",
           "half" in legacy_calls["detect_and_embed"][0] and "half" not in legacy_calls["detect_and_embed"][1])
        check("legacy detect_and_embed returns empty detections", [], dae["detections"])
        check("legacy embed_crops retries without half", [{"half": True}, {}], legacy_calls["embed_crops"])
        check("legacy embed_crops returns embeddings", (1, 2), embs.shape)

        # 3. detect fallback (missing detect_only -> legacy detect_and_embed without half).
        fallback_dae_calls: list[dict] = []

        def legacy_dae_for_fallback(image_bytes, **kw):
            fallback_dae_calls.append(dict(kw))
            if "half" in kw:
                raise TypeError("detect_and_embed() got an unexpected keyword argument 'half'")
            return {"detections": [{"box": (2.0, 3.0, 12.0, 13.0), "conf": 0.7}]}

        backend._instance = SimpleNamespace(
            detect_only=RemoteMethod(
                remote_fn=lambda *a, **kw: (_ for _ in ()).throw(
                    RuntimeError("remote method detect_only not found")
                )
            ),
            detect_and_embed=RemoteMethod(remote_fn=legacy_dae_for_fallback),
        )
        fallback_dets = backend.detect(image)
        check("detect fallback to legacy detect_and_embed returns boxes", 1, len(fallback_dets))
        ok("detect fallback retries legacy detect_and_embed without half",
           len(fallback_dae_calls) == 2
           and "half" in fallback_dae_calls[0]
           and "half" not in fallback_dae_calls[1])

        # 4. Non-half errors propagate without retry.
        err_calls = 0

        def failing_embed(*args, **kw):
            nonlocal err_calls
            err_calls += 1
            raise RuntimeError("Modal worker OOM")

        backend._instance = SimpleNamespace(embed_crops=RemoteMethod(remote_fn=failing_embed))
        propagated = None
        try:
            backend.embed_crops([crop])
        except RuntimeError as e:
            propagated = str(e)
        check("non-half remote error propagates", "Modal worker OOM", propagated)
        check("non-half remote error does not retry", 1, err_calls)

        # 5. remote_call_deadline honored for detect, detect_and_embed, and embed_crops
        #    (timeout propagation + legacy half retry under deadline).
        for label, method_name, invoke_fn in (
            ("detect", "detect_only", lambda b: b.detect(image)),
            ("detect_and_embed", "detect_and_embed", lambda b: b.detect_and_embed(b"img", conf=0.5, detect_imgsz=640, pad_pct=0.03)),
            ("embed_crops", "embed_crops", lambda b: b.embed_crops([crop])),
        ):
            spawn_timeouts: list[float] = []

            class SlowCall:
                object_id = f"fc-{method_name}-timeout"

                def get(self, timeout=None):
                    spawn_timeouts.append(timeout)
                    raise ModalTimeout(f"{method_name} timed out")

            backend._instance = SimpleNamespace(
                **{
                    method_name: RemoteMethod(
                        remote_fn=lambda *a, **kw: (_ for _ in ()).throw(
                            AssertionError("should use spawn under deadline")
                        ),
                        spawn_fn=lambda *a, **kw: SlowCall(),
                    )
                }
            )
            with patch.dict(sys.modules, {"modal.exception": SimpleNamespace(TimeoutError=ModalTimeout)}):
                timed_out = False
                try:
                    with remote_call_deadline(time.monotonic() + 2.0):
                        invoke_fn(backend)
                except TimeoutError:
                    timed_out = True
            ok(f"Modal {label} honors remote_call_deadline and raises TimeoutError", timed_out)
            ok(f"Modal {label} passed bounded timeout to call.get",
               len(spawn_timeouts) == 1 and spawn_timeouts[0] is not None and 0.0 < spawn_timeouts[0] <= 2.0)

            legacy_spawn_kwargs: list[dict] = []
            ok_result = {"detections": []} if method_name != "embed_crops" else [[0.1, 0.2]]

            class OkCall:
                object_id = f"fc-{method_name}-ok"

                def get(self, timeout=None):
                    return ok_result

            def legacy_spawn(*args, **kw):
                legacy_spawn_kwargs.append(dict(kw))
                if "half" in kw:
                    raise TypeError("got an unexpected keyword argument 'half'")
                return OkCall()

            backend._instance = SimpleNamespace(
                **{method_name: RemoteMethod(spawn_fn=legacy_spawn)}
            )
            with patch.dict(sys.modules, {"modal.exception": SimpleNamespace(TimeoutError=ModalTimeout)}):
                with remote_call_deadline(time.monotonic() + 2.0):
                    invoke_fn(backend)
            ok(f"Modal {label} legacy half retry works under remote_call_deadline",
               len(legacy_spawn_kwargs) == 2
               and "half" in legacy_spawn_kwargs[0]
               and "half" not in legacy_spawn_kwargs[1])
    finally:
        settings.cv_half = previous_half


def test_modal_cv_inference_fp16_and_autocast() -> None:
    """CVInference guards FP16/autocast on CUDA and keeps float32 L2 normalization."""
    import contextlib
    import importlib.util
    import io as _io
    from types import SimpleNamespace
    from unittest.mock import patch

    from PIL import Image

    autocast_events: list[tuple[str, str]] = []
    inference_mode_depth = [0]
    normalize_inputs: list[str] = []

    class FakeTensor:
        def __init__(self, data, dtype="float16"):
            self._data = data
            self.dtype = dtype
            self.device = "cpu"

        def to(self, device):
            self.device = device
            return self

        def float(self):
            return FakeTensor(self._data, dtype="float32")

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self._data, dtype=np.float32)

        def tolist(self):
            return self._data

    @contextlib.contextmanager
    def fake_inference_mode():
        inference_mode_depth[0] += 1
        try:
            yield
        finally:
            inference_mode_depth[0] -= 1

    @contextlib.contextmanager
    def fake_autocast(device_type, dtype=None):
        autocast_events.append((device_type, str(dtype)))
        yield

    def fake_normalize(tensor, p=2, dim=1):
        normalize_inputs.append(tensor.dtype)
        return tensor

    class FakeModule:
        def __init__(self):
            pass

    fake_torch = SimpleNamespace(
        float16="torch.float16",
        inference_mode=fake_inference_mode,
        autocast=fake_autocast,
        stack=lambda items: FakeTensor(items, dtype="float32"),
        nn=SimpleNamespace(
            Module=FakeModule,
            Sequential=lambda *layers: (lambda x: FakeTensor([[1.0, 2.0]], dtype="float16")),
            Linear=lambda *a, **kw: None,
            BatchNorm1d=lambda *a, **kw: None,
            PReLU=lambda *a, **kw: None,
            functional=SimpleNamespace(normalize=fake_normalize),
        ),
    )
    fake_timm = SimpleNamespace(
        create_model=lambda *a, **kw: (lambda x: x),
    )

    class FakeImageSpec:
        def apt_install(self, *a, **kw):
            return self

        def pip_install(self, *a, **kw):
            return self

    class FakeApp:
        def __init__(self, *a, **kw):
            pass

        def cls(self, *a, **kw):
            return lambda c: c

        def local_entrypoint(self, *a, **kw):
            return lambda fn: fn

    fake_modal = SimpleNamespace(
        is_local=lambda: False,
        Image=SimpleNamespace(debian_slim=lambda **kw: FakeImageSpec()),
        App=FakeApp,
        concurrent=lambda **kw: (lambda cls: cls),
        enter=lambda **kw: (lambda fn: fn),
        method=lambda **kw: (lambda fn: fn),
    )

    cv_path = Path(__file__).resolve().parents[1] / "cloud" / "modal" / "cv_inference.py"
    spec = importlib.util.spec_from_file_location("_test_cv_inference_mod", cv_path)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modal": fake_modal, "torch": fake_torch, "timm": fake_timm}):
        spec.loader.exec_module(mod)

        # 1. DINOv3Wrapper.forward casts emb to float32 before L2 normalization.
        wrapper = mod._build_encoder()
        out = wrapper.forward(FakeTensor([[0.5, 0.5]], dtype="float16"))
        check("DINOv3Wrapper normalizes in float32", ["float32"], normalize_inputs)
        check("DINOv3Wrapper returns float32 tensor", "float32", out.dtype)

        # 2. CVInference methods respect half flag and CUDA device guard.
        buf = _io.BytesIO()
        Image.new("RGB", (32, 32)).save(buf, format="JPEG")
        img_bytes = buf.getvalue()

        yolo_calls: list[dict] = []

        class FakeBoxes:
            xyxy = FakeTensor([[2.0, 2.0, 20.0, 20.0]], dtype="float32")
            conf = FakeTensor([0.95], dtype="float32")

        class FakeYolo:
            def predict(self, img, **kw):
                yolo_calls.append({"half": kw.get("half"), "in_inference_mode": inference_mode_depth[0] > 0})
                return [SimpleNamespace(boxes=FakeBoxes())]

        inst = mod.CVInference()
        inst._yolo = FakeYolo()
        inst._prep = lambda im: [0.0]
        inst._encoder = lambda batch: FakeTensor([[0.6, 0.8]], dtype="float32")

        # CUDA + half=True
        inst._device = SimpleNamespace(type="cuda")
        yolo_calls.clear()
        autocast_events.clear()
        inst.detect_only(img_bytes, half=True)
        check("CVInference.detect_only uses half=True on CUDA",
              [{"half": True, "in_inference_mode": True}], yolo_calls)

        yolo_calls.clear()
        autocast_events.clear()
        inst.detect_and_embed(img_bytes, half=True)
        check("CVInference.detect_and_embed uses half=True on CUDA",
              [{"half": True, "in_inference_mode": True}], yolo_calls)
        check("CVInference.detect_and_embed enters CUDA fp16 autocast",
              [("cuda", "torch.float16")], autocast_events)

        autocast_events.clear()
        inst.embed_crops([img_bytes], half=True)
        check("CVInference.embed_crops enters CUDA fp16 autocast",
              [("cuda", "torch.float16")], autocast_events)

        # CUDA + half=False
        yolo_calls.clear()
        autocast_events.clear()
        inst.detect_only(img_bytes, half=False)
        inst.detect_and_embed(img_bytes, half=False)
        inst.embed_crops([img_bytes], half=False)
        check("CVInference respects half=False on CUDA for YOLO",
              [False, False], [c["half"] for c in yolo_calls])
        check("CVInference skips autocast when half=False", [], autocast_events)

        # CPU + half=True
        inst._device = SimpleNamespace(type="cpu")
        yolo_calls.clear()
        autocast_events.clear()
        inst.detect_only(img_bytes, half=True)
        inst.detect_and_embed(img_bytes, half=True)
        inst.embed_crops([img_bytes], half=True)
        check("CVInference keeps FP32 on CPU even when half=True",
              [False, False], [c["half"] for c in yolo_calls])
        check("CVInference skips CUDA autocast on CPU", [], autocast_events)

def _orientation_sensitive_embed(crop) -> np.ndarray:
    """Deterministic unit-norm 4D embedding sensitive to rotation and horizontal flip."""
    arr = np.asarray(crop.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    mid_y = max(1, h // 2)
    mid_x = max(1, w // 2)
    vec = np.array([
        float(arr[:mid_y, :mid_x, 0].mean()),
        float(arr[:mid_y, mid_x:, 1].mean()),
        float(arr[mid_y:, :mid_x, 2].mean()),
        float(arr[mid_y:, mid_x:, :].mean()),
    ], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return vec / norm


def _make_patterned_jpeg(width: int = 160, height: int = 120) -> bytes:
    """Create a JPEG with strong asymmetric color gradients so rotations/flips differ."""
    import io
    from PIL import Image

    arr = np.zeros((height, width, 3), dtype=np.uint8)
    ys = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    xs = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    arr[:, :, 0] = xs
    arr[:, :, 1] = ys
    arr[:, :, 2] = (xs // 2 + (255 - ys) // 2).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_batched_rerank_identify_boxes_and_parity() -> None:
    """identify_boxes batches base + non-zero rerank crops in 1 RPC with exact score parity."""
    import io
    from unittest.mock import patch
    from PIL import Image

    from tomcat.vision import backend as B
    from tomcat.vision import vision as V

    img_bytes = _make_patterned_jpeg(180, 120)
    real_gallery = (V._gallery_emb, V._gallery_names, V._gallery_cat_indices)
    real_rerank = (V._RERANK_ENABLED, V._RERANK_ANGLES, V._RERANK_HFLIP, V._RERANK_TOP_N, V._RERANK_EMBED_BATCH_SIZE)

    try:
        # Multi-cat gallery with distinct vectors so rotations/flips shift candidate scores.
        gallery = V._l2_normalize(np.array([
            [0.80, 0.30, 0.40, 0.20],
            [0.35, 0.85, 0.20, 0.30],
            [0.25, 0.25, 0.85, 0.40],
            [0.45, 0.45, 0.45, 0.62],
            [0.60, 0.55, 0.15, 0.56],
        ], dtype=np.float32))
        V._gallery_emb = gallery
        V._gallery_names = ["Miso", "Twix", "Eraser", "Melvin", "Miso"]
        V._rebuild_gallery_cat_indices()
        V._RERANK_ENABLED = True
        V._RERANK_ANGLES = [-10.0, 0.0, 10.0]
        V._RERANK_TOP_N = 15
        V._RERANK_EMBED_BATCH_SIZE = 48

        class RecordingBackend:
            def __init__(self):
                self.calls: List[int] = []

            def embed_crops(self, crops):
                self.calls.append(len(crops))
                return np.stack([_orientation_sensitive_embed(c) for c in crops], axis=0)

        # 1. 3-box photo with HFLIP=0: 1 RPC with 9 crops (instead of 4 RPCs with 12 crops).
        V._RERANK_HFLIP = False
        boxes_3 = [
            (0.25, 0.30, 0.25, 0.35),
            (0.55, 0.50, 0.25, 0.35),
            (0.80, 0.70, 0.20, 0.30),
        ]
        be_3 = RecordingBackend()
        with patch.object(B, "get_backend", lambda: be_3), \
                patch.object(V, "_ensure_gallery", lambda: None):
            res_3 = V.identify_boxes(
                img_bytes, boxes_3, rerank=True, include_ref_thumbs=False, refs_per=0
            )
        check("3-box identify_boxes invokes embed_crops once with 9 crops", [9], be_3.calls)
        check("3-box identify_boxes returns 3 results", 3, len(res_3.results))

        # 2. 12-box photo with default angles: 36 unique crops in 1 RPC (and chunked when cap < 36).
        boxes_12 = [
            (0.15 + 0.22 * (i % 4), 0.20 + 0.30 * (i // 4), 0.18, 0.22)
            for i in range(12)
        ]
        be_12 = RecordingBackend()
        with patch.object(B, "get_backend", lambda: be_12), \
                patch.object(V, "_ensure_gallery", lambda: None):
            res_12 = V.identify_boxes(
                img_bytes, boxes_12, rerank=True, include_ref_thumbs=False, refs_per=0
            )
        check("12-box identify_boxes sends 36 unique crops in 1 RPC", [36], be_12.calls)
        check("12-box identify_boxes returns 12 results", 12, len(res_12.results))

        V._RERANK_EMBED_BATCH_SIZE = 16
        be_12_chunked = RecordingBackend()
        with patch.object(B, "get_backend", lambda: be_12_chunked), \
                patch.object(V, "_ensure_gallery", lambda: None):
            res_12_chunked = V.identify_boxes(
                img_bytes, boxes_12, rerank=True, include_ref_thumbs=False, refs_per=0
            )
        check("12-box identify_boxes chunks cleanly above batch cap", [16, 16, 4], be_12_chunked.calls)
        check(
            "chunked and unchunked 12-box rankings match exactly",
            [[(c["name"], round(float(c["conf"]), 6)) for c in r["candidates"]] for r in res_12.results],
            [[(c["name"], round(float(c["conf"]), 6)) for c in r["candidates"]] for r in res_12_chunked.results],
        )
        V._RERANK_EMBED_BATCH_SIZE = 48

        # 3. Exact score & ranking parity vs sequential _rerank_scores_for_crop for HFLIP=0 and HFLIP=1.
        for hflip in (False, True):
            V._RERANK_HFLIP = hflip
            be_batched = RecordingBackend()
            with patch.object(B, "get_backend", lambda: be_batched), \
                    patch.object(V, "_ensure_gallery", lambda: None):
                batched_res = V.identify_boxes(
                    img_bytes, boxes_3, rerank=True, include_ref_thumbs=False, refs_per=0
                )
            expected_crops = 3 * (6 if hflip else 3)
            check(f"HFLIP={int(hflip)} batched identify_boxes sends {expected_crops} crops in 1 RPC",
                  [expected_crops], be_batched.calls)

            # Reconstruct exact crops and run the legacy sequential path for comparison.
            im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img_w, img_h = im.size
            from tomcat.config import settings
            seq_be = RecordingBackend()
            with patch.object(B, "get_backend", lambda: seq_be), \
                    patch.object(V, "_ensure_gallery", lambda: None):
                for idx, (cx, cy, w, h) in enumerate(boxes_3):
                    x1, y1 = (cx - w / 2) * img_w, (cy - h / 2) * img_h
                    x2, y2 = (cx + w / 2) * img_w, (cy + h / 2) * img_h
                    cx1, cy1, cx2, cy2 = V._expand_box(x1, y1, x2, y2, settings.cv_pad_pct, img_w, img_h)
                    crop = im.crop((cx1, cy1, cx2, cy2))
                    base_emb = _orientation_sensitive_embed(crop).reshape(1, -1)
                    sims = (base_emb @ V._gallery_emb.T)[0]
                    seq_rows = V._rank_unique_candidates_for_similarity(
                        sims, crop=crop, rerank=True, rerank_embs=None
                    )
                    batched_top = [
                        (c["name"], float(c["conf"]))
                        for c in batched_res.results[idx]["candidates"][:5]
                    ]
                    seq_top = [(name, V._clamp_confidence_score(score)) for name, score, _ in seq_rows[:5]]
                    check(
                        f"HFLIP={int(hflip)} box {idx}: candidate order matches sequential rerank",
                        [n for n, _ in seq_top],
                        [n for n, _ in batched_top],
                    )
                    max_diff = max(abs(a - b) for (_, a), (_, b) in zip(seq_top, batched_top))
                    ok(
                        f"HFLIP={int(hflip)} box {idx}: scores match sequential rerank within 1e-6",
                        max_diff <= 1e-6,
                        f"max_diff={max_diff}",
                    )
            im.close()

        # 4. Discord identify() batches all non-zero rerank variants into at most 1 embed_crops RPC.
        for hflip in (False, True):
            V._RERANK_HFLIP = hflip
            im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            det_specs = [
                ((10.0, 10.0, 60.0, 60.0), (8.0, 8.0, 62.0, 62.0)),
                ((65.0, 20.0, 115.0, 75.0), (63.0, 18.0, 117.0, 77.0)),
                ((120.0, 40.0, 170.0, 100.0), (118.0, 38.0, 172.0, 102.0)),
            ]
            fake_dets = []
            for box, crop_box in det_specs:
                crop = im.crop(crop_box)
                fake_dets.append({
                    "box": box,
                    "crop_box": crop_box,
                    "conf": 0.95,
                    "embedding": _orientation_sensitive_embed(crop).tolist(),
                })
            im.close()

            class DiscordBackend(RecordingBackend):
                def detect_and_embed(self, image_bytes, **kwargs):
                    return {"image_size": (180, 120), "detections": list(fake_dets)}

            discord_be = DiscordBackend()
            with patch.object(B, "get_backend", lambda: discord_be), \
                    patch.object(V, "_ensure_gallery", lambda: None):
                id_res = V.identify(img_bytes)
            expected_variants = 3 * (5 if hflip else 2)
            check(
                f"identify() HFLIP={int(hflip)} batches {expected_variants} variants into 1 embed_crops RPC",
                [expected_variants],
                discord_be.calls,
            )
            check(f"identify() HFLIP={int(hflip)} returns 3 results", 3, len(id_res.results))

        # 5. Angles=[0.0], HFLIP=False -> 0 extra variant RPCs in identify().
        V._RERANK_HFLIP = False
        V._RERANK_ANGLES = [0.0]
        zero_be = DiscordBackend()
        with patch.object(B, "get_backend", lambda: zero_be), \
                patch.object(V, "_ensure_gallery", lambda: None):
            V.identify(img_bytes)
        check("identify() with only 0-degree angle makes 0 rerank embed_crops calls", [], zero_be.calls)
    finally:
        V._gallery_emb, V._gallery_names, V._gallery_cat_indices = real_gallery
        (
            V._RERANK_ENABLED,
            V._RERANK_ANGLES,
            V._RERANK_HFLIP,
            V._RERANK_TOP_N,
            V._RERANK_EMBED_BATCH_SIZE,
        ) = real_rerank


def test_modal_cv_inference_concurrency_and_lock() -> None:
    """CVInference declares @modal.concurrent and locks GPU calls while leaving decode/ping unlocked."""
    import ast
    import importlib.util
    import io
    import threading
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image

    cv_path = Path(__file__).resolve().parents[1] / "cloud" / "modal" / "cv_inference.py"
    tree = ast.parse(cv_path.read_text(encoding="utf-8"))

    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CVInference"
    )
    has_concurrent = False
    concurrent_kwargs = {}
    app_cls_kwargs = {}
    for dec in cls_node.decorator_list:
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
            if dec.func.attr == "concurrent":
                has_concurrent = True
                concurrent_kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in dec.keywords}
            elif dec.func.attr == "cls":
                app_cls_kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in dec.keywords}

    ok("CVInference defines @modal.concurrent", has_concurrent)
    check("@modal.concurrent configures max_inputs=4, target_inputs=2",
          {"max_inputs": 4, "target_inputs": 2}, concurrent_kwargs)
    check("@app.cls preserves max_containers=2 and scaledown_window=900",
          (2, 900, "t4"),
          (app_cls_kwargs.get("max_containers"), app_cls_kwargs.get("scaledown_window"), app_cls_kwargs.get("gpu")))

    # Verify runtime lock behavior by loading cv_inference.py with a lightweight modal stub.
    class FakeImage:
        def apt_install(self, *a, **kw):
            return self
        def pip_install(self, *a, **kw):
            return self
        def add_local_file(self, *a, **kw):
            return self

    fake_modal = SimpleNamespace(
        is_local=lambda: False,
        Image=SimpleNamespace(debian_slim=lambda **kw: FakeImage()),
        App=lambda *a, **kw: SimpleNamespace(
            cls=lambda **ckw: (lambda c: c),
            local_entrypoint=lambda: (lambda f: f),
        ),
        concurrent=lambda **kw: (lambda c: c),
        enter=lambda **kw: (lambda f: f),
        method=lambda **kw: (lambda f: f),
    )

    spec = importlib.util.spec_from_file_location("_test_cv_inference", str(cv_path))
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modal": fake_modal}):
        spec.loader.exec_module(mod)

    inst = mod.CVInference()
    inst._gpu_lock = threading.Lock()
    inst._device = SimpleNamespace(type="cpu")

    # ping() must succeed even while _gpu_lock is held by another thread.
    ping_done = threading.Event()
    ping_result = {}
    with inst._gpu_lock:
        def run_ping():
            ping_result["out"] = inst.ping()
            ping_done.set()

        t = threading.Thread(target=run_ping)
        t.start()
        ok("ping() completes while GPU lock is held", ping_done.wait(timeout=1.5))
        t.join(timeout=1.5)
    check("ping() returns ok=True", True, bool((ping_result.get("out") or {}).get("ok")))

    # Verify embed_crops decodes/preps outside _gpu_lock and acquires _gpu_lock around self._encoder.
    prep_lock_states = []
    encoder_lock_states = []

    class FakeTensor:
        def __init__(self, data):
            self._data = data
        def to(self, _dev):
            return self
        def detach(self):
            return self
        def cpu(self):
            return self
        def tolist(self):
            return self._data

    class FakeTorch:
        @staticmethod
        def stack(items):
            return FakeTensor([[0.1, 0.2] for _ in items])

        @staticmethod
        def inference_mode():
            class _Ctx:
                def __enter__(self_ctx):
                    return None
                def __exit__(self_ctx, *a):
                    return False
            return _Ctx()

        class cuda:
            @staticmethod
            def is_available():
                return False

    def fake_prep(im):
        prep_lock_states.append(inst._gpu_lock.locked())
        return im

    def fake_encoder(batch):
        encoder_lock_states.append(inst._gpu_lock.locked())
        return batch

    inst._prep = fake_prep
    inst._encoder = fake_encoder

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(buf, format="JPEG")
    crop_jpeg = buf.getvalue()

    with patch.dict(sys.modules, {"torch": FakeTorch}):
        embs = inst.embed_crops([crop_jpeg, crop_jpeg])
    check("embed_crops returns embeddings for all crops", 2, len(embs))
    check("embed_crops runs _prep outside _gpu_lock", [False, False], prep_lock_states)
    check("embed_crops acquires _gpu_lock around _encoder", [True], encoder_lock_states)

    # Verify detect_only acquires _gpu_lock around _yolo.predict and sam_refine_crop around _sam.
    yolo_lock_states = []
    sam_lock_states = []

    class FakeYolo:
        def predict(self, *a, **kw):
            yolo_lock_states.append(inst._gpu_lock.locked())
            return []

    def fake_sam(*a, **kw):
        sam_lock_states.append(inst._gpu_lock.locked())
        return []

    inst._yolo = FakeYolo()
    inst._sam = fake_sam
    with patch.dict(sys.modules, {"torch": FakeTorch}):
        inst.detect_only(crop_jpeg)
        inst.sam_refine_crop(crop_jpeg, [0.0, 0.0, 10.0, 10.0])
    check("detect_only acquires _gpu_lock around _yolo.predict", [True], yolo_lock_states)
    check("sam_refine_crop acquires _gpu_lock around _sam", [True], sam_lock_states)


def _make_mask_png(w: int, h: int, box_xyxy: tuple[int, int, int, int]) -> bytes:
    import io as _io
    from PIL import Image

    arr = np.zeros((h, w), dtype=np.uint8)
    x1, y1, x2, y2 = box_xyxy
    arr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 255
    buf = _io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def test_modal_sam_batch_rpc_and_parity() -> None:
    """detect_and_refine and refine_boxes batch all SAM2 crops into 1 Modal RPC with exact parity."""
    import io as _io
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image

    from tomcat.config import settings
    from tomcat.vision import backend as B
    from tomcat.vision import vision as V

    img = Image.new("RGB", (320, 240), color=(40, 80, 120))
    buf = _io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    jpeg_bytes = buf.getvalue()

    det_boxes = [
        (20.0, 20.0, 100.0, 100.0),
        (120.0, 30.0, 200.0, 130.0),
        (210.0, 100.0, 300.0, 210.0),
    ]

    def fake_sam_mask_for_prompt(cw: int, ch: int, prompt_box: list[float]) -> bytes:
        px1 = max(0, int(round(prompt_box[0])) + 2)
        py1 = max(0, int(round(prompt_box[1])) + 2)
        px2 = min(cw, max(px1 + 10, int(round(prompt_box[2])) - 2))
        py2 = min(ch, max(py1 + 10, int(round(prompt_box[3])) - 2))
        return _make_mask_png(cw, ch, (px1, py1, px2, py2))

    class RemoteMethod:
        def __init__(self, fn):
            self.remote = fn

    rpc_counts = {"detect_only": 0, "sam_refine_crops_batch": 0, "sam_refine_crop": 0}
    seen_batch_image_bytes: list[bytes] = []
    seen_batch_half: list[Any] = []

    def fake_detect_only(image_bytes, **kwargs):
        rpc_counts["detect_only"] += 1
        return {
            "image_size": (320, 240),
            "detections": [{"box": b, "conf": 0.9} for b in det_boxes],
        }

    def fake_sam_batch(image_bytes, crop_prompts, **kwargs):
        rpc_counts["sam_refine_crops_batch"] += 1
        seen_batch_image_bytes.append(image_bytes)
        seen_batch_half.append(kwargs.get("half"))
        with Image.open(_io.BytesIO(image_bytes)) as src:
            src.convert("RGB")
            out = []
            for guard_box, rel_prompt in crop_prompts:
                gx1, gy1, gx2, gy2 = [int(v) for v in guard_box]
                out.append([fake_sam_mask_for_prompt(gx2 - gx1, gy2 - gy1, rel_prompt)])
            return out

    def fake_sam_single(crop_bytes, prompt_box, **kwargs):
        rpc_counts["sam_refine_crop"] += 1
        with Image.open(_io.BytesIO(crop_bytes)) as crop:
            cw, ch = crop.size
        return [fake_sam_mask_for_prompt(cw, ch, prompt_box)]

    modal_backend = B.ModalBackend()
    modal_backend._instance = SimpleNamespace(
        detect_only=RemoteMethod(fake_detect_only),
        sam_refine_crops_batch=RemoteMethod(fake_sam_batch),
        sam_refine_crop=RemoteMethod(fake_sam_single),
    )

    ensure_sam_called = {"n": 0}
    on_detect_done_called = {"n": 0}

    def fail_if_ensure_sam():
        ensure_sam_called["n"] += 1
        raise AssertionError("_ensure_sam must not be called on ModalBackend")

    previous_half = settings.cv_half
    try:
        settings.cv_half = True
        with patch.object(B, "get_backend", lambda: modal_backend), \
                patch.object(V, "_ensure_sam", fail_if_ensure_sam), \
                patch.object(V, "_sam", None):
            batch_res = V.detect_and_refine_with_diagnostics(
                jpeg_bytes,
                passes=1,
                on_detect_done=lambda: on_detect_done_called.__setitem__("n", on_detect_done_called["n"] + 1),
            )
    finally:
        settings.cv_half = previous_half

    check("Modal detect_and_refine calls detect_only once", 1, rpc_counts["detect_only"])
    check("Modal detect_and_refine calls sam_refine_crops_batch once for 3 boxes", 1, rpc_counts["sam_refine_crops_batch"])
    check("Modal detect_and_refine makes zero sam_refine_crop calls", 0, rpc_counts["sam_refine_crop"])
    check("Modal detect_and_refine never calls _ensure_sam", 0, ensure_sam_called["n"])
    check("Modal detect_and_refine preserves on_detect_done callback", 1, on_detect_done_called["n"])
    check("Modal batch SAM passes configured half flag", [True], seen_batch_half)
    ok("Modal batch SAM reuses passthrough JPEG bytes without re-encoding",
       len(seen_batch_image_bytes) == 1 and seen_batch_image_bytes[0] == jpeg_bytes)
    ok("Modal detect_and_refine returned 3 refined boxes",
       batch_res.refine is not None and len(batch_res.refine.boxes) == 3)

    # Compare against rolling-deploy single-box fallback on identical inputs for exact parity.
    fallback_counts = {"detect_only": 0, "sam_refine_crop": 0}
    legacy_backend = B.ModalBackend()
    legacy_backend._instance = SimpleNamespace(
        detect_only=RemoteMethod(lambda ib, **kw: (fallback_counts.__setitem__("detect_only", fallback_counts["detect_only"] + 1) or {"image_size": (320, 240), "detections": [{"box": b, "conf": 0.9} for b in det_boxes]})),
        sam_refine_crop=RemoteMethod(lambda cb, pb, **kw: (fallback_counts.__setitem__("sam_refine_crop", fallback_counts["sam_refine_crop"] + 1) or fake_sam_single(cb, pb, **kw))),
    )
    with patch.object(B, "get_backend", lambda: legacy_backend), \
            patch.object(V, "_ensure_sam", fail_if_ensure_sam), \
            patch.object(V, "_sam", None):
        legacy_res = V.detect_and_refine_with_diagnostics(jpeg_bytes, passes=1)

    check("legacy Modal without batch method falls back to 3 sam_refine_crop calls", 3, fallback_counts["sam_refine_crop"])
    check("batched refined boxes match single-box fallback", legacy_res.refine.boxes, batch_res.refine.boxes)
    check("batched diagnostics summary matches single-box fallback", legacy_res.refine.summary, batch_res.refine.summary)
    check("batched polygons match single-box fallback", legacy_res.refine.polygons, batch_res.refine.polygons)
    check("batched mask tiles match single-box fallback", legacy_res.refine.mask_tiles, batch_res.refine.mask_tiles)

    # Standalone refine_boxes_with_diagnostics executes 1 Modal RPC regardless of box count N.
    rpc_counts["sam_refine_crops_batch"] = 0
    rpc_counts["sam_refine_crop"] = 0
    yolo_boxes = [
        ((b[0] + b[2]) / 2 / 320.0, (b[1] + b[3]) / 2 / 240.0, (b[2] - b[0]) / 320.0, (b[3] - b[1]) / 240.0)
        for b in det_boxes
    ]
    with patch.object(B, "get_backend", lambda: modal_backend), \
            patch.object(V, "_ensure_sam", fail_if_ensure_sam), \
            patch.object(V, "_sam", None):
        standalone_res = V.refine_boxes_with_diagnostics(jpeg_bytes, yolo_boxes, passes=1)
    check("Modal refine_boxes_with_diagnostics calls sam_refine_crops_batch once for 3 boxes", 1, rpc_counts["sam_refine_crops_batch"])
    check("Modal refine_boxes_with_diagnostics makes zero sam_refine_crop calls", 0, rpc_counts["sam_refine_crop"])
    check("Modal refine_boxes_with_diagnostics matches detect_and_refine boxes", batch_res.refine.boxes, standalone_res.boxes)


def test_modal_sam_batch_fallback_and_deadlines() -> None:
    """ModalBackend.sam_refine_crops_batch handles missing-method errors, deadlines, and non-missing errors."""
    import time
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image

    from tomcat.vision.backend import ModalBackend, remote_call_deadline

    class ModalTimeout(Exception):
        pass

    class SpawnableMethod:
        def __init__(self, *, remote_fn=None, spawn_fn=None):
            self.remote = remote_fn
            self.spawn = spawn_fn

    img = Image.new("RGB", (100, 80))
    crop_prompts = [((0, 0, 50, 40), [5.0, 5.0, 45.0, 35.0]), ((50, 40, 100, 80), [5.0, 5.0, 45.0, 35.0])]

    # 1. Missing-method exceptions fall back to sam_refine_crop per box.
    for label, exc in [
        ("AttributeError", AttributeError("sam_refine_crops_batch")),
        ("NotImplementedError", NotImplementedError("sam_refine_crops_batch")),
        ("Modal not-found error", RuntimeError("remote method sam_refine_crops_batch not found in deployed app")),
    ]:
        single_calls = []
        backend = ModalBackend()
        backend._instance = SimpleNamespace(
            sam_refine_crops_batch=SpawnableMethod(remote_fn=lambda *a, **kw: (_ for _ in ()).throw(exc)),
            sam_refine_crop=SpawnableMethod(
                remote_fn=lambda cb, pb, **kw: (single_calls.append(pb) or [_make_mask_png(50, 40, (5, 5, 45, 35))])
            ),
        )
        masks = backend.sam_refine_crops_batch(img, crop_prompts)
        check(f"missing-method fallback ({label}) calls sam_refine_crop for each box", 2, len(single_calls))
        check(f"missing-method fallback ({label}) returns decoded masks for each box", [(1, 40, 50), (1, 40, 50)], [m.shape for m in masks])

    # 2. Non-missing remote errors propagate instead of falling back.
    backend = ModalBackend()
    single_fallback_calls = []
    backend._instance = SimpleNamespace(
        sam_refine_crops_batch=SpawnableMethod(remote_fn=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Modal GPU OOM"))),
        sam_refine_crop=SpawnableMethod(remote_fn=lambda *a, **kw: single_fallback_calls.append(a) or []),
    )
    err_msg = None
    try:
        backend.sam_refine_crops_batch(img, crop_prompts)
    except RuntimeError as e:
        err_msg = str(e)
    check("non-missing batch error propagates", "Modal GPU OOM", err_msg)
    check("non-missing batch error does not fall back to sam_refine_crop", 0, len(single_fallback_calls))

    # 3. Honors remote_call_deadline via _invoke and propagates TimeoutError.
    class SlowCall:
        object_id = "fc-sam-batch-timeout"

        def get(self, timeout=None):
            raise ModalTimeout("batch timed out")

    backend._instance = SimpleNamespace(
        sam_refine_crops_batch=SpawnableMethod(
            remote_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should spawn under deadline")),
            spawn_fn=lambda *a, **kw: SlowCall(),
        ),
        sam_refine_crop=SpawnableMethod(remote_fn=lambda *a, **kw: single_fallback_calls.append(a) or []),
    )
    raised_timeout = False
    with patch.dict(sys.modules, {"modal.exception": SimpleNamespace(TimeoutError=ModalTimeout)}):
        try:
            with remote_call_deadline(time.monotonic() + 2.0):
                backend.sam_refine_crops_batch(img, crop_prompts)
        except TimeoutError:
            raised_timeout = True
    ok("Modal batch SAM honors remote_call_deadline and raises TimeoutError", raised_timeout)
    check("timed-out batch SAM does not fall back to sam_refine_crop", 0, len(single_fallback_calls))


def test_local_sam_availability_and_mixed_invalid_guard_crops() -> None:
    """LocalBackend checks _ensure_sam; mixed invalid/empty guard crops do not skip valid boxes."""
    import subprocess
    from unittest.mock import patch

    from tomcat.vision import backend as B
    from tomcat.vision import vision as V

    img_array = np.zeros((100, 120, 3), dtype=np.uint8)
    local_backend = B.LocalBackend()

    # 1. LocalBackend calls _ensure_sam and returns sam_unavailable when _sam fails to load.
    ensure_calls = {"n": 0}

    def fake_ensure_sam_fail():
        ensure_calls["n"] += 1
        V._sam = None

    with patch.object(B, "get_backend", lambda: local_backend), \
            patch.object(V, "_ensure_sam", fake_ensure_sam_fail), \
            patch.object(V, "_sam", None):
        boxes, diags, polys, tiles = V._sam_refine_boxes_batch(
            img_array,
            [[10.0, 10.0, 50.0, 50.0]],
            detector_boxes=[[10.0, 10.0, 50.0, 50.0]],
            guard_boxes=[[0.0, 0.0, 60.0, 60.0]],
        )
    check("LocalBackend calls _ensure_sam", 1, ensure_calls["n"])
    check("LocalBackend returns fallback_reason='sam_unavailable' when _sam is None",
          "sam_unavailable", diags[0].get("fallback_reason"))
    check("LocalBackend preserves detector box on sam_unavailable", [(10.0, 10.0, 50.0, 50.0)], boxes)

    # 1b. LocalBackend with loaded SAM produces identical refined boxes and diagnostics.
    local_sam_calls = []

    def fake_local_sam(crop, *, bboxes, verbose, half):
        ch, cw = int(crop.shape[0]), int(crop.shape[1])
        local_sam_calls.append({"shape": (ch, cw), "bboxes": bboxes})
        mask = np.zeros((1, ch, cw), dtype=np.float32)
        p = bboxes[0]
        x1 = max(0, int(round(p[0])) + 1)
        y1 = max(0, int(round(p[1])) + 1)
        x2 = min(cw, max(x1 + 5, int(round(p[2])) - 1))
        y2 = min(ch, max(y1 + 5, int(round(p[3])) - 1))
        mask[0, y1:y2, x1:x2] = 1.0
        return [mask]

    with patch.object(B, "get_backend", lambda: local_backend), \
            patch.object(V, "_ensure_sam", lambda: None), \
            patch.object(V, "_sam", fake_local_sam), \
            patch.object(V, "_extract_sam_masks", lambda res: res[0] > 0.5):
        local_boxes, local_diags, _lpolys, _ltiles = V._sam_refine_boxes_batch(
            img_array,
            [[10.0, 10.0, 50.0, 50.0], [60.0, 40.0, 100.0, 80.0]],
            detector_boxes=[[10.0, 10.0, 50.0, 50.0], [60.0, 40.0, 100.0, 80.0]],
            guard_boxes=[[5.0, 5.0, 55.0, 55.0], [55.0, 35.0, 105.0, 85.0]],
        )
        single_box_0, single_diag_0 = V._sam_refine_one_box(
            img_array, (10.0, 10.0, 50.0, 50.0),
            detector_box=(10.0, 10.0, 50.0, 50.0),
            guard_box=(5.0, 5.0, 55.0, 55.0),
        )
    check("LocalBackend batch ran SAM on both crops", 2, len(local_sam_calls[:2]))
    check("LocalBackend batch box 0 matches single-box path", single_box_0, local_boxes[0])
    check("LocalBackend batch selected_source matches single-box path",
          single_diag_0.get("selected_source"), local_diags[0].get("selected_source"))

    # 2. Mixed batch with invalid guard crop + valid boxes refines valid boxes in one batch call.
    batch_calls = []

    class RecordingBatchBackend:
        def is_sam_available(self):
            return True

        def sam_refine_crops_batch(self, img, crop_prompts, *, raw_bytes=None):
            batch_calls.append(crop_prompts)
            out = []
            for guard_box, rel_prompt in crop_prompts:
                gx1, gy1, gx2, gy2 = guard_box
                cw, ch = gx2 - gx1, gy2 - gy1
                mask = np.zeros((1, ch, cw), dtype=bool)
                x1 = max(0, int(round(rel_prompt[0])) + 1)
                y1 = max(0, int(round(rel_prompt[1])) + 1)
                x2 = min(cw, max(x1 + 5, int(round(rel_prompt[2])) - 1))
                y2 = min(ch, max(y1 + 5, int(round(rel_prompt[3])) - 1))
                mask[0, y1:y2, x1:x2] = True
                out.append(mask)
            return out

    rec_backend = RecordingBatchBackend()
    with patch.object(B, "get_backend", lambda: rec_backend):
        boxes, diags, _polys, _tiles = V._sam_refine_boxes_batch(
            img_array,
            [
                [10.0, 10.0, 50.0, 50.0],   # valid
                [20.0, 20.0, 20.0, 20.0],   # invalid guard crop (zero area)
                [60.0, 40.0, 100.0, 80.0],  # valid
            ],
            detector_boxes=[
                [10.0, 10.0, 50.0, 50.0],
                [20.0, 20.0, 20.0, 20.0],
                [60.0, 40.0, 100.0, 80.0],
            ],
            guard_boxes=[
                [5.0, 5.0, 55.0, 55.0],
                [20.0, 20.0, 20.0, 20.0],
                [55.0, 35.0, 105.0, 85.0],
            ],
        )
    check("mixed batch invokes sam_refine_crops_batch once", 1, len(batch_calls))
    check("mixed batch sends only the 2 valid crops to backend", 2, len(batch_calls[0]))
    check("mixed batch preserves invalid_guard_crop fallback", "invalid_guard_crop", diags[1].get("fallback_reason"))
    check("mixed batch refines valid box 0", "tight", diags[0].get("selected_source"))
    check("mixed batch refines valid box 2", "tight", diags[2].get("selected_source"))
    check("mixed batch preserves box_index ordering", [0, 1, 2], [d.get("box_index") for d in diags])

    # 3. Clean subprocess check: ModalBackend SAM refinement path never imports torch.
    root = str(Path(__file__).resolve().parents[1])
    probe = (
        f"import io, sys; sys.path.insert(0, {root!r}); "
        "import numpy as np; from PIL import Image; "
        "from types import SimpleNamespace; "
        "from tomcat.vision import backend as B, vision as V; "
        "mb = B.ModalBackend(); "
        "mb._instance = SimpleNamespace(sam_refine_crops_batch=SimpleNamespace(remote=lambda ib, cp, **kw: [[] for _ in cp])); "
        "B._backend = mb; "
        "V._sam_refine_boxes_batch(np.zeros((32, 32, 3), dtype=np.uint8), [[4.0, 4.0, 24.0, 24.0]]); "
        "loaded = [m for m in sys.modules if m == 'torch' or m.startswith('torch.')]; "
        "print('TORCH' if loaded else 'CLEAN')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    verdict = (proc.stdout or "").strip().splitlines()[-1] if (proc.stdout or "").strip() else ""
    check("Modal SAM batch path runs without importing torch", (0, "CLEAN"), (proc.returncode, verdict))


def test_cv_inference_sam_batch_server() -> None:
    """CVInference.sam_refine_crops_batch decodes once, crops each guard box, and returns grouped PNGs."""
    import importlib.util
    import io as _io
    from types import SimpleNamespace
    from unittest.mock import patch
    from PIL import Image

    class FakeModal:
        concurrent = staticmethod(lambda **kw: lambda cls: cls)
        @staticmethod
        def is_local():
            return False

        class Image:
            @staticmethod
            def debian_slim(**kw):
                class _Img:
                    def apt_install(self, *a, **k):
                        return self

                    def pip_install(self, *a, **k):
                        return self
                return _Img()

        class App:
            def __init__(self, *a, **kw):
                pass

            def cls(self, *a, **kw):
                return lambda c: c

            def local_entrypoint(self, *a, **kw):
                return lambda f: f

        @staticmethod
        def enter(**kw):
            return lambda f: f

        @staticmethod
        def method(**kw):
            return lambda f: f

    spec = importlib.util.spec_from_file_location(
        "_test_cv_inference",
        Path(__file__).resolve().parents[1] / "cloud" / "modal" / "cv_inference.py",
    )
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modal": FakeModal}):
        spec.loader.exec_module(mod)

    class FakeTensor:
        def __init__(self, arr):
            self._arr = arr

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    sam_calls = []

    def fake_sam(crop_img, *, bboxes, verbose, half):
        cw, ch = crop_img.size
        sam_calls.append({"size": (cw, ch), "bboxes": bboxes, "half": half})
        arr = np.zeros((1, ch, cw), dtype=np.float32)
        arr[0, 1:ch - 1, 1:cw - 1] = 1.0
        return [SimpleNamespace(masks=SimpleNamespace(data=FakeTensor(arr)))]

    inst = mod.CVInference()
    inst._sam = fake_sam
    inst._device = SimpleNamespace(type="cuda")

    src = Image.new("RGB", (120, 90), color=(10, 20, 30))
    buf = _io.BytesIO()
    src.save(buf, format="JPEG", quality=92)
    img_bytes = buf.getvalue()

    out = inst.sam_refine_crops_batch(
        img_bytes,
        [
            ([10, 10, 50, 40], [2.0, 2.0, 38.0, 28.0]),
            ([60, 20, 110, 80], [4.0, 4.0, 46.0, 56.0]),
            ([50, 50, 50, 50], [0.0, 0.0, 0.0, 0.0]),  # invalid guard box
        ],
        half=True,
    )
    check("CVInference batch returns one mask list per prompt", 3, len(out))
    check("CVInference batch ran SAM only for the 2 valid crops", 2, len(sam_calls))
    check("CVInference batch sliced exact guard crop sizes", [(40, 30), (50, 60)], [c["size"] for c in sam_calls])
    check("CVInference batch forwarded exact relative prompts",
          [[[2.0, 2.0, 38.0, 28.0]], [[4.0, 4.0, 46.0, 56.0]]],
          [c["bboxes"] for c in sam_calls])
    check("CVInference batch forwarded half=True on cuda", [True, True], [c["half"] for c in sam_calls])
    check("CVInference batch returned empty list for invalid guard box", [], out[2])
    with Image.open(_io.BytesIO(out[0][0])) as m0:
        check("CVInference batch PNG mask 0 matches crop size", (40, 30), m0.size)
    with Image.open(_io.BytesIO(out[1][0])) as m1:
        check("CVInference batch PNG mask 1 matches crop size", (50, 60), m1.size)
    check("CVInference batch returns [] for empty prompts", [], inst.sam_refine_crops_batch(img_bytes, []))


def main() -> int:
    print("=" * 70)
    print("embedding backend boundary tests")
    print("=" * 70)

    from tomcat.vision import vision as V

    print("\n[1] _as_embeddings takes whatever a backend hands it")
    #Modal's shape: a list of lists straight off the wire.
    out = V._as_embeddings([[1.0, 2.0], [3.0, 4.0]])
    check("a list of lists", (2, 2), out.shape)
    check("becomes float32", "float32", str(out.dtype))
    out = V._as_embeddings(np.zeros((3, 512), dtype=np.float64))
    check("a float64 array is narrowed", "float32", str(out.dtype))
    check("a single vector gains a row axis", (1, 4),
          V._as_embeddings(np.zeros(4, dtype=np.float32)).shape)

    if not HAVE_TORCH:
        print("  SKIP torch not installed, cannot check the tensor path")
    else:
        import torch

        #Local's shape: a tensor, possibly fp16 from autocast.
        out = V._as_embeddings(torch.zeros((2, 512), dtype=torch.float16))
        check("a torch tensor", (2, 512), out.shape)
        check("and is narrowed to float32", "float32", str(out.dtype))

    print("\n[2] the retrain accepts either backend's embeddings")
    #This is the line a Modal retrain died on.
    from tomcat.services import gallery_updater as GU

    if not HAVE_TORCH:
        print("  SKIP torch not installed, the retrain needs it")
    else:
        import torch

        as_numpy = GU._as_cpu_tensor(np.ones((4, 512), dtype=np.float32))
        ok("numpy in, torch out", hasattr(as_numpy, "detach"))
        check("shape survives", (4, 512), tuple(as_numpy.shape))
        #The line a Modal retrain used to die on. float32 normalize lands a
        #hair under 1.0, so this is a tolerance rather than an equality.
        normalized = torch.nn.functional.normalize(as_numpy, p=2, dim=1)
        ok("and normalize works on it", abs(float(normalized[0].norm()) - 1.0) < 1e-6,
           f"norm={float(normalized[0].norm())!r}")

        as_tensor = GU._as_cpu_tensor(torch.ones((4, 512), dtype=torch.float16))
        ok("a tensor stays a tensor", hasattr(as_tensor, "detach"))
        check("and is float32 on the cpu", "torch.float32", str(as_tensor.dtype))

    print("\n[3] the manual-review query path returns something numpy can use")
    #_embed_query_from_box used to call .numel() and .detach() on this.
    real_embed = V._embed_crops
    V._embed_crops = lambda crops: np.ones((1, 512), dtype=np.float32)
    try:
        from PIL import Image
        import io as _io

        buf = _io.BytesIO()
        Image.new("RGB", (64, 64)).save(buf, format="JPEG")
        emb = V._embed_query_from_box(buf.getvalue(), (0.5, 0.5, 0.5, 0.5))
        ok("an embedding comes back", emb is not None)
        if emb is not None:
            check("one flat vector", (512,), np.asarray(emb).shape)
            #What manual_review_candidates does with it next.
            ok("and it multiplies against the gallery",
               float((np.ones((3, 512), np.float32) @ np.asarray(emb).reshape(-1))[0]) == 512.0)

        V._embed_crops = lambda crops: np.zeros((0, 512), dtype=np.float32)
        check("no crops means no embedding", None,
              V._embed_query_from_box(buf.getvalue(), (0.5, 0.5, 0.5, 0.5)))
    finally:
        V._embed_crops = real_embed

    print("\n[4] scoring works on a plain numpy gallery")
    #No file, no model: just the arithmetic every identify depends on.
    real_emb, real_names, real_idx = V._gallery_emb, V._gallery_names, V._gallery_cat_indices
    try:
        V._gallery_emb = V._l2_normalize(np.array(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32))
        V._gallery_names = ["Eraser", "Eraser", "Twix"]
        V._rebuild_gallery_cat_indices()
        check("one index array per cat", ["Eraser", "Twix"],
              sorted(V._gallery_cat_indices))
        rows = V._rank_unique_candidates_for_similarity(
            V._gallery_emb @ np.array([1.0, 0.0], dtype=np.float32), rerank=False)
        check("one row per cat, best first", ["Eraser", "Twix"], [r[0] for r in rows])
        ok("the nearer cat scores higher", rows[0][1] > rows[1][1])

        print("\n[5] ties break toward the lower index, every time")
        #torch.topk left this to BLAS accumulation order, so the labeler could
        #show a different reference crop for the same query between runs.
        tied = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        picks = {tuple(V._topk_desc(tied, 2)[1].tolist()) for _ in range(50)}
        check("same answer every time", {(0, 1)}, picks)
        values, indices = V._topk_desc(np.array([0.1, 0.9, 0.5], np.float32), 2)
        check("largest first", [1, 2], indices.tolist())
        check("with its values", [0.9, 0.5], [round(float(v), 3) for v in values])
        check("asking for more than exists", 3,
              int(V._topk_desc(np.zeros(3, np.float32), 99)[1].size))
        check("asking for none", 0, int(V._topk_desc(np.zeros(3, np.float32), 0)[1].size))
    finally:
        V._gallery_emb, V._gallery_names = real_emb, real_names
        V._gallery_cat_indices = real_idx

    print("\n[6] a zero row does not become nan")
    #torch's normalize clamps with eps; a nan here would poison every
    #similarity computed against that row.
    normed = V._l2_normalize(np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32))
    ok("no nan", not bool(np.isnan(normed).any()))
    check("and a real row is unit length", 1.0, round(float(np.linalg.norm(normed[1])), 6))

    print("\n[7] Modal fast paths and compatibility")
    test_modal_fast_paths()

    print("\n[8] Modal SAM _invoke routing, deadlines, and error propagation")
    test_modal_sam_invoke_and_errors()

    print("\n[9] _sam_refine_one_box error classification and timeout abort")
    test_sam_refine_error_and_timeout_propagation()

    print("\n[10] Modal CV half forwarding, legacy retry, and deadlines")
    test_modal_cv_half_forwarding_retry_and_deadlines()

    print("\n[11] Modal CVInference FP16, autocast, and float32 normalization")
    test_modal_cv_inference_fp16_and_autocast()

    print("\n[10] batched rerank in identify_boxes and identify with score parity")
    test_batched_rerank_identify_boxes_and_parity()

    print("\n[11] Modal CVInference @modal.concurrent and GPU inference lock")
    test_modal_cv_inference_concurrency_and_lock()

    print("\n" + "=" * 70)
    if FAILURES:
        print(f"{len(FAILURES)} failure(s).")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    test_modal_sam_batch_rpc_and_parity()
    test_modal_sam_batch_fallback_and_deadlines()
    test_local_sam_availability_and_mixed_invalid_guard_crops()
    test_cv_inference_sam_batch_server()
    raise SystemExit(main())
