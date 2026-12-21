"""Exact frozen R6 identity projection for research feature adapters.

This module loads only the projection head from the verified R6 checkpoint; it
does not construct or invoke the DINOv3 backbone. Inputs are raw pooled 1024-D
backbone outputs. Outputs match production's head -> L2-normalize path.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


R6_CHECKPOINT_SHA256 = "c88e7bc9fb2bdc065201aeef662c262f717fcd6aeec953068b051b094b2eec22"
FEATURE_STAGE = "final_backbone_pooled_before_identity_projection"
FEATURE_SPACE = "backbone_output"
OUTPUT_SPACE = "identity_projection"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_identity_projection_head(
    weights_path: str | Path,
    *,
    expected_sha256: str = R6_CHECKPOINT_SHA256,
    device: str | torch.device = "cpu",
) -> nn.Sequential:
    """Load the checkpoint-verified Linear(1024,512)+BN+PReLU projection."""
    weights_path = Path(weights_path)
    actual = file_sha256(weights_path)
    if actual != expected_sha256:
        raise ValueError(
            f"R6 checkpoint SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    state: Any = torch.load(weights_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError("R6 checkpoint must be a state-dict mapping")
    required = {
        "head.0.weight": (512, 1024),
        "head.0.bias": (512,),
        "head.1.weight": (512,),
        "head.1.bias": (512,),
        "head.1.running_mean": (512,),
        "head.1.running_var": (512,),
        "head.1.num_batches_tracked": (),
        "head.2.weight": (1,),
    }
    for key, shape in required.items():
        value = state.get(key)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError(f"R6 checkpoint projection parameter mismatch: {key}")

    head = nn.Sequential(nn.Linear(1024, 512, bias=True), nn.BatchNorm1d(512), nn.PReLU())
    projection_state = {
        "0.weight": state["head.0.weight"],
        "0.bias": state["head.0.bias"],
        "1.weight": state["head.1.weight"],
        "1.bias": state["head.1.bias"],
        "1.running_mean": state["head.1.running_mean"],
        "1.running_var": state["head.1.running_var"],
        "1.num_batches_tracked": state["head.1.num_batches_tracked"],
        "2.weight": state["head.2.weight"],
    }
    head.load_state_dict(projection_state, strict=True)
    head.to(device=device, dtype=torch.float32)
    head.eval()
    for parameter in head.parameters():
        parameter.requires_grad_(False)
    return head


@torch.inference_mode()
def project_raw_backbone(features: torch.Tensor, projector: nn.Module) -> torch.Tensor:
    """Apply the frozen identity head to raw `[N,1024]` features and unit-normalize."""
    x = torch.as_tensor(features, dtype=torch.float32)
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if x.ndim != 2 or x.shape[1] != 1024:
        raise ValueError(f"Expected raw [N,1024] backbone features, got {tuple(x.shape)}")
    if not torch.isfinite(x).all():
        raise ValueError("Backbone features contain non-finite values")
    norms = torch.linalg.vector_norm(x, ord=2, dim=1)
    if not torch.isfinite(norms).all() or torch.any(norms <= 0):
        raise ValueError("Backbone features must have finite nonzero norms")
    try:
        target_device = next(projector.parameters()).device
    except StopIteration:
        target_device = x.device
    raw = x.to(device=target_device)
    embeddings = projector(raw)
    if embeddings.shape != (x.shape[0], 512):
        raise ValueError(f"Projection returned unexpected shape {tuple(embeddings.shape)}")
    if not torch.isfinite(embeddings).all():
        raise ValueError("Identity projection produced non-finite values")
    return F.normalize(embeddings, p=2, dim=1)
