"""Research-only assessability gates for frozen appearance trait annotations.

These scores estimate whether a trait can be assessed under the annotation
process. They are not calibrated probabilities or guarantees of physical
visibility, and they do not predict whether a trait is present.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_assessability_gate(gate_path: str | Path,
                            policy_path: str | Path) -> dict:
    """Load gate weights and threshold policy, checking their shared hash."""
    gate_path, policy_path = Path(gate_path), Path(policy_path)
    gate_sha = _sha256(gate_path)
    policy = json.loads(policy_path.read_text(encoding='utf-8'))
    if policy.get('research_only') is not True:
        raise ValueError('Assessability policy must be marked research_only')
    if policy.get('gate_sha256') != gate_sha:
        raise ValueError('Assessability gate hash does not match policy')
    with np.load(gate_path, allow_pickle=False) as archive:
        names = archive['trait_names'].astype(str)
        weights = archive['weights'].astype(float)
        bias = archive['bias'].astype(float)
        metadata = json.loads(str(archive['metadata_json'].item()))
    if (weights.shape != (len(names), 1024) or bias.shape != (len(names),)
            or not np.isfinite(weights).all() or not np.isfinite(bias).all()):
        raise ValueError('Invalid assessability gate arrays')
    if len(set(names.tolist())) != len(names):
        raise ValueError('Assessability gate trait names must be unique')
    if metadata.get('research_only') is not True or metadata.get('calibrated') is not False:
        raise ValueError('Expected a research-only, uncalibrated gate')
    if (metadata.get('feature_space') != 'backbone_output'
            or metadata.get('feature_normalization') != 'l2'
            or metadata.get('input_region') != 'whole_cat'):
        raise ValueError('Assessability gate feature contract mismatch')
    traits = policy.get('traits')
    if not isinstance(traits, dict) or set(traits) != set(names.tolist()):
        raise ValueError('Assessability policy trait set mismatch')
    for name, item in traits.items():
        if item.get('comparator') != 'score >= threshold':
            raise ValueError(f'Unsupported assessability comparator for {name}')
        threshold = item.get('threshold')
        if item.get('active'):
            if not isinstance(threshold, (int, float)) or not np.isfinite(threshold):
                raise ValueError(f'Active assessability gate lacks threshold for {name}')
        elif threshold is not None:
            raise ValueError(f'Inactive assessability gate must have null threshold for {name}')
    return dict(trait_names=names, weights=weights, bias=bias, metadata=metadata,
                policy=policy, gate_sha256=gate_sha)


def score_assessability(features, gate: dict, *, encoder_revision: str,
                        weight_sha256: str, feature_space: str = 'backbone_output',
                        input_region: str = 'whole_cat') -> list[dict]:
    """Return assessability logits and threshold decisions for one feature row."""
    metadata = gate['metadata']
    if feature_space != metadata.get('feature_space'):
        raise ValueError('Assessability feature_space mismatch')
    for key, actual in (('encoder_revision', encoder_revision),
                        ('weight_sha256', weight_sha256), ('input_region', input_region)):
        if metadata.get(key) != actual:
            raise ValueError(f'Assessability gate {key} mismatch')
    vector = np.asarray(features, dtype=float).reshape(-1)
    if vector.shape != (1024,) or not np.isfinite(vector).all():
        raise ValueError('Expected a finite nonzero 1024-D backbone feature vector')
    # Scale first so a finite but very large vector cannot overflow its norm
    # and silently turn into a zero vector during normalization.
    magnitude = float(np.max(np.abs(vector)))
    if not np.isfinite(magnitude) or magnitude <= 0:
        raise ValueError('Expected a finite nonzero 1024-D backbone feature vector')
    scaled = vector / magnitude
    scaled_norm = float(np.linalg.norm(scaled))
    if not np.isfinite(scaled_norm) or scaled_norm <= 0:
        raise ValueError('Expected a finite nonzero 1024-D backbone feature vector')
    logits = gate['weights'] @ (scaled / scaled_norm) + gate['bias']
    decisions = []
    for name, score in zip(gate['trait_names'], logits):
        policy = gate['policy']['traits'][str(name)]
        active = bool(policy.get('active'))
        threshold = policy.get('threshold')
        decisions.append(dict(
            trait=str(name), score=float(score), active=active,
            assessable=(bool(score >= threshold) if active else None),
            meaning='annotation assessability proxy; not guaranteed physical visibility'))
    return decisions
