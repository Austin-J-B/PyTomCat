"""Research-only positive appearance descriptions from frozen R6 features.

The module imports NumPy only. Callers may pass a production-matched 1024-D
feature vector; source and model provenance are checked before any description
is emitted. Scores are uncalibrated logits and assessability is an annotation
knownness proxy, not physical visibility ground truth.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


EXPECTED_REVISION = 'R6'
EXPECTED_FEATURE_SPACE = 'backbone_output'
EXPECTED_FEATURE_STAGE = 'final_backbone_pooled_before_identity_projection'
EXPECTED_INPUT_REGION = 'whole_cat'
EXPECTED_PREPROCESSING = 'PIL RGB JPEG quality92 then square448 ImageNet normalization'
DETECTOR_CROP_PREPROCESSING = (
    'source photo EXIF-transposed RGB max-edge-limited by CV_MAX_IMAGE_DIM (default 5000) then JPEG quality92 transport, worker decode, padded detector crop, square448 ImageNet normalization'
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_appearance_description_models(head_path: str | Path,
                                      trait_policy_path: str | Path,
                                      gate_path: str | Path,
                                      gate_policy_path: str | Path) -> dict[str, Any]:
    """Load NumPy heads and validate file hashes and shared R6 contracts."""
    from .trait_assessability import load_assessability_gate

    head_path = Path(head_path)
    trait_policy_path = Path(trait_policy_path)
    gate_path = Path(gate_path)
    gate_policy_path = Path(gate_policy_path)
    head_sha = _sha256(head_path)
    trait_policy_sha = _sha256(trait_policy_path)
    trait_policy = json.loads(trait_policy_path.read_text(encoding='utf-8'))
    if trait_policy.get('schema_version') != 1 or trait_policy.get('research_only') is not True:
        raise ValueError('Trait description policy must be research-only schema version 1')
    if trait_policy.get('head_sha256') != head_sha:
        raise ValueError('Trait description head hash does not match policy')
    with np.load(head_path, allow_pickle=False) as archive:
        head_names = archive['trait_names'].astype(str)
        weights = archive['weights'].astype(float)
        bias = archive['bias'].astype(float)
        head_metadata = json.loads(str(archive['metadata_json'].item()))
    if (weights.shape != (len(head_names), 1024) or bias.shape != (len(head_names),)
            or not np.isfinite(weights).all() or not np.isfinite(bias).all()
            or len(set(head_names.tolist())) != len(head_names)):
        raise ValueError('Invalid appearance head arrays')
    expected = {'encoder_revision': EXPECTED_REVISION, 'feature_space': EXPECTED_FEATURE_SPACE,
                'input_region': EXPECTED_INPUT_REGION, 'feature_normalization': 'l2'}
    if head_metadata.get('research_only') is not True or head_metadata.get('calibrated') is not False:
        raise ValueError('Appearance head must be research-only and uncalibrated')
    for key, value in expected.items():
        if head_metadata.get(key) != value:
            raise ValueError(f'Appearance head {key} contract mismatch')
    policy_metadata = trait_policy.get('metadata')
    if not isinstance(policy_metadata, dict) or policy_metadata.get('head_sha256') != head_sha:
        raise ValueError('Trait description policy metadata does not match head')
    for key in ('encoder_revision', 'weight_sha256', 'feature_space', 'input_region'):
        if policy_metadata.get(key) != head_metadata.get(key):
            raise ValueError(f'Trait policy/head {key} mismatch')
    descriptions = trait_policy.get('traits')
    if not isinstance(descriptions, dict) or not descriptions:
        raise ValueError('Trait description policy has no traits')
    head_index = {name: i for i, name in enumerate(head_names.tolist())}
    for name, item in descriptions.items():
        if name not in head_index or not isinstance(item, dict) or not isinstance(item.get('phrase'), str):
            raise ValueError(f'Invalid trait phrase/head entry for {name}')
        if item.get('comparator') != 'score >= threshold':
            raise ValueError(f'Unsupported trait comparator for {name}')
        threshold = item.get('threshold')
        if item.get('active'):
            if not isinstance(threshold, (int, float)) or not np.isfinite(threshold):
                raise ValueError(f'Active trait policy lacks threshold for {name}')
        elif threshold is not None:
            raise ValueError(f'Inactive trait policy must have null threshold for {name}')
    gate = load_assessability_gate(gate_path, gate_policy_path)
    gate_meta = gate['metadata']
    for key, value in expected.items():
        if key == 'feature_normalization':
            continue
        if gate_meta.get(key) != value:
            raise ValueError(f'Assessability gate {key} contract mismatch')
    if gate_meta.get('weight_sha256') != head_metadata.get('weight_sha256'):
        raise ValueError('Appearance and assessability checkpoint hashes differ')
    if set(descriptions) - set(gate['trait_names'].tolist()):
        raise ValueError('Each described trait must have a matching assessability gate')
    # external_features_sha256 and external dataset IDs remain evaluation
    # provenance in these metadata files; they are intentionally not used to
    # validate a new request payload.
    return {'head_path': head_path, 'trait_policy_path': trait_policy_path,
            'gate_path': gate_path, 'gate_policy_path': gate_policy_path,
            'head_names': head_names, 'weights': weights, 'bias': bias,
            'head_metadata': head_metadata, 'trait_policy': trait_policy,
            'trait_policy_sha256': trait_policy_sha, 'head_sha256': head_sha,
            'gate': gate, 'gate_policy_sha256': _sha256(gate_policy_path)}


def describe_backbone_features(features, models: dict[str, Any], *,
                               encoder_revision: str, weight_sha256: str,
                               feature_space: str, feature_stage: str,
                               input_region: str, preprocessing: str,
                               request_id: str | None = None,
                               request_payload_sha256: str | None = None) -> dict[str, Any]:
    """Return positive trait phrases and explicit abstentions for one crop.

    `features` must be the real final pooled R6 backbone output, before the
    identity projection. The function does not inspect image files or labels.
    """
    metadata = models['head_metadata']
    required = {'encoder_revision': EXPECTED_REVISION,
                'weight_sha256': metadata.get('weight_sha256'),
                'feature_space': EXPECTED_FEATURE_SPACE,
                'feature_stage': EXPECTED_FEATURE_STAGE,
                'input_region': EXPECTED_INPUT_REGION}
    actual = {'encoder_revision': encoder_revision, 'weight_sha256': weight_sha256,
              'feature_space': feature_space, 'feature_stage': feature_stage,
              'input_region': input_region, 'preprocessing': preprocessing}
    for key, expected in required.items():
        if actual[key] != expected:
            raise ValueError(f'Request {key} does not match the frozen model contract')
    if actual['preprocessing'] not in (EXPECTED_PREPROCESSING, DETECTOR_CROP_PREPROCESSING):
        raise ValueError('Request preprocessing does not match an accepted research contract')
    vector = np.asarray(features, dtype=float).reshape(-1)
    if vector.shape != (1024,) or not np.isfinite(vector).all():
        raise ValueError('Expected one finite nonzero 1024-D R6 backbone feature vector')
    magnitude = float(np.max(np.abs(vector)))
    if not np.isfinite(magnitude) or magnitude <= 0:
        raise ValueError('Expected one finite nonzero 1024-D R6 backbone feature vector')
    scaled = vector / magnitude
    scaled_norm = float(np.linalg.norm(scaled))
    if not np.isfinite(scaled_norm) or scaled_norm <= 0:
        raise ValueError('Expected one finite nonzero 1024-D R6 backbone feature vector')
    vector = scaled / scaled_norm
    logits = models['weights'] @ vector + models['bias']
    head_index = {name: i for i, name in enumerate(models['head_names'].tolist())}
    gate_results = self_gate_results(vector, models['gate'], actual)
    gate_index = {row['trait']: row for row in gate_results}
    trait_rows = []
    positives = []
    for name, policy in models['trait_policy']['traits'].items():
        score = float(logits[head_index[name]])
        gate_result = gate_index[name]
        reason = None
        emitted = False
        if not policy.get('active'):
            reason = 'trait_policy_inactive'
        elif not gate_result['active']:
            reason = 'assessability_gate_inactive'
        elif gate_result['assessable'] is not True:
            reason = 'assessability_proxy_below_threshold'
        elif score < policy['threshold']:
            reason = 'trait_threshold_not_met'
        else:
            emitted = True
            positives.append(policy['phrase'])
        trait_rows.append({'trait': name, 'score_logit': score, 'phrase': policy['phrase'],
                           'active': bool(policy.get('active')), 'emitted': emitted,
                           'abstention_reason': reason,
                           'assessability_score': gate_result['score'],
                           'assessability_active': gate_result['active'],
                           'assessable': gate_result['assessable']})
    description = ('Possible appearance cues: ' + '; '.join(positives) + '.') if positives else None
    variant = ('cat_crop_jpeg92' if preprocessing == EXPECTED_PREPROCESSING
               else 'source_photo_jpeg92_then_detector_crop')
    shift = preprocessing != EXPECTED_PREPROCESSING
    return {'research_only': True, 'calibrated': False, 'actual_ID_explanation': False,
            'description': description,
            'traits': trait_rows, 'abstentions': [row for row in trait_rows if not row['emitted']],
            'provenance': {'encoder_revision': encoder_revision, 'weight_sha256': weight_sha256,
                           'feature_space': feature_space, 'feature_stage': feature_stage,
                           'input_region': input_region, 'preprocessing': preprocessing,
                           'training_preprocessing': EXPECTED_PREPROCESSING,
                           'head_sha256': models['head_sha256'],
                           'trait_policy_sha256': models['trait_policy_sha256'],
                           'gate_sha256': models['gate']['gate_sha256'],
                           'gate_policy_sha256': models['gate_policy_sha256'],
                           'training_features_sha256': metadata.get('features_sha256'),
                           'training_annotations_sha256': metadata.get('annotations_sha256'),
                           'training_manifest_sha256': metadata.get('manifest_sha256')},
            'request': {'request_id': request_id,
                        'request_payload_sha256': request_payload_sha256,
                        'payload_is_model_provenance': False,
                        'input_region': input_region,
                        'preprocessing_variant': variant,
                        'preprocessing': preprocessing,
                        'preprocessing_shift_warning': shift,
                        'preprocessing_shift_warning_code': ('request_preprocessing_differs_from_training'
                                                             if shift else None)}}


def self_gate_results(vector: np.ndarray, gate: dict, contract: dict) -> list[dict]:
    """Local gate scoring with the same explicit request contract checks."""
    from .trait_assessability import score_assessability
    return score_assessability(vector, gate,
                               encoder_revision=contract['encoder_revision'],
                               weight_sha256=contract['weight_sha256'],
                               feature_space=contract['feature_space'],
                               input_region=contract['input_region'])
