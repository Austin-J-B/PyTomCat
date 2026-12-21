"""Train and audit research-only trait assessability gates.

The gate learns whether the source annotation was present (0/1) or missing.
This predicts annotation assessability, not certified physical visibility.
External labels are used only for a separate offline audit, never fitting or
threshold selection. Unlabeled external photos remain unevaluated unknowns.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from train_frozen_trait_head import fit, load_features, sha  # noqa: E402


TRAITS = ('large_body_patches', 'white_nose_blaze')
SEED = 20261022
FOLDS = 5
STEPS = 800
PENALTY = .01


def seeded_class_folds(target: np.ndarray, seed: int) -> np.ndarray:
    """Spread both assessability classes across fixed folds by cat."""
    rng = np.random.default_rng(seed)
    folds = np.full(len(target), -1, dtype=int)
    for label in (0, 1):
        indices = np.flatnonzero(target == label)
        rng.shuffle(indices)
        for index, position in enumerate(indices):
            folds[position] = index % FOLDS
    if (folds < 0).any():
        raise ValueError('Assessability targets must be binary for every training cat')
    return folds


def threshold_from_oof(scores: np.ndarray, truth: np.ndarray) -> dict | None:
    choices = []
    for threshold in np.unique(scores):
        predicted = scores >= threshold
        called = int(predicted.sum())
        if called < 8:
            continue
        true_called = int(((truth == 1) & predicted).sum())
        precision = true_called / called
        recall = true_called / int((truth == 1).sum())
        if precision >= .90:
            choices.append((recall, precision, -float(threshold), float(threshold), called, true_called))
    if not choices:
        return None
    recall, precision, _, threshold, called, true_called = max(choices)
    return dict(threshold=threshold, precision=precision, recall=recall,
                predicted_assessable_cats=called, correctly_called_assessable_cats=true_called)


def read_external_labels(paths: list[Path], manifest: dict[int, dict]) -> dict[int, dict]:
    observations: dict[int, dict] = {}
    schemas: set[tuple[str, ...]] = set()
    for path in paths:
        rows = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(rows, list):
            raise ValueError(f'External labels must be a JSON list: {path}')
        for row in rows:
            if not isinstance(row, dict) or type(row.get('review_id')) is not int:
                raise ValueError(f'Malformed external label row in {path}')
            key = row['review_id']
            if key not in manifest:
                raise ValueError(f'Unknown external review ID: {key}')
            if key in observations:
                raise ValueError(f'Duplicate external label ID: {key}')
            if row.get('quality') not in ('good', 'poor') or not isinstance(row.get('labels'), dict):
                raise ValueError(f'Invalid quality or labels for external ID {key}')
            schema = tuple(sorted(row['labels']))
            schemas.add(schema)
            if any(value is not None and (type(value) is not int or value not in (0, 1))
                   for value in row['labels'].values()):
                raise ValueError(f'Invalid external label value for ID {key}')
            observations[key] = row
    if len(schemas) != 1:
        raise ValueError('Inconsistent external label-key schemas')
    if not observations:
        raise ValueError('No external label rows provided')
    return observations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--external-features', type=Path, required=True)
    parser.add_argument('--external-manifest', type=Path, required=True)
    parser.add_argument('--external-labels', type=Path, nargs='+', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    ids, features, meta = load_features(args.features)
    original_rows = json.loads(args.manifest.read_text(encoding='utf-8'))
    original = {int(row['review_id']): row for row in original_rows}
    if len(original) != len(original_rows) or set(ids) != set(original):
        raise ValueError('Training feature IDs do not match the source manifest')
    if meta.get('manifest_sha256') != sha(args.manifest):
        raise ValueError('Training feature manifest hash mismatch')
    with args.annotations.open(encoding='utf-8-sig', newline='') as stream:
        annotation_rows = list(csv.DictReader(stream))
    annotations = {int(row['review_id']): row for row in annotation_rows}
    if len(annotations) != len(annotation_rows) or set(annotations) != set(ids):
        raise ValueError('Training annotation IDs do not match features')
    if any(annotations[key]['cat'] != original[key]['cat'] for key in ids):
        raise ValueError('Training annotation cats do not match manifest')

    ext_rows = json.loads(args.external_manifest.read_text(encoding='utf-8'))
    external_manifest = {int(row['review_id']): row for row in ext_rows}
    if len(external_manifest) != len(ext_rows):
        raise ValueError('External manifest review IDs must be unique')
    excluded_cats = {row['cat'] for row in external_manifest.values()}
    ext_ids, ext_features, ext_meta = load_features(args.external_features)
    if set(ext_ids) != set(external_manifest) or ext_meta.get('manifest_sha256') != sha(args.external_manifest):
        raise ValueError('External feature IDs or manifest hash mismatch')
    for key in ('encoder_revision', 'weight_sha256'):
        if meta.get(key) != ext_meta.get(key):
            raise ValueError(f'External feature {key} mismatch')
    observations = read_external_labels(args.external_labels, external_manifest)

    active_indices, train_cats = [], []
    for index, key in enumerate(ids):
        row = annotations[key]
        if row.get('excluded') == 'False' and row['cat'] not in excluded_cats:
            active_indices.append(index)
            train_cats.append(row['cat'])
    if len(train_cats) != 142 or len(set(train_cats)) != 142:
        raise ValueError(f'Expected 142 unique external-excluded training cats; got {len(train_cats)}')
    x_train = features[active_indices]

    oof_scores: dict[str, np.ndarray] = {}
    fold_ids_by_trait: dict[str, np.ndarray] = {}
    trained_targets: dict[str, np.ndarray] = {}
    fold_rows: dict[str, list[dict]] = {}
    final_weights, final_bias = [], []
    policy_traits = {}
    for trait_index, trait in enumerate(TRAITS):
        if trait not in annotations[ids[active_indices[0]]]:
            raise ValueError(f'Missing source annotation column: {trait}')
        source_values = [annotations[ids[index]].get(trait, '') for index in active_indices]
        invalid = [value for value in source_values if value not in ('0', '1', '', None)]
        if invalid:
            raise ValueError(f'Unexpected annotation values for {trait}: {sorted(set(invalid))}')
        # A known 0 or 1 is an assessor call; blank means unknown/uncertain.
        target = np.array([int(value in ('0', '1')) for value in source_values], dtype=float)
        counts = {'assessable': int((target == 1).sum()), 'unknown': int((target == 0).sum())}
        if min(counts.values()) < 5:
            raise ValueError(f'Insufficient assessability classes for five-fold training: {trait} {counts}')
        folds = seeded_class_folds(target, SEED + trait_index)
        scores = np.full(len(target), np.nan, dtype=float)
        fold_rows[trait] = []
        for fold in range(FOLDS):
            held = folds == fold
            fit_indices = ~held
            train_positive = int((target[fit_indices] == 1).sum())
            train_negative = int((target[fit_indices] == 0).sum())
            if min(train_positive, train_negative) < 2:
                raise ValueError(f'{trait} fold {fold} has fewer than two cats per class')
            weights, bias = fit(x_train[fit_indices], target[fit_indices, None], STEPS, PENALTY)
            scores[held] = x_train[held] @ weights[:, 0] + bias[0]
            fold_rows[trait].append(dict(fold=fold, training_cats=int(fit_indices.sum()),
                                         heldout_cats=int(held.sum()),
                                         train_assessable=train_positive,
                                         train_unknown=train_negative))
        selected = threshold_from_oof(scores, target.astype(int))
        final_w, final_b = fit(x_train, target[:, None], STEPS, PENALTY)
        final_weights.append(final_w[:, 0])
        final_bias.append(final_b[0])
        oof_scores[trait] = scores
        fold_ids_by_trait[trait] = folds
        trained_targets[trait] = target
        policy_traits[trait] = dict(
            threshold=selected['threshold'] if selected else None,
            comparator='score >= threshold',
            active=selected is not None,
            precision=selected['precision'] if selected else None,
            recall=selected['recall'] if selected else None,
            predicted_assessable_cats=selected['predicted_assessable_cats'] if selected else 0,
            correctly_called_assessable_cats=selected['correctly_called_assessable_cats'] if selected else 0,
            oof_cats=len(target), oof_assessable=int((target == 1).sum()),
            oof_unknown=int((target == 0).sum()),
            threshold_rule=dict(min_empirical_precision=.90, min_predicted_assessable_cats=8,
                                objective='maximize recall among eligible thresholds'),
            precision_is_training_selection_statistic=True,
            meaning='annotation assessability proxy; not guaranteed physical visibility')

    gate_path = args.output_dir / 'gate.npz'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gate_metadata = dict(research_only=True, calibrated=False,
                         gate_target='annotation_assessability_known_vs_missing',
                         encoder_revision=meta['encoder_revision'], weight_sha256=meta['weight_sha256'],
                         feature_space='backbone_output', input_region='whole_cat', feature_normalization='l2',
                         features_sha256=sha(args.features), manifest_sha256=sha(args.manifest),
                         annotations_sha256=sha(args.annotations),
                         external_manifest_sha256=sha(args.external_manifest),
                         excluded_external_cats=sorted(excluded_cats), excluded_external_cat_count=len(excluded_cats),
                         training_cats=len(train_cats), steps=STEPS, penalty=PENALTY)
    np.savez_compressed(gate_path, trait_names=np.array(TRAITS, dtype=str),
                        weights=np.stack(final_weights), bias=np.asarray(final_bias),
                        metadata_json=json.dumps(gate_metadata))

    # Apply the training-only fixed thresholds to the external photos. The
    # 18 absent IDs stay unannotated unknowns and never become negative labels.
    ext_positions = {int(key): index for index, key in enumerate(ext_ids)}
    ext_scores = ext_features @ np.stack(final_weights).T + np.asarray(final_bias)
    eval_rows, report_traits = [], {}
    for column, trait in enumerate(TRAITS):
        p = policy_traits[trait]
        observations_trait = []
        for key, row in observations.items():
            labels = row['labels']
            if trait not in labels:
                raise ValueError(f'External labels missing target trait {trait}')
            value = labels[trait]
            j = ext_positions[key]
            prediction = (bool(ext_scores[j, column] >= p['threshold']) if p['active'] else None)
            assessability_truth = int(value is not None)
            observations_trait.append((key, value, assessability_truth, prediction,
                                      float(ext_scores[j, column]), row.get('quality', 'unknown')))
            eval_rows.append(dict(trait=trait, review_id=key, cat=external_manifest[key]['cat'],
                                  quality=row.get('quality'), trait_label=value,
                                  assessability_truth=assessability_truth,
                                  gate_active=p['active'], gate_assessable_prediction=prediction,
                                  gate_score=float(ext_scores[j, column])))

        labeled = [item for item in observations_trait if item[5] == 'good']
        known = [item for item in labeled if item[1] in (0, 1)]
        unknown = [item for item in labeled if item[1] is None]
        predicted_assessable = [item for item in known if item[3] is True]
        tp = len(predicted_assessable)
        gate_positive_photos = sum(item[3] is True for item in labeled)
        pmetrics = dict(labeled_photos=len(labeled), labeled_review_ids=len(labeled),
                        labeled_cats=len({external_manifest[item[0]]['cat'] for item in labeled}),
                        known_trait_label_photos=len(known),
                        unknown_trait_labels=len(unknown), unlabeled_manifest_photos=len(external_manifest)-len(observations),
                        unlabeled_photos_are_evaluation_unknown=True,
                        gate_active=p['active'], threshold=p['threshold'],
                        gate_positive_photos=gate_positive_photos,
                        true_positive_assessable_photos=tp,
                        gate_positive_cats=len({external_manifest[item[0]]['cat'] for item in labeled
                                                if item[3] is True}),
                        assessability_precision=(tp / gate_positive_photos
                                                 if p['active'] and gate_positive_photos else None),
                        assessability_recall=(tp / len(known) if p['active'] and known else None))
        for label, name in ((1, 'trait_present'), (0, 'trait_absent')):
            group = [item for item in known if item[1] == label]
            pmetrics[name] = dict(photos=len(group),
                                  cats=len({external_manifest[item[0]]['cat'] for item in group}),
                                  gate_positive_photos=sum(item[3] is True for item in group),
                                  gate_positive_cats=len({external_manifest[item[0]]['cat'] for item in group
                                                          if item[3] is True}),
                                  gate_positive_rate=(sum(item[3] is True for item in group)/len(group)
                                                      if p['active'] and group else None),
                                  mean_gate_score=(float(np.mean([item[4] for item in group]))
                                                   if group else None))
        report_traits[trait] = pmetrics

    metadata = dict(gate_sha256=hashlib.sha256(gate_path.read_bytes()).hexdigest(),
                    policy_threshold_source='training-only five-fold OOF',
                    external_features_sha256=sha(args.external_features),
                    external_labels_sha256={str(path): sha(path) for path in args.external_labels},
                    external_labeled_ids=len(observations), external_manifest_ids=len(external_manifest),
                    external_unlabeled_ids=len(set(external_manifest) - set(observations)),
                    external_unlabeled_semantics='unknown; excluded from evaluation negatives',
                    oof_seed=SEED, folds=FOLDS)
    policy = dict(schema_version=1, research_only=True, gate_target=gate_metadata['gate_target'],
                  gate_sha256=metadata['gate_sha256'], gate_metadata=gate_metadata,
                  metadata=metadata, traits=policy_traits,
                  limitations=[
                      'Known original labels are treated as annotation assessability, not physical visibility ground truth.',
                      'Unknown and unlabeled photos are not assumed physically invisible.',
                      'Threshold precision/recall are selected on training OOF labels and are not independent guarantees.',
                      'Gate scores are logits, not calibrated probabilities.',
                      'External labels are used only for the separate audit and never at prediction time.'
                  ])
    (args.output_dir / 'policy.json').write_text(json.dumps(policy, indent=2), encoding='utf-8')
    (args.output_dir / 'folds.json').write_text(json.dumps(fold_rows, indent=2), encoding='utf-8')
    (args.output_dir / 'external_evaluation.json').write_text(
        json.dumps(dict(metadata=metadata, traits=report_traits), indent=2), encoding='utf-8')
    with (args.output_dir / 'oof_logits.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['trait', 'cat', 'review_id', 'fold',
                                                    'assessability_label', 'oof_logit'])
        writer.writeheader()
        for trait in TRAITS:
            for index, cat in enumerate(train_cats):
                writer.writerow(dict(trait=trait, cat=cat, review_id=ids[active_indices[index]],
                                     fold=int(fold_ids_by_trait[trait][index]),
                                     assessability_label=int(trained_targets[trait][index]),
                                     oof_logit=float(oof_scores[trait][index])))
    with (args.output_dir / 'external_scores.csv').open('w', newline='', encoding='utf-8') as stream:
        fields = ['trait', 'review_id', 'cat', 'quality', 'trait_label', 'assessability_truth',
                  'gate_active', 'gate_assessable_prediction', 'gate_score']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(eval_rows)
    report = dict(metadata=metadata, traits=report_traits, policy=policy_traits,
                  limitations=policy['limitations'])
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
