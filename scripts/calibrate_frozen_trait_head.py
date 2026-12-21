"""Research-only training-fold threshold selection for frozen appearance traits.

Thresholds are selected on out-of-fold training logits and are not certified
precision guarantees or calibrated probabilities. External photos are excluded
from both threshold selection and model fitting.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from train_frozen_trait_head import fit, load_features, sha


TRAITS = ('white_nose_blaze', 'large_body_patches')
SEED = 20261022
FOLDS = 5
STEPS = 800
PENALTY = .01


def balanced_folds(y, seed, n_folds):
    """Assign cat indices to folds, spreading each observed class evenly."""
    rng = np.random.default_rng(seed)
    fold_ids = np.full(len(y), -1, dtype=int)
    for value in (0, 1):
        members = np.flatnonzero(np.isfinite(y) & (y == value))
        rng.shuffle(members)
        for position, index in enumerate(members):
            fold_ids[index] = position % n_folds
    unknown = np.flatnonzero(fold_ids < 0)
    rng.shuffle(unknown)
    counts = np.bincount(fold_ids[fold_ids >= 0], minlength=n_folds)
    for index in unknown:
        fold = int(np.argmin(counts))
        fold_ids[index] = fold
        counts[fold] += 1
    return fold_ids


def choose_threshold(scores, truth):
    candidates = np.unique(scores)
    eligible = []
    for threshold in candidates:
        predicted = scores >= threshold
        positives = int(predicted.sum())
        if positives < 8:
            continue
        tp = int(((truth == 1) & predicted).sum())
        precision = tp / positives
        recall = tp / int((truth == 1).sum()) if (truth == 1).any() else 0.0
        if precision >= .90:
            eligible.append((recall, precision, positives, float(threshold), tp))
    if not eligible:
        return None
    # Maximize recall; deterministic tie-breaks favor higher precision then a
    # lower threshold among identical prediction sets/recall values.
    recall, precision, positives, threshold, tp = max(
        eligible, key=lambda item: (item[0], item[1], -item[3]))
    return dict(threshold=threshold, precision=precision, recall=recall,
                predicted_positive_cats=positives, true_positive_cats=tp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--external-manifest', type=Path, required=True)
    parser.add_argument('--head', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    ids, x, feature_meta = load_features(args.features)
    manifest_rows = json.loads(args.manifest.read_text(encoding='utf-8'))
    source = {row['review_id']: row for row in manifest_rows}
    if (feature_meta['manifest_sha256'] != sha(args.manifest)
            or set(ids) != set(source)):
        raise ValueError('Training feature manifest mismatch')
    with args.annotations.open(encoding='utf-8-sig', newline='') as stream:
        annotations = {int(row['review_id']): row for row in csv.DictReader(stream)}
    if set(ids) != set(annotations):
        raise ValueError('Training annotation coverage mismatch')
    if any(annotations[key]['cat'] != source[key]['cat'] for key in ids):
        raise ValueError('Training cat identity mismatch')

    external_manifest = json.loads(args.external_manifest.read_text(encoding='utf-8'))
    excluded = {row['cat'] for row in external_manifest}
    with np.load(args.head, allow_pickle=False) as head_data:
        head_meta = json.loads(str(head_data['metadata_json'].item()))
        head_traits = set(head_data['trait_names'].astype(str).tolist())
    expected_head_provenance = {
        'features_sha256': sha(args.features),
        'annotations_sha256': sha(args.annotations),
        'manifest_sha256': sha(args.manifest),
        'external_manifest_sha256': sha(args.external_manifest),
        'encoder_revision': feature_meta['encoder_revision'],
        'weight_sha256': feature_meta['weight_sha256'],
        'steps': STEPS,
        'penalty': PENALTY,
        'training_cats': 142,
        'excluded_cats': sorted(excluded),
    }
    mismatches = {key: (head_meta.get(key), expected)
                  for key, expected in expected_head_provenance.items()
                  if head_meta.get(key) != expected}
    if mismatches:
        raise ValueError(f'Transfer head provenance does not match calibration inputs: {mismatches}')
    if not set(TRAITS).issubset(head_traits):
        raise ValueError('Transfer head is missing one or more target traits')
    active_ids, active_x, cats = [], [], []
    for index, key in enumerate(ids):
        row = annotations[key]
        if row['excluded'] != 'False' or row['cat'] in excluded:
            continue
        active_ids.append(key)
        active_x.append(x[index])
        cats.append(row['cat'])
    if len(set(cats)) != len(cats):
        raise ValueError('Expected one training photo per cat')
    x_train = np.asarray(active_x, dtype=float)
    n_cats = len(active_ids)
    if n_cats != 142:
        raise ValueError(f'Expected 142 external-excluded training cats, found {n_cats}')

    y_by_trait = {}
    for trait in TRAITS:
        if trait not in annotations[active_ids[0]]:
            raise ValueError(f'Missing training annotation trait: {trait}')
        vals = [annotations[key][trait] for key in active_ids]
        if any(value not in ('0', '1', '') for value in vals):
            raise ValueError(f'Invalid weak-label value for {trait}')
        y_by_trait[trait] = np.array([float(value) if value in ('0', '1') else np.nan
                                      for value in vals], dtype=float)

    oof_rows, trait_policy, fold_summary = [], {}, {}
    for trait_index, trait in enumerate(TRAITS):
        y = y_by_trait[trait]
        known = np.isfinite(y)
        totals = {str(value): int((y[known] == value).sum()) for value in (0, 1)}
        fold_ids = balanced_folds(y, SEED + trait_index, FOLDS)
        scores = np.full(n_cats, np.nan, dtype=float)
        fold_summary[trait] = []
        for fold in range(FOLDS):
            held = fold_ids == fold
            train = ~held
            pos = int(((y == 1) & train).sum())
            neg = int(((y == 0) & train).sum())
            if min(pos, neg) < 2:
                raise ValueError(f'{trait} fold {fold} has fewer than two examples in a class')
            weights, bias = fit(x_train[train], y[train, None], STEPS, PENALTY)
            scores[held] = (x_train[held] @ weights[:, 0] + bias[0])
            fold_summary[trait].append(dict(fold=fold, training_cats=int(train.sum()),
                                           heldout_cats=int(held.sum()),
                                           training_positive_cats=pos,
                                           training_negative_cats=neg,
                                           heldout_labeled_cats=int((held & known).sum())))
        evaluable = known & np.isfinite(scores)
        truth = y[evaluable].astype(int)
        oof_scores = scores[evaluable]
        selection = choose_threshold(oof_scores, truth)
        policy = dict(
            threshold=selection['threshold'] if selection else None,
            comparator='score >= threshold',
            phrase=('white nose blaze' if trait == 'white_nose_blaze'
                    else 'large contrasting coat patches on the body'),
            active=selection is not None,
            precision=selection['precision'] if selection else None,
            recall=selection['recall'] if selection else None,
            predicted_positive_cats=selection['predicted_positive_cats'] if selection else 0,
            true_positive_cats=selection['true_positive_cats'] if selection else 0,
            oof_labeled_cats=int(evaluable.sum()),
            oof_positive_cats=int((truth == 1).sum()),
            oof_negative_cats=int((truth == 0).sum()),
            training_label_counts=totals,
            threshold_rule=dict(min_empirical_precision=0.90,
                                min_predicted_positive_cats=8,
                                objective='maximize recall among eligible thresholds'),
            precision_is_selection_statistic=True,
        )
        trait_policy[trait] = policy
        for index, cat in enumerate(cats):
            if not np.isfinite(scores[index]):
                continue
            oof_rows.append(dict(trait=trait, cat=cat, review_id=active_ids[index],
                                 fold=int(fold_ids[index]), label=int(y[index]) if known[index] else '',
                                 oof_logit=float(scores[index])))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        research_only=True,
        head_sha256=sha(args.head),
        features_sha256=sha(args.features),
        manifest_sha256=sha(args.manifest),
        annotations_sha256=sha(args.annotations),
        external_manifest_sha256=sha(args.external_manifest),
        encoder_revision=feature_meta['encoder_revision'],
        weight_sha256=feature_meta['weight_sha256'],
        feature_space='backbone_output', input_region='whole_cat',
        feature_normalization='l2', training_cats=n_cats,
        excluded_external_cats=len(excluded), excluded_external_cat_names=sorted(excluded),
        steps=STEPS, penalty=PENALTY, fold_count=FOLDS, seed=SEED,
        fold_assignment='trait-specific seeded balanced 5-fold split by cat',
        policy_rule='OOF empirical precision >= 0.90, at least 8 predicted positive cats, maximize recall',
        limitations=[
            'Threshold selection uses these OOF training labels; reported precision and recall are selection statistics, not an independent estimate or guarantee.',
            'The fitted logits are not calibrated probabilities.',
            'Labels are uncertain automated photo annotations, not certified ground truth.',
            'The source cohort was selected during earlier research, not prospectively sampled.',
            'External cats and photos were not used to fit or select thresholds.'
        ])
    policy_doc = dict(schema_version=1, research_only=True,
                      head_sha256=metadata['head_sha256'], metadata=metadata,
                      traits=trait_policy)
    (args.output_dir / 'policy.json').write_text(json.dumps(policy_doc, indent=2), encoding='utf-8')
    (args.output_dir / 'folds.json').write_text(json.dumps(fold_summary, indent=2), encoding='utf-8')
    with (args.output_dir / 'oof_logits.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['trait', 'cat', 'review_id', 'fold', 'label', 'oof_logit'])
        writer.writeheader()
        writer.writerows(oof_rows)
    print(json.dumps(policy_doc, indent=2), flush=True)


if __name__ == '__main__':
    main()
