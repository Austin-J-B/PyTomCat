"""Evaluate frozen original-trait heads on a corrected blind coat cohort."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from train_frozen_trait_head import fit, load_features, sha
from embedding_trait_poc import _final_cav


STEPS = 800
PENALTY = .01
PROTOCOL = ROOT / 'docs/research/frozen_head_annotation_protocol.md'


def canonical(value: str) -> str:
    return re.sub(r'\s+', ' ', str(value).strip()).casefold()


def auc(y: np.ndarray, scores: np.ndarray):
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return None
    pos, neg = scores[y == 1], scores[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + .5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def load_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('train-features', 'train-manifest', 'train-annotations', 'descriptions',
                'external-features', 'external-manifest', 'labels-dir', 'output-dir'):
        ap.add_argument('--' + arg, type=Path, required=True)
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--penalty', type=float, default=PENALTY)
    args = ap.parse_args()

    train_ids, x, train_meta = load_features(args.train_features)
    with np.load(args.train_features, allow_pickle=False) as source:
        train_identity_ids = source['review_ids'].astype(int).tolist()
        train_identity = source['embeddings'].astype(float)
    if train_identity_ids != train_ids or train_identity.shape != (len(train_ids), 512):
        raise ValueError('Original identity embedding matrix mismatch')
    train_identity /= np.maximum(np.linalg.norm(train_identity, axis=1, keepdims=True), 1e-12)
    train_manifest = {int(r['review_id']): r for r in load_json(args.train_manifest)}
    if train_meta.get('manifest_sha256') != sha(args.train_manifest) or set(train_ids) != set(train_manifest):
        raise ValueError('Original training feature/manifest mismatch')
    with args.train_annotations.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        ann_fields = list(reader.fieldnames or [])
        annotations = {int(row['review_id']): row for row in reader}
    if set(annotations) != set(train_ids) or any(
        canonical(annotations[k]['cat']) != canonical(train_manifest[k]['cat']) for k in train_ids
    ):
        raise ValueError('Original training annotations do not match manifest')
    active = [i for i, key in enumerate(train_ids) if annotations[key].get('excluded') == 'False']
    train_cats = [annotations[train_ids[i]]['cat'] for i in active]
    if len(set(map(canonical, train_cats))) != len(train_cats):
        raise ValueError('Expected one training photo per canonical cat')
    train_traits = ann_fields[ann_fields.index('asymmetric_face'):ann_fields.index('reviewer_white_muzzle')]
    y_all = np.array([[float(annotations[train_ids[i]][t])
                       if annotations[train_ids[i]].get(t) in ('0', '1') else np.nan
                       for t in train_traits] for i in active], dtype=float)
    x_all = x[active]
    identity_all = train_identity[active]

    ext_ids, ext_x, ext_meta = load_features(args.external_features)
    with np.load(args.external_features, allow_pickle=False) as source:
        external_identity_ids = source['review_ids'].astype(int).tolist()
        external_identity = source['embeddings'].astype(float)
    if external_identity_ids != ext_ids or external_identity.shape != (len(ext_ids), 512):
        raise ValueError('External identity embedding matrix mismatch')
    external_identity /= np.maximum(np.linalg.norm(external_identity, axis=1, keepdims=True), 1e-12)
    manifest_rows = load_json(args.external_manifest)
    ext_manifest = {int(r['review_id']): r for r in manifest_rows}
    if set(ext_ids) != set(ext_manifest) or ext_meta.get('manifest_sha256') != sha(args.external_manifest):
        raise ValueError('External feature/manifest mismatch')
    for key in ('encoder_revision', 'weight_sha256'):
        if ext_meta.get(key) != train_meta.get(key):
            raise ValueError(f'Feature provenance mismatch for {key}')
    external_cats = {canonical(r['cat']) for r in manifest_rows}
    retained = np.array([canonical(cat) not in external_cats for cat in train_cats])
    if set(map(canonical, np.array(train_cats)[~retained])) != external_cats.intersection(set(map(canonical, train_cats))):
        raise ValueError('External-cat exclusion canonicalization failed')

    label_paths = [args.labels_dir / f'labels_{i}.json' for i in (1, 2, 3)]
    observations = {}
    label_schema = None
    for path in label_paths:
        rows = load_json(path)
        for row in rows:
            key = row.get('review_id')
            if type(key) is not int or key not in ext_manifest or key in observations:
                raise ValueError(f'Unknown or duplicate external review ID: {key!r}')
            if row.get('quality') not in ('good', 'poor') or not isinstance(row.get('labels'), dict):
                raise ValueError(f'Malformed external annotation for {key}')
            schema = tuple(sorted(row['labels']))
            if label_schema is None:
                label_schema = schema
            elif schema != label_schema:
                raise ValueError('Inconsistent external annotation schema')
            if any(v is not None and (type(v) is not int or v not in (0, 1)) for v in row['labels'].values()):
                raise ValueError(f'Invalid external label value for {key}')
            observations[key] = row
    if set(observations) != set(ext_manifest):
        raise ValueError('Expected complete 48-photo external annotation coverage')
    common = sorted(set(train_traits) & set(label_schema or ()))
    if not common:
        raise ValueError('No exact shared traits')
    trait_indices = [train_traits.index(t) for t in common]
    y = y_all[:, trait_indices]
    pos_counts = np.sum(y == 1, axis=0)
    neg_counts = np.sum(y == 0, axis=0)
    supported = (pos_counts >= 2) & (neg_counts >= 2)
    dropped = {trait: {'positive_cats': int(pos_counts[i]), 'negative_cats': int(neg_counts[i]),
                       'reason': 'transfer training split has fewer than two cats in a class'}
               for i, trait in enumerate(common) if not supported[i]}
    common = [t for t, keep in zip(common, supported) if keep]
    y = y[:, supported]
    if not common:
        raise ValueError('No shared traits have at least two training cats per class after exclusion')
    w, b = fit(x_all[retained], y[retained], args.steps, args.penalty)
    head_scores = ext_x @ w + b
    cav_scores = np.zeros_like(head_scores)
    identity_cav_scores = np.full_like(head_scores, np.nan)
    for j in range(len(common)):
        known = retained & np.isfinite(y[:, j])
        direction, threshold, scale = _final_cav(x_all[known], y[known, j].astype(int))
        cav_scores[:, j] = (ext_x @ direction - threshold) / scale
        if common[j] in ('long_coat', 'fluffy_neck_ruff', 'bushy_tail'):
            id_direction, id_threshold, id_scale = _final_cav(identity_all[known], y[known, j].astype(int))
            identity_cav_scores[:, j] = (external_identity @ id_direction - id_threshold) / id_scale

    good = {key: row for key, row in observations.items() if row['quality'] == 'good'}
    photo_rows = []
    cat_rows = []
    pair_rows = []
    trait_reports = []
    for j, trait in enumerate(common):
        photo_by_cat = defaultdict(list)
        for k, key in enumerate(ext_ids):
            row = observations[key]
            val = row['labels'].get(trait)
            if row['quality'] != 'good' or val not in (0, 1):
                continue
            cat = ext_manifest[key]['cat']
            item = {'label': int(val), 'head': float(head_scores[k, j]), 'cav': float(cav_scores[k, j]),
                    'identity_cav': float(identity_cav_scores[k, j]) if np.isfinite(identity_cav_scores[k, j]) else None,
                    'review_id': key}
            photo_by_cat[canonical(cat)].append(item)
            photo_rows.append({'trait': trait, 'cat': cat, 'review_id': key, 'label': int(val),
                               'quality': row['quality'], 'cohort': ext_manifest[key]['cohort'],
                               'head_logit': item['head'], 'cav_margin': item['cav'],
                               'identity_512_cav_margin': item['identity_cav']})
        stable, conflicts = {}, []
        for c, vals in photo_by_cat.items():
            labs = {v['label'] for v in vals}
            if len(labs) != 1:
                conflicts.append(c)
                continue
            stable[c] = {'label': vals[0]['label'], 'head': float(np.mean([v['head'] for v in vals])),
                         'cav': float(np.mean([v['cav'] for v in vals])),
                         'identity_cav': (float(np.mean([v['identity_cav'] for v in vals]))
                                          if all(v['identity_cav'] is not None for v in vals) else None),
                         'photos': vals}
        names = list(stable)
        cy = np.array([stable[c]['label'] for c in names], dtype=int)
        hs = np.array([stable[c]['head'] for c in names])
        cs = np.array([stable[c]['cav'] for c in names])
        reps = [c for c in names if len(stable[c]['photos']) >= 2]
        ry = np.array([stable[c]['label'] for c in reps], dtype=int)
        rh = np.array([stable[c]['head'] for c in reps])
        rc = np.array([stable[c]['cav'] for c in reps])
        identity_names = [c for c in names if stable[c]['identity_cav'] is not None]
        identity_y = np.array([stable[c]['label'] for c in identity_names], dtype=int)
        identity_scores = np.array([stable[c]['identity_cav'] for c in identity_names])
        identity_reps = [c for c in identity_names if len(stable[c]['photos']) >= 2]
        identity_ry = np.array([stable[c]['label'] for c in identity_reps], dtype=int)
        identity_rs = np.array([stable[c]['identity_cav'] for c in identity_reps])
        report = {'trait': trait,
                  'training_positive_cats': int((y[retained, j] == 1).sum()),
                  'training_negative_cats': int((y[retained, j] == 0).sum()),
                  'good_labeled_photos': sum(len(v) for v in photo_by_cat.values()),
                  'unknown_or_poor_photos': sum(row['quality'] != 'good' or row['labels'].get(trait) not in (0, 1)
                                                for row in observations.values()),
                  'stable_external_cats': len(stable), 'positive_cats': int((cy == 1).sum()),
                  'negative_cats': int((cy == 0).sum()), 'conflicting_label_cats_excluded': len(conflicts),
                  'head_auc_cat_average': auc(cy, hs), 'cav_auc_cat_average': auc(cy, cs),
                  'head_auc_repeated_views_2plus': auc(ry, rh), 'cav_auc_repeated_views_2plus': auc(ry, rc),
                  'identity_512_cav_auc_cat_average': auc(identity_y, identity_scores) if identity_names else None,
                  'identity_512_cav_auc_repeated_views_2plus': auc(identity_ry, identity_rs) if identity_reps else None,
                  'repeated_view_cats': len(reps), 'description_seeded_longcoat': {},
                  'palette_pair_diagnostic': {'stable_palette_matched_pairs': 0, 'same_label_pairs': 0,
                                              'label_discordant_pairs': 0,
                                              'head_correct_order_pairs': 0, 'cav_correct_order_pairs': 0,
                                              'head_pairwise_accuracy': None, 'cav_pairwise_accuracy': None}}
        for cohort in ('description_seeded_longcoat', 'palette_control'):
            vals = list({canonical(r['cat']): stable[canonical(r['cat'])] for r in manifest_rows
                         if r['cohort'] == cohort and canonical(r['cat']) in stable}.values())
            report['description_seeded_longcoat'][cohort] = {
                'stable_cats': len(vals), 'known_positive_cats': sum(v['label'] == 1 for v in vals),
                'known_negative_cats': sum(v['label'] == 0 for v in vals),
                'interpretation': 'blind photo-label confirmation diagnostic only; cohort membership is not a label'}
        private_path = args.labels_dir / 'selection_private.json'
        private = load_json(private_path) if private_path.exists() else None
        if private:
            for pair in private.get('positive_control_pairs', []):
                pcat, ccat = canonical(pair['positive_cat']), canonical(pair['control_cat'])
                palette = pair.get('palette') or []
                if not palette:
                    continue
                if pcat not in stable or ccat not in stable:
                    continue
                pv, cv = stable[pcat], stable[ccat]
                report['palette_pair_diagnostic']['stable_palette_matched_pairs'] += 1
                if pv['label'] != cv['label']:
                    report['palette_pair_diagnostic']['label_discordant_pairs'] += 1
                    hp = (pv['head'] > cv['head']) if pv['label'] == 1 else (cv['head'] > pv['head'])
                    cp = (pv['cav'] > cv['cav']) if pv['label'] == 1 else (cv['cav'] > pv['cav'])
                    report['palette_pair_diagnostic']['head_correct_order_pairs'] += float(hp) + .5 * float(pv['head'] == cv['head'])
                    report['palette_pair_diagnostic']['cav_correct_order_pairs'] += float(cp) + .5 * float(pv['cav'] == cv['cav'])
                else:
                    report['palette_pair_diagnostic']['same_label_pairs'] += 1
                pair_rows.append({'trait': trait, 'positive_cohort_cat': pair['positive_cat'],
                                  'control_cat': pair['control_cat'], 'positive_cat_label': pv['label'],
                                  'control_cat_label': cv['label'], 'positive_cat_head_logit': pv['head'],
                                  'control_cat_head_logit': cv['head'], 'positive_cat_cav_margin': pv['cav'],
                                  'control_cat_cav_margin': cv['cav'], 'recorded_palette': '|'.join(palette),
                                  'interpretation': 'matched-palette label diagnostic; cohort side is not ground truth'})
            n = report['palette_pair_diagnostic']['label_discordant_pairs']
            if n:
                report['palette_pair_diagnostic']['head_pairwise_accuracy'] = report['palette_pair_diagnostic']['head_correct_order_pairs'] / n
                report['palette_pair_diagnostic']['cav_pairwise_accuracy'] = report['palette_pair_diagnostic']['cav_correct_order_pairs'] / n
        cat_name_lookup = {canonical(ext_manifest[k]['cat']): ext_manifest[k]['cat'] for k in ext_ids}
        for c, val in stable.items():
            cat_rows.append({'trait': trait, 'cat': cat_name_lookup[c],
                             'label': val['label'], 'known_good_photos': len(val['photos']),
                             'head_logit': val['head'], 'cav_margin': val['cav'],
                             'identity_512_cav_margin': val['identity_cav']})
        trait_reports.append(report)

    quality_counts = {q: sum(row['quality'] == q for row in observations.values()) for q in ('good', 'poor')}
    selection_path = args.labels_dir / 'selection_private.json'
    metadata = {'steps': args.steps, 'penalty': args.penalty, 'encoder_revision': train_meta['encoder_revision'],
                'weight_sha256': train_meta['weight_sha256'], 'feature_space': 'backbone_output',
                'feature_normalization': 'l2', 'input_region': 'whole_cat',
                'train_features_sha256': sha(args.train_features), 'train_manifest_sha256': sha(args.train_manifest),
                'train_annotations_sha256': sha(args.train_annotations),
                'external_features_sha256': sha(args.external_features),
                'external_manifest_sha256': sha(args.external_manifest),
                'external_labels_sha256': {str(p): sha(p) for p in label_paths},
                'selection_private_sha256': sha(selection_path) if selection_path.exists() else None,
                'annotation_protocol': str(PROTOCOL.relative_to(ROOT)), 'annotation_protocol_sha256': sha(PROTOCOL),
                'training_cats_total': len(train_cats), 'external_cats_excluded': len(external_cats),
                'training_cats_retained_for_transfer': int(retained.sum()),
                'external_photos': len(ext_ids), 'external_quality_counts': quality_counts,
                'partial_blindness_note': 'The reviewer for labels_1.json also prepared the selection; that batch is only partially blind.',
                'external_cats_canonical_excluded': sorted(external_cats),
                'traits_fit': common, 'traits_dropped': dropped,
                'description_seed_longcoat': 'selection cohort metadata is used only for a post-hoc confirmation diagnostic'}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / 'transfer_head.npz', trait_names=np.array(common), weights=w.T, bias=b,
                        metadata_json=json.dumps({**metadata, 'training_cats': int(retained.sum()), 'excluded_cats': sorted(external_cats)}))
    report = {'metadata': metadata, 'traits': trait_reports,
              'limitations': ['The corrected blind cohort is small, repeated-view, and selected through earlier research.',
                              'Only good-quality human-annotated photos with known labels contribute to primary metrics.',
                              'Cats with conflicting known labels across views are excluded from cat-level metrics.',
                              'The original annotation labels are weak training annotations; the external protocol is different and measures transfer plus rubric sensitivity.',
                              'The reviewer for labels_1.json also prepared the selection, so that batch is only partially blind; treat those judgments cautiously.',
                              'Palette pairings and description-seeded cohort membership are diagnostic selection metadata, never label truth.',
                              'Linear scores are uncalibrated and not independent probability or identity claims.',
                              'No encoder coordinates or production behavior were changed.']}
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for name, rows in [('external_photo_scores.csv', photo_rows), ('external_cat_scores.csv', cat_rows),
                       ('palette_pair_diagnostics.csv', pair_rows)]:
        if rows:
            with (args.output_dir / name).open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
