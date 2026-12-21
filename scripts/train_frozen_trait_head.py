"""Train masked appearance outputs without changing R6, then audit other photos.

No labels are inferred for unknown cells. Fixed hyperparameters and folds are
not selected against the external multiview cohort. External cats are excluded
entirely from the transfer head, including every original training image.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from embedding_trait_poc import _auc, _final_cav
from embedding_trait_discovery import read_profiles
from embedding_trait_poc import _weak_labels


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(x, y, steps, penalty):
    torch.set_num_threads(1)
    xt = torch.tensor(x, dtype=torch.float32)
    known = np.isfinite(y)
    positive = ((y == 1) & known).sum(0)
    negative = ((y == 0) & known).sum(0)
    if np.minimum(positive, negative).min() < 2:
        raise ValueError('Training split has fewer than two cats in a class')
    # Every trait has total positive weight 0.5 and negative weight 0.5.
    mass = np.where(y == 1, .5 / positive, .5 / negative) * known
    target = torch.tensor(np.nan_to_num(y), dtype=torch.float32)
    mass = torch.tensor(mass, dtype=torch.float32)
    weights = torch.zeros((x.shape[1], y.shape[1]), requires_grad=True)
    bias = torch.zeros(y.shape[1], requires_grad=True)
    optimizer = torch.optim.Adam([weights, bias], lr=.05)
    for _ in range(steps):
        optimizer.zero_grad()
        losses = torch.nn.functional.binary_cross_entropy_with_logits(xt @ weights + bias, target, reduction='none')
        loss = (losses * mass).sum(0).mean() + penalty * weights.square().sum(0).mean()
        loss.backward()
        optimizer.step()
    return weights.detach().numpy(), bias.detach().numpy()


def load_features(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data['metadata_json'].item()))
        ids = data['review_ids'].astype(int).tolist()
        x = data['backbone_features'].astype(float)
    if (meta['production_match_min_cosine'] < .9999 or x.shape != (len(ids), 1024)
            or not np.isfinite(x).all() or (np.linalg.norm(x, axis=1) <= 1e-12).any()):
        raise ValueError('Invalid production-matched backbone features')
    return ids, x / np.linalg.norm(x, axis=1, keepdims=True), meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('features', 'manifest', 'annotations', 'descriptions', 'external-features', 'external-manifest', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--external-labels', type=Path, nargs='+', required=True)
    p.add_argument('--allow-partial-external-labels', action='store_true',
                   help='Allow labeled external IDs to be a subset of the external manifest')
    p.add_argument('--annotation-protocol', type=Path,
                   help='Optional annotation protocol file to record for traceability')
    p.add_argument('--steps', type=int, default=800)
    p.add_argument('--penalty', type=float, default=.01)
    args = p.parse_args()
    ids, x, meta = load_features(args.features)
    original = {r['review_id']:r for r in json.loads(args.manifest.read_text())}
    if meta['manifest_sha256'] != sha(args.manifest) or set(ids) != set(original):
        raise ValueError('Original feature manifest mismatch')
    with args.annotations.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f); fields = list(reader.fieldnames)
        labels = {int(row['review_id']): row for row in reader}
    if set(ids) != set(labels): raise ValueError('Annotation coverage mismatch')
    if any(labels[key]['cat'] != original[key]['cat'] for key in ids):
        raise ValueError('Training cat identity mismatch')
    active = [i for i, key in enumerate(ids) if labels[key]['excluded'] == 'False']
    x = x[active]; cats = [labels[ids[i]]['cat'] for i in active]
    if len(set(cats)) != len(cats): raise ValueError('Expected one training photo per cat')
    traits = fields[fields.index('asymmetric_face'):fields.index('reviewer_white_muzzle')]
    y = np.array([[float(labels[ids[i]][t]) if labels[ids[i]][t] in ('0','1') else np.nan for t in traits] for i in active])
    eligible = np.minimum((y == 1).sum(0), (y == 0).sum(0)) >= 4
    y = y[:, eligible]; traits = [t for t, use in zip(traits, eligible) if use]
    external_ids, external_x, external_meta = load_features(args.external_features)
    manifest = {r['review_id']: r for r in json.loads(args.external_manifest.read_text())}
    if set(external_ids) != set(manifest) or external_meta['manifest_sha256'] != sha(args.external_manifest):
        raise ValueError('External manifest mismatch')
    for key in ('encoder_revision', 'weight_sha256'):
        if meta[key] != external_meta[key]: raise ValueError('Checkpoint mismatch')
    observations = {}
    external_label_schema = None
    for path in args.external_labels:
        for row in json.loads(path.read_text()):
            if not isinstance(row, dict) or 'review_id' not in row or 'labels' not in row:
                raise ValueError('Malformed external label row')
            key = row['review_id']
            if type(key) is not int or key not in manifest:
                raise ValueError(f'Unknown external review ID: {key!r}')
            if key in observations: raise ValueError(f'Duplicate external label ID: {key}')
            if row.get('quality') not in ('good', 'poor'):
                raise ValueError(f'Invalid quality for external review ID {key}')
            if not isinstance(row['labels'], dict) or not row['labels']:
                raise ValueError(f'Invalid labels for external review ID {key}')
            schema = tuple(sorted(row['labels']))
            if external_label_schema is None:
                external_label_schema = schema
            elif schema != external_label_schema:
                raise ValueError('Inconsistent external label-key schema')
            if any(value is not None and (type(value) is not int or value not in (0, 1))
                   for value in row['labels'].values()):
                raise ValueError(f'External labels must be 0, 1, or null for review ID {key}')
            observations[row['review_id']] = row
    if not observations:
        raise ValueError('No external labels provided')
    if not args.allow_partial_external_labels and set(observations) != set(manifest):
        raise ValueError('External label coverage mismatch')
    if args.allow_partial_external_labels and not set(observations).issubset(manifest):
        raise ValueError('External labels contain IDs outside the manifest')
    coverage = {
        'labeled_review_ids': len(observations),
        'manifest_review_ids': len(manifest),
        'unlabeled_review_ids': len(set(manifest) - set(observations)),
        'good_review_ids': sum(row['quality'] == 'good' for row in observations.values()),
        'poor_review_ids': sum(row['quality'] == 'poor' for row in observations.values()),
        'per_trait': {
            trait: {
                'non_null_labels': sum(row['labels'][trait] is not None for row in observations.values()),
                'good_non_null_labels': sum(row['quality'] == 'good' and row['labels'][trait] is not None
                                            for row in observations.values()),
            }
            for trait in external_label_schema
        },
    }
    excluded = {r['cat'] for r in manifest.values()}
    palettes = {}
    for name,profile in read_profiles(args.descriptions).items():
        values = _weak_labels(profile['Physical Description'])
        palettes[name] = tuple(c for c in ('gray','white','black','brown','orange') if values[c] == 1)
    train = np.array([cat not in excluded for cat in cats])
    w, b = fit(x[train], y[train], args.steps, args.penalty)
    scores = external_x @ w + b
    results, photo_rows, cat_rows = [], [], []
    # Exact shared trait names only: do not silently equate plume with bushy,
    # or a differently specified neck ruff with the original annotation schema.
    common = sorted(set(traits) & set(external_label_schema))
    for trait in common:
        column = traits.index(trait)
        known_train = train & np.isfinite(y[:, column])
        direction, threshold, scale = _final_cav(x[known_train], y[known_train, column].astype(int))
        cav = (external_x @ direction - threshold) / scale
        cat_values = {}
        for j, key in enumerate(external_ids):
            if key not in observations:
                continue
            obs = observations[key]; value = obs['labels'][trait]
            if obs['quality'] != 'good' or value not in (0, 1): continue
            name = manifest[key]['cat']
            photo_rows.append(dict(trait=trait, cat=name, review_id=key, label=value,
                                   serial=manifest[key]['serial'], timestamp=manifest[key]['timestamp'],
                                   head_logit=float(scores[j,column]), cav_margin=float(cav[j])))
            cat_values.setdefault(name, []).append((value, scores[j,column], cav[j]))
        # Conflicting per-photo labels cannot become a stable cat-level target.
        stable = [(name, values) for name,values in cat_values.items() if len({v[0] for v in values}) == 1]
        ey = np.array([values[0][0] for _,values in stable], dtype=int)
        hs = np.array([np.mean([v[1] for v in values]) for _,values in stable])
        cs = np.array([np.mean([v[2] for v in values]) for _,values in stable])
        pos, neg = int((ey == 1).sum()), int((ey == 0).sum())
        for (name,values),label,h,c in zip(stable,ey,hs,cs):
            cat_rows.append(dict(trait=trait,cat=name,label=int(label),known_photos=len(values),
                                 head_logit=float(h),cav_margin=float(c),
                                 head_sign_consistent=len({v[1]>=0 for v in values}) == 1))
        repeated = np.array([i for i,(_,values) in enumerate(stable) if len(values)>=2],dtype=int)
        rpos,rneg=int((ey[repeated]==1).sum()),int((ey[repeated]==0).sum())
        strata={}
        for i,(name,_) in enumerate(stable):
            palette=palettes.get(name.casefold(),())
            if palette: strata.setdefault(palette,[]).append(i)
        usable=[np.array(v) for v in strata.values() if min(int((ey[v]==1).sum()),int((ey[v]==0).sum()))>=2]
        pairs=[int((ey[v]==1).sum()*(ey[v]==0).sum()) for v in usable]
        palette_auc=sum(_auc(ey[v],hs[v])*weight for v,weight in zip(usable,pairs))/sum(pairs) if pairs else None
        results.append(dict(trait=trait, positive_cats=pos, negative_cats=neg,
                            usable_photos=sum(len(v) for _,v in stable),
                            conflicting_cats=len(cat_values)-len(stable),
                            head_auc=_auc(ey,hs) if min(pos,neg)>=2 else None,
                            cav_auc=_auc(ey,cs) if min(pos,neg)>=2 else None,
                            repeated_view_positive_cats=rpos,repeated_view_negative_cats=rneg,
                            repeated_view_head_auc=_auc(ey[repeated],hs[repeated]) if min(rpos,rneg)>=2 else None,
                            repeated_view_consistent_sign_cats=sum(len({v[1]>=0 for v in values})==1 for _,values in stable if len(values)>=2),
                            within_recorded_palette_head_auc=palette_auc,
                            palette_matched_cats=sum(len(v) for v in usable),palette_matched_pairs=sum(pairs),
                            cat_accuracy_at_zero_logit=float(np.mean((hs>=0)==ey)) if len(ey) else None))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shared=dict(encoder_revision=meta['encoder_revision'], weight_sha256=meta['weight_sha256'],
                feature_space='backbone_output', input_region='whole_cat', feature_normalization='l2',
                research_only=True, calibrated=False, steps=args.steps, penalty=args.penalty,
                features_sha256=sha(args.features), annotations_sha256=sha(args.annotations),
                manifest_sha256=sha(args.manifest), descriptions_sha256=sha(args.descriptions),
                external_features_sha256=sha(args.external_features),
                external_manifest_sha256=sha(args.external_manifest),
                external_labels_sha256={str(path):sha(path) for path in args.external_labels},
                external_label_coverage=coverage,
                annotation_protocol=str(args.annotation_protocol) if args.annotation_protocol else None,
                annotation_protocol_sha256=sha(args.annotation_protocol) if args.annotation_protocol else None)
    np.savez_compressed(args.output_dir/'transfer_head.npz', trait_names=np.array(traits),
                        weights=w.T, bias=b, metadata_json=json.dumps({**shared,'training_cats':int(train.sum()),'excluded_cats':sorted(excluded)}))
    full_w, full_b = fit(x,y,args.steps,args.penalty)
    np.savez_compressed(args.output_dir/'appearance_head.npz', trait_names=np.array(traits),
                        weights=full_w.T, bias=full_b, metadata_json=json.dumps({**shared,'training_cats':len(cats)}))
    report=dict(metadata=shared, outputs=len(traits), training_cats=len(cats), transfer_training_cats=int(train.sum()),
                external_cats=len(excluded), traits=results,
                limitations=['Weak automated labels, not independent human ground truth.',
                             f'{len(common)} exact shared trait definitions permit the transfer audit.',
                             'Cohort was selected during earlier research; not a pristine prospective holdout.',
                             'Class-balanced logits are not calibrated probabilities or visibility estimates.',
                             'Frozen encoder: no identity behavior or encoder coordinates changed.',
                             'No causal explanation and no production deployment.'])
    (args.output_dir/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for filename,rows in [('external_photo_scores.csv',photo_rows),('external_cat_scores.csv',cat_rows)]:
        if rows:
            with (args.output_dir/filename).open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__': main()
