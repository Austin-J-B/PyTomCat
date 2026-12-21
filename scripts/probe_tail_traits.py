"""Explore localized tail appearance separately from changeable photo posture.

Automated labels are hypotheses. Evaluation holds out cats, compares input
regions on identical cohorts, and repeats within striped cats. No bot changes.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from embedding_trait_poc import _auc, _bootstrap_intervals, _final_cav, _loo_cav_scores, _sha256
from evaluate_tnr_trait import load_embeddings
from probe_visual_annotations import bh_adjust, nested_ridge_scores

APPEARANCE = ('plume_tail', 'thin_tail', 'tail_terminal_white', 'tail_terminal_dark', 'tail_rings')
POSE = ('hooked_tail', 'curled_tail', 'tail_upright', 'seated', 'lying', 'standing')


def reviews(paths, corrections=None):
    rows = {}
    for path in paths:
        for row in json.loads(path.read_text(encoding='utf-8')):
            key = int(row['review_id'])
            if key in rows or set(row['labels']) != set(APPEARANCE + POSE):
                raise ValueError(f'Duplicate ID or unexpected labels: {key}')
            if any(v is not None and (type(v) is not int or v not in (0, 1)) for v in row['labels'].values()):
                raise ValueError(f'Invalid label: {key}')
            if row['tail_visibility'] not in ('full', 'partial', 'hidden') or type(row['box_clean']) is not bool:
                raise ValueError(f'Invalid visibility: {key}')
            rows[key] = row
    if corrections:
        for correction in json.loads(corrections.read_text(encoding='utf-8')):
            key = correction['review_id']
            if key not in rows:
                raise ValueError(f'Unknown corrected ID {key}')
            for field, value in correction.items():
                if field == 'labels':
                    for trait, label in value.items():
                        if trait not in rows[key]['labels'] or (label is not None and (type(label) is not int or label not in (0,1))):
                            raise ValueError('Invalid corrected label')
                    rows[key]['labels'].update(value)
                elif field != 'review_id':
                    rows[key][field] = value
    return rows


def build(args):
    labels = reviews(args.reviews, args.corrections)
    sources = {r['review_id']: r for r in json.loads(args.manifest.read_text(encoding='utf-8'))}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for key, row in sorted(labels.items()):
        box = row['tail_box']
        if box is None or row['tail_visibility'] == 'hidden' or not row['box_clean']:
            skipped.append({'review_id': key, 'reason': 'hidden, unavailable, or torso-contaminated rectangle'})
            continue
        if (len(box) != 4 or not all(np.isfinite(box)) or not 0 <= box[0] < box[2] <= 1
                or not 0 <= box[1] < box[3] <= 1):
            raise ValueError(f'Invalid box {key}')
        source = args.image_dir / f'review_{key:03d}.jpg'
        with Image.open(source) as im:
            image = im.convert('RGB')
        w, h = image.size
        # Preserve the submitted box: no automatic padding into the torso.
        pixels = (int(box[0]*w), int(box[1]*h), int(np.ceil(box[2]*w)), int(np.ceil(box[3]*h)))
        crop = image.crop(pixels)
        if min(crop.size) < 12:
            skipped.append({'review_id': key, 'reason': 'tail rectangle under 12 pixels on short side'})
            continue
        target = args.output_dir / f'tail_{key:03d}.jpg'
        crop.save(target, quality=95)
        rows.append({**sources[key], 'tail_box': box, 'pixel_box': list(pixels),
                     'tail_visibility': row['tail_visibility'], 'image_sha256': _sha256(target),
                     'source_crop_sha256': _sha256(source), 'tail_size': list(crop.size)})
    (args.output_dir/'embedding_manifest.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    provenance = {'source_manifest_sha256': _sha256(args.manifest),
                  'review_sha256': {str(p): _sha256(p) for p in args.reviews},
                  'corrections_sha256': _sha256(args.corrections) if args.corrections else None,
                  'skipped': skipped, 'input_region': 'tail'}
    (args.output_dir/'selection.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    for start in range(0, len(rows), 12):
        sheet = Image.new('RGB', (1200, 960), '#eeeeee')
        for j, row in enumerate(rows[start:start+12]):
            with Image.open(args.output_dir/f"tail_{row['review_id']:03d}.jpg") as im:
                thumb = ImageOps.contain(im, (290, 280))
            x, y = j % 4 * 300, j // 4 * 320
            sheet.paste(thumb, (x+(300-thumb.width)//2, y+32))
            ImageDraw.Draw(sheet).text((x+8,y+8), str(row['review_id']), fill='black')
        sheet.save(args.output_dir/f'tail_sheet_{start//12+1:02d}.jpg', quality=95)
    print(json.dumps({'reviewed': len(labels), 'tail_crops': len(rows), 'skipped': len(skipped)}))


def evaluate(args):
    labels = reviews(args.reviews, args.corrections)
    with args.annotations.open(encoding='utf-8', newline='') as stream:
        annotations = {int(r['review_id']): r for r in csv.DictReader(stream)}
    whole, wm = load_embeddings(args.whole_embeddings)
    tail, tm = load_embeddings(args.tail_embeddings)
    manifest = json.loads(args.tail_manifest.read_text(encoding='utf-8'))
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    if tm.get('input_region') != 'tail' or wm.get('input_region', 'whole_cat') != 'whole_cat':
        raise ValueError('Wrong embedding input region')
    if tm['encoder_revision'] != wm['encoder_revision'] or tm['manifest_sha256'] != _sha256(args.tail_manifest):
        raise ValueError('Encoder or manifest mismatch')
    if selection['source_manifest_sha256'] != wm['manifest_sha256']:
        raise ValueError('Whole-image source manifest mismatch')
    if selection['review_sha256'] != {str(p): _sha256(p) for p in args.reviews}:
        raise ValueError('Labels changed after tail selection')
    if selection.get('corrections_sha256') != (_sha256(args.corrections) if args.corrections else None):
        raise ValueError('Corrections changed after tail selection')
    if set(tail) != {r['review_id'] for r in manifest}:
        raise ValueError('Tail IDs mismatch')
    for row in manifest:
        key = row['review_id']
        if (row['cat'] != annotations[key]['cat'] or
                row['source_crop_sha256'] != wm['crop_sha256'][str(key)] or
                row['image_sha256'] != tm['crop_sha256'][str(key)]):
            raise ValueError(f'Input provenance mismatch: {key}')
    if len({annotations[i]['cat'].casefold() for i in labels}) != len(labels):
        raise ValueError('Require one photo per cat')
    if any(annotations[i]['excluded'] != 'False' for i in labels):
        raise ValueError('Excluded source in cohort')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, coordinates, held_out, probe_rows = [], [], [], {'whole_cat': [], 'tail': []}
    for trait in APPEARANCE + POSE:
        # Tail-vs-whole appearance uses identical cats. Pose uses all reviewed
        # whole-cat crops; tail crops cannot identify body posture meaningfully.
        cohorts = [('all_reviewed', sorted(labels), ('whole_cat',))] if trait in POSE else [
            ('all_reviewed', sorted(labels), ('whole_cat',)),
            ('matched_tail', sorted(tail), ('whole_cat', 'tail')),
            ('striped_matched_tail', [i for i in sorted(tail) if annotations[i]['fine_body_stripes'] == '1'], ('whole_cat', 'tail'))]
        for cohort, ids, regions in cohorts:
            ids = [i for i in ids if labels[i]['labels'][trait] is not None]
            y = np.array([labels[i]['labels'][trait] for i in ids], dtype=np.int8)
            pos, neg = int((y == 1).sum()), int((y == 0).sum())
            for region in regions:
                row = dict(trait=trait, cohort=cohort, input_region=region, positive=pos, negative=neg,
                           status='insufficient labels', review_ids=ids)
                if min(pos, neg) < 4:
                    results.append(row)
                    continue
                x = np.stack([(tail if region == 'tail' else whole)[i] for i in ids])
                cav = _loo_cav_scores(x, y)
                ridge, _ = nested_ridge_scores(x, y)
                row.update(status='exploratory automated labels', cav_auc=_auc(y, cav),
                           ridge_auc=_auc(y, ridge),
                           cav_auc95=_bootstrap_intervals(y, cav, seed=20261022)['auc95'])
                # Fixed-cohort label permutations rerun the CAV fit. BH includes
                # every evaluated trait, region and cohort in this experiment.
                rng = np.random.default_rng(20261022)
                null = [_auc(p, _loo_cav_scores(x, p)) for p in (rng.permutation(y) for _ in range(args.permutations))]
                row['cav_permutation_p'] = (1+sum(v >= row['cav_auc'] for v in null))/(1+len(null))
                for i, label, cs, rs in zip(ids, y, cav, ridge):
                    held_out.append(dict(trait=trait, cohort=cohort, input_region=region, review_id=i,
                                         label=int(label), cav_margin=float(cs), ridge_margin=float(rs)))
                centered, cy = x-x.mean(axis=0), y-y.mean()
                r = centered.T@cy/np.maximum(np.sqrt(np.square(centered).sum(axis=0)*np.square(cy).sum()), 1e-12)
                if cohort in ('matched_tail', 'all_reviewed'):
                    for dim, value in enumerate(r):
                        coordinates.append(dict(trait=trait, cohort=cohort, input_region=region,
                                                dimension_1_based=dim+1, correlation=float(value)))
                # Tail artifact fitted to the matched tail cohort; whole artifact
                # fitted to all reviewed cats. Conditional cohorts aren't deployable.
                if (region == 'tail' and cohort == 'matched_tail') or (region == 'whole_cat' and cohort == 'all_reviewed'):
                    probe_rows[region].append((trait, *_final_cav(x, y)))
                results.append(row)
                print(f"{trait} {cohort} {region}: {pos}/{neg}, CAV {row['cav_auc']:.3f}, ridge {row['ridge_auc']:.3f}", flush=True)
    p = {str(i):r['cav_permutation_p'] for i,r in enumerate(results) if 'cav_permutation_p' in r}
    for i,q in bh_adjust(p).items():
        results[int(i)]['cav_permutation_bh_q'] = q
    metadata = {'encoder_revision': wm['encoder_revision'], 'whole_embeddings_sha256': _sha256(args.whole_embeddings),
                'tail_embeddings_sha256': _sha256(args.tail_embeddings), 'tail_manifest_sha256': _sha256(args.tail_manifest),
                'annotations_sha256': _sha256(args.annotations),
                'review_sha256': selection['review_sha256'],
                'corrections_sha256': selection.get('corrections_sha256'),
                'descriptions_sha256': _sha256(args.descriptions), 'permutations': args.permutations,
                'reviewed_cats': len(labels), 'clean_tail_crops': len(tail), 'validated': False,
                'limitations': ['Model-generated labels; no independent ground truth',
                               'One photo per cat; cross-photo identity benefit not measured',
                               'Tail crops rescaled into encoder trained on whole cats',
                               'Production square resize distorts tail aspect ratio; no physical width or length measurement established',
                               'Bootstrap ranges condition on held-out scores, not complete training resamples',
                               'Coordinates are descriptive associations without axis significance tests',
                               'Coat conditioning uses previous automated stripe labels; small cohorts can be unevaluable',
                               'Pose is transient; tail appearance requires cross-photo confirmation']}
    for region, rows in probe_rows.items():
        if rows:
            np.savez_compressed(args.output_dir/f'{region}_probes.npz', trait_names=np.array([r[0] for r in rows]),
                                directions=np.stack([r[1] for r in rows]), thresholds=np.array([r[2] for r in rows]),
                                scales=np.array([r[3] for r in rows]),
                                metadata_json=json.dumps({**metadata, 'input_region': region, 'research_only': True}))
    report = {'metadata': metadata, 'results': results}
    (args.output_dir/'tail_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for name, rows in [('dimension_map', coordinates), ('held_out_scores', held_out)]:
        if rows:
            with (args.output_dir/f'{name}.csv').open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Tail appearance and photo posture', '',
           'Exploratory automated labels; one image per cat. No identity accuracy improvement demonstrated.', '',
           '| Trait | Cohort | Region | Positive / negative | CAV AUC | Ridge AUC | CAV BH q |',
           '|---|---|---|---:|---:|---:|---:|']
    for r in results:
        metrics = f"{r['cav_auc']:.3f} | {r['ridge_auc']:.3f} | {r['cav_permutation_bh_q']:.3f}" if 'cav_auc' in r else '— | — | —'
        lines.append(f"| {r['trait']} | {r['cohort']} | {r['input_region']} | {r['positive']} / {r['negative']} | {metrics} |")
    lines += ['', '## Limits', ''] + ['- '+v for v in metadata['limitations']]
    (args.output_dir/'tail_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build')
    b.add_argument('--manifest',type=Path,required=True)
    b.add_argument('--image-dir',type=Path,required=True)
    e=sub.add_parser('evaluate')
    for name in ('annotations','whole-embeddings','tail-embeddings','tail-manifest','selection','descriptions'):
        e.add_argument('--'+name,type=Path,required=True)
    e.add_argument('--permutations',type=int,default=999)
    for p in (b,e):
        p.add_argument('--reviews',type=Path,nargs='+',required=True)
        p.add_argument('--corrections',type=Path)
        p.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='evaluate' and args.permutations<1:
        parser.error('permutations must be positive')
    (build if args.command=='build' else evaluate)(args)


if __name__=='__main__':
    main()
