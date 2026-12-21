"""Reference-withheld identity retrieval and masked-background location study.

Research only: reads an isolated production snapshot and writes separate
artifacts. No application imports or changes to live identity ranking.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import numpy as np


REFERENCE_END = '2026-09-30'
DEV_START = '2026-10-15'
TEST_START = '2026-11-01'
WEIGHTS = [0., .01, .02, .04, .06]
CHECKPOINT_SHA = 'c88e7bc9fb2bdc065201aeef662c262f717fcd6aeec953068b051b094b2eec22'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return re.sub(r'^\s*\d+\s*[.)\-:]?\s*', '', str(value)).strip().casefold()


def serial(value):
    match = re.fullmatch(r'(?:sn)?(\d+)', str(value).strip(), re.I)
    return int(match[1]) if match else 0


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_snapshot(root):
    manifest = read_json(root / 'snapshot_manifest.json')
    for name, expected in manifest['files'].items():
        if sha(root / name) != expected['sha256']:
            raise ValueError(f'Snapshot hash mismatch: {name}')
    with (root / 'TomCatBot Pics.csv').open(encoding='utf-8-sig', newline='') as stream:
        photos = list(csv.DictReader(stream))
    by_serial = {}
    metadata_audit = Counter()
    conflicts = set()
    for row in photos:
        sn = serial(row['Serial Number'])
        if not sn:
            continue
        if sn in conflicts:
            continue
        if sn in by_serial:
            metadata_audit['duplicate_metadata_serial_rows'] += 1
            fields = ['Timestamp','Box Coordinates','Box Cat IDs','Discord URL','Message ID']
            if any(row.get(key) != by_serial[sn].get(key) for key in fields):
                conflicts.add(sn)
                by_serial.pop(sn)
                metadata_audit['conflicting_metadata_serials_excluded'] += 1
            continue
        by_serial[sn] = row
    manifest['_metadata_audit'] = dict(metadata_audit)
    with (root / 'cache/catabase/Catabase - CatDatabase.csv').open(encoding='utf-8-sig', newline='') as stream:
        profiles = list(csv.reader(stream))
    header = profiles.pop(0)
    location_column = header.index('Location')
    membership, raw_locations = {}, {}
    for row in profiles:
        if not row or not row[0].strip():
            continue
        cat = canonical(row[0])
        location = row[location_column].strip() if len(row) > location_column else ''
        raw_locations[cat] = location
        # Preserve slash-delimited place names; only commas separate areas.
        # Roaming cats have no restricted area hint, including mixed "All over".
        membership[cat] = ([] if not location or 'all over' in location.casefold()
                           else sorted({part.strip() for part in location.split(',') if part.strip()}))
    with np.load(root / manifest['resolved_gallery'], allow_pickle=False) as data:
        embeddings = data['emb'].astype(np.float32)
        labels = data['label'].astype(int)
        meta = json.loads(str(data['meta'].item()))
    if not np.isfinite(embeddings).all() or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=2e-5):
        raise ValueError('Expected finite normalized production embeddings')
    if len(meta['records']) != len(embeddings) or len(labels) != len(embeddings):
        raise ValueError('Gallery alignment mismatch')
    class_names = {int(value): canonical(key) for key, value in meta['class_to_idx'].items()}
    for i, record in enumerate(meta['records']):
        if canonical(record['cat_name']) != class_names[labels[i]]:
            raise ValueError('Record and numeric class disagree')
    return manifest, photos, by_serial, membership, raw_locations, embeddings, meta


def photo_annotation(row):
    box_texts = [value.strip() for value in row.get('Box Coordinates', '').split('|') if value.strip()]
    cats = [canonical(value) for value in row.get('Box Cat IDs', '').split('|')]
    if len(box_texts) != len(cats):
        return [], []
    boxes = []
    try:
        for value in box_texts:
            box = [float(x) for x in value.split()]
            if len(box) != 4 or not np.isfinite(box).all() or box[2] <= 0 or box[3] <= 0:
                return [], []
            boxes.append(box)
    except ValueError:
        return [], []
    return boxes, cats


def source_tokens(row):
    url = urlsplit(row.get('Discord URL', ''))
    return {('url', url.netloc + url.path)} if url.netloc and url.path else set()


def all_source_tokens(row):
    tokens = source_tokens(row)
    if row.get('Message ID', '').strip():
        tokens.add(('message', row['Message ID'].strip()))
    return tokens


def weak_area(cats, membership):
    if not cats or any(not membership.get(cat) for cat in cats):
        return None
    common = set(membership[cats[0]])
    for cat in cats[1:]:
        common.intersection_update(membership[cat])
    return next(iter(common)) if len(common) == 1 else None


def mask_background(image, boxes):
    """Mask every annotation, irrespective of its identity or review status."""
    from PIL import Image, ImageDraw
    image = image.convert('RGB').copy()
    w,h = image.size
    mask = Image.new('1',(w,h),0)
    draw = ImageDraw.Draw(mask)
    for cx,cy,bw,bh in boxes:
        draw.rectangle((max(0,int((cx-.6*bw)*w)),max(0,int((cy-.6*bh)*h)),
                        min(w-1,int(np.ceil((cx+.6*bw)*w))),min(h-1,int(np.ceil((cy+.6*bh)*h)))),fill=1)
    fraction = 1-float(np.asarray(mask,dtype=np.float32).mean())
    image.paste((124,116,104),(0,0,w,h),mask)
    return image, fraction


def prepare(args):
    args.work.mkdir(parents=True, exist_ok=True)
    manifest, photos, by_serial, members, locations, embeddings, meta = load_snapshot(args.snapshot)
    counts = Counter(manifest['_metadata_audit'])
    rows = []
    seen = set()
    for index, record in enumerate(meta['records']):
        if record.get('source') != 'photo_metadata':
            counts['non_photo_metadata_record'] += 1
            continue
        sn, crop = int(record.get('serial') or 0), int(record.get('crop') or 0)
        row = by_serial.get(sn)
        if row is None:
            counts['missing_current_photo_row'] += 1
            continue
        boxes, cats = photo_annotation(row)
        if crop < 1 or crop > len(cats):
            counts['invalid_box_or_crop_alignment'] += 1
            continue
        cat = canonical(record['cat_name'])
        if cats[crop - 1] != cat:
            counts['gallery_current_label_disagreement'] += 1
            continue
        if (sn, crop) in seen:
            counts['duplicate_source_crop'] += 1
            continue
        seen.add((sn, crop))
        try:
            stamp = datetime.fromisoformat(row['Timestamp'].replace('Z', '+00:00')).astimezone(timezone.utc)
        except (ValueError, TypeError):
            counts['invalid_timestamp'] += 1
            continue
        date = stamp.date().isoformat()
        part = ('reference' if date <= REFERENCE_END else 'development' if DEV_START <= date < TEST_START
                else 'test' if date >= TEST_START else 'embargo')
        rows.append(dict(index=index, serial=sn, crop=crop, cat=cat, date=date, part=part))
    references = [r for r in rows if r['part'] == 'reference']
    reference_tokens = set().union(*(all_source_tokens(by_serial[r['serial']]) for r in references))
    dev_tokens = set().union(*(all_source_tokens(by_serial[r['serial']]) for r in rows if r['part'] == 'development'))
    queries = []
    candidate_cats = sorted({r['cat'] for r in references})
    for row in rows:
        if row['part'] not in {'development', 'test'}:
            continue
        tokens = all_source_tokens(by_serial[row['serial']])
        if tokens & reference_tokens or (row['part'] == 'test' and tokens & dev_tokens):
            counts['query_repeated_source_url_or_message'] += 1
            continue
        if row['cat'] not in candidate_cats:
            counts[f"{row['part']}_cat_without_reference"] += 1
            continue
        queries.append(row)
    if not queries or not references:
        raise ValueError('Empty reference/query split')
    rx = embeddings[[r['index'] for r in references]]
    qx = embeddings[[r['index'] for r in queries]]
    similarities = qx @ rx.T
    suspected = np.max(similarities, axis=1) >= .9999
    counts['query_reference_cosine_at_least_0.9999'] = int(suspected.sum())
    queries = [row for row, drop in zip(queries, suspected) if not drop]
    similarities = similarities[~suspected]
    # Per-cat max is the current production first-pass aggregation.
    appearance = np.stack([similarities[:, [i for i, row in enumerate(references) if row['cat'] == cat]].max(axis=1)
                           for cat in candidate_cats], axis=1)
    photo_index = {serial(Path(item['name']).stem): item['name']
                   for item in read_json(args.snapshot / 'photo_file_index.json')
                   if re.fullmatch(r'sn\d+\.(?:jpg|jpeg|png|webp)', item['name'], re.I)}
    photo_items = {}
    reference_pool = defaultdict(list)
    for sn in sorted({row['serial'] for row in references}):
        row = by_serial[sn]
        boxes, cats = photo_annotation(row)
        area = weak_area(cats, members)
        if area and sn in photo_index:
            reference_pool[area].append(dict(serial=sn, cats=cats, boxes=boxes, weak_area=area,
                                            date=row['Timestamp'][:10], part='reference', source_name=photo_index[sn]))
    for area, pool in sorted(reference_pool.items()):
        by_cat = defaultdict(list)
        used_sessions = set()
        for item in sorted(pool, key=lambda x: (x['date'], x['serial']), reverse=True):
            anchor = tuple(sorted(set(item['cats'])))
            session = (anchor, item['date'])
            if session not in used_sessions:
                by_cat[anchor].append(item)
                used_sessions.add(session)
        selected = []
        while len(selected) < 24 and any(by_cat.values()):
            for anchor in sorted(by_cat):
                if by_cat[anchor] and len(selected) < 24:
                    selected.append(by_cat[anchor].pop(0))
        for item in selected:
            photo_items[item['serial']] = item
    for query in queries:
        sn = query['serial']
        if sn not in photo_index:
            counts['query_photo_missing_on_production'] += 1
            continue
        row = by_serial[sn]
        boxes, cats = photo_annotation(row)
        photo_items[sn] = dict(serial=sn, cats=cats, boxes=boxes, weak_area=weak_area(cats, members),
                               date=query['date'], part=query['part'], source_name=photo_index[sn])
    payload = {
        'snapshot_directory':str(args.snapshot), 'snapshot_manifest_sha256':sha(args.snapshot / 'snapshot_manifest.json'),
        'production_capture_utc':manifest['captured_at_utc'], 'production_revision':manifest['production_revision'],
        'gallery':manifest['resolved_gallery'], 'gallery_sha256':manifest['files'][manifest['resolved_gallery']]['sha256'],
        'gallery_crops':len(embeddings), 'gallery_cats':len(meta['class_to_idx']),
        'metadata_photos':len(photos), 'latest_photo_timestamp':max(row['Timestamp'] for row in photos),
        'profile_rows_with_names':len(locations), 'profile_area_counts':dict(Counter(locations.values())),
        'membership':members, 'raw_locations':locations,
        'candidate_cats':candidate_cats, 'references':references, 'queries':queries,
        'excluded':dict(counts), 'split_counts':dict(Counter(row['part'] for row in rows)),
        'scene_reference_selection':dict(Counter(item['weak_area'] for item in photo_items.values() if item['part']=='reference')),
        'photos':list(sorted(photo_items.values(), key=lambda x:x['serial'])),
    }
    write_json(args.work / 'plan.json', payload)
    np.savez_compressed(args.work / 'appearance_scores.npz', scores=appearance.astype(np.float32),
                        query_indices=np.asarray([row['index'] for row in queries]),
                        candidate_cats=np.asarray(candidate_cats))
    print(json.dumps({k:payload[k] for k in ['production_capture_utc','gallery_crops','gallery_cats','metadata_photos',
                                           'latest_photo_timestamp','split_counts','excluded','scene_reference_selection']}, indent=2))
    print('eligible_queries',dict(Counter(row['part'] for row in queries)),'research_photos',len(photo_items))


def extract(args):
    import torch
    import timm
    from PIL import Image
    from torchvision.transforms import Compose, Resize, ToTensor, Normalize
    plan = read_json(args.work / 'plan.json')
    photo_manifest = read_json(args.work / 'photos' / 'photo_manifest.json')
    if photo_manifest['plan_sha256'] != sha(args.work / 'plan.json'):
        raise ValueError('Photo export does not match selection plan')
    if sha(args.weights) != CHECKPOINT_SHA:
        raise ValueError('Unexpected local R6 checkpoint')
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model('vit_large_patch16_dinov3', pretrained=False, num_classes=0)
            self.head = torch.nn.Sequential(torch.nn.Linear(1024,512), torch.nn.BatchNorm1d(512), torch.nn.PReLU())
    started = time.monotonic()
    model = Encoder()
    model.load_state_dict(torch.load(args.weights, map_location='cpu', weights_only=True), strict=True)
    model = model.to(args.device).eval()
    prep = Compose([Resize((224,224)),ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])])
    features, serials, retained = [], [], []
    skipped = Counter()
    batch, batch_sn = [], []
    def flush():
        if not batch:
            return
        x = torch.stack(batch).to(args.device)
        with torch.inference_mode(), torch.autocast(device_type=args.device.split(':')[0], enabled=args.device.startswith('cuda')):
            pooled = model.backbone(x)
        vectors = pooled.float().cpu().numpy()
        vectors /= np.linalg.norm(vectors,axis=1,keepdims=True)
        if vectors.shape != (len(batch),1024) or not np.isfinite(vectors).all():
            raise ValueError('Invalid scene vectors')
        features.extend(vectors)
        serials.extend(batch_sn)
        batch.clear()
        batch_sn.clear()
    masked_dir = args.work / 'masked_scenes'
    masked_dir.mkdir(exist_ok=True)
    for item in plan['photos']:
        sn = item['serial']
        source = args.work / 'photos' / f'sn{sn:05d}.jpg'
        audit = photo_manifest['files'].get(str(sn))
        if audit is None or not source.exists():
            skipped['missing_photo'] += 1
            continue
        if sha(source) != audit['research_sha256']:
            raise ValueError(f'Photo hash mismatch {sn}')
        with Image.open(source) as image:
            image,bg = mask_background(image,item['boxes'])
            if bg < .2:
                skipped['less_than_20_percent_background'] += 1
                continue
            image.save(masked_dir / f'sn{sn:05d}.jpg',quality=90)
            retained.append(dict(serial=sn, background_fraction=bg, part=item['part']))
            batch.append(prep(image));batch_sn.append(sn)
        if len(batch) >= args.batch_size:
            flush()
            if len(serials)%64==0:
                print(f'Extracted {len(serials)} masked scenes in {time.monotonic()-started:.1f}s',flush=True)
    flush()
    metadata = dict(plan_sha256=sha(args.work/'plan.json'),checkpoint_sha256=CHECKPOINT_SHA,
                    input='full photo with all annotated boxes expanded 10 percent per side and masked',
                    dimensions=1024,image_size=224,device=args.device,torch_version=torch.__version__,
                    timm_version=timm.__version__,skipped=dict(skipped),elapsed_seconds=time.monotonic()-started,
                    autocast=args.device.startswith('cuda'),retained=retained)
    np.savez_compressed(args.work/'scene_features.npz',serials=np.asarray(serials),features=np.asarray(features),
                        metadata_json=json.dumps(metadata))
    print(json.dumps({k:v for k,v in metadata.items()if k!='retained'},indent=2),flush=True)


def metrics(scores, truth, cats):
    order = np.argsort(-scores, axis=1, kind='stable')
    rank = np.argmax(order == truth[:,None],axis=1)+1
    correct = rank == 1
    return dict(queries=len(truth), cats=len(set(cats)),top1=float(correct.mean()),top5=float((rank<=5).mean()),
                cat_macro_top1=float(np.mean([correct[np.asarray(cats)==cat].mean() for cat in sorted(set(cats))])),
                mean_rank=float(rank.mean()),mrr=float(np.mean(1/rank))), order, rank


def paired_summary(base_order, order, truth, cats):
    before = base_order[:,0] == truth
    after = order[:,0] == truth
    diff = after.astype(float)-before.astype(float)
    groups = sorted(set(cats))
    group_diffs = np.asarray([diff[np.asarray(cats)==cat].mean() for cat in groups])
    rng = np.random.default_rng(20261116)
    boot = group_diffs[rng.integers(0,len(groups),(5000,len(groups)))].mean(axis=1)
    return dict(corrections=int((~before&after).sum()),regressions=int((before&~after).sum()),
                prediction_changes=int((base_order[:,0]!=order[:,0]).sum()),micro_difference=float(diff.mean()),
                macro_difference=float(group_diffs.mean()),exploratory_cat_bootstrap_macro_95=list(np.quantile(boot,[.025,.975])))


def evaluate(args):
    plan = read_json(args.work/'plan.json')
    with np.load(args.work/'appearance_scores.npz') as data:
        base = data['scores'].astype(float)
        candidates = data['candidate_cats'].tolist()
    with np.load(args.work/'scene_features.npz') as data:
        if json.loads(str(data['metadata_json'].item()))['plan_sha256'] != sha(args.work/'plan.json'):
            raise ValueError('Scene features do not match plan')
        feature_by_serial = dict(zip(data['serials'].astype(int),data['features'].astype(float)))
        scene_metadata = json.loads(str(data['metadata_json'].item()))
    query_rows = plan['queries']
    photos = {item['serial']:item for item in plan['photos']}
    reference_scenes = [item for item in plan['photos'] if item['part']=='reference' and item['serial'] in feature_by_serial]
    areas = sorted({item['weak_area'] for item in reference_scenes})
    rx = np.stack([feature_by_serial[item['serial']]for item in reference_scenes])
    membership = plan['membership']
    candidate_members = [set(membership.get(cat,[])) for cat in candidates]
    hints = {name:np.zeros_like(base) for name in ['scene_strict','scene_all','roster_hint','wrong_hint']}
    hint_details = []
    for i,row in enumerate(query_rows):
        item = photos.get(row['serial'])
        strict_area, strict_strength, all_area, all_strength = None,0.,None,0.
        truth_areas = membership.get(row['cat'],[])
        roster_area = truth_areas[0] if len(truth_areas)==1 else None
        # Optimistic arm explicitly uses the true identity's roster; never an observed location.
        if roster_area:
            hints['roster_hint'][i] = [float(roster_area in locations)for locations in candidate_members]
            wrong_area = next((area for area in areas if area not in truth_areas),None)
            if wrong_area:
                hints['wrong_hint'][i] = [float(wrong_area in locations)for locations in candidate_members]
        if item and row['serial'] in feature_by_serial:
            sims = rx @ feature_by_serial[row['serial']]
            query_cats = set(item['cats'])
            for mode in ['scene_strict','scene_all']:
                valid = np.asarray([mode=='scene_all' or not (query_cats & set(ref['cats']))for ref in reference_scenes])
                scores = []
                for area in areas:
                    values = sims[valid & np.asarray([ref['weak_area']==area for ref in reference_scenes])]
                    scores.append(float(np.mean(np.sort(values)[-3:])) if len(values) else -np.inf)
                order = np.argsort(-np.asarray(scores),kind='stable')
                if len(order)<2 or not np.isfinite(scores[int(order[1])]):
                    continue
                area = areas[int(order[0])]
                strength = float(np.clip((scores[int(order[0])]-scores[int(order[1])])/.10,0,1))
                hints[mode][i] = [strength*float(area in locations)for locations in candidate_members]
                if mode=='scene_strict':strict_area,strict_strength=area,strength
                else:all_area,all_strength=area,strength
        hint_details.append(dict(serial=row['serial'],crop=row['crop'],cat=row['cat'],part=row['part'],
                                 roster_areas=' | '.join(truth_areas),weak_photo_area=item.get('weak_area')if item else None,
                                 strict_scene_area=strict_area,strict_scene_strength=strict_strength,
                                 all_scene_area=all_area,all_scene_strength=all_strength))
    truth = np.asarray([candidates.index(row['cat'])for row in query_rows])
    cats = [row['cat']for row in query_rows]
    development = np.asarray([row['part']=='development'for row in query_rows])
    test = np.asarray([row['part']=='test'for row in query_rows])
    if not development.any()or not test.any():raise ValueError('Need development and test queries')
    selected = {}
    tuning = []
    for mode in hints:
        results = []
        for weight in WEIGHTS:
            score,_,_ = metrics((base+weight*hints[mode])[development],truth[development],np.asarray(cats)[development].tolist())
            results.append((score['cat_macro_top1'],score['top1'],-weight,weight))
            tuning.append(dict(mode=mode,weight=weight,**score))
        selected[mode] = max(results)[-1]
    report = dict(research_only=True,production_capture_utc=plan['production_capture_utc'],
                  gallery=plan['gallery'],gallery_sha256=plan['gallery_sha256'],
                  snapshot_manifest_sha256=plan['snapshot_manifest_sha256'],
                  plan_sha256=sha(args.work/'plan.json'),scene_features_sha256=sha(args.work/'scene_features.npz'),
                  gallery_crops=plan['gallery_crops'],gallery_cats=plan['gallery_cats'],
                  metadata_photos=plan['metadata_photos'],latest_photo_timestamp=plan['latest_photo_timestamp'],
                  reference_crops=len(plan['references']),reference_cats=len(candidates),
                  exclusions=plan['excluded'],scene_reference_photos=len(reference_scenes),
                  scene_area_reference_counts=dict(Counter(item['weak_area']for item in reference_scenes)),
                  selected_weights=selected,development_tuning=tuning,partitions={},
                  scene_descriptor={k:v for k,v in scene_metadata.items()if k!='retained'})
    case_rows = []
    for part,mask in [('development',development),('test',test)]:
        bm,bo,br = metrics(base[mask],truth[mask],np.asarray(cats)[mask].tolist())
        arms = {'appearance_only':bm}
        for mode in hints:
            scores = base+selected[mode]*hints[mode]
            mm,order,rank = metrics(scores[mask],truth[mask],np.asarray(cats)[mask].tolist())
            arms[mode] = {**mm,**paired_summary(bo,order,truth[mask],np.asarray(cats)[mask].tolist())}
        # Fixed-cap sensitivity is not a selected/deployable improvement claim.
        for mode in ['roster_hint','wrong_hint','scene_strict']:
            mm,order,_ = metrics((base+.06*hints[mode])[mask],truth[mask],np.asarray(cats)[mask].tolist())
            arms[mode+'_fixed_cap_0.06']={**mm,**paired_summary(bo,order,truth[mask],np.asarray(cats)[mask].tolist())}
        part_details = [row for row,keep in zip(hint_details,mask)if keep]
        scene_agreement = {}
        for mode,prefix in [('scene_strict','strict'),('scene_all','all')]:
            covered = [row for row in part_details if row['weak_photo_area']and row[prefix+'_scene_area']]
            scene_agreement[mode] = dict(photos=len({row['serial']for row in covered}),
                 crops=len(covered),weak_roster_agreement=float(np.mean([row['weak_photo_area']==row[prefix+'_scene_area']for row in covered]))if covered else None,
                 hinted_crops=sum(bool(row[prefix+'_scene_area'])for row in part_details))
        report['partitions'][part]=dict(arms=arms,scene_agreement=scene_agreement)
        for i in np.flatnonzero(mask):
            order=np.argsort(-base[i],kind='stable')
            out=dict(**hint_details[i],appearance_top1=candidates[int(order[0])],appearance_top2=candidates[int(order[1])],
                     appearance_margin=float(base[i,order[0]]-base[i,order[1]]),appearance_correct=int(order[0]==truth[i]))
            for mode in hints:
                prediction=int(np.argmax(base[i]+selected[mode]*hints[mode][i]))
                out[mode+'_top1']=candidates[prediction]
                out[mode+'_correct']=int(prediction==truth[i])
            case_rows.append(out)
    report['limitations']=[
        'Resident areas come from current cat profiles, not independent capture-location labels.',
        'The roster-hint arm uses the true query identity and is an optimistic sensitivity analysis, not background recognition.',
        'Background references are weakly labeled; agreement with roster does not prove actual photo location.',
        'Gallery-only, reference-withheld first-pass retrieval; encoder-training overlap is unknown and no rotation reranking/detection/joint assignment is evaluated.',
        'UTC date separation reduces session leakage, but full-corpus exact/perceptual duplicate audit is not available.',
        'Exploratory one-snapshot study; no production settings or active galleries changed.',
    ]
    write_json(args.work/'report.json',report)
    write_csv(args.work/'per_query.csv',case_rows)
    write_csv(args.work/'development_tuning.csv',tuning)
    print(json.dumps({'selected_weights':selected,'partitions':report['partitions']},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','extract','evaluate'])
    parser.add_argument('--snapshot',type=Path,default=Path('cache/location_context/production_20261116'))
    parser.add_argument('--work',type=Path,default=Path('cache/location_context/study_20261116'))
    parser.add_argument('--weights',type=Path,default=Path('weights/R6_cat_DINOv3_encoder.pth'))
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch-size',type=int,default=8)
    args=parser.parse_args()
    {'prepare':prepare,'extract':extract,'evaluate':evaluate}[args.command](args)


if __name__=='__main__':main()
