"""Select repeated views of described cats and their closest visual lookalikes.

Selection is a research cohort, not an identity benchmark. Source names and
descriptions stay outside the blind reviewer files. No original photo edits.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from embedding_trait_poc import _load_gallery, _sha256

SEEDS = ('Microwave', 'Rubber', 'Ariel', 'Paquini', 'Tepi', 'Tonalli',
         'Bobbie', 'Friga', 'Cassie', 'Faye', 'Bruno', 'Dumpster', 'Ahua', 'Mayatl', 'Eraser')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('gallery','photos','references','descriptions','output-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--minimum-days',type=int,default=14)
    args=parser.parse_args()
    x,_,names,_=_load_gallery(args.gallery)
    x=x.astype(float);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    with np.load(args.gallery,allow_pickle=True) as data:
        records=json.loads(str(data['meta'].item()))['records']
    refs={r['cat']:r for r in json.loads(args.references.read_text(encoding='utf-8')) if r['cat'] not in ('Melvin','Stove','Bandit')}
    centers={name:x[np.array(names)==name].mean(axis=0) for name in refs}
    centers={name:v/np.linalg.norm(v) for name,v in centers.items()}
    selected=set(SEEDS)&set(refs);neighbors={}
    for name in SEEDS:
        if name not in centers:
            continue
        ranked=sorted(((float(centers[name]@v),n) for n,v in centers.items() if n!=name),reverse=True)
        neighbors[name]=[dict(cat=n,cosine=s) for s,n in ranked[:5]]
        selected.add(ranked[0][1])
    photos={}
    with args.photos.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            try:serial=int(row['Serial Number'].removeprefix('sn'))
            except ValueError:continue
            for crop,box in enumerate(row['Box Coordinates'].split('|'),1):
                photos[serial,crop]={'box':box.strip(),'timestamp':row['Timestamp']}
    chosen,excluded=[],[]
    for name in sorted(selected):
        source=refs[name]
        first_time=datetime.fromisoformat(source['timestamp'].replace('Z','+00:00'))
        picks=[dict(source)]
        candidates=[]
        seen={(source['serial'],source['crop'])}
        for i,rec in enumerate(records):
            serial,crop=rec.get('serial'),rec.get('crop')
            if names[i]!=name or (serial,crop) not in photos or (serial,crop) in seen:
                continue
            seen.add((serial,crop));p=photos[serial,crop]
            if len(p['box'].split())!=4:continue
            when=datetime.fromisoformat(p['timestamp'].replace('Z','+00:00'))
            candidates.append(dict(cat=name,gallery_row=i,serial=serial,crop=crop,**p,_time=when))
        # Restrict to the 80 most central embeddings to reduce bad-label outliers,
        # then prefer a different visual view among separated calendar dates.
        candidates=sorted(candidates,key=lambda r:float(x[r['gallery_row']]@centers[name]),reverse=True)[:80]
        while len(picks)<3:
            valid=[r for r in candidates if all(abs((r['_time']-datetime.fromisoformat(p['timestamp'].replace('Z','+00:00'))).total_seconds())>=args.minimum_days*86400 for p in picks)]
            if not valid:break
            nxt=max(valid,key=lambda r:min(1-float(x[r['gallery_row']]@x[p['gallery_row']]) for p in picks))
            picks.append({k:v for k,v in nxt.items() if k!='_time'})
            candidates=[r for r in candidates if r['serial']!=nxt['serial']]
        if len(picks)<3:
            excluded.append(dict(cat=name,reason='fewer than three source views at required time separation',available=len(picks)))
            continue
        for view,pick in enumerate(picks):
            chosen.append({**pick,'view_index':view,'reference_review_id':source['review_id']})
    # Randomized IDs prevent neighboring numbers revealing identity grouping.
    rng=np.random.default_rng(20261022);order=rng.permutation(len(chosen));manifest=[]
    for key,i in enumerate(order,1):manifest.append({**chosen[i],'review_id':key})
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (args.output_dir/'selection.json').write_text(json.dumps(dict(
        gallery_sha256=_sha256(args.gallery),photo_metadata_sha256=_sha256(args.photos),
        reference_manifest_sha256=_sha256(args.references),descriptions_sha256=_sha256(args.descriptions),
        minimum_days=args.minimum_days,seed=20261022,nearest_lookalikes=neighbors,excluded=excluded,
        notes='One existing reference and two embedding-diverse views; nearest prototype neighbors are hypotheses, not known confusion errors.'),indent=2),encoding='utf-8')
    for group in range(3):
        (args.output_dir/f'blind_ids_{group+1}.json').write_text(json.dumps([r['review_id'] for r in manifest][group::3]),encoding='utf-8')
    print(json.dumps(dict(cats=len(manifest)//3,photos=len(manifest),excluded=excluded)))


if __name__=='__main__':main()
