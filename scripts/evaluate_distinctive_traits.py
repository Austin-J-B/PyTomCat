"""Audit repeated visual observations and produce traceable lookalike evidence.

Source images were selected from an existing gallery. Retrieval below is a
curated demonstration, not a general production accuracy estimate. Description
previews use automated visible labels, separately from held-out embedding probes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tomcat.vision.distinctive_traits import consistent_trait_profile, rank_distinctive_observations
from embedding_trait_poc import _auc, _bootstrap_intervals, _final_cav, _sha256
from evaluate_tnr_trait import load_embeddings
from probe_visual_annotations import bh_adjust

PHRASES = {
    'cheek_dark_spot':'an isolated dark cheek spot', 'chin_dark_patch':'a dark chin marking',
    'nose_bridge_dark_patch':'a dark patch on the nose bridge', 'white_nose_blaze':'a white nose blaze',
    'split_face_colors':'different colors across the two face halves', 'white_chest_bib':'a white chest bib',
    'white_front_toes':'small white front toe markings', 'high_front_socks':'high white front socks',
    'high_rear_socks':'high white rear socks', 'uneven_front_socks':'uneven white front socks',
    'isolated_shoulder_patch':'an isolated shoulder patch', 'isolated_flank_patch':'an isolated flank patch',
    'white_tail_tip':'a white tail tip', 'dark_tail_tip':'a dark tail tip',
    'plume_tail':'a plume-like tail', 'short_tail':'a short tail', 'ear_notch':'a visible ear notch',
    'neck_ruff':'a fluffy neck ruff',
}


def write_csv(path, rows):
    if rows:
        with path.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','selection','embeddings','image-dir','output-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--labels',type=Path,nargs='+',required=True)
    parser.add_argument('--corrections',type=Path)
    parser.add_argument('--peer-count',type=int,default=5)
    parser.add_argument('--permutations',type=int,default=999)
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'));by_id={r['review_id']:r for r in manifest}
    x,meta=load_embeddings(args.embeddings)
    if meta['manifest_sha256']!=_sha256(args.manifest) or meta.get('input_region')!='whole_cat' or set(x)!=set(by_id):
        raise ValueError('Embedding source mismatch')
    annotations={}
    for path in args.labels:
        for row in json.loads(path.read_text(encoding='utf-8')):
            key=row['review_id']
            if key in annotations or set(row['labels'])!=set(PHRASES) or row['quality'] not in ('good','poor'):
                raise ValueError('Invalid annotation row')
            if any(v is not None and (type(v) is not int or v not in (0,1)) for v in row['labels'].values()):
                raise ValueError('Invalid observation')
            annotations[key]=row
    if set(annotations)!=set(by_id):raise ValueError('Incomplete annotation coverage')
    if args.corrections:
        for row in json.loads(args.corrections.read_text(encoding='utf-8')):
            if row['review_id'] not in annotations:raise ValueError('Unknown correction ID')
            for trait,value in row['labels'].items():
                if trait not in PHRASES or (value is not None and (type(value) is not int or value not in (0,1))):
                    raise ValueError('Invalid corrected label')
                annotations[row['review_id']]['labels'][trait]=value
    for key in x:
        if meta['crop_sha256'][str(key)]!=_sha256(args.image_dir/f'review_{key:03d}.jpg'):
            raise ValueError('Input image hash mismatch')
    groups={name:[r['review_id'] for r in manifest if r['cat']==name] for name in sorted({r['cat'] for r in manifest})}
    if any(len(ids)!=3 or len({by_id[i]['serial'] for i in ids})!=3 for ids in groups.values()):
        raise ValueError('Require three different serials per cat')
    minimum_days=json.loads(args.selection.read_text(encoding='utf-8'))['minimum_days']
    from datetime import datetime
    for ids in groups.values():
        times=[datetime.fromisoformat(by_id[i]['timestamp'].replace('Z','+00:00')) for i in ids]
        if any(abs((a-b).total_seconds())<minimum_days*86400 for j,a in enumerate(times) for b in times[j+1:]):
            raise ValueError('Time separation mismatch')
    good={key:dict(row['labels']) for key,row in annotations.items() if row['quality']=='good'}
    rejected=[]
    for key,values in good.items():
        # The protocol defines toe-only white and above-ankle front socks as
        # distinct categories. A reviewer sometimes marked both; don't silently
        # reinterpret that error as a new positive training observation.
        if values['white_front_toes']==1 and values['high_front_socks']==1:
            values['white_front_toes']=None
            values['high_front_socks']=None
            rejected.append(dict(review_id=key,trait='white_front_toes',
                                 reason='Toe-only positive conflicts with high-front-sock positive; both left unknown pending visual review.'))
    results,observations,scores,axes,profiles={},[],[],[],{}
    for name,ids in groups.items():
        profiles[name]=consistent_trait_profile([good[i] for i in ids if i in good],minimum_views=2)
        for trait in PHRASES:
            observations.append(dict(cat=name,trait=trait,stable_value=profiles[name][0].get(trait),
                                     **profiles[name][1].get(trait,dict(known_views=0,conflicting_views=False))))
    for trait in PHRASES:
        cats=[];labels=[];vectors=[];photo_ids=[]
        for name,ids in groups.items():
            known=[i for i in ids if i in good and good[i].get(trait) is not None]
            values={good[i][trait] for i in known}
            if not known or len(values)!=1:continue
            cats.append(name);labels.append(values.pop());photo_ids.append(known)
            v=np.mean([x[i] for i in known],axis=0);vectors.append(v/max(np.linalg.norm(v),1e-12))
        y=np.array(labels,dtype=np.int8);pos,neg=int((y==1).sum()),int((y==0).sum())
        result=dict(positive_cats=pos,negative_cats=neg,
                    cats_with_two_agreeing_views=sum(p[0].get(trait) is not None for p in profiles.values()),
                    cats_with_conflicts=sum(p[1].get(trait,{}).get('conflicting_views',False) for p in profiles.values()),
                    status='insufficient labels')
        if min(pos,neg)>=4:
            matrix=np.stack(vectors);cat_scores=[]
            for j,name in enumerate(cats):
                train=np.arange(len(cats))!=j
                direction,threshold,scale=_final_cav(matrix[train],y[train])
                values=[float((x[i]@direction-threshold)/scale) for i in photo_ids[j]]
                cat_scores.append(float(np.mean(values)))
                for i,value in zip(photo_ids[j],values):
                    scores.append(dict(trait=trait,cat=name,review_id=i,label=int(y[j]),held_out_cat_margin=value))
            result.update(status='exploratory held-out-cat fit',cav_auc=_auc(y,np.array(cat_scores)),
                          auc95=_bootstrap_intervals(y,np.array(cat_scores),seed=20261022)['auc95'])
            query_vectors=np.stack([np.mean([x[i] for i in group],axis=0) for group in photo_ids])
            rng=np.random.default_rng(20261022);null=[]
            for _ in range(args.permutations):
                perm=rng.permutation(y);pred=[]
                for j in range(len(cats)):
                    train=np.arange(len(cats))!=j
                    direction,threshold,scale=_final_cav(matrix[train],perm[train])
                    pred.append(float((query_vectors[j]@direction-threshold)/scale))
                null.append(_auc(perm,np.array(pred)))
            result['permutation_p']=(1+sum(a>=result['cav_auc'] for a in null))/(1+args.permutations)
            centered=matrix-matrix.mean(axis=0);cy=y-y.mean()
            r=centered.T@cy/np.maximum(np.sqrt(np.square(centered).sum(axis=0)*np.square(cy).sum()),1e-12)
            result['top_axes']=[dict(dimension_1_based=int(i+1),r=float(r[i])) for i in np.argsort(-abs(r))[:5]]
            for i,value in enumerate(r):axes.append(dict(trait=trait,dimension_1_based=i+1,correlation=float(value)))
        results[trait]=result
    adjusted=bh_adjust({t:r['permutation_p'] for t,r in results.items() if 'permutation_p' in r})
    for t,q in adjusted.items():results[t]['permutation_bh_q']=q
    # Retrieval uses each query's two *other* target views and all views of
    # other cats. Exact duplicate crop hashes are excluded across all classes.
    cards=[]
    for key,query in x.items():
        refs={};ref_ids={}
        for name,ids in groups.items():
            eligible=[i for i in ids if i!=key and meta['crop_sha256'][str(i)]!=meta['crop_sha256'][str(key)]]
            if not eligible:continue
            vec=np.mean([x[i] for i in eligible],axis=0);refs[name]=vec/max(np.linalg.norm(vec),1e-12);ref_ids[name]=eligible
        ranking=sorted(refs,key=lambda name:float(query@refs[name]),reverse=True)
        candidate=ranking[0];peers=ranking[1:1+args.peer_count]
        candidate_profile,candidate_support=consistent_trait_profile([good[i] for i in ref_ids[candidate] if i in good])
        peer_profiles={name:consistent_trait_profile([good[i] for i in ref_ids[name] if i in good])[0] for name in peers}
        evidence=rank_distinctive_observations(good.get(key,{}),candidate_profile,peer_profiles)
        # Only independently observed query labels enter this preview. Probe
        # predictions above are deliberately not presented as verified details.
        chosen=evidence[:3]
        text=('Visible markings consistent with '+candidate+' include '+', '.join(PHRASES[r['trait']] for r in chosen)+'.') if chosen else 'No sufficiently supported distinguishing marking is available for this photo.'
        for row in evidence:
            row['candidate_support']=candidate_support[row['trait']]
            row['candidate_reference_ids']=[i for i in ref_ids[candidate] if i in good and good[i][row['trait']]==1]
        cards.append(dict(review_id=key,recorded_cat=by_id[key]['cat'],candidate=candidate,
                          candidate_correct=candidate==by_id[key]['cat'],candidate_reference_ids=ref_ids[candidate],
                          peers=peers,query_quality=annotations[key]['quality'],evidence=evidence,text=text,
                          basis='automated observed query labels plus repeated reference agreement; not an embedding-only caption or causal explanation'))
    metadata=dict(encoder_revision=meta['encoder_revision'],manifest_sha256=_sha256(args.manifest),
                  embeddings_sha256=_sha256(args.embeddings),selection_sha256=_sha256(args.selection),
                  label_sha256={str(p):_sha256(p) for p in args.labels},cats=len(groups),photos=len(manifest),
                  corrections_sha256=_sha256(args.corrections) if args.corrections else None,
                  permutations=args.permutations,
                  good_photos=len(good),poor_photos=len(manifest)-len(good),minimum_days=minimum_days,
                  rejected_observations=rejected,
                  descriptive_cards=sum(bool(c['evidence']) for c in cards),
                  curated_retrieval_top1=sum(c['candidate_correct'] for c in cards)/len(cards),
                  validated=False,limitations=[
                      'Automated descriptions and labels are provisional, not human ground truth.',
                      'Three selected views per cat; appearance-diverse sampling and sparse traits limit generalization.',
                      'Conflicting cats excluded separately for each embedding probe; poor images excluded from all trait fitting.',
                      'At least four positive and four negative cats required; no coordinate significance claim.',
                      'No inference that R6 encoder was trained without these identities or photos.',
                      'Caption previews use observed visual labels, not predictions solely from embeddings.',
                      'Curated retrieval is not production accuracy; source labels and background can be shortcuts.',
                      'Two agreeing automated reference labels do not prove a permanent anatomical trait.',
                  ])
    args.output_dir.mkdir(parents=True,exist_ok=True)
    report=dict(metadata=metadata,traits=results)
    (args.output_dir/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (args.output_dir/'evidence_cards.json').write_text(json.dumps(cards,indent=2),encoding='utf-8')
    for name,rows in [('observations',observations),('held_out_scores',scores),('dimension_map',axes)]:write_csv(args.output_dir/(name+'.csv'),rows)
    lines=['# Repeated-view distinctive traits','','Automated observations; research-only descriptions.','',
           '| Trait | Positive / negative cats | Cats with >=2 agreeing views | Cats with conflict | Held-out-cat CAV AUC | BH q |',
           '|---|---:|---:|---:|---:|---:|']
    for t,r in results.items():
        auc=f"{r['cav_auc']:.3f}" if 'cav_auc' in r else 'insufficient'
        q=f"{r['permutation_bh_q']:.3f}" if 'permutation_bh_q' in r else '—'
        lines.append(f"| {t} | {r['positive_cats']} / {r['negative_cats']} | {r['cats_with_two_agreeing_views']} | {r['cats_with_conflicts']} | {auc} | {q} |")
    lines+=['','## Scope','',f"{len(groups)} cats; {len(manifest)} photos; {len(good)} good and {len(manifest)-len(good)} poor quality. {metadata['descriptive_cards']} query previews retained distinguishing observed cues.",'']
    lines+=['- '+v for v in metadata['limitations']]
    (args.output_dir/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
