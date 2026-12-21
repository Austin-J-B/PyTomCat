"""Compare matched whole-cat and anatomical embeddings on repeated views.

Trait fitting excludes entire cats. Retrieval is a separate curated paired
demonstration with identical query/reference choices for each representation.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from embedding_trait_poc import _auc,_bootstrap_intervals,_final_cav
from embedding_trait_discovery import read_profiles
from embedding_trait_poc import _weak_labels
from evaluate_tnr_trait import load_embeddings
from extract_trait_patch_features import sha
from probe_visual_annotations import bh_adjust

PARTS=('aligned_face','aligned_muzzle','aligned_left_front_lower_leg','aligned_right_front_lower_leg')
TRAITS={'aligned_face':('cheek_dark_spot','chin_dark_patch','nose_bridge_dark_patch','white_nose_blaze','split_face_colors'),
        'aligned_muzzle':('chin_dark_patch','nose_bridge_dark_patch','white_nose_blaze')}


def held_cat_scores(prototypes,queries,y):
    scores=[]
    for j in range(len(y)):
        train=np.arange(len(y))!=j
        direction,threshold,scale=_final_cav(prototypes[train],y[train])
        scores.append(float((queries[j]@direction-threshold)/scale))
    return np.array(scores)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','whole-embeddings','region-dir','descriptions','output-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--labels',type=Path,nargs='+',required=True)
    parser.add_argument('--corrections',type=Path)
    parser.add_argument('--permutations',type=int,default=999)
    args=parser.parse_args()
    if args.permutations<1:parser.error('Require positive permutation count')
    sources={r['review_id']:r for r in json.loads(args.manifest.read_text(encoding='utf-8'))}
    whole,wm=load_embeddings(args.whole_embeddings)
    if wm['manifest_sha256']!=sha(args.manifest) or wm.get('input_region')!='whole_cat':raise ValueError('Whole source mismatch')
    qa=json.loads((args.region_dir/'visual_qa.json').read_text(encoding='utf-8'))
    observations={r['review_id']:r['labels'] for path in args.labels for r in json.loads(path.read_text(encoding='utf-8'))}
    if args.corrections:
        for c in json.loads(args.corrections.read_text(encoding='utf-8')):observations[c['review_id']].update(c['labels'])
    profiles=read_profiles(args.descriptions);palettes={}
    for name,profile in profiles.items():
        values=_weak_labels(profile['Physical Description'])
        palettes[name]=tuple(c for c in ('gray','white','black','brown','orange') if values[c]==1)
    results=[];retrieval=[];held=[];maps=[];probe_rows=defaultdict(list)
    metadata=dict(source_manifest_sha256=sha(args.manifest),whole_embeddings_sha256=sha(args.whole_embeddings),
                  qa_sha256=sha(args.region_dir/'visual_qa.json'),selection_sha256=sha(args.region_dir/'selection.json'),
                  descriptions_sha256=sha(args.descriptions),label_sha256={str(p):sha(p) for p in args.labels},
                  corrections_sha256=sha(args.corrections) if args.corrections else None,
                  encoder_revision=wm['encoder_revision'],region_embeddings_sha256={},region_manifest_sha256={},
                  permutations=args.permutations,validated=False)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for part in PARTS:
        folder=args.region_dir/part;manifest_path=folder/'approved_manifest.json'
        rows=json.loads(manifest_path.read_text(encoding='utf-8'));regional,rm=load_embeddings(folder/'embeddings.npz')
        if rm['manifest_sha256']!=sha(manifest_path) or rm['input_region']!=part or rm['encoder_revision']!=wm['encoder_revision']:
            raise ValueError('Regional embedding provenance mismatch')
        if set(regional)!=set(qa['approved_ids'][part]) or set(regional)!={r['review_id'] for r in rows}:raise ValueError('Regional IDs mismatch')
        for row in rows:
            key=row['review_id']
            if (any(row[k]!=sources[key][k] for k in ('cat','serial','crop')) or
                row['source_crop_sha256']!=wm['crop_sha256'][str(key)] or
                row['image_sha256']!=rm['crop_sha256'][str(key)] or
                row['image_sha256']!=sha(folder/f'review_{key:03d}.jpg')):raise ValueError('Region source/image mismatch')
        metadata['region_embeddings_sha256'][part]=sha(folder/'embeddings.npz')
        metadata['region_manifest_sha256'][part]=sha(manifest_path)
        groups={name:[r['review_id'] for r in rows if r['cat']==name] for name in sorted({r['cat'] for r in rows})}
        # The same chronological reference and query IDs are used for both
        # representations. Each identity needs at least two accepted views.
        groups={name:ids for name,ids in groups.items() if len(ids)>=2}
        references={name:min(ids,key=lambda i:sources[i]['timestamp']) for name,ids in groups.items()}
        for name,ids in groups.items():
            for key in ids:
                if key==references[name]:continue
                gap=abs((datetime.fromisoformat(sources[key]['timestamp'].replace('Z','+00:00'))-datetime.fromisoformat(sources[references[name]]['timestamp'].replace('Z','+00:00'))).total_seconds())/86400
                if gap<14:raise ValueError('Query/reference insufficient date separation')
                for cohort in ('all_eligible','same_recorded_palette'):
                    candidates=list(groups)
                    if cohort=='same_recorded_palette':
                        palette=palettes.get(name.casefold(),())
                        candidates=[n for n in candidates if palette and palettes.get(n.casefold())==palette]
                    if len(candidates)<2:continue
                    for region,lookup in (('whole_cat',whole),(part,regional)):
                        ranking=sorted(candidates,key=lambda n:float(lookup[key]@lookup[references[n]]),reverse=True)
                        retrieval.append(dict(part=part,cohort=cohort,representation=region,review_id=key,cat=name,
                                              reference_id=references[name],reference_date_gap_days=gap,
                                              candidate_count=len(candidates),predicted=ranking[0],correct=ranking[0]==name,
                                              true_rank=ranking.index(name)+1))
        for trait in TRAITS.get(part,()):
            cats=[];y=[];ids_per_cat=[]
            for name in sorted({r['cat'] for r in rows}):
                ids=[r['review_id'] for r in rows if r['cat']==name and observations[r['review_id']].get(trait) is not None]
                values={observations[i][trait] for i in ids}
                if len(values)!=1:continue
                cats.append(name);y.append(values.pop());ids_per_cat.append(ids)
            y=np.array(y,dtype=np.int8);pos,neg=int((y==1).sum()),int((y==0).sum())
            for region,lookup in (('whole_cat',whole),(part,regional)):
                row=dict(part=part,trait=trait,representation=region,positive_cats=pos,negative_cats=neg,
                         status='insufficient labels',cats=cats,photo_ids=ids_per_cat)
                if min(pos,neg)<4:results.append(row);continue
                queries=np.stack([np.mean([lookup[i] for i in ids],axis=0) for ids in ids_per_cat])
                prototypes=queries/np.maximum(np.linalg.norm(queries,axis=1,keepdims=True),1e-12)
                scores=held_cat_scores(prototypes,queries,y);auc=_auc(y,scores)
                rng=np.random.default_rng(20261022);null=[]
                for _ in range(args.permutations):
                    perm=rng.permutation(y);null.append(_auc(perm,held_cat_scores(prototypes,queries,perm)))
                row.update(status='exploratory held-out-cat fit',cav_auc=auc,
                           auc95=_bootstrap_intervals(y,scores,seed=20261022)['auc95'],
                           permutation_p=(1+sum(a>=auc for a in null))/(1+len(null)))
                for j,(name,ids) in enumerate(zip(cats,ids_per_cat)):
                    train=np.arange(len(y))!=j;direction,threshold,scale=_final_cav(prototypes[train],y[train])
                    for key in ids:
                        value=float((lookup[key]@direction-threshold)/scale)
                        held.append(dict(part=part,trait=trait,representation=region,cat=name,review_id=key,
                                         label=int(y[j]),held_out_cat_margin=value))
                direction,threshold,scale=_final_cav(prototypes,y)
                if region==part:probe_rows[part].append((trait,direction,threshold,scale))
                centered=prototypes-prototypes.mean(axis=0);cy=y-y.mean()
                corr=centered.T@cy/np.maximum(np.sqrt(np.square(centered).sum(axis=0)*np.square(cy).sum()),1e-12)
                for d,value in enumerate(corr):maps.append(dict(part=part,trait=trait,representation=region,dimension_1_based=d+1,correlation=float(value)))
                results.append(row)
    p={str(i):r['permutation_p'] for i,r in enumerate(results) if 'permutation_p' in r}
    for key,q in bh_adjust(p).items():results[int(key)]['permutation_bh_q']=q
    summaries=[]
    for part in PARTS:
        for cohort in ('all_eligible','same_recorded_palette'):
            for representation in ('whole_cat',part):
                selected=[r for r in retrieval if r['part']==part and r['cohort']==cohort and r['representation']==representation]
                if not selected:continue
                by_cat=defaultdict(list)
                for r in selected:by_cat[r['cat']].append(r['correct'])
                summaries.append(dict(part=part,cohort=cohort,representation=representation,queries=len(selected),
                                      cats=len(by_cat),top1_count=sum(r['correct'] for r in selected),
                                      cat_macro_top1=float(np.mean([np.mean(v) for v in by_cat.values()]))))
    metadata['limitations']=['Automated landmarks, labels and crop QA remain provisional.',
                             'Curated identity comparisons are not production accuracy; R6 training exposure is unknown.',
                             'Whole and regional methods use identical cohorts and references; no fusion is fitted.',
                             'Named trait labels apply to the full inspected photo; only face/muzzle traits are fitted regionally.',
                             'AP-10K left/right side assignment and mirrored photos are not independently verified.',
                             'Only small cohorts; permutation q values do not remove annotation or selection bias.',
                             'A region association is not proof that it caused the original whole-cat decision.']
    for part,rows in probe_rows.items():
        np.savez_compressed(args.output_dir/(part+'_probes.npz'),trait_names=np.array([r[0] for r in rows]),
                            directions=np.stack([r[1] for r in rows]),thresholds=np.array([r[2] for r in rows]),
                            scales=np.array([r[3] for r in rows]),metadata_json=json.dumps({**metadata,'input_region':part,'research_only':True}))
    (args.output_dir/'report.json').write_text(json.dumps(dict(metadata=metadata,traits=results,retrieval=summaries),indent=2),encoding='utf-8')
    import csv
    for name,rows in [('held_out_scores',held),('dimension_map',maps),('retrieval',retrieval)]:
        if rows:
            with (args.output_dir/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Anatomically aligned appearance research','','## Held-out-cat trait comparisons','',
           '| Part | Trait | Representation | Positive / negative cats | CAV AUC | BH q |','|---|---|---|---:|---:|---:|']
    for r in results:
        metric=f"{r['cav_auc']:.3f} | {r['permutation_bh_q']:.3f}" if 'cav_auc' in r else 'insufficient | —'
        lines.append(f"| {r['part']} | {r['trait']} | {r['representation']} | {r['positive_cats']} / {r['negative_cats']} | {metric} |")
    lines+=['','## Curated retrieval comparison','','| Part | Cohort | Representation | Queries | Cats | Correct | Cat macro top-1 |','|---|---|---|---:|---:|---:|---:|']
    for r in summaries:lines.append(f"| {r['part']} | {r['cohort']} | {r['representation']} | {r['queries']} | {r['cats']} | {r['top1_count']} | {r['cat_macro_top1']:.3f} |")
    lines+=['','## Limits','']+['- '+v for v in metadata['limitations']]
    (args.output_dir/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))


if __name__=='__main__':main()
