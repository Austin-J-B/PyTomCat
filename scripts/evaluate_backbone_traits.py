"""Compare frozen R6 feature stages using existing photo-visible trait labels.

All stages use identical cats/photos and leave-one-cat-out CAV fits. Bootstrap
differences condition on the fitted held-out scores; no discovery or causal
attribution is claimed from this exploratory representation comparison.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from embedding_trait_poc import _auc,_final_cav,_loo_cav_scores
from extract_trait_patch_features import sha
from embedding_trait_discovery import read_profiles
from embedding_trait_poc import _weak_labels

SPACES={'identity_projection':'embeddings','backbone_output':'backbone_features','block11_cls':'intermediate_cls_features'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('features','annotations','manifest','output-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--descriptions',type=Path,required=True)
    args=parser.parse_args()
    with np.load(args.features,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata_json'].item()));ids=[int(i) for i in z['review_ids']]
        matrices={space:z[field].astype(float) for space,field in SPACES.items()}
    if meta['manifest_sha256']!=sha(args.manifest) or meta['production_match_min_cosine']<.9999:
        raise ValueError('Feature production/source mismatch')
    if meta['input_region']!='whole_cat_backbone' or meta['patch_layer']!='block_11':raise ValueError('Unexpected feature stage')
    with args.annotations.open(encoding='utf-8',newline='') as stream:
        annotations={int(r['review_id']):r for r in csv.DictReader(stream)}
    source={r['review_id']:r for r in json.loads(args.manifest.read_text(encoding='utf-8'))}
    if set(ids)!=set(source) or set(annotations)!=set(source):raise ValueError('IDs mismatch')
    active=[i for i,key in enumerate(ids) if annotations[key]['excluded']=='False']
    if len({annotations[ids[i]]['cat'] for i in active})!=len(active):raise ValueError('Require unique cats')
    for key in ids:
        if annotations[key]['cat']!=source[key]['cat']:raise ValueError('Cat source mismatch')
    for name,matrix in matrices.items():
        expected=512 if name=='identity_projection' else 1024
        if matrix.shape!=(len(ids),expected) or not np.isfinite(matrix).all():raise ValueError('Invalid feature matrix')
        norms=np.linalg.norm(matrix,axis=1,keepdims=True)
        if (norms<=1e-12).any():raise ValueError('Zero feature')
        matrices[name]=matrix/norms
    fields=list(next(iter(annotations.values())).keys())
    # The original photo-label columns precede the independent reviewer fields.
    traits=fields[fields.index('asymmetric_face'):fields.index('reviewer_white_muzzle')]
    palettes={}
    for name,profile in read_profiles(args.descriptions).items():
        labels=_weak_labels(profile['Physical Description'])
        palettes[name]=tuple(c for c in ('gray','white','black','brown','orange') if labels[c]==1)
    results=[];held=[];coordinate_rows=[];secondary_rows=[];probes={space:[] for space in SPACES}
    for trait in traits:
        selected=[i for i in active if annotations[ids[i]].get(trait) in ('0','1')]
        y=np.array([int(annotations[ids[i]][trait]) for i in selected],dtype=np.int8)
        positive,negative=int((y==1).sum()),int((y==0).sum())
        if min(positive,negative)<4:
            results.append(dict(trait=trait,status='insufficient labels',positive=positive,negative=negative));continue
        scores={space:_loo_cav_scores(matrix[selected],y) for space,matrix in matrices.items()}
        auc={space:_auc(y,score) for space,score in scores.items()}
        pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0);rng=np.random.default_rng(20261022)
        samples={space:[] for space in SPACES}
        for _ in range(args.bootstrap):
            index=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
            for space,score in scores.items():samples[space].append(_auc(y[index],score[index]))
        for space,matrix in matrices.items():
            values=np.array(samples[space]);baseline=np.array(samples['identity_projection'])
            row=dict(trait=trait,status='exploratory held-out-cat fit',feature_space=space,dimensions=matrix.shape[1],
                     positive=positive,negative=negative,cav_auc=auc[space],auc95=np.quantile(values,[.025,.975]).tolist(),
                     delta_vs_projection=auc[space]-auc['identity_projection'],
                     paired_delta95=np.quantile(values-baseline,[.025,.975]).tolist())
            strata={}
            for j,i in enumerate(selected):
                palette=palettes.get(annotations[ids[i]]['cat'].casefold(),())
                if palette:strata.setdefault(palette,[]).append(j)
            usable=[np.array(index) for index in strata.values() if min(int((y[index]==1).sum()),int((y[index]==0).sum()))>=2]
            pairs=[int((y[index]==1).sum()*(y[index]==0).sum()) for index in usable]
            row['within_recorded_palette']={'auc':sum(_auc(y[index],scores[space][index])*weight for index,weight in zip(usable,pairs))/sum(pairs) if pairs else None,
                                            'strata':len(usable),'cats':sum(len(index) for index in usable),'positive_negative_pairs':sum(pairs)}
            stripe=np.array([j for j,i in enumerate(selected) if annotations[ids[i]]['fine_body_stripes']=='1'],dtype=int)
            stripe_pos=int((y[stripe]==1).sum());stripe_neg=int((y[stripe]==0).sum())
            row['within_striped_photos']={'auc':_auc(y[stripe],scores[space][stripe]) if min(stripe_pos,stripe_neg)>=4 else None,
                                          'positive':stripe_pos,'negative':stripe_neg}
            reviewer=[i for i in active if annotations[ids[i]].get('reviewer_'+trait) in ('0','1')]
            ry=np.array([int(annotations[ids[i]]['reviewer_'+trait]) for i in reviewer],dtype=np.int8)
            row['secondary_annotation_sensitivity']={'positive':int((ry==1).sum()),'negative':int((ry==0).sum()),'auc':None}
            if min(int((ry==1).sum()),int((ry==0).sum()))>=4:
                rs=[]
                for i,label in zip(reviewer,ry):
                    train=np.array([j!=i for j in selected])
                    direction,threshold,scale=_final_cav(matrix[np.array(selected)[train]],y[train])
                    margin=float((matrix[i]@direction-threshold)/scale);rs.append(margin)
                    secondary_rows.append(dict(trait=trait,feature_space=space,review_id=ids[i],label=int(label),held_out_cat_margin=margin))
                row['secondary_annotation_sensitivity']['auc']=_auc(ry,np.array(rs))
            results.append(row)
            for i,label,margin in zip(selected,y,scores[space]):
                held.append(dict(trait=trait,feature_space=space,review_id=ids[i],cat=annotations[ids[i]]['cat'],
                                 label=int(label),held_out_cat_margin=float(margin)))
            x=matrix[selected];centered=x-x.mean(axis=0);cy=y-y.mean()
            r=centered.T@cy/np.maximum(np.sqrt(np.square(centered).sum(axis=0)*np.square(cy).sum()),1e-12)
            for j,value in enumerate(r):coordinate_rows.append(dict(trait=trait,feature_space=space,dimension_1_based=j+1,correlation=float(value)))
            probes[space].append((trait,*_final_cav(x,y)))
        print(trait,positive,negative,{k:round(v,3) for k,v in auc.items()},flush=True)
    metadata=dict(features_sha256=sha(args.features),annotations_sha256=sha(args.annotations),
                  descriptions_sha256=sha(args.descriptions),
                  manifest_sha256=sha(args.manifest),encoder_revision=meta['encoder_revision'],weight_sha256=meta['weight_sha256'],
                  production_match_min_cosine=meta['production_match_min_cosine'],bootstrap=args.bootstrap,
                  input_region='whole_cat',cats=len(active),validated=False,
                  limitations=['Existing automated visual labels remain uncertain and are not independent ground truth.',
                               'Bootstrap intervals condition on fitted held-out scores, not complete training resamples.',
                               'Intervals are unadjusted for the full comparison family; no confirmed discoveries are claimed.',
                               'One selected photo per cat; new-stage cross-photo generalization is not established.',
                               '1024-D backbone/intermediate features are not the 512-D identity embedding.',
                               'Coordinate correlations are descriptive, not individual axis significance tests.',
                               'Recorded palette matching is incomplete and may not control all color or pattern differences.',
                               'Secondary automated annotation sensitivity is not independent certified ground truth.',
                               'No deployment, encoder retraining, or causal explanation.'])
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for space,rows in probes.items():
        np.savez_compressed(args.output_dir/(space+'_probes.npz'),trait_names=np.array([r[0] for r in rows]),
                            directions=np.stack([r[1] for r in rows]),thresholds=np.array([r[2] for r in rows]),
                            scales=np.array([r[3] for r in rows]),metadata_json=json.dumps({**metadata,'feature_space':space,'research_only':True}))
    (args.output_dir/'report.json').write_text(json.dumps(dict(metadata=metadata,traits=results),indent=2),encoding='utf-8')
    for name,rows in [('held_out_scores',held),('coordinate_map',coordinate_rows),('secondary_review_scores',secondary_rows)]:
        if not rows:continue
        with (args.output_dir/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# R6 feature-stage comparison','','Exploratory; same inspected photos and leave-one-cat-out fits. Unadjusted uncertainty ranges.','',
           '| Trait | Positive / negative | 512-D identity CAV AUC | 1024-D backbone CAV AUC | Block 12 class token CAV AUC |','|---|---:|---:|---:|---:|']
    for trait in traits:
        rows=[r for r in results if r['trait']==trait]
        if rows[0]['status']=='insufficient labels':continue
        values={r['feature_space']:r for r in rows}
        lines.append(f"| {trait} | {rows[0]['positive']} / {rows[0]['negative']} | "+' | '.join(f"{values[s]['cav_auc']:.3f}" for s in SPACES)+' |')
    lines+=['','## Limits','']+['- '+v for v in metadata['limitations']]
    (args.output_dir/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
