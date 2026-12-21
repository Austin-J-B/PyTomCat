"""Post hoc fixed-cap diagnostics; never select a new deployment setting.

Reuses saved heads and features without refitting. Primary seasonal selection
remains unchanged. Tests negative location evidence and reports every fixed
threshold rather than choosing the best result on test.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from evaluate_location_context import load_snapshot,read_json,write_csv,write_json,sha
from study_seasonal_location_context import evidence,logits,softmax


def auc(labels,scores):
    positive=scores[labels];negative=scores[~labels]
    if not len(positive)or not len(negative):return None,0
    delta=positive[:,None]-negative[None,:]
    return float(np.mean((delta>0)+.5*(delta==0))),int(delta.size)


def main():
    import csv
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('cache/location_context/seasonal_20261116'))
    args=parser.parse_args();work=args.work
    plan=read_json(work/'plan.json');primary=read_json(work/'report.json')
    rows=list(csv.DictReader((work/'per_query.csv').open(encoding='utf-8',newline='')))
    _,_,_,_,_,emb,_=load_snapshot(Path(plan['snapshot_directory']))
    with np.load(work/'features.npz')as f:
        feature_index={int(sn):i for i,sn in enumerate(f['serials'])}
        features={k:f[k].astype(float)for k in ['background','geometry']}
    record_index={(row['serial'],row['crop']):row['index']for row in plan['gallery_rows']}
    members=plan['membership'];all_details=[];binary=[];baseline_counts=Counter()
    outcomes=defaultdict(Counter)
    def increment(counts,true,pred):
        actual=set(members.get(true,[]));guessed=set(members.get(pred,[]));wrong=true!=pred
        counts['queries']+=1;counts['correct']+=int(not wrong)
        counts['false_lot50_identity_on_other_cat']+=int(wrong and 'Lot 50'not in actual and 'Lot 50'in guessed)
        church='Bookstore / First Baptist Church'
        counts['false_church_identity_on_other_cat']+=int(wrong and church not in actual and church in guessed)
        counts['within_church_identity_errors']+=int(wrong and church in actual and church in guessed)
    for fold in primary['folds']:
        name=fold['fold'];subset=[row for row in rows if row['fold']==name]
        if not subset:continue
        refs=[row for row in plan['gallery_rows']if row['date']<=fold['train_end']]
        candidates=sorted({row['cat']for row in refs});candidate_members=[members.get(cat,[])for cat in candidates]
        sx=emb[[record_index[(int(row['serial']),int(row['crop']))]for row in subset]]@emb[[r['index']for r in refs]].T
        base=np.stack([sx[:,[i for i,row in enumerate(refs)if row['cat']==cat]].max(axis=1)for cat in candidates],axis=1)
        truth=[row['cat']for row in subset]
        base_names=[candidates[int(i)]for i in np.argmax(base,axis=1)]
        assert base_names==[row['appearance_top1']for row in subset]
        for actual,pred in zip(truth,base_names):increment(baseline_counts,actual,pred)
        for kind in ['background','geometry']:
            with np.load(work/'heads'/f'{name}_{kind}.npz')as data:
                head={k:data[k]for k in ['mean','scale','weight','bias']}
                areas=data['areas'].tolist();temperature=float(data['temperature'])
            probs=softmax(logits(features[kind][[feature_index[int(row['serial'])]for row in subset]],head),temperature)
            if 'Lot 50'in areas:
                # One score per photo, so group photos do not count twice.
                chosen={}
                for i,row in enumerate(subset):chosen.setdefault(int(row['serial']),i)
                indices=list(chosen.values())
                labels=np.asarray(['Lot 50'in members.get(subset[i]['cat'],[])for i in indices])
                value,pairs=auc(labels,probs[indices,areas.index('Lot 50')])
                binary.append(dict(fold=name,model=kind,photos=len(indices),lot50_positive=int(labels.sum()),
                                   non_lot50=int((~labels).sum()),within_fold_auc=value,comparable_pairs=pairs))
            for mode in (['positive','signed']if kind=='background'else['signed']):
                for threshold in [0.,.5,.7]:
                    key=f'{kind}_{mode}_cap006_threshold{threshold:g}'
                    delta=.06*evidence(probs,areas,candidate_members,mode,threshold)
                    predictions=np.argmax(base+delta,axis=1)
                    for i,(row,pred)in enumerate(zip(subset,predictions)):
                        actual=row['cat'];pred=candidates[int(pred)];before=base_names[i]
                        increment(outcomes[key],actual,pred)
                        outcomes[key]['corrections']+=int(before!=actual and pred==actual)
                        outcomes[key]['regressions']+=int(before==actual and pred!=actual)
                        outcomes[key]['changed_predictions']+=int(before!=pred)
                        if before!=pred:
                            all_details.append(dict(setting=key,fold=name,serial=row['serial'],crop=row['crop'],
                               cat=actual,appearance_top1=before,fixed_cap_top1=pred,
                               predicted_area=areas[int(np.argmax(probs[i]))],confidence=float(probs[i].max()),
                               correction=int(before!=actual and pred==actual),regression=int(before==actual and pred!=actual)))
    aggregate=[]
    for kind in ['background','geometry']:
        supported=[r for r in binary if r['model']==kind and r['within_fold_auc']is not None]
        pairs=sum(r['comparable_pairs']for r in supported)
        aggregate.append(dict(model=kind,within_fold_pair_weighted_lot50_auc=
                              sum(r['within_fold_auc']*r['comparable_pairs']for r in supported)/pairs if pairs else None,
                              comparable_pairs=pairs,folds=len(supported)))
    result=dict(post_hoc=True,purpose='Fixed .06 cap sensitivity and negative Lot 50 evidence; no settings selected from these results.',
                primary_report_sha256=sha(work/'report.json'),baseline=dict(baseline_counts),
                fixed_cap_settings={key:dict(value,top1=value['correct']/value['queries'])for key,value in outcomes.items()},
                lot50_binary=aggregate,lot50_binary_by_fold=binary,
                limitations=['Scene labels are current resident areas rather than independently verified capture locations.',
                 'AUC is calculated within each seasonal fold; raw scores from separately calibrated folds are not pooled.',
                 'Fixed-cap results are post hoc diagnostics, not fresh test evidence for a chosen policy.'])
    write_json(work/'fixed_cap_diagnostics.json',result)
    write_csv(work/'fixed_cap_changed_cases.csv',all_details)
    print(__import__('json').dumps(result,indent=2))


if __name__=='__main__':main()
