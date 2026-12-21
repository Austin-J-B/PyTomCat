"""Post hoc scene diagnostic holding out complete cat identities.

Uses fixed pretrained features and the same fixed head fit. No fusion tuning
or new deployment policy. Unsupported held-out areas are explicitly excluded
from scene-label agreement, not silently counted as known classes.
"""
from __future__ import annotations

from collections import Counter,defaultdict
import hashlib
from pathlib import Path

import numpy as np

from diagnose_seasonal_location_context import auc
from evaluate_location_context import read_json,sha,write_json
from study_seasonal_location_context import balanced_weights,fit_head,logits,softmax


def main():
    import torch
    torch.set_num_threads(4)
    root=Path('cache/location_context/seasonal_20261116')
    plan=read_json(root/'plan.json');photos={x['serial']:x for x in plan['photos']}
    with np.load(root/'features.npz')as f:
        serials=f['serials'].astype(int);features={k:f[k].astype(float)for k in ['background','geometry']};hashes=f['dhashes']
    items=[photos[sn]for sn in serials]
    cats=sorted({cat for item in items if item['primary']for cat in item['cats']})
    fold_by_cat={cat:int(hashlib.sha256(cat.encode()).hexdigest()[:8],16)%5 for cat in cats}
    parent=list(range(len(items)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i in range(len(items)):
        for j in range(i):
            if(int(hashes[i])^int(hashes[j])).bit_count()<=4:
                a,b=find(i),find(j)
                if a!=b:parent[a]=b
    records=[]
    for fold in range(5):
        held={cat for cat,f in fold_by_cat.items()if f==fold}
        train=[i for i,item in enumerate(items)if item['primary']and not(set(item['cats'])&held)]
        test=[i for i,item in enumerate(items)if item['primary']and item['cats']and set(item['cats']).issubset(held)]
        train_groups={find(i)for i in train};test=[i for i in test if find(i)not in train_groups]
        counts=Counter(items[i]['weak_area']for i in train)
        areas=sorted(area for area,count in counts.items()if area and count>=4)
        train=[i for i in train if items[i]['weak_area']in areas]
        supported=[i for i in test if items[i]['weak_area']in areas]
        if not train or not supported:continue
        assert not({cat for i in train for cat in items[i]['cats']}&{cat for i in supported for cat in items[i]['cats']})
        out=dict(fold=fold,training_photos=len(train),test_photos=len(test),supported_test_photos=len(supported),
                 heldout_cats=len(held),evaluated_cats=len({cat for i in supported for cat in items[i]['cats']}),
                 unsupported_areas=dict(Counter(items[i]['weak_area']for i in test if items[i]['weak_area']not in areas)),
                 area_counts=dict(Counter(items[i]['weak_area']for i in train)),models={})
        for kind in ['background','geometry']:
            head=fit_head(features[kind][train],[areas.index(items[i]['weak_area'])for i in train],balanced_weights([items[i]for i in train]))
            probs=softmax(logits(features[kind][supported],head),1.)
            truth=np.asarray([areas.index(items[i]['weak_area'])for i in supported]);pred=np.argmax(probs,axis=1)
            correct=pred==truth
            model=dict(weak_area_agreement=float(correct.mean()),
                       area_macro_agreement=float(np.mean([correct[truth==k].mean()for k in sorted(set(truth))])),
                       correct=int(correct.sum()),photos=len(supported))
            if 'Lot 50'in areas:
                labels=truth==areas.index('Lot 50');value,pairs=auc(labels,probs[:,areas.index('Lot 50')])
                model.update(lot50_vs_rest_auc=value,lot50_pairs=pairs)
            out['models'][kind]=model
        records.append(out)
    pooled={}
    for kind in ['background','geometry']:
        photos_count=sum(row['models'][kind]['photos']for row in records)
        pairs=sum(row['models'][kind].get('lot50_pairs',0)for row in records)
        pooled[kind]=dict(photos=photos_count,weak_area_agreement=sum(row['models'][kind]['correct']for row in records)/photos_count,
                         within_fold_pair_weighted_lot50_auc=sum(row['models'][kind].get('lot50_pairs',0)*(row['models'][kind].get('lot50_vs_rest_auc')or 0)for row in records)/pairs if pairs else None)
    result=dict(post_hoc=True,purpose='Can background features predict recorded areas for entirely unseen cat identities?',
                plan_sha256=sha(root/'plan.json'),features_sha256=sha(root/'features.npz'),
                folds=records,pooled=pooled,
                limitations=['This identity-held-out diagnostic mixes dates and is separate from the chronological seasonal tests.',
                 'Labels remain resident-profile weak labels, not verified photo-location truth.',
                 'Mask-only geometry can encode photographic framing, not necessarily cat identity.',
                 'No head or fusion setting was selected from these diagnostic outcomes.'])
    write_json(root/'identity_shortcut_audit.json',result)
    print(__import__('json').dumps({'pooled':pooled,'fold_counts':[{k:row[k]for k in ['fold','training_photos','supported_test_photos','evaluated_cats']}for row in records]},indent=2))


if __name__=='__main__':main()
