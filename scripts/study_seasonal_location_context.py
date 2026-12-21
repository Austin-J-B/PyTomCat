"""Train separate lightweight masked-background classifiers across seasons.

Research only. Read current production snapshots and preserve the original
November experiment. No application imports, deployment, or active-gallery edits.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from evaluate_location_context import (
    all_source_tokens, canonical, load_snapshot, mask_background, metrics,
    paired_summary, photo_annotation, read_json, serial, sha, weak_area, write_csv, write_json,
)


FOLDS = [
    ('spring_2025','2025-02-28','2025-03-15','2025-03-31','2025-04-15','2025-05-31'),
    ('summer_2025','2025-04-30','2025-05-15','2025-05-31','2025-06-15','2025-08-31'),
    ('fall_2025','2025-07-31','2025-08-15','2025-08-31','2025-09-15','2025-11-30'),
    ('winter_2025_26','2025-09-30','2025-10-15','2025-11-30','2025-12-15','2026-02-28'),
    ('spring_2026','2025-12-31','2026-01-15','2026-02-28','2026-03-15','2026-05-31'),
    ('late_2026','2026-04-30','2026-05-15','2026-05-31','2026-08-01','2026-11-15'),
]
AREA_MERGES = {'Mary Kay Apartments':'Mary Kay / Zen Gardens','Zen Gardens Apartments':'Mary Kay / Zen Gardens'}
CAPS = [0.,.01,.02,.04,.06]
THRESHOLDS = [0.,.5,.7]


def merged_membership(raw):
    return {cat:sorted({AREA_MERGES.get(area,area)for area in areas})for cat,areas in raw.items()}


def date_part(date, fold):
    _,end,ds,de,ts,te=fold
    if '2025-01-01'<=date<=end:return 'train'
    if ds<=date<=de:return 'development'
    if ts<=date<=te:return 'test'
    return 'unused'


def balanced_select(pool, limit):
    groups=defaultdict(list)
    for item in sorted(pool,key=lambda x:hashlib.sha256(str(x['serial']).encode()).hexdigest()):
        groups[tuple(sorted(set(item['cats'])))].append(item)
    chosen=[];used_dates=set()
    while len(chosen)<limit and any(groups.values()):
        for cats in sorted(groups):
            if not groups[cats]or len(chosen)>=limit:continue
            best=next((i for i,item in enumerate(groups[cats])if item['date']not in used_dates),0)
            item=groups[cats].pop(best);chosen.append(item);used_dates.add(item['date'])
    return chosen


def prepare(args):
    args.work.mkdir(parents=True,exist_ok=True)
    manifest,photos,by_sn,members,locations,emb,meta=load_snapshot(args.snapshot)
    members=merged_membership(members)
    index={serial(Path(x['name']).stem):x['name']for x in read_json(args.snapshot/'photo_file_index.json')
           if Path(x['name']).stem.casefold().startswith('sn')}
    valid=[];excluded=Counter(manifest['_metadata_audit']);seen=set()
    for i,record in enumerate(meta['records']):
        if record.get('source')!='photo_metadata':continue
        sn,crop=int(record.get('serial')or 0),int(record.get('crop')or 0)
        photo=by_sn.get(sn)
        if photo is None:excluded['gallery_source_missing_or_conflicting']+=1;continue
        boxes,cats=photo_annotation(photo)
        if not 0<crop<=len(cats)or cats[crop-1]!=canonical(record['cat_name']):
            excluded['annotation_gallery_disagreement']+=1;continue
        if(sn,crop)in seen:excluded['repeated_gallery_source_crop']+=1;continue
        seen.add((sn,crop))
        date=photo['Timestamp'][:10]
        if date<'2025-01-01':continue
        valid.append(dict(index=i,serial=sn,crop=crop,cat=cats[crop-1],date=date))
    rows_by_photo=defaultdict(list)
    for row in valid:rows_by_photo[row['serial']].append(row)
    pool=defaultdict(list);all_items={}
    for sn,rows in rows_by_photo.items():
        if sn not in index:continue
        photo=by_sn[sn];boxes,cats=photo_annotation(photo)
        scene_cats=[c for c in cats if c not in {'rejected','needsreview','needs review','notacat','not a cat','0. notacat',''}]
        area=weak_area(scene_cats,members)
        date=photo['Timestamp'][:10]
        item=dict(serial=sn,cats=scene_cats,boxes=boxes,weak_area=area,date=date,month=date[:7],
                  part='seasonal',source_name=index[sn],primary=False)
        all_items[sn]=item
        if area:pool[(area,date[:7])].append(item)
    selected={}
    for _,items in sorted(pool.items()):
        for item in balanced_select(items,8):selected[item['serial']]=dict(item,primary=True)
    old=read_json(args.previous_work/'plan.json')
    for prior in old['photos']:
        sn=prior['serial']
        if prior['part']!='reference'and sn in all_items and sn not in selected:selected[sn]=all_items[sn]
    plan=dict(snapshot_directory=str(args.snapshot),snapshot_manifest_sha256=sha(args.snapshot/'snapshot_manifest.json'),
              production_capture_utc=manifest['captured_at_utc'],gallery=manifest['resolved_gallery'],
              gallery_sha256=sha(args.snapshot/manifest['resolved_gallery']),gallery_crops=len(emb),
              gallery_cats=len(meta['class_to_idx']),area_merges=AREA_MERGES,membership=members,
              raw_locations=locations,gallery_rows=valid,excluded=dict(excluded),
              photos=sorted(selected.values(),key=lambda x:x['serial']),
              folds=[dict(zip(['name','train_end','development_start','development_end','test_start','test_end'],fold))for fold in FOLDS])
    write_json(args.work/'plan.json',plan)
    print(json.dumps({'primary_photos':sum(p['primary']for p in selected.values()),'total_photos':len(selected),
                      'primary_by_month':dict(sorted(Counter(p['month']for p in selected.values()if p['primary']).items())),
                      'primary_by_area':dict(Counter(p['weak_area']for p in selected.values()if p['primary'])),
                      'gallery_rows':len(valid),'area_merges':AREA_MERGES},indent=2))


def geometry_image(image,boxes):
    from PIL import Image
    return mask_background(Image.new('RGB',image.size,(210,210,210)),boxes)[0]


def dhash(image):
    from PIL import Image
    grid=np.asarray(image.convert('L').resize((9,8),Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(grid[:,1:]>grid[:,:-1]).tobytes(),'big')


def extract(args):
    import torch
    import torchvision
    from PIL import Image
    from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
    from torchvision.transforms import Compose,Resize,ToTensor,Normalize
    started=time.monotonic();plan=read_json(args.work/'plan.json')
    photo_audit=read_json(args.work/'photos/photo_manifest.json')
    if photo_audit['plan_sha256']!=sha(args.work/'plan.json'):raise ValueError('Photos do not match selection plan')
    torch.manual_seed(20261115)
    weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model=mobilenet_v3_small(weights=weights)
    trunk=torch.nn.Sequential(model.features,model.avgpool,torch.nn.Flatten(1)).to(args.device).eval()
    prep=Compose([Resize((224,224)),ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])])
    serials=[];background=[];geometry=[];fractions=[];hashes=[];skipped=Counter();batch=[];keys=[]
    masked=args.work/'masked_scenes';masked.mkdir(exist_ok=True)
    def flush():
        if not batch:return
        with torch.inference_mode():features=trunk(torch.stack(batch).to(args.device)).float().cpu().numpy()
        features/=np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-12)
        for i,key in enumerate(keys):
            background.append(features[2*i]);geometry.append(features[2*i+1]);serials.append(key)
        batch.clear();keys.clear()
    for item in plan['photos']:
        sn=item['serial'];path=args.work/'photos'/f'sn{sn:05d}.jpg'
        if sha(path)!=photo_audit['files'][str(sn)]['research_sha256']:raise ValueError('Photo hash mismatch')
        with Image.open(path)as im:
            im=im.convert('RGB');scene,fraction=mask_background(im,item['boxes'])
            if fraction<.2:skipped['less_than_20_percent_background']+=1;continue
            scene.save(masked/f'sn{sn:05d}.jpg',quality=90)
            batch.extend([prep(scene),prep(geometry_image(im,item['boxes']))]);keys.append(sn)
            fractions.append(fraction);hashes.append(dhash(im))
        if len(batch)>=64:
            flush()
            if len(serials)%128==0:print(f'Encoded {len(serials)} scenes and geometry controls in {time.monotonic()-started:.1f}s',flush=True)
    flush()
    model_path=args.work/'mobilenet_scene_backbone.pt'
    torch.save(trunk.cpu().state_dict(),model_path)
    metadata=dict(plan_sha256=sha(args.work/'plan.json'),model='torchvision MobileNetV3 Small IMAGENET1K_V1 frozen features',
                  weights_url=weights.url,torch_version=torch.__version__,torchvision_version=torchvision.__version__,
                  backbone_sha256=sha(model_path),backbone_parameters=sum(p.numel()for p in trunk.parameters()),
                  dimensions=576,image_size=224,skipped=dict(skipped),elapsed_seconds=time.monotonic()-started,
                  feature_scope='all annotated boxes expanded 10 percent per side; ImageNet mean fill',
                  control_scope='uniform image background with identical rectangle masks; no real scene pixels')
    np.savez_compressed(args.work/'features.npz',serials=np.asarray(serials),background=np.asarray(background),
                        geometry=np.asarray(geometry),background_fraction=np.asarray(fractions),
                        dhashes=np.asarray(hashes,dtype=np.uint64),metadata_json=json.dumps(metadata))
    print(json.dumps(metadata,indent=2),flush=True)


def balanced_weights(items):
    counts=Counter((x['weak_area'],x['month'])for x in items)
    months=Counter(area for area,month in counts)
    values=np.asarray([1/(counts[(x['weak_area'],x['month'])]*months[x['weak_area']])for x in items],dtype=np.float64)
    return values/values.sum()


def fit_head(features,labels,sample_weights):
    import torch
    mean=features.mean(axis=0);scale=np.maximum(features.std(axis=0),.02)
    x=torch.tensor((features-mean)/scale,dtype=torch.float64)
    y=torch.tensor(labels,dtype=torch.long);sw=torch.tensor(sample_weights,dtype=torch.float64)
    count=int(max(labels))+1
    weight=torch.zeros((count,x.shape[1]),dtype=torch.float64,requires_grad=True)
    bias=torch.zeros(count,dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([weight,bias],lr=1.,max_iter=200,tolerance_grad=1e-8,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss=(torch.nn.functional.cross_entropy(x@weight.T+bias,y,reduction='none')*sw).sum()+.01*weight.square().sum()
        loss.backward();return loss
    optimizer.step(closure)
    return dict(mean=mean,scale=scale,weight=weight.detach().numpy(),bias=bias.detach().numpy())


def logits(features,head):return ((features-head['mean'])/head['scale'])@head['weight'].T+head['bias']


def softmax(values,temperature):
    z=values/temperature;z-=z.max(axis=1,keepdims=True)
    ex=np.exp(z);return ex/ex.sum(axis=1,keepdims=True)


def choose_temperature(values,labels,items):
    if not len(labels):return 1.
    weights=balanced_weights(items)
    return min([.5,1.,2.,4.],key=lambda t:(float((-np.log(np.maximum(softmax(values,t)[np.arange(len(labels)),labels],1e-12))*weights).sum()),abs(t-1)))


def evidence(probabilities,areas,candidate_members,mode,threshold):
    confidence=probabilities.max(axis=1)
    result=np.zeros((len(probabilities),len(candidate_members)))
    area_to_idx={area:i for i,area in enumerate(areas)}
    for j,locations in enumerate(candidate_members):
        indices=[area_to_idx[area]for area in locations if area in area_to_idx]
        if not indices:continue
        if mode=='positive':
            strongest=np.argmax(probabilities,axis=1)
            result[:,j]=confidence*np.isin(strongest,indices)
        else:
            support=probabilities[:,indices].max(axis=1)
            result[:,j]=.5*np.clip(np.log(np.maximum(support,1e-8)*len(areas))/np.log(10),-1,1)
    result[confidence<threshold]=0
    return result


def run(args):
    import torch
    torch.set_num_threads(4)
    started=time.monotonic();plan=read_json(args.work/'plan.json')
    snapshot=Path(plan['snapshot_directory'])
    _,_,by_sn,_,_,emb,_=load_snapshot(snapshot)
    with np.load(args.work/'features.npz')as f:
        serials=f['serials'].astype(int);features={k:f[k].astype(float)for k in ['background','geometry']}
        image_hashes=f['dhashes'];feature_meta=json.loads(str(f['metadata_json'].item()))
    if feature_meta['plan_sha256']!=sha(args.work/'plan.json'):raise ValueError('Stale features')
    selected={x['serial']:x for x in plan['photos']}
    items=[selected[sn]for sn in serials];idx_by_sn={int(sn):i for i,sn in enumerate(serials)}
    original_hashes=read_json(args.work/'photos/photo_manifest.json')['files']
    # Group selected exact/perceptual duplicates without consulting their labels.
    parent=list(range(len(items)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    duplicate_pairs=0
    for i in range(len(items)):
        for j in range(i):
            exact=original_hashes[str(items[i]['serial'])]['original_sha256']==original_hashes[str(items[j]['serial'])]['original_sha256']
            if exact or (int(image_hashes[i])^int(image_hashes[j])).bit_count()<=4:
                a,b=find(i),find(j)
                if a!=b:parent[a]=b;duplicate_pairs+=1
    reports=[];paired=[];models=args.work/'heads';models.mkdir(exist_ok=True)
    for fold in FOLDS:
        name,end,ds,de,ts,te=fold
        parts=[date_part(x['date'],fold)for x in items]
        groups=defaultdict(set)
        for i,part in enumerate(parts):
            if part!='unused'and items[i]['primary']:groups[find(i)].add(part)
        bad={group for group,values in groups.items()if len(values)>1}
        train=[i for i,x in enumerate(items)if x['primary']and parts[i]=='train'and find(i)not in bad and x['weak_area']]
        area_counts=Counter(items[i]['weak_area']for i in train)
        areas=sorted(area for area,count in area_counts.items()if count>=4)
        train=[i for i in train if items[i]['weak_area']in areas]
        development=[i for i,x in enumerate(items)if x['primary']and parts[i]=='development'and find(i)not in bad]
        test=[i for i,x in enumerate(items)if x['primary']and parts[i]=='test'and find(i)not in bad]
        if len(areas)<2 or not development or not test:
            reports.append(dict(fold=name,status='insufficient split support'));continue
        refs=[row for row in plan['gallery_rows']if row['date']<=end]
        reference_tokens=set().union(*(all_source_tokens(by_sn[row['serial']])for row in refs))
        dev_tokens=set().union(*(all_source_tokens(by_sn[items[i]['serial']])for i in development))
        candidates=sorted({row['cat']for row in refs});candidate_members=[plan['membership'].get(cat,[])for cat in candidates]
        ref_emb=emb[[row['index']for row in refs]]
        ref_cat_indices={cat:np.asarray([i for i,row in enumerate(refs)if row['cat']==cat])for cat in candidates}
        query=[];excluded=Counter()
        for row in plan['gallery_rows']:
            sn=row['serial'];ix=idx_by_sn.get(sn)
            if ix is None or ix not in set(development+test):continue
            part=parts[ix]
            if row['cat']not in candidates:excluded[part+'_cat_missing_reference']+=1;continue
            tokens=all_source_tokens(by_sn[sn])
            if tokens&reference_tokens or(part=='test'and tokens&dev_tokens):excluded[part+'_source_overlap']+=1;continue
            query.append(dict(row,part=part,feature_index=ix))
        if not query:continue
        similarities=emb[[row['index']for row in query]]@ref_emb.T
        suspected=similarities.max(axis=1)>=.9999
        excluded['suspected_duplicate_cosine_0.9999']=int(suspected.sum())
        query=[row for row,drop in zip(query,suspected)if not drop];similarities=similarities[~suspected]
        base=np.stack([similarities[:,ref_cat_indices[cat]].max(axis=1)for cat in candidates],axis=1).astype(float)
        truth=np.asarray([candidates.index(row['cat'])for row in query]);cats=np.asarray([row['cat']for row in query])
        dev=np.asarray([row['part']=='development'for row in query]);test_mask=~dev
        if not dev.any()or not test_mask.any():continue
        bm,bo,_=metrics(base[test_mask],truth[test_mask],cats[test_mask].tolist())
        report=dict(fold=name,train_end=end,development=[ds,de],test=[ts,te],training_scenes=len(train),
                    development_scenes=len(development),test_scenes=len(test),area_counts=dict(Counter(items[i]['weak_area']for i in train)),
                    identity_reference_crops=len(refs),identity_candidates=len(candidates),excluded=dict(excluded),
                    duplicate_groups_crossing_partitions=len(bad),arms={'appearance_only':bm},scene={})
        predictions={};probability_by_model={};settings={}
        for kind in ['background','geometry']:
            head=fit_head(features[kind][train],[areas.index(items[i]['weak_area'])for i in train],balanced_weights([items[i]for i in train]))
            calibration=[i for i in development if items[i]['weak_area']in areas]
            t=choose_temperature(logits(features[kind][calibration],head),np.asarray([areas.index(items[i]['weak_area'])for i in calibration]),[items[i]for i in calibration])
            all_prob=softmax(logits(features[kind],head),t)
            probability_by_model[kind]=all_prob
            np.savez_compressed(models/f'{name}_{kind}.npz',**head,areas=np.asarray(areas),temperature=t)
            for part,indices in [('development',development),('test',test)]:
                supported=[i for i in indices if items[i]['weak_area']in areas]
                predicted=[areas[int(np.argmax(all_prob[i]))]for i in supported]
                correct=np.asarray([pred==items[i]['weak_area']for pred,i in zip(predicted,supported)])
                report['scene'][kind+'_'+part]=dict(total_photos=len(indices),supported_photos=len(supported),
                    weak_area_agreement=float(correct.mean())if len(correct)else None,
                    area_macro_agreement=float(np.mean([correct[np.asarray([items[i]['weak_area']for i in supported])==area].mean()for area in sorted({items[i]['weak_area']for i in supported})]))if len(correct)else None)
            probs=all_prob[[row['feature_index']for row in query]]
            modes=['positive','signed']if kind=='background'else['signed']
            for mode in modes:
                key=kind+'_'+mode;choices=[]
                for threshold in THRESHOLDS:
                    hint=evidence(probs,areas,candidate_members,mode,threshold)
                    for cap in CAPS:
                        mm,_,_=metrics((base+cap*hint)[dev],truth[dev],cats[dev].tolist())
                        choices.append((mm['cat_macro_top1'],mm['top1'],-cap,threshold,cap))
                best=max(choices);threshold,cap=best[-2:]
                scores=base+cap*evidence(probs,areas,candidate_members,mode,threshold)
                mm,order,_=metrics(scores[test_mask],truth[test_mask],cats[test_mask].tolist())
                report['arms'][key]={**mm,**paired_summary(bo,order,truth[test_mask],cats[test_mask].tolist()),
                                     'selected_cap':cap,'selected_threshold':threshold,'selected_temperature':t}
                predictions[key]=np.argmax(scores,axis=1);settings[key]=dict(cap=cap,threshold=threshold,temperature=t)
        for i,row in enumerate(query):
            if row['part']!='test':continue
            out=dict(fold=name,serial=row['serial'],crop=row['crop'],date=row['date'],cat=row['cat'],
                     recorded_areas=' | '.join(plan['membership'].get(row['cat'],[])),appearance_top1=candidates[int(np.argmax(base[i]))],
                     appearance_correct=int(np.argmax(base[i])==truth[i]),weak_area=items[row['feature_index']]['weak_area'])
            for key,pred in predictions.items():out[key+'_top1']=candidates[int(pred[i])];out[key+'_correct']=int(pred[i]==truth[i])
            for kind,probs in probability_by_model.items():
                pp=probs[row['feature_index']];out[kind+'_area']=areas[int(np.argmax(pp))];out[kind+'_confidence']=float(pp.max())
                out[kind+'_lot50_probability']=float(pp[areas.index('Lot 50')])if 'Lot 50'in areas else None
            paired.append(out)
        reports.append(report)
        print(json.dumps({'fold':name,'train_scenes':len(train),'test_queries':bm['queries'],
                          'baseline':bm['top1'],'background_signed':report['arms']['background_signed']['top1'],
                          'background_positive':report['arms']['background_positive']['top1'],
                          'geometry_signed':report['arms']['geometry_signed']['top1']},indent=2),flush=True)
    def diagnostic(subset,prediction_field):
        counts=Counter()
        for row in subset:
            actual=set(plan['membership'].get(row['cat'],[]));pred=set(plan['membership'].get(row[prediction_field],[]))
            wrong=row[prediction_field]!=row['cat']
            counts['queries']+=1;counts['correct']+=int(not wrong)
            counts['true_lot50']+=int('Lot 50'in actual)
            counts['false_lot50_identity_on_other_cat']+=int(wrong and 'Lot 50'not in actual and 'Lot 50'in pred)
            church='Bookstore / First Baptist Church'
            counts['false_church_identity_on_other_cat']+=int(wrong and church not in actual and church in pred)
            counts['within_church_identity_errors']+=int(wrong and church in actual and church in pred)
        return dict(counts)
    pooled={}
    for method,field in [('appearance_only','appearance_top1'),('background_signed','background_signed_top1'),
                         ('background_positive','background_positive_top1'),('geometry_signed','geometry_signed_top1')]:
        result=diagnostic(paired,field)
        result['top1']=result['correct']/result['queries']if result['queries']else None
        by_cat=defaultdict(list)
        for row in paired:by_cat[row['cat']].append(row[field]==row['cat'])
        result['cat_macro_top1']=float(np.mean([np.mean(v)for v in by_cat.values()]))if by_cat else None
        if method!='appearance_only':
            result['corrections']=sum(row['appearance_top1']!=row['cat']and row[field]==row['cat']for row in paired)
            result['regressions']=sum(row['appearance_top1']==row['cat']and row[field]!=row['cat']for row in paired)
        pooled[method]=result
    result=dict(research_only=True,production_capture_utc=plan['production_capture_utc'],
                snapshot_manifest_sha256=plan['snapshot_manifest_sha256'],gallery=plan['gallery'],gallery_sha256=plan['gallery_sha256'],
                area_merges=AREA_MERGES,features=feature_meta,selected_photo_counts=dict(primary=sum(x['primary']for x in items),all=len(items)),
                exact_or_dhash_duplicate_unions=duplicate_pairs,folds=reports,pooled=pooled,
                elapsed_seconds=time.monotonic()-started,
                limitations=['Area truth is weak and derived from current resident profiles, not verified capture locations.',
                 'Fixed area/month sample is not the natural arrival distribution; report seasonal and cat-macro metrics.',
                 'The original identity encoder training split is unknown; this is reference-withheld first-pass retrieval.',
                 'MobileNet backbone is frozen; only a separate linear scene head is trained.',
                 'Original November 2026 results were already observed and taxonomy was corrected from user knowledge.',
                 'No production behavior changed.'])
    write_json(args.work/'report.json',result);write_csv(args.work/'per_query.csv',paired)
    print(json.dumps({'pooled':pooled,'elapsed_seconds':result['elapsed_seconds']},indent=2))


def sam_audit(args):
    from PIL import Image,ImageDraw,ImageFilter,ImageOps
    from ultralytics import SAM
    plan=read_json(args.work/'plan.json')
    groups=defaultdict(list)
    for item in plan['photos']:
        if item['primary']:
            quarter=f"{item['date'][:4]}Q{(int(item['date'][5:7])-1)//3+1}"
            groups[(item['weak_area'],quarter)].append(item)
    selected=[]
    for key,pool in sorted(groups.items()):
        selected.append(sorted(pool,key=lambda x:hashlib.sha256(str(x['serial']).encode()).hexdigest())[0])
    selected=balanced_select(selected,64)
    output=args.work/'sam_audit';output.mkdir(exist_ok=True)
    model=SAM('weights/sam2_s.pt')
    if not hasattr(model.model,'warmup'):setattr(model.model,'warmup',lambda *a,**k:None)
    results=[]
    for j,item in enumerate(selected):
        sn=item['serial'];path=args.work/'photos'/f'sn{sn:05d}.jpg'
        with Image.open(path)as source:image=source.convert('RGB')
        w,h=image.size;boxes=[]
        for cx,cy,bw,bh in item['boxes']:
            boxes.append([max(0,(cx-.5*bw)*w),max(0,(cy-.5*bh)*h),min(w-1,(cx+.5*bw)*w),min(h-1,(cy+.5*bh)*h)])
        prediction=model(image,bboxes=boxes,device=0,half=True,verbose=False)[0]
        row=dict(serial=sn,weak_area=item['weak_area'],date=item['date'],prompt_boxes=len(boxes),status='missing_mask')
        box_masked,box_bg=mask_background(image,item['boxes'])
        row['expanded_box_background_fraction']=box_bg
        sam_image=image.copy()
        if prediction.masks is not None and len(prediction.masks.data):
            arrays=prediction.masks.data.cpu().numpy().astype(bool)
            if arrays.shape[1:]!=(h,w):raise ValueError('SAM masks have unexpected coordinates')
            mask=Image.fromarray(np.any(arrays,axis=0).astype('uint8')*255).filter(ImageFilter.MaxFilter(9))
            row['mask_count']=len(arrays);row['sam_background_fraction']=1-float(np.asarray(mask,dtype=float).mean()/255)
            row['status']='candidate'if len(arrays)>=len(boxes)and .01<1-row['sam_background_fraction']<.95 else 'geometry_or_count_flag'
            mask.save(output/f'sn{sn:05d}_mask.png');sam_image.paste((124,116,104),(0,0,w,h),mask)
        thumb=Image.new('RGB',(720,220),'white');draw=ImageDraw.Draw(thumb)
        for k,(label,im)in enumerate([('original',image),('expanded boxes',box_masked),('SAM2 + dilation',sam_image)]):
            a=ImageOps.contain(im,(232,185));thumb.paste(a,(k*240+(232-a.width)//2,30+(185-a.height)//2));draw.text((k*240+3,3),label,fill='black')
        thumb.save(output/f'sn{sn:05d}_comparison.jpg',quality=90)
        results.append(row)
        if(j+1)%8==0:print(f'SAM2 feasibility audit {j+1}/{len(selected)}',flush=True)
    for start in range(0,len(results),8):
        sheet=Image.new('RGB',(1440,960),'#eeeeee');draw=ImageDraw.Draw(sheet)
        for j,row in enumerate(results[start:start+8]):
            x=(j%2)*720;y=(j//2)*240
            draw.text((x+5,y+3),f"sn{row['serial']} {row['weak_area']} {row['status']}",fill='black')
            with Image.open(output/f"sn{row['serial']:05d}_comparison.jpg")as im:sheet.paste(im,(x,y+20))
        sheet.save(output/f'sheet_{start//8+1:02d}.jpg',quality=90)
    result=dict(research_only=True,model='existing SAM2 small, not SAM3',weights_sha256=sha('weights/sam2_s.pt'),
                plan_sha256=sha(args.work/'plan.json'),records=results,
                note='Feasibility and visual audit only; no ground-truth segmentation accuracy or trained SAM-masked classifier result.')
    write_json(output/'report.json',result)
    print(json.dumps({'audit_photos':len(results),'status_counts':dict(Counter(r['status']for r in results)),
                      'median_box_background':float(np.median([r['expanded_box_background_fraction']for r in results])),
                      'median_sam_background':float(np.median([r['sam_background_fraction']for r in results if 'sam_background_fraction'in r]))},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','extract','run','sam-audit'])
    parser.add_argument('--snapshot',type=Path,default=Path('cache/location_context/production_seasonal_20261116'))
    parser.add_argument('--work',type=Path,default=Path('cache/location_context/seasonal_20261116'))
    parser.add_argument('--previous-work',type=Path,default=Path('cache/location_context/study_20261116'))
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args();{'prepare':prepare,'extract':extract,'run':run,'sam-audit':sam_audit}[args.command](args)


if __name__=='__main__':main()
