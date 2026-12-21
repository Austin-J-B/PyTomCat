"""Fine-tune a separate Lot 50 scene model, with auditable abstention.

Offline research only. Residence labels, caption evidence, and independently
reviewed locations remain distinct. No production behavior is changed.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from evaluate_location_context import load_snapshot,mask_background,photo_annotation,read_json,sha,weak_area,write_csv,write_json
from study_seasonal_location_context import balanced_select,dhash,merged_membership


def held_out_cat(cat):
    return int(hashlib.sha256(('lot50pilotcat:'+cat).encode()).hexdigest()[:8],16)%5==0


def prepare(args):
    args.work.mkdir(parents=True,exist_ok=True)
    prior=read_json(args.previous_work/'plan.json')
    fresh,photos,by_sn,members,locations,emb,meta=load_snapshot(args.snapshot)
    members=merged_membership(members)
    if sha(args.snapshot/fresh['resolved_gallery'])!=prior['gallery_sha256']:
        raise ValueError('Production gallery changed; regenerate the seasonal source audit first')
    for name in ['TomCatBot Pics.csv','cache/catabase/Catabase - CatDatabase.csv']:
        if sha(args.snapshot/name)!=sha(Path(prior['snapshot_directory'])/name):
            raise ValueError('Production labels changed; regenerate the seasonal source audit first')
    names={int(''.join(filter(str.isdigit,Path(x['name']).stem))or'0'):x['name']
           for x in read_json(args.snapshot/'photo_file_index.json')if Path(x['name']).stem.casefold().startswith('sn')}
    selected={x['serial']:dict(x,source_cohort='prior_primary')for x in prior['photos']if x['primary']}
    used={x['serial']for x in prior['photos']};records_by_photo=defaultdict(list)
    for row in prior['gallery_rows']:records_by_photo[row['serial']].append(row)
    pools=defaultdict(list)
    for sn,rows in records_by_photo.items():
        if sn in used or sn not in names:continue
        source=by_sn[sn];date=source['Timestamp'][:10]
        if not '2026-08-01'<=date<='2026-11-15':continue
        boxes,cats=photo_annotation(source)
        cats=[c for c in cats if c not in {'rejected','needsreview','needs review','notacat','not a cat','0. notacat',''}]
        area=weak_area(cats,members)
        if not area:continue
        item=dict(serial=sn,cats=cats,boxes=boxes,weak_area=area,date=date,month=date[:7],part='pilot',source_name=names[sn],
                  primary=False,source_cohort='new_reserved')
        pools[(date[:7],int(area=='Lot 50'))].append(item)
    for key,pool in sorted(pools.items()):
        for item in balanced_select(pool,20):selected[item['serial']]=item
    for item in selected.values():
        date=item['date'];item['label']=int(item['weak_area']=='Lot 50')
        item['location_label_source']='current resident-area weak label'
        item['identity_reserved']=any(held_out_cat(cat)for cat in item['cats'])
        item['part']=('novel_test'if item['source_cohort']=='new_reserved'else
                      'identity_holdout'if item['identity_reserved']else
                      'train'if date<='2025-12-31'else
                      'development'if'2026-01-15'<=date<='2026-05-31'else
                      'historical_test'if'2026-08-01'<=date<='2026-11-15'else'gap')
    plan=dict(snapshot_directory=str(args.snapshot),production_capture_utc=fresh['captured_at_utc'],
              snapshot_manifest_sha256=sha(args.snapshot/'snapshot_manifest.json'),gallery=fresh['resolved_gallery'],
              gallery_sha256=sha(args.snapshot/fresh['resolved_gallery']),membership=members,
              prior_plan_sha256=sha(args.previous_work/'plan.json'),photos=sorted(selected.values(),key=lambda x:x['serial']),
              independent_location_labels={},label_audit_status='Captions/landmarks not yet reviewed; no independent labels assumed')
    write_json(args.work/'plan.json',plan)
    print(json.dumps({'photos':len(selected),'parts':dict(Counter(x['part']for x in selected.values())),
                      'novel_by_month_label':dict(Counter(f"{x['month']}:{x['label']}"for x in selected.values()if x['part']=='novel_test'))},indent=2))


def contained(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/max(1,(a[2]-a[0])*(a[3]-a[1]))


def masks(args):
    from PIL import Image,ImageFilter,ImageDraw
    from ultralytics import YOLO,SAM
    plan=read_json(args.work/'plan.json');audit=read_json(args.work/'photos/photo_manifest.json')
    if audit['plan_sha256']!=sha(args.work/'plan.json'):raise ValueError('Photo selection mismatch')
    detector=YOLO('weights/984_917_yolo12s.pt');sam=SAM('weights/sam2_s.pt')
    if not hasattr(sam.model,'warmup'):setattr(sam.model,'warmup',lambda *a,**k:None)
    out=args.work/'masked';out.mkdir(exist_ok=True);manifest_path=out/'manifest.json'
    records=read_json(manifest_path)['records']if manifest_path.exists()else[]
    done={r['serial']for r in records};started=time.monotonic()
    for item in plan['photos']:
        sn=item['serial']
        if sn in done:continue
        path=args.work/'photos'/f'sn{sn:05d}.jpg'
        if sha(path)!=audit['files'][str(sn)]['research_sha256']:raise ValueError('Research image changed')
        with Image.open(path)as im:image=im.convert('RGB')
        w,h=image.size;boxes=[]
        for cx,cy,bw,bh in item['boxes']:
            boxes.append([max(0,(cx-.5*bw)*w),max(0,(cy-.5*bh)*h),min(w-1,(cx+.5*bw)*w),min(h-1,(cy+.5*bh)*h)])
        result=detector.predict(image,conf=.10,imgsz=640,max_det=30,device=0,half=True,verbose=False)[0]
        extras=0
        for predicted in result.boxes.xyxy.cpu().numpy().tolist():
            if not any(contained(predicted,existing)>=.9 for existing in boxes):boxes.append(predicted);extras+=1
        normalized=[[(b[0]+b[2])/(2*w),(b[1]+b[3])/(2*h),(b[2]-b[0])/w,(b[3]-b[1])/h]for b in boxes]
        box_image,box_fraction=mask_background(image,normalized)
        rectangle_mask=Image.new('L',image.size,0);draw=ImageDraw.Draw(rectangle_mask)
        for cx,cy,bw,bh in normalized:
            draw.rectangle((max(0,int((cx-.6*bw)*w)),max(0,int((cy-.6*bh)*h)),min(w-1,int(np.ceil((cx+.6*bw)*w))),min(h-1,int(np.ceil((cy+.6*bh)*h)))),fill=255)
        prediction=sam(image,bboxes=boxes,device=0,half=True,verbose=False)[0]
        mask=rectangle_mask;status='rectangle_fallback'
        if prediction.masks is not None and len(prediction.masks.data)>=len(boxes):
            arrays=prediction.masks.data.cpu().numpy().astype(bool)
            if arrays.shape[1:]!=(h,w):raise ValueError('SAM coordinate mismatch')
            mask=Image.fromarray(np.any(arrays,axis=0).astype('uint8')*255).filter(ImageFilter.MaxFilter(9));status='sam_candidate'
        sam_image=image.copy();sam_image.paste((124,116,104),(0,0,w,h),mask)
        sam_fraction=1-float(np.asarray(mask,dtype=float).mean()/255)
        for name,value in [('bbox',box_image),('sam',sam_image)]:
            value.resize((224,224),Image.Resampling.BILINEAR).save(out/f'{sn}_{name}.png')
        for name,value in [('bbox',rectangle_mask),('sam',mask)]:
            control=Image.new('RGB',image.size,(210,210,210));control.paste((124,116,104),(0,0,w,h),value)
            control.resize((224,224),Image.Resampling.BILINEAR).save(out/f'{sn}_geometry_{name}.png')
        records.append(dict(serial=sn,extra_detector_boxes=extras,prompt_boxes=len(boxes),sam_status=status,
                            bbox_background_fraction=box_fraction,sam_background_fraction=sam_fraction,
                            common_eligible=box_fraction>=.2 and sam_fraction>=.2,dhash=dhash(image),
                            source_sha256=audit['files'][str(sn)]['original_sha256']))
        if len(records)%32==0:
            write_json(manifest_path,dict(plan_sha256=sha(args.work/'plan.json'),records=records,
                       detector_sha256=sha('weights/984_917_yolo12s.pt'),sam_sha256=sha('weights/sam2_s.pt')))
            print(f'Masked {len(records)}/{len(plan["photos"])} images ({time.monotonic()-started:.0f}s)',flush=True)
    write_json(manifest_path,dict(plan_sha256=sha(args.work/'plan.json'),records=records,
               detector_sha256=sha('weights/984_917_yolo12s.pt'),sam_sha256=sha('weights/sam2_s.pt')))
    print(json.dumps({'masked':len(records),'common_eligible':sum(r['common_eligible']for r in records),
                      'extra_boxes':sum(r['extra_detector_boxes']for r in records),'sam_statuses':dict(Counter(r['sam_status']for r in records))},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','masks'])
    parser.add_argument('--snapshot',type=Path,default=Path('cache/location_context/production_lot50_20261116'))
    parser.add_argument('--previous-work',type=Path,default=Path('cache/location_context/seasonal_20261116'))
    parser.add_argument('--work',type=Path,default=Path('cache/location_context/lot50_pilot_20261116'))
    args=parser.parse_args();{'prepare':prepare,'masks':masks}[args.command](args)


if __name__=='__main__':main()
