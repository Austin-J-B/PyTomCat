"""Create SAM2 foreground hypotheses for offline patch correspondence research."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageOps

from extract_trait_patch_features import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('weights','manifest','image-dir','output-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--labels',type=Path,nargs='+',required=True)
    args=parser.parse_args()
    from ultralytics import SAM
    labels={row['review_id']:row for p in args.labels for row in json.loads(p.read_text(encoding='utf-8'))}
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    model=SAM(str(args.weights))
    # Same Ultralytics compatibility workaround as the production service.
    if not hasattr(model.model,'warmup'):setattr(model.model,'warmup',lambda *a,**k:None)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for source in manifest:
        key=source['review_id']
        if labels[key]['quality']!='good':continue
        path=args.image_dir/f'review_{key:03d}.jpg'
        with Image.open(path) as im:image=im.convert('RGB')
        w,h=image.size
        result=model(image,bboxes=[[1,1,w-1,h-1]],device=0,half=True,verbose=False)[0]
        row=dict(review_id=key,source_sha256=sha(path),status='no mask')
        if result.masks is not None and len(result.masks.data):
            candidates=result.masks.data.cpu().numpy().astype(bool)
            if candidates.shape[1:]!=(h,w):raise ValueError('SAM output coordinates do not match source image')
            # One box prompt should yield a single best mask; record the
            # selection rule explicitly if this version returns alternatives.
            mask=max(candidates,key=lambda m:int(m.sum()))
            fraction=float(mask.mean())
            pil=Image.fromarray(mask.astype('uint8')*255)
            target=args.output_dir/f'mask_{key:03d}.png';pil.save(target)
            patch=np.asarray(pil.resize((28,28),Image.Resampling.BOX),dtype=float)/255>=.6
            row.update(mask_sha256=sha(target),foreground_fraction=fraction,foreground_patches=int(patch.sum()),
                       status='candidate' if .05<=fraction<=.95 and patch.sum()>=30 else 'rejected geometry')
            overlay=np.asarray(image).copy();overlay[~mask]=(overlay[~mask]*.2).astype('uint8')
            Image.fromarray(overlay).save(args.output_dir/f'overlay_{key:03d}.jpg',quality=95)
        rows.append(row)
        print(key,row['status'],row.get('foreground_fraction'),flush=True)
    visible=[r for r in rows if 'mask_sha256' in r]
    for start in range(0,len(visible),12):
        sheet=Image.new('RGB',(1200,960),'#eeeeee')
        for j,row in enumerate(visible[start:start+12]):
            with Image.open(args.output_dir/f"overlay_{row['review_id']:03d}.jpg") as im:thumb=ImageOps.contain(im,(290,280))
            x,y=j%4*300,j//4*320;sheet.paste(thumb,(x+(300-thumb.width)//2,y+30));ImageDraw.Draw(sheet).text((x+5,y+6),str(row['review_id']),fill='black')
        sheet.save(args.output_dir/f'masks_sheet_{start//12+1:02d}.jpg',quality=95)
    report=dict(metadata=dict(manifest_sha256=sha(args.manifest),sam_weight_sha256=sha(args.weights),
                             label_sha256={str(p):sha(p) for p in args.labels},prompt='almost full crop pixel box',
                             selection='largest returned mask; geometric guards; pending visual QA',validated=False),records=rows)
    (args.output_dir/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
