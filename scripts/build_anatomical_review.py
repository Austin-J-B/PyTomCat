"""Build separate, visibility-aware anatomical inputs from blind localizations."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageOps

from extract_trait_patch_features import sha

PARTS=('face','muzzle','chest','front_paws','tail')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','image-dir','output-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--regions',type=Path,nargs='+',required=True)
    parser.add_argument('--corrections',type=Path)
    args=parser.parse_args()
    sources={r['review_id']:r for r in json.loads(args.manifest.read_text(encoding='utf-8'))}
    regions={}
    for path in args.regions:
        for row in json.loads(path.read_text(encoding='utf-8')):
            key=row['review_id']
            if key in regions or key not in sources or set(row['regions'])!=set(PARTS):raise ValueError('Region IDs/schema mismatch')
            regions[key]=row['regions']
    if args.corrections:
        for row in json.loads(args.corrections.read_text(encoding='utf-8')):
            key=row['review_id'];part=row['part']
            if key not in regions or part not in PARTS:raise ValueError('Unknown corrected region')
            regions[key][part].update(row['changes'])
    all_rows=[];skipped=[]
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for part in PARTS:
        out=args.output_dir/part;out.mkdir(exist_ok=True);rows=[]
        for key,parts in sorted(regions.items()):
            region=parts[part];box=region['box']
            if region['visibility'] not in ('clear','partial','hidden'):raise ValueError('Invalid visibility')
            if box is None or region['visibility']!='clear':
                skipped.append(dict(review_id=key,part=part,reason='not clearly visible'));continue
            if len(box)!=4 or not np.isfinite(box).all() or not 0<=box[0]<box[2]<=1 or not 0<=box[1]<box[3]<=1:raise ValueError('Invalid box')
            source=args.image_dir/f'review_{key:03d}.jpg'
            with Image.open(source) as im:image=im.convert('RGB')
            w,h=image.size;pixels=[int(box[0]*w),int(box[1]*h),int(np.ceil(box[2]*w)),int(np.ceil(box[3]*h))]
            crop=image.crop(pixels)
            if min(crop.size)<24:
                skipped.append(dict(review_id=key,part=part,reason='under 24 pixels on short side'));continue
            path=out/f'review_{key:03d}.jpg';crop.save(path,quality=95)
            row={**sources[key],'input_region':part,'normalized_box':box,'pixel_box':pixels,
                 'source_crop_sha256':sha(source),'image_sha256':sha(path),'crop_size':list(crop.size)}
            rows.append(row);all_rows.append(row)
        (out/'manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        for start in range(0,len(rows),12):
            sheet=Image.new('RGB',(1200,960),'#eeeeee')
            for j,row in enumerate(rows[start:start+12]):
                with Image.open(out/f"review_{row['review_id']:03d}.jpg") as im:thumb=ImageOps.contain(im,(290,280))
                x,y=j%4*300,j//4*320;sheet.paste(thumb,(x+(300-thumb.width)//2,y+30));ImageDraw.Draw(sheet).text((x+8,y+8),str(row['review_id']),fill='black')
            sheet.save(out/f'sheet_{start//12+1:02d}.jpg',quality=95)
        print(part,len(rows),flush=True)
    metadata=dict(source_manifest_sha256=sha(args.manifest),region_sha256={str(p):sha(p) for p in args.regions},
                  corrections_sha256=sha(args.corrections) if args.corrections else None,skipped=skipped,
                  policy='clear complete part; at least 24 pixels per side; no padding; source photos untouched')
    (args.output_dir/'selection.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')


if __name__=='__main__':main()
