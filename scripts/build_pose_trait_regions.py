"""Create canonical face/muzzle/lower-leg copies from provisional AP-10K points."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image,ImageDraw,ImageOps

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tomcat.vision.trait_regions import face_alignment,lower_leg_alignment
from extract_trait_patch_features import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('pose','manifest','image-dir','output-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--labels',type=Path,nargs='+',required=True)
    parser.add_argument('--minimum-score',type=float,default=.8)
    parser.add_argument('--minimum-coverage',type=float,default=.9)
    args=parser.parse_args()
    import cv2
    pose=json.loads(args.pose.read_text(encoding='utf-8'))
    if pose['metadata']['manifest_sha256']!=sha(args.manifest):raise ValueError('Pose source mismatch')
    sources={r['review_id']:r for r in json.loads(args.manifest.read_text(encoding='utf-8'))}
    labels={r['review_id']:r for p in args.labels for r in json.loads(p.read_text(encoding='utf-8'))}
    grouped={p:[] for p in ('aligned_face','aligned_muzzle','aligned_left_front_lower_leg','aligned_right_front_lower_leg')}
    decisions=[];args.output_dir.mkdir(parents=True,exist_ok=True)
    for row in pose['records']:
        key=row['review_id'];source=args.image_dir/f'review_{key:03d}.jpg'
        if sha(source)!=row['source_sha256']:raise ValueError('Image hash mismatch')
        if labels[key]['quality']!='good':
            decisions.append(dict(review_id=key,status='abstained',reason='prior poor-quality review'));continue
        image=cv2.imread(str(source));h,w=image.shape[:2]
        points={p['name']:p for p in row['keypoints']}
        transforms=[('aligned_face',face_alignment(points,minimum_score=args.minimum_score))]
        transforms += [('aligned_'+side+'_front_lower_leg',lower_leg_alignment(points,side=side,minimum_score=args.minimum_score)) for side in ('left','right')]
        for part,alignment in transforms:
            decision=dict(review_id=key,part=part,**alignment)
            if alignment['status']!='candidate':decisions.append(decision);continue
            matrix=np.array(alignment['source_to_canonical'],dtype=float)
            size=alignment['canvas_size']
            coverage=cv2.warpAffine(np.ones((h,w),dtype=np.uint8),matrix,(size,size),flags=cv2.INTER_NEAREST,borderValue=0)
            fraction=float(coverage.mean());decision['source_coverage']=fraction
            if fraction<args.minimum_coverage:
                decision.update(status='abstained',reason='canonical crop extends outside source');decisions.append(decision);continue
            crop=cv2.warpAffine(image,matrix,(size,size),flags=cv2.INTER_LINEAR,borderValue=(114,114,114))
            out=args.output_dir/part;out.mkdir(exist_ok=True);path=out/f'review_{key:03d}.jpg'
            cv2.imwrite(str(path),crop,[cv2.IMWRITE_JPEG_QUALITY,95])
            record={**sources[key],'input_region':part,'alignment':alignment,'source_coverage':fraction,
                    'source_crop_sha256':sha(source),'image_sha256':sha(path)}
            grouped[part].append(record);decision['status']='pending visual review';decisions.append(decision)
            if part=='aligned_face':
                # Muzzle uses the same eye-anchored geometry, preserving position
                # below the eyes rather than a freehand guess at its location.
                muzzle=crop[101:213,34:190]
                out=args.output_dir/'aligned_muzzle';out.mkdir(exist_ok=True);target=out/f'review_{key:03d}.jpg'
                cv2.imwrite(str(target),muzzle,[cv2.IMWRITE_JPEG_QUALITY,95])
                grouped['aligned_muzzle'].append({**record,'input_region':'aligned_muzzle','canonical_subbox':[34,101,190,213],
                                                   'image_sha256':sha(target)})
    for part,rows in grouped.items():
        out=args.output_dir/part;out.mkdir(exist_ok=True)
        (out/'manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        for start in range(0,len(rows),12):
            sheet=Image.new('RGB',(1200,960),'#eeeeee')
            for j,row in enumerate(rows[start:start+12]):
                with Image.open(out/f"review_{row['review_id']:03d}.jpg") as im:thumb=ImageOps.contain(im,(290,280))
                x,y=j%4*300,j//4*320;sheet.paste(thumb,(x+(300-thumb.width)//2,y+30));ImageDraw.Draw(sheet).text((x+5,y+8),str(row['review_id']),fill='black')
            sheet.save(out/f'sheet_{start//12+1:02d}.jpg',quality=95)
        print(part,len(rows),flush=True)
    report=dict(metadata=dict(pose_sha256=sha(args.pose),source_manifest_sha256=sha(args.manifest),
                              label_sha256={str(p):sha(p) for p in args.labels},minimum_score=args.minimum_score,
                              minimum_source_coverage=args.minimum_coverage,minimum_eye_distance_pixels=12,
                              note='Pending visual region QA; neither confidence scores nor gates prove visible anatomy.'),decisions=decisions)
    (args.output_dir/'selection.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
