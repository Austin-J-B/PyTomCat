"""Run a pretrained AP-10K animal localizer on saved cat inspection crops.

YOLO and R6 remain the production detector/identity encoder. This auxiliary
model supplies provisional anatomical coordinates without user labels.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image,ImageDraw,ImageOps

from extract_trait_patch_features import sha

NAMES=('left_eye','right_eye','nose','neck','tail_root','left_shoulder','left_elbow',
       'left_front_paw','right_shoulder','right_elbow','right_front_paw','left_hip',
       'left_knee','left_rear_paw','right_hip','right_knee','right_rear_paw')
EDGES=((0,1),(0,2),(1,2),(2,3),(3,4),(3,5),(5,6),(6,7),(3,8),(8,9),(9,10),(4,11),(11,12),(12,13),(4,14),(14,15),(15,16))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('model','manifest','image-dir','output-dir','runtime-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--backend',choices=['opencv','onnxruntime'],default='opencv')
    args=parser.parse_args();sys.path.insert(0,str(args.runtime_dir.resolve()))
    import cv2
    from rtmlib import RTMPose
    model=RTMPose(str(args.model),model_input_size=(256,256),to_openpose=False,backend=args.backend,device='cpu')
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'));records=[]
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for row in manifest:
        key=row['review_id'];path=args.image_dir/f'review_{key:03d}.jpg'
        image=cv2.imread(str(path))
        if image is None:raise ValueError('Unreadable source')
        points,scores=model(image)
        if points.shape!=(1,17,2) or scores.shape!=(1,17):raise ValueError('Unexpected AP-10K outputs')
        points=points[0];scores=scores[0]
        if not np.isfinite(points).all() or not np.isfinite(scores).all():raise ValueError('Nonfinite pose')
        h,w=image.shape[:2]
        record=dict(review_id=key,source_sha256=sha(path),image_size=[w,h],
                    keypoints=[dict(name=name,x=float(p[0]),y=float(p[1]),score=float(s)) for name,p,s in zip(NAMES,points,scores)])
        records.append(record)
        with Image.open(path) as im:overlay=im.convert('RGB')
        draw=ImageDraw.Draw(overlay);radius=max(2,min(w,h)//100)
        for a,b in EDGES:
            if min(scores[a],scores[b])>=.5:draw.line([tuple(points[a]),tuple(points[b])],fill='yellow',width=radius)
        for index,(p,s) in enumerate(zip(points,scores)):
            if s<.5:continue
            color='cyan' if index<3 else 'red'
            draw.ellipse((p[0]-radius,p[1]-radius,p[0]+radius,p[1]+radius),fill=color);draw.text(tuple(p),str(index),fill='white')
        overlay.save(args.output_dir/f'pose_{key:03d}.jpg',quality=95)
        print(key,'face scores',np.round(scores[:3],3).tolist(),flush=True)
    for start in range(0,len(records),12):
        sheet=Image.new('RGB',(1200,960),'#eeeeee')
        for j,row in enumerate(records[start:start+12]):
            with Image.open(args.output_dir/f"pose_{row['review_id']:03d}.jpg") as im:thumb=ImageOps.contain(im,(290,280))
            x,y=j%4*300,j//4*320;sheet.paste(thumb,(x+(300-thumb.width)//2,y+30));ImageDraw.Draw(sheet).text((x+5,y+8),str(row['review_id']),fill='black')
        sheet.save(args.output_dir/f'pose_sheet_{start//12+1:02d}.jpg',quality=95)
    report=dict(metadata=dict(model_sha256=sha(args.model),manifest_sha256=sha(args.manifest),
                              keypoint_schema='AP-10K 17 landmarks; model anatomical side labels are provisional',
                              rtmlib_version=importlib.metadata.version('rtmlib'),opencv_version=cv2.__version__,
                              backend=args.backend,device='cpu',visualization_threshold=.5,
                              score_is_probability=False,validated=False),records=records)
    (args.output_dir/'pose_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
