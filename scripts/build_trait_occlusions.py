"""Create paired forehead/torso perturbations for controlled trait audits.

Original photos are read only. Equal-size rectangles and two interventions
(local mean color and blur) help expose region-independent masking artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def perturb(image, box, method):
    out = image.copy()
    patch = image.crop(box)
    if method == "mean":
        color = tuple(np.asarray(patch).mean(axis=(0, 1)).round().astype(int).tolist())
        patch = Image.new("RGB", patch.size, color)
    elif method == "blur":
        patch = patch.filter(ImageFilter.GaussianBlur(radius=max(2, min(patch.size)/3)))
    else:
        raise ValueError("Unknown perturbation method")
    out.paste(patch, box)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", type=Path, nargs="+", required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--corrections", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    proposals = []
    for path in args.regions:
        proposals.extend(json.loads(path.read_text(encoding="utf-8")))
    if len({r["review_id"] for r in proposals}) != len(proposals):
        raise ValueError("Duplicate region review IDs")
    if args.corrections:
        by_id = {r["review_id"]:r for r in proposals}
        for correction in json.loads(args.corrections.read_text(encoding="utf-8")):
            row = by_id[int(correction["review_id"])]
            row["forehead_box"] = correction["forehead_box"]
            row["adjudication_note"] = correction["reason"]
    manifest, cases, exclusions = [], [], []
    previews = []
    for row in sorted(proposals, key=lambda r:r["review_id"]):
        source_id = int(row["review_id"])
        if not row["usable"] or row["forehead_box"] is None or row["torso_center"] is None:
            exclusions.append({"review_id": source_id, "reason": row["notes"]})
            continue
        source = args.image_dir/f"review_{source_id:03d}.jpg"
        with Image.open(source) as im:
            image = im.convert("RGB")
        w,h = image.size
        b, center = row["forehead_box"], row["torso_center"]
        if len(b)!=4 or not 0<=b[0]<b[2]<=1 or not 0<=b[1]<b[3]<=1 or len(center)!=2 or not all(0<=c<=1 for c in center):
            raise ValueError(f"Invalid normalized region {source_id}")
        target = (int(b[0]*w), int(b[1]*h), int(b[2]*w), int(b[3]*h))
        rw,rh = target[2]-target[0], target[3]-target[1]
        if min(rw,rh)<6 or rw*rh > .2*w*h:
            exclusions.append({"review_id":source_id,"reason":"region too small or implausibly large"})
            continue
        cx = min(max(int(center[0]*w)-rw//2,0),w-rw)
        cy = min(max(int(center[1]*h)-rh//2,0),h-rh)
        control = (cx,cy,cx+rw,cy+rh)
        overlap = max(0,min(target[2],control[2])-max(target[0],control[0]))*max(0,min(target[3],control[3])-max(target[1],control[1]))
        if overlap:
            exclusions.append({"review_id":source_id,"reason":"forehead and control rectangles overlap"})
            continue
        case = {"source_review_id":source_id,"source_sha256":sha(source),
                "forehead_pixel_box":list(target),"torso_pixel_box":list(control),
                "image_size":[w,h],"rectangle_area_fraction":rw*rh/(w*h),"localization_notes":row["notes"]}
        case["adjudication_note"] = row.get("adjudication_note", "")
        cases.append(case)
        variants = [("baseline",image)]
        for method in ("mean","blur"):
            variants.extend([(f"forehead_{method}",perturb(image,target,method)),
                             (f"torso_{method}",perturb(image,control,method))])
        for index,(name,variant) in enumerate(variants):
            variant_id = source_id*10+index
            path = args.output_dir/f"review_{variant_id:03d}.jpg"
            variant.save(path,quality=95)
            manifest.append({"review_id":variant_id,"source_review_id":source_id,
                             "variant":name,"image_sha256":sha(path)})
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        draw.rectangle(target,outline="#ff3030",width=max(2,w//200))
        draw.rectangle(control,outline="#2080ff",width=max(2,w//200))
        tile = Image.new("RGB",(340,340),"#eeeeee")
        thumb = ImageOps.contain(annotated,(332,310))
        tile.paste(thumb,((340-thumb.width)//2,28+(310-thumb.height)//2))
        ImageDraw.Draw(tile).text((8,7),f"ID {source_id:03d}",fill="black")
        previews.append(tile)
    for start in range(0,len(previews),12):
        sheet = Image.new("RGB",(1360,1020),"#eeeeee")
        for i,tile in enumerate(previews[start:start+12]):
            sheet.paste(tile,((i%4)*340,(i//4)*340))
        sheet.save(args.output_dir/f"regions_sheet_{start//12+1:02d}.jpg",quality=95)
    (args.output_dir/"embedding_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (args.output_dir/"cases.json").write_text(json.dumps({"metadata":{"region_files":{str(p):sha(p) for p in args.regions},
        "corrections_sha256":sha(args.corrections) if args.corrections else None,
        "policy":"identical rectangle size; baseline and all edits saved through same JPEG path; no originals modified"},
        "cases":cases,"exclusions":exclusions},indent=2),encoding="utf-8")
    print(json.dumps({"cases":len(cases),"variants":len(manifest),"excluded":len(exclusions)}))


if __name__ == "__main__":
    main()
