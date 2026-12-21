"""Contrast frozen R6 local matches against a candidate and its closest rival.

Candidate/rival come from the global embedding rank. Local heatmaps are a
separate correspondence diagnostic, never an additive identity attribution.
Only manually reviewed research SAM foreground hypotheses enter comparisons.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageOps

from extract_trait_patch_features import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('features','manifest','image-dir','mask-dir','output-dir'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--center-features',action='store_true')
    parser.add_argument('--same-palette',action='store_true')
    parser.add_argument('--descriptions',type=Path)
    args=parser.parse_args()
    import torch
    palettes={}
    if args.same_palette:
        if not args.descriptions:parser.error('--same-palette requires --descriptions')
        from embedding_trait_discovery import read_profiles
        from embedding_trait_poc import _weak_labels
        for name,profile in read_profiles(args.descriptions).items():
            labels=_weak_labels(profile['Physical Description'])
            palettes[name]=tuple(c for c in ('gray','white','black','brown','orange') if labels[c]==1)
    with np.load(args.features,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata_json'].item()));ids=[int(i) for i in z['review_ids']]
        raw=np.asarray(z['patch_features'],dtype=np.float32);glob=np.asarray(z['embeddings'],dtype=np.float64)
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'));by={r['review_id']:r for r in manifest}
    masks=json.loads((args.mask_dir/'manifest.json').read_text(encoding='utf-8'))
    qa=json.loads((args.mask_dir/'visual_qa.json').read_text(encoding='utf-8'))
    if meta['manifest_sha256']!=sha(args.manifest) or masks['metadata']['manifest_sha256']!=sha(args.manifest):
        raise ValueError('Manifest mismatch')
    if meta['production_match_min_cosine']<.9999 or meta['patch_grid']!=[28,28]:raise ValueError('Unverified patch extraction')
    if set(ids)!=set(by) or raw.shape!=(len(ids),784,1024):raise ValueError('Feature IDs or shape mismatch')
    mask_records={r['review_id']:r for r in masks['records']}
    approved=set(qa['approved_ids'])
    if len(approved)!=len(qa['approved_ids']) or not approved<=set(mask_records):raise ValueError('Invalid approved IDs')
    loc={key:i for i,key in enumerate(ids)};foreground={};patches={}
    for key in approved:
        p=args.image_dir/f'review_{key:03d}.jpg';mp=args.mask_dir/f'mask_{key:03d}.png'
        if sha(p)!=meta['crop_sha256'][str(key)] or sha(mp)!=mask_records[key]['mask_sha256']:
            raise ValueError('Source or mask hash mismatch')
        if mask_records[key]['status']!='candidate':raise ValueError('Rejected mask approved')
        with Image.open(mp) as im:fg=np.asarray(im.convert('L').resize((28,28),Image.Resampling.BOX),dtype=float)/255>=.6
        foreground[key]=fg.ravel()
        values=raw[loc[key],fg.ravel()]
        if args.center_features:values=values-values.mean(axis=0,keepdims=True)
        values/=np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12)
        patches[key]=torch.from_numpy(values).to('cuda')
    glob/=np.linalg.norm(glob,axis=1,keepdims=True)
    groups={name:[i for i in ids if by[i]['cat']==name] for name in sorted({r['cat'] for r in manifest})}
    args.output_dir.mkdir(parents=True,exist_ok=True)
    cards=[]
    for key in sorted(approved):
        eligible={name:[i for i in group if i!=key and meta['crop_sha256'][str(i)]!=meta['crop_sha256'][str(key)]] for name,group in groups.items()}
        centers={name:glob[[loc[i] for i in group]].mean(axis=0) for name,group in eligible.items() if group}
        centers={name:v/np.linalg.norm(v) for name,v in centers.items()}
        ranking=sorted(centers,key=lambda name:float(glob[loc[key]]@centers[name]),reverse=True)
        candidate=ranking[0]
        rivals=ranking[1:]
        if args.same_palette:
            palette=palettes.get(candidate.casefold(),())
            rivals=[name for name in rivals if palette and palettes.get(name.casefold())==palette]
        if not rivals:
            cards.append(dict(review_id=key,candidate=candidate,status='no same-palette rival'))
            continue
        rival=rivals[0];candidate_ids=[i for i in eligible[candidate] if i in approved];rival_ids=[i for i in eligible[rival] if i in approved]
        card=dict(review_id=key,recorded_cat=by[key]['cat'],candidate=candidate,rival=rival,
                  candidate_reference_ids=candidate_ids,rival_reference_ids=rival_ids,
                  global_candidate_advantage=float(glob[loc[key]]@(centers[candidate]-centers[rival])),
                  status='insufficient reviewed reference masks')
        # Two independent candidate views enforce repeated local support. A
        # single rival view is enough to challenge that support conservatively.
        if len(candidate_ids)<2 or not rival_ids:
            cards.append(card);continue
        q=patches[key];per_view={};argmax={}
        for ref in candidate_ids+rival_ids:
            similarity=q@patches[ref].T
            best,index=similarity.max(dim=1)
            per_view[ref]=best.cpu().numpy();argmax[ref]=index.cpu().numpy()
        # Candidate must match every available candidate view; rival can use
        # its single strongest available view for each query patch.
        cand=np.min(np.stack([per_view[i] for i in candidate_ids]),axis=0)
        alt=np.max(np.stack([per_view[i] for i in rival_ids]),axis=0)
        advantage=cand-alt;grid=np.full(784,np.nan);grid[foreground[key]]=advantage;grid=grid.reshape(28,28)
        np.savez_compressed(args.output_dir/f'contrast_{key:03d}.npz',advantage=grid,
                            foreground=foreground[key].reshape(28,28),candidate_similarity=cand,rival_similarity=alt)
        with Image.open(args.image_dir/f'review_{key:03d}.jpg') as im:image=im.convert('RGB')
        w,h=image.size
        # The display scale is fixed across photos. Red favors candidate local
        # matches; blue favors rival. Alpha zero hides background/unknown pixels.
        val=np.nan_to_num(grid);color=np.zeros((28,28,4),dtype=np.uint8)
        color[...,0]=np.where(val>=0,255,30);color[...,1]=30;color[...,2]=np.where(val>=0,30,255)
        color[...,3]=(np.minimum(abs(val)/.15,1)*170*foreground[key].reshape(28,28)).astype('uint8')
        heat=Image.alpha_composite(image.convert('RGBA'),Image.fromarray(color).resize((w,h),Image.Resampling.NEAREST)).convert('RGB')
        # Report three separated 3x3-patch windows with greatest mean positive
        # contrast. Foreground coverage must exceed two-thirds in each window.
        windows=[]
        for y in range(26):
            for x in range(26):
                values=grid[y:y+3,x:x+3];finite=np.isfinite(values)
                if finite.sum()>=6:windows.append((float(np.nanmean(values)),x,y))
        chosen=[]
        for value,x,y in sorted(windows,reverse=True):
            if value<=0:break
            if all(abs(x-p['patch_box'][0])>=4 or abs(y-p['patch_box'][1])>=4 for p in chosen):
                chosen.append(dict(patch_box=[x,y,x+3,y+3],normalized_box=[x/28,y/28,(x+3)/28,(y+3)/28],mean_local_contrast=value))
            if len(chosen)==3:break
        for index,region in enumerate(chosen,1):
            x,y,x2,y2=region['patch_box'];ImageDraw.Draw(heat).rectangle((x*w/28,y*h/28,x2*w/28,y2*h/28),outline='yellow',width=max(1,w//250));ImageDraw.Draw(heat).text((x*w/28,y*h/28),str(index),fill='yellow')
        heat.save(args.output_dir/f'heatmap_{key:03d}.jpg',quality=95)
        card.update(status='research local correspondence',regions=chosen,
                    mean_foreground_local_contrast=float(advantage.mean()),positive_foreground_fraction=float((advantage>0).mean()),
                    local_summary='overall candidate favored' if advantage.mean()>0 else 'overall rival favored')
        cards.append(card);print(key,candidate,'vs',rival,len(chosen),'regions',flush=True)
    ready=[c for c in cards if c['status']=='research local correspondence']
    for start in range(0,len(ready),12):
        sheet=Image.new('RGB',(1200,1080),'#eeeeee')
        for j,card in enumerate(ready[start:start+12]):
            with Image.open(args.output_dir/f"heatmap_{card['review_id']:03d}.jpg") as im:thumb=ImageOps.contain(im,(290,290))
            x,y=j%4*300,j//4*360;sheet.paste(thumb,(x+(300-thumb.width)//2,y+52));draw=ImageDraw.Draw(sheet)
            draw.text((x+5,y+5),f"ID {card['review_id']} {card['candidate']}",fill='black');draw.text((x+5,y+23),'vs '+card['rival'],fill='black')
        sheet.save(args.output_dir/f'contrast_sheet_{start//12+1:02d}.jpg',quality=95)
    report=dict(metadata=dict(features_sha256=sha(args.features),mask_manifest_sha256=sha(args.mask_dir/'manifest.json'),
                              mask_qa_sha256=sha(args.mask_dir/'visual_qa.json'),manifest_sha256=sha(args.manifest),
                              approved_query_masks=len(approved),contrasts=len(ready),validated=False,
                              method='Unit patch nearest-neighbor cosine; minimum across candidate views minus maximum across rival views.',
                              patch_layer=meta.get('patch_layer','final_normalized'),
                              center_features=args.center_features,same_recorded_palette=args.same_palette,
                              descriptions_sha256=sha(args.descriptions) if args.descriptions else None,
                              limitations=['Global rank uses curated 17-cat reference set, not production gallery ranking.',
                                           'SAM masks are approximate, reviewed automatically, and may retain occlusions.',
                                           'Patch tokens have global context; a spatial location is not causal attribution.',
                                           'Within-image mean removal is an exploratory diagnostic; it does not guarantee disentanglement.',
                                           'Recorded palette matching depends on incomplete text and does not control coat pattern or all color differences.',
                                           'No patch fusion or accuracy claim; no learned trait names for highlighted regions.',
                                           'Reference counts and views differ; scores are descriptive, not calibrated probabilities.']),cards=cards)
    (args.output_dir/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['metadata'],indent=2))


if __name__=='__main__':main()
