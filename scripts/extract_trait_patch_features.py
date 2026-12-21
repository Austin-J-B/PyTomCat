"""Read local R6 patch features and check global outputs against production.

Frozen inference only. The checkpoint must reproduce the exact production
inspection-crop embeddings before patch features can be accepted for research.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('weights','manifest','image-dir','reference-embeddings','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--minimum-cosine',type=float,default=.9999)
    parser.add_argument('--layer-block',type=int,help='Optional zero-based intermediate block; global output still uses final layer')
    parser.add_argument('--global-only',action='store_true',help='Store backbone/global features without large patch arrays')
    args=parser.parse_args()
    import torch
    import timm
    import torchvision
    from PIL import Image
    from torchvision.transforms import Compose,Resize,ToTensor,Normalize

    rows=json.loads(args.manifest.read_text(encoding='utf-8'))
    with np.load(args.reference_embeddings,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata_json'].item()))
        refs={int(key):vector.astype(float) for key,vector in zip(data['review_ids'],data['embeddings'])}
    if meta['manifest_sha256']!=sha(args.manifest) or meta.get('input_region','whole_cat')!='whole_cat' or meta['encoder_revision']!='R6':
        raise ValueError('Require exact production R6 whole-cat references')
    if not rows or {r['review_id'] for r in rows}!=set(refs) or len(rows)!=len(refs):raise ValueError('Reference IDs mismatch')
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=timm.create_model('vit_large_patch16_dinov3',pretrained=False,num_classes=0)
            self.head=torch.nn.Sequential(torch.nn.Linear(1024,512,bias=True),torch.nn.BatchNorm1d(512),torch.nn.PReLU())
    print('Loading local R6 checkpoint',flush=True)
    model=Encoder()
    model.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True),strict=True)
    model=model.to(args.device).eval()
    captured=[]
    if args.layer_block is not None:
        if not 0<=args.layer_block<len(model.backbone.blocks):raise ValueError('Invalid block index')
        model.backbone.blocks[args.layer_block].register_forward_hook(lambda module,inputs,output:captured.append(output.detach()))
    prep=Compose([Resize((448,448)),ToTensor(),Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    patches,globals_,cosines,backbone_features,intermediate_features=[],[],[],[],[]
    for j,row in enumerate(rows):
        key=row['review_id'];path=args.image_dir/f'review_{key:03d}.jpg'
        if sha(path)!=meta['crop_sha256'][str(key)]:raise ValueError('Input hash mismatch')
        # Match ModalBackend's actual JPEG transport, not the original saved
        # quality-95 inspection bytes. This is a second JPEG encode by design.
        with Image.open(path) as im:
            buf=io.BytesIO();im.convert('RGB').save(buf,format='JPEG',quality=92)
        with Image.open(io.BytesIO(buf.getvalue())) as im:
            batch=prep(im.convert('RGB')).unsqueeze(0).to(args.device)
        with torch.inference_mode():
            captured.clear()
            tokens=model.backbone.forward_features(batch)
            if not torch.is_tensor(tokens) or tokens.ndim!=3:raise ValueError('Unexpected token output')
            prefix=int(model.backbone.num_prefix_tokens)
            patch=(captured[0] if args.layer_block is not None else tokens)[:,prefix:]
            if patch.shape!=(1,784,1024):raise ValueError(f'Unexpected patch grid: {patch.shape}')
            pooled=model.backbone.forward_head(tokens)
            emb=torch.nn.functional.normalize(model.head(pooled),p=2,dim=1)[0].cpu().numpy()
        reference=refs[key];reference/=np.linalg.norm(reference)
        emb_double=emb.astype(np.float64)
        cosine=float(np.clip(emb_double@reference/np.linalg.norm(emb_double),-1,1));cosines.append(cosine)
        if cosine<args.minimum_cosine:
            raise ValueError(f'Local checkpoint/preprocessing differs from production at ID {key}: cosine {cosine:.8f}')
        if not args.global_only:patches.append(patch[0].cpu().numpy().astype(np.float16))
        globals_.append(emb);backbone_features.append(pooled[0].cpu().numpy())
        if args.layer_block is not None:intermediate_features.append(captured[0][0,0].cpu().numpy())
        print(f'{j+1}/{len(rows)} ID {key}: production cosine {cosine:.8f}',flush=True)
    metadata=dict(input_region='whole_cat_backbone' if args.global_only else 'whole_cat_patch_grid',encoder_revision='R6',weight_sha256=sha(args.weights),
                  manifest_sha256=sha(args.manifest),reference_embeddings_sha256=sha(args.reference_embeddings),
                  production_match_min_cosine=min(cosines),production_match_mean_cosine=float(np.mean(cosines)),
                  crop_sha256=meta['crop_sha256'],patch_grid=[28,28],patch_dimensions=1024,
                  prefix_tokens_excluded=prefix,patch_storage='float16 unnormalized tokens',
                  patch_layer='final_normalized' if args.layer_block is None else f'block_{args.layer_block}',
                  feature_spaces={'embeddings':'512-D normalized R6 identity projection',
                                  'backbone_features':'1024-D final backbone output before R6 identity projection',
                                  'intermediate_cls_features':None if args.layer_block is None else f'1024-D class token after zero-based block {args.layer_block}, before final normalization'},
                  torch_version=torch.__version__,timm_version=timm.__version__,torchvision_version=torchvision.__version__,
                  device=args.device,transport='PIL RGB JPEG quality92 then square448 ImageNet normalization',
                  validated_local_semantics=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(review_ids=np.array([r['review_id'] for r in rows]),embeddings=np.stack(globals_),
                 backbone_features=np.stack(backbone_features),metadata_json=json.dumps(metadata))
    if patches:payload['patch_features']=np.stack(patches)
    if intermediate_features:payload['intermediate_cls_features']=np.stack(intermediate_features)
    np.savez_compressed(args.output,**payload)
    print(json.dumps(metadata,indent=2),flush=True)


if __name__=='__main__':main()
