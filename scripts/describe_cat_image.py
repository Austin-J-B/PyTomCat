"""Generate research-only appearance phrases from one or more cat crops.

The input must already be a single-cat crop. For a whole photo, pass an
explicit normalized `--bbox x0 y0 x1 y1`; this CLI does not run detection.
The local R6 checkpoint and timm/PyTorch runtime are large (about 1.2 GB for
the checkpoint plus model activations). Scoring heads alone needs NumPy only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PREPROCESSING = 'PIL RGB JPEG quality92 then square448 ImageNet normalization'
FEATURE_STAGE = 'final_backbone_pooled_before_identity_projection'


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def crop_image(image, bbox):
    from PIL import ImageOps
    image = ImageOps.exif_transpose(image).convert('RGB')
    if bbox is None:
        return image
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError('Normalized bbox must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1')
    px = (round(x0 * image.width), round(y0 * image.height),
          round(x1 * image.width), round(y1 * image.height))
    return image.crop(px)


def load_encoder(weights_path: Path, device: str, expected_sha256: str):
    import torch
    import timm

    actual = sha_file(weights_path)
    if actual != expected_sha256:
        raise ValueError(f'R6 checkpoint hash mismatch: expected {expected_sha256}, got {actual}')

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model('vit_large_patch16_dinov3', pretrained=False, num_classes=0)
            self.head = torch.nn.Sequential(torch.nn.Linear(1024, 512, bias=True),
                                            torch.nn.BatchNorm1d(512), torch.nn.PReLU())

    model = Encoder()
    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    return model, torch


def backbone_feature(image, model, torch, device: str):
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor

    buffer = io.BytesIO()
    image.convert('RGB').save(buffer, format='JPEG', quality=92)
    buffer.seek(0)
    from PIL import Image
    with Image.open(buffer) as transported:
        transform = Compose([Resize((448, 448)), ToTensor(),
                             Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
        batch = transform(transported.convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode():
        tokens = model.backbone.forward_features(batch)
        pooled = model.backbone.forward_head(tokens)
    vector = pooled[0].detach().float().cpu().numpy()
    if vector.shape != (1024,):
        raise ValueError(f'Unexpected final backbone feature shape: {vector.shape}')
    return vector


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--image', type=Path, nargs='+', required=True,
                    help='Single-cat crop(s); full photo requires an explicit --bbox')
    ap.add_argument('--bbox', type=float, nargs=4, metavar=('X0', 'Y0', 'X1', 'Y1'),
                    help='Optional normalized crop box within every supplied image')
    ap.add_argument('--weights', type=Path, required=True, help='Exact R6_cat_DINOv3_encoder.pth checkpoint')
    ap.add_argument('--head', type=Path, required=True)
    ap.add_argument('--trait-policy', type=Path, required=True)
    ap.add_argument('--gate', type=Path, required=True)
    ap.add_argument('--gate-policy', type=Path, required=True)
    ap.add_argument('--device', default=None, help='Defaults to CUDA when available, otherwise CPU')
    ap.add_argument('--output', type=Path, help='Optional JSON output file; stdout always receives results')
    args = ap.parse_args()

    from PIL import Image
    import torch
    from tomcat.vision.appearance_description import (
        EXPECTED_FEATURE_SPACE, EXPECTED_INPUT_REGION, EXPECTED_REVISION,
        load_appearance_description_models, describe_backbone_features,
    )

    models = load_appearance_description_models(args.head, args.trait_policy, args.gate, args.gate_policy)
    if args.device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    encoder, torch = load_encoder(args.weights, device, models['head_metadata']['weight_sha256'])
    outputs = []
    for path in args.image:
        payload = path.read_bytes()
        with Image.open(io.BytesIO(payload)) as source:
            crop = crop_image(source, args.bbox)
        vector = backbone_feature(crop, encoder, torch, device)
        outputs.append(describe_backbone_features(
            vector, models,
            encoder_revision=EXPECTED_REVISION,
            weight_sha256=models['head_metadata']['weight_sha256'],
            feature_space=EXPECTED_FEATURE_SPACE,
            feature_stage=FEATURE_STAGE,
            input_region=EXPECTED_INPUT_REGION,
            preprocessing=PREPROCESSING,
            request_id=path.stem, request_payload_sha256=sha_bytes(payload)))
    rendered = json.dumps(outputs, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered)


if __name__ == '__main__':
    main()
