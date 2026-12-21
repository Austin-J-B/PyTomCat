# Appearance description review quickstart

This is an offline, research-only appearance preview. It does not identify a cat, explain an identity match, send a Discord message, or deploy a worker. The bot integration defaults off. The added Modal worker source is not deployed in the R6 production snapshot.

## Read the saved example without model weights

The precomputed functional example is [positive_functional_review_019.json](../frozen_head/image_service/positive_functional_review_019.json). Its input crop is archived as [example_cat_crop.jpg](example_cat_crop.jpg), with source and SHA-256 details in [example_cat_crop_provenance.json](example_cat_crop_provenance.json). The archived image has the same SHA-256 as the payload used for the saved inference.

To inspect the saved output in PowerShell from the repository root:

```powershell
Get-Content docs/research/frozen_head/image_service/positive_functional_review_019.json
```

The saved output emitted one possible appearance cue. Its score and phrase were also compared against the cached result; this is a reproducibility example, not an accuracy claim.

## Optional raw-image inference

The local CLI treats each input as an already-cropped, single-cat image. For a whole photo, provide an explicit normalized `--bbox`; the CLI does not detect cats. It JPEG-encodes the crop at quality 92, resizes it to 448×448, applies ImageNet normalization, and runs frozen R6 backbone inference.

The exact `weights/R6_cat_DINOv3_encoder.pth` checkpoint is required and is not bundled here. Its expected SHA-256 is `c88e7bc9fb2bdc065201aeef662c262f717fcd6aeec953068b051b094b2eec22`. It is about 1.2 GB, and the ViT-L model needs additional memory for loading and activations. The head, trait policy, gate, and gate policy below are archived in the repository and checked against their recorded hashes. The existing Python environment must include PyTorch, timm, torchvision, Pillow, and NumPy.

The recorded local inference used the workspace `.venv` versions PyTorch 2.4.1+cu121, timm 1.0.30, torchvision 0.19.1+cu121, Pillow 12.2.0, and NumPy 1.26.4. These are the observed versions for the archived functional run, not a newly tested cross-platform compatibility range.

```powershell
.venv/Scripts/python.exe scripts/describe_cat_image.py `
  --image docs/research/review/example_cat_crop.jpg `
  --weights weights/R6_cat_DINOv3_encoder.pth `
  --head docs/research/frozen_head/automatic_descriptions/transfer_head.npz `
  --trait-policy docs/research/frozen_head/automatic_descriptions/trait_policy.json `
  --gate docs/research/frozen_head/automatic_descriptions/assessability_gate.npz `
  --gate-policy docs/research/frozen_head/automatic_descriptions/assessability_policy.json `
  --output appearance_review_output.json
```

The result is written locally as structured JSON with research-only, uncalibrated logits and abstention reasons. The assessability gate models whether the original annotation process supplied a label, not verified physical visibility. A description is a possible appearance cue and is explicitly marked as not an identity explanation.

The integrated bot path is opt-in via `CV_RESEARCH_APPEARANCE_DESCRIPTIONS=true`. It uses full-photo JPEG-92 transport followed by a padded detector crop and 448×448/ImageNet preprocessing, so its preprocessing differs from the CLI crop-JPEG path; the service records this variant and a shift warning. Existing deployed remote workers without the opt-in feature contract fail closed to the unchanged identity output.
