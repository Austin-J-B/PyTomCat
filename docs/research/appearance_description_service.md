# Research appearance description service

For an offline-first runnable example using versioned image and model artifacts, see [`review/QUICKSTART.md`](review/QUICKSTART.md).

The shared NumPy-only service is `tomcat.vision.appearance_description`. It accepts one production-matched R6 feature vector (1024-D final pooled backbone output before the identity projection) and returns a short possible-appearance phrase or abstentions. The separately loadable assessability gate is only an annotation-knownness proxy; it is not physical visibility ground truth. Scores are logits, not probabilities, and the output explicitly sets `actual_ID_explanation` to false.

## Model and source guards

The service checks the transfer head file hash against the description policy, and the assessability gate hash against its gate policy. It also checks R6 revision, checkpoint SHA-256, feature space, stage, input region, normalization, and preprocessing contract. Each request supplies the actual encoder revision and checkpoint hash plus `feature_space=backbone_output`, `feature_stage=final_backbone_pooled_before_identity_projection`, and `input_region=whole_cat`. The accepted preprocessing values are the CLI/training cat-crop JPEG-Q92 contract and the explicitly separate detector-crop contract, which includes EXIF orientation and `CV_MAX_IMAGE_DIM` max-edge limiting (default 5000) before full-photo JPEG-Q92 transport.

Training feature/annotation/manifest hashes remain model provenance. The frozen policy also records the hash of its earlier 51-photo evaluation features; that evaluation hash is not compared to request payloads. Each request may include a payload SHA-256, which is recorded separately and explicitly marked as not model provenance. Prediction reads no annotation labels or identity manifests.

The bot's opt-in defaults use archived matching artifacts, so a clean checkout does not depend on ignored cache files:

- `CV_RESEARCH_APPEARANCE_HEAD=docs/research/frozen_head/automatic_descriptions/transfer_head.npz`
- `CV_RESEARCH_APPEARANCE_POLICY=docs/research/frozen_head/automatic_descriptions/trait_policy.json`
- `CV_RESEARCH_ASSESSABILITY_GATE=docs/research/frozen_head/automatic_descriptions/assessability_gate.npz`
- `CV_RESEARCH_ASSESSABILITY_POLICY=docs/research/frozen_head/automatic_descriptions/assessability_policy.json`

The cached originals and archived copies have matching SHA-256 hashes for all four files. Environment overrides remain available; descriptions stay disabled unless `CV_RESEARCH_APPEARANCE_DESCRIPTIONS=true`.

The local CLI also requires the exact `weights/R6_cat_DINOv3_encoder.pth` checkpoint matching the SHA in the head metadata. It runs frozen inference only. The checkpoint is about 1.2 GB on disk and needs additional RAM/VRAM for the ViT-L model and activations; CUDA is used when available, otherwise inference falls back to CPU.

## Raw crop CLI

`describe_cat_image.py` accepts one or more image paths. Each path must already be a single-cat crop. It does not run detection. For a full photo, callers must supply an explicit normalized `--bbox x0 y0 x1 y1`; the box applies to every image in the invocation after EXIF orientation is applied.

Example:

```powershell
.venv/Scripts/python.exe scripts/describe_cat_image.py `
  --image docs/research/review/example_cat_crop.jpg `
  --weights weights/R6_cat_DINOv3_encoder.pth `
  --head docs/research/frozen_head/automatic_descriptions/transfer_head.npz `
  --trait-policy docs/research/frozen_head/automatic_descriptions/trait_policy.json `
  --gate docs/research/frozen_head/automatic_descriptions/assessability_gate.npz `
  --gate-policy docs/research/frozen_head/automatic_descriptions/assessability_policy.json `
  --output cache/local_appearance_review.json
```

The input is converted to RGB, re-encoded as JPEG quality 92, decoded, resized to 448×448, and ImageNet-normalized to match the production transport. The CLI outputs structured per-trait logits, emitted phrases, explicit abstention reasons, artifact hashes, and the source payload hash. It does not output identity or identity explanations.

## Runtime evidence

Actual local frozen inference was run on three crops from the earlier 51-photo evaluation set and three corrected-coat crops. The cached `large_body_patches` logits matched the original cached scores for review IDs 1, 3, and 8 to floating-point precision (absolute differences 0, 5.6e-17, and 2.8e-17). The three corrected-coat examples produced structured abstentions; they are functional examples only and are not accuracy evidence. Full output is archived at `docs/research/frozen_head/image_service/runtime_reproduction.json`.

A fresh raw-image CLI inference on `review_019.jpg` emitted “Possible appearance cues: large contrasting coat patches on the body.” Its `large_body_patches` logit was 0.40891996446724965 versus the cached 0.4089199644672499 (absolute difference 2.22e-16), and the emitted phrase matched the cached score under the current policy. This is one functional reproducibility example, not an accuracy result. The structured output, comparison, and both accepted preprocessing-contract examples are archived at `docs/research/frozen_head/image_service/positive_functional_review_019.json`, `positive_functional_review_019_comparison.json`, and `preprocessing_contract_examples.json`. The crop-Q92 variant has no shift warning, while the detector-crop variant sets it true.

The description policy currently enables only `large_body_patches`; `white_nose_blaze` is inactive and always abstains. No threshold or caption was changed as part of this service work.

## Bot integration status and preprocessing variants

The opt-in bot path is controlled by `CV_RESEARCH_APPEARANCE_DESCRIPTIONS` and defaults off. It is separate from the identity score and ranking; any phrase is placed only in an explicitly experimental field and is not an explanation of an identity match. The 1024-D request feature is stripped before the result is rendered.

The bot worker contract is `source photo EXIF-transposed RGB max-edge-limited by CV_MAX_IMAGE_DIM (default 5000) then JPEG quality92 transport, worker decode, padded detector crop, square448 ImageNet normalization`, distinct from the crop-file CLI contract. `identify()` EXIF-transposes the source, applies `_enforce_max_dim` using `CV_MAX_IMAGE_DIM` (default 5000 pixels on the long edge), then sends the full source photo as RGB JPEG quality 92. The worker decodes it, takes the padded detector crop, then resizes and ImageNet-normalizes that crop to 448×448. It does not JPEG-encode the detector crop a second time. The service records this as `source_photo_jpeg92_then_detector_crop`, marks `preprocessing_shift_warning=true`, and identifies the request preprocessing separately from the crop-Q92 training variant. The local CLI and training feature path use a cat crop encoded as JPEG quality 92 before resize; their variant is `cat_crop_jpeg92` and has no variant warning.

The added Modal worker source is not deployed as of the R6 production snapshot. Calls to an existing remote worker without the optional feature contract fail closed, leaving the ID result unchanged until an explicit deployment. The service continues to reject wrong checkpoint hashes, revisions, feature spaces, stages, input regions, or unrecognized preprocessing contracts.
