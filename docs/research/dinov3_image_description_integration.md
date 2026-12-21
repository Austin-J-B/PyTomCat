# DINOv3 image appearance description integration

## Current path

The research feature path is opt-in through `CV_RESEARCH_APPEARANCE_DESCRIPTIONS` (default `false`). When enabled, the identify pipeline requests the final pooled 1024-D R6 backbone vector from the existing detector-expanded cat crop, alongside the normal 512-D identity embedding. The local scorer checks the frozen head and policy hashes and requires the matching R6 checkpoint SHA-256, feature space `backbone_output`, stage `final_backbone_pooled_before_identity_projection`, region `whole_cat`, and the production preprocessing contract. It returns signed logits and emits only positive phrases allowed by the frozen policy. Output is explicitly marked research-only, uncalibrated, and not an identity explanation.

The assessability gate is an annotation-knownness proxy. It decides whether a trait score is eligible for the phrase policy; it does not establish that a physical trait is visible. Inactive traits, gate-ineligible results, and scores below threshold abstain. No annotation labels or identity manifests are read at inference. Training and evaluation hashes remain model provenance; request image hashes are stored separately and are not compared with the fixed evaluation-feature hash.

The Discord identify response labels any emitted cues “Experimental appearance cues (not an ID explanation).” Raw backbone vectors and trait logits stay inside the vision pipeline and are not added to the user-facing result. The identity ranking path is unchanged when the setting is off, and its ordinary embedding result is retained if the optional feature path is unavailable.

## Production compatibility

The tracked `HEAD` worker and backend files match the production R6 source hashes captured read-only over SSH on 2026-10-23: `cloud/modal/cv_inference.py` SHA-256 `de02e0ddca7250f508f9da0393be137744bba7e40e6b23153d31608703149553`; `tomcat/vision/backend.py` SHA-256 `496cf8388146301dda468653739251e3a4a3d0f73cfd5f9ca1cb914231f3c8e9`. The current working-tree changes add the opt-in backbone feature response, but those changes are not present in that production snapshot. With the old Modal worker, the backend retries the ordinary identify call and the appearance-description branch receives no feature contract, so it abstains. The optional Modal feature endpoint must be deployed before the bot can emit these cues in production. The standalone local CLI does not depend on a deployed Modal worker.

The worker path follows the inspected production architecture: the full RGB photo is JPEG quality-92 transported, decoded, detector-expanded to a cat crop, then resized to 448 square and ImageNet-normalized before the final pooled R6 backbone output is taken. The checkpoint hash is measured from the loaded worker checkpoint, rather than accepted from the request. This preprocessing differs from the standalone CLI, which re-encodes the already-cropped cat image as JPEG quality 92 before resizing. These are separate request contracts (`source_photo_jpeg92_then_detector_crop` and `cat_crop_jpeg92`); the frozen training thresholds have not been specifically validated for the worker's detector-crop variant, so worker results carry a `request_preprocessing_differs_from_training` covariate-shift warning.

## Functional inference evidence

The standalone frozen CLI is `scripts/describe_cat_image.py`. It accepts already-cropped single-cat images, or a full image with an explicit normalized bounding box; it does not run detection. An example invocation is:

```powershell
.venv/Scripts/python.exe scripts/describe_cat_image.py `
  --image cache/trait_poc/distinctive_review/images/review_001.jpg `
         cache/trait_poc/coat_review_corrected/images/review_020.jpg `
  --weights weights/R6_cat_DINOv3_encoder.pth `
  --head cache/trait_poc/frozen_head/expanded_transfer/transfer_head.npz `
  --trait-policy cache/trait_poc/frozen_head/description_policy/policy.json `
  --gate cache/trait_poc/frozen_head/assessability_gate/gate.npz `
  --gate-policy cache/trait_poc/frozen_head/assessability_gate/policy.json
```

An actual local CLI run scored three previously cached review crops (IDs 1, 3, and 8) and three corrected-cohort crops (IDs 1, 20, and 32). The recomputed `large_body_patches` logits for the first three matched the archived feature-preview scores to floating-point precision (absolute differences 0, `5.6e-17`, and `2.8e-17`). All three corrected-cohort examples returned structured abstentions. This demonstrates the CLI crop-JPEG feature extraction, contract validation, head/gate scoring, and abstention behavior; it is not an accuracy evaluation and does not validate the distinct worker detector-crop preprocessing. The complete outputs are in [runtime_reproduction.json](../../cache/trait_poc/frozen_head/runtime_reproduction.json), and the invocation/resource details are in [appearance_description_service.md](appearance_description_service.md).

## Limits

- The current frozen policy enables only `large_body_patches`; `white_nose_blaze` is inactive. No additional phrase is emitted for inactive traits.
- Scores are uncalibrated logits, not probabilities or confidence estimates.
- The data are small and clustered by cat. The previous 51-photo preview emitted a phrase on 5 photos and abstained on 46; these counts are coverage evidence, not correctness evidence. Its assessability audit also showed association with trait status, so gate-positive must not be interpreted as physical visibility.
- A model phrase is a possible appearance cue, not a verified description of a specific photo and not an explanation for an identity match.
- Current production Modal source lacks the optional feature response. This bot path remains dormant in production until a compatible worker is deployed and its source/checkpoint contract is verified.
