# Frozen-head preprocessing transfer probe

## Design

This fixed-box probe isolates image transport and crop preprocessing from detector behavior. It uses 12 quality-good corrected-cohort photos from 12 distinct cats, one photo per cat, with six known `large_body_patches` labels of 1 and six of 0. The subset was chosen before the paired run to balance the labels and include baseline policy emissions. That deliberate selection makes this a sensitivity probe, not an accuracy sample. The annotations are visual review labels, not certified ground truth.

For every source, the exact source photo SHA-256 and recorded normalized center-x/center-y/width/height box were verified against the cohort's private selection file and the current photo metadata snapshot. The unpadded crop was also reconstructed from the source at quality 95 and matched the corrected review-image SHA for all 12 inputs. The two primary routes use the same recorded box with 3% padding:

- `cat_crop_jpeg92_pad03`: crop the oriented source image at the fixed padded box, JPEG quality 92 encode/decode the crop, then resize to 448 square and apply ImageNet normalization.
- `bot_full_photo_maxedge_jpeg92_then_crop_pad03`: mirror the bot source opener (JPEG draft toward the max-edge target, EXIF transpose, RGB conversion, 5000-pixel long-edge bilinear enforcement), JPEG quality 92 encode/decode the full image, then crop the same fixed padded box and apply the same 448/ImageNet transform.

The probe also includes three diagnostic routes to separate effects: unpadded cat-crop JPEG, full-photo JPEG before a padded crop without max-edge resizing, and the saved quality-95 corrected crop re-encoded at quality 92. The source boxes are fixed; the script does not call YOLO or claim to measure detection or crop-localization error. Padding is varied only in the explicit unpadded-versus-3% control.

The R6 backbone and frozen head/gate were used without fitting or threshold changes. The enabled `large_body_patches` threshold is an uncalibrated logit threshold selected from training-only out-of-fold labels. The assessability gate is an annotation-knownness proxy, not physical visibility. The run measured feature cosine, raw trait-logit changes, gate outputs, and frozen-policy emission flips.

## Results

The primary paired comparison found very small representation changes in this selected set. Across 12 photos, crop-JPEG versus bot full-photo-JPEG/max-edge features had mean cosine `0.999658` (minimum `0.998860`), median absolute `large_body_patches` logit change `0.002634`, and maximum absolute change `0.009022`. The frozen policy emitted for 3 photos in each route, with no emission flips.

The ablations separated the main effects:

| Comparison | Mean feature cosine | Median absolute logit delta | Maximum absolute logit delta | Emission flips |
|---|---:|---:|---:|---:|
| Crop JPEG vs full-photo JPEG before the same padded crop, no resize | 0.999738 | 0.001836 | 0.009022 | 0 / 12 |
| Full-photo JPEG, no max resize vs 5000-pixel max-edge path | 0.999857 | 0.000000 | 0.004175 | 0 / 12 |
| Unpadded vs 3%-padded crop JPEG | 0.992168 | 0.012648 | 0.043699 | 1 / 12 |

Only three of the 12 sources exceeded the 5000-pixel long-edge cap. Padding changed the representation more than the transport-order or max-edge effects in this sample. The one padding-related emission flip was review ID 13. In the primary routes, the three emissions included one photo whose visual label was negative; this is reported as a reason not to infer correctness from stability. The IDs were selected partly to include baseline emissions, so these counts do not estimate precision or accuracy.

## Reproduction and provenance

Run the paired inference from the repository root with:

```powershell
.venv/Scripts/python.exe scripts/probe_appearance_preprocessing.py --device cuda
```

The script checks the source photo hashes, cohort box coordinates, current production photo-metadata hash, R6 checkpoint hash, and frozen artifact contracts. It writes all per-image boxes, source hashes, variant transport hashes, feature/logit/gate outputs, and summaries to [preprocessing_probe.json](../../cache/trait_poc/preprocessing_transfer/preprocessing_probe.json). The archived full JSON is [preprocessing_probe.json](preprocessing_transfer/preprocessing_probe.json); a compact metric and provenance summary is [summary.json](preprocessing_transfer/summary.json). The completed JSON SHA-256 is `0bb62f3a56ce391086d0f3033cc1d15ba8d68c1bc3743a97a87d9cb0f616510b`.

The 3% padding was not guessed: local `.venv` `tomcat.config.settings` resolved `cv_pad_pct=0.03`, `cv_max_image_dim=5000`, and `cv_clf_imgsz=448` for this run. A separate read-only SSH inspection on `tomcat-bot` of the current production checkout's `.venv` `Settings` confirmed the same values. This confirms the checked-out configuration, not the live daemon's in-memory settings.

The probe is limited to 12 selected photos from 12 cats. It does not validate threshold transfer, physical visibility, model accuracy, production deployment, or YOLO box quality. It shows only that, with a recorded box held fixed, the measured cat-crop and full-photo transport routes had little effect on this head's scores for these examples; crop padding produced a larger difference.
