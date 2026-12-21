# Lot 50 scene fine-tuning pilot

Recorded November 15, 2026 (America/Chicago), before model fitting.
Research only; no production model/ranking changes or external messages.

## Objective and provenance

Train a separate lightweight Lot 50-versus-elsewhere classifier on masked
photos and measure when it should abstain. Previous multi-area experiments
trained only a readout; this pilot updates MobileNetV3 Small feature blocks.
Use a fresh production snapshot and preserve all previous experiments.

Cat residence is a weak photo-location label. Build a reviewable benchmark
that keeps separate fields for residence, independent caption/location
evidence, and whether the visible background is distinctive. Do not promote
a residence label to verified location. Relevant original photo messages may
be retrieved with bounded GET-only requests; retain raw captions only under
ignored cache and expose redacted relevant evidence in the review artifact.
Map/landmark references establish geography, not the location of a generic
grass or pavement image. If independent labels are sparse, report that
limitation instead of inventing a gold benchmark.

## Data and fixed split

- Existing primary seasonal sample supplies weak training/development labels.
- Train: January 1–December 31, 2025.
- Development: January 15–May 31, 2026; this larger window avoids the four-photo
  development problem found in the prior late-2026 assessment.
- Historical test: August 1–November 15, 2026 from the existing primary sample.
  Previously inspected test results make this a follow-up pilot, not globally
  untouched confirmatory evidence.
- Add up to 20 **previously unused** gallery photos for each binary class and
  month in August–November 2026, balanced across cats/dates. Reserve all these
  new photos from fitting and checkpoint/threshold choice.
- Exclude repeated source/message, original-file hash, and selected-image
  near-duplicate groups across partitions. Keep complete photos together.
- Reserve photos with explicit independent location evidence from fitting;
  record their source and label uncertainty. Cat identity is never a model
  input or classification target.

Reserve hash-selected cat identities (SHA256 of `lot50pilotcat:` plus the
canonical name, modulo five equals zero) from fitting and development. Any
photo containing such a cat is reserved. Report this identity-held-out
diagnostic separately from chronological tests. Before masking, also run the
existing detector at confidence .10 and union additional cat boxes with the
annotations, to reduce leakage from unannotated cats. No detector is trained.

## Model candidates and masking

Use the official torchvision MobileNetV3 Small ImageNet checkpoint with pooled
576-D features and a dropout(.2)+linear binary head. Warm the head for two
epochs, then fine-tune the last four feature blocks for eight epochs. Keep
BatchNorm running statistics fixed. Use AdamW, head LR .001, feature LR .0001,
weight decay .0001, batch size 32, balanced binary cross-entropy, fixed seeds
0 and 1 for the two real-background candidates. Select checkpoint by
development balanced binary cross-entropy only, never test results.

Compare expanded rectangle masks and existing SAM2 Small union masks with a
9x9 dilation filter; fallback to expanded boxes when SAM produces no mask or
an incomplete prompt count. Retain >=20% background. A mask-only control
removes all real scene pixels. Training adds mild brightness/contrast/color
variation and horizontal flipping; evaluation is deterministic square224.
Do not assert that a precise silhouette eliminates identity cues.

## Abstention and evaluation

Fit a single score temperature on development from {.5,1,2,4}. For each
direction, choose the threshold with greatest development coverage whose
Wilson 95% lower precision bound is >=.90 and with >=10 assertions. If no
threshold qualifies, abstain for that direction. A score is not a location
certainty. Report coverage, point precision and interval, wrong assertions,
and unknown/abstain separately for both Lot 50 and elsewhere.

Report AUC, class-balanced accuracy, checkpoint selection, calibration size,
seed stability, and abstention for historical and newly reserved photos.
Verified-location and residence-only results must have distinct denominators.
Inspect uncertain, confidently wrong, and representative cases. Do not tune
identity fusion in this phase; only consider it after trustworthy location
assertions have been demonstrated.
