# Location context: preliminary offline protocol

Recorded before scoring the new production snapshot on 2026-11-16 UTC.
This work changes no production settings, encoder, detector, or gallery.

## Question and inputs

Can a bounded location adjustment improve identity retrieval, and can masked
photo backgrounds supply useful location information? Use a newly downloaded,
hash-verified production gallery, current photo labels, current cat location
roster, and station definitions. Preserve the raw snapshot in ignored cache/.

The photo CSV has no independent capture-location column. A cat's profile
location is a **weak resident-area label**, not verified location for a photo.
Never call a location inferred from the query's true identity an observed
background prediction. Report such an arm only as an optimistic roster-hint
sensitivity analysis. Cats may roam and the current roster is not historical.

## Fixed retrieval split

- Identity references: photo-metadata gallery records dated through September
  30, 2026. Exclude Discord feedback records with no aligned source photo.
- Development: October 15–31, 2026. Choose a fusion weight here only.
- Test: November 1 onward, as available in the downloaded gallery.
- Preserve a 14-day embargo between references and development; all test
  queries are more than a month after the reference cutoff.
- Require current source labels to agree with gallery labels. Exclude repeated
  source keys/URLs/messages across reference and query partitions and flag
  queries with reference cosine >= .9999 as suspected duplicates.
- Treat cats missing from references separately; do not silently count them as
  ordinary known-identity retrieval queries. Encoder training membership is
  unknown, so this is a reference-withheld retrieval study, not a claim about
  fully unseen encoder-training data or live end-to-end accuracy.
- Identity score is maximum cosine over each cat's saved reference vectors,
  matching the production first-pass aggregation. Rotation reranking, detector
  misses, and multi-cat joint assignment are outside this first-pass study.

## Background experiment

Select at most 24 reference photos per weak area, balancing identities and
dates. Prefer recent reference photos, but take none after the reference cutoff.
Use all development/test photos with eligible identity queries. Transfer
resized research copies from production and retain hashes of the originals.

Mask **every annotated box**, expanded by 10% per side, before extracting
features; keep an image only if at least 20% background remains. Normalize
masked pixels to the ImageNet mean and extract the L2-normalized 1024-D pooled
backbone output from the local frozen R6 DINOv3 checkpoint at square 224 px.
This is an experimental scene descriptor, not a calibrated location model.

Score each area by mean of its top three reference-photo cosines. The primary
diagnostic excludes all background references sharing any annotated cat with
the query photo. This exclusion uses truth only to remove possible identity
shortcuts, never to select the predicted location or identity. Also report an
ordinary all-reference diagnostic. Missing area support and unusable scenes
must abstain. Photo-location accuracy is only weak-roster agreement unless
independent location annotations are obtained.

## Fusion and reporting

Add a positive bounded bonus to candidates resident in the predicted area.
Scene strength is clip((best area cosine - second area cosine) / .10, 0, 1).
Choose the bonus cap from {0, .01, .02, .04, .06} by development cat-macro top-1,
then development photo-micro top-1; break ties toward the smaller cap. Use the
same selected cap unchanged on test. The cap includes zero, allowing a null
result. No hard location filtering and no promotion of unknown identities to
known ones merely from location.

Report appearance-only, optimistic roster-hint, background-assisted, and
deliberately wrong-hint sensitivity arms. Show top-1/top-5, cat-macro top-1,
paired corrections/regressions, area coverage, reference/query counts, and
case tables. Bootstrap differences by cat as exploratory uncertainty, not
proof of production improvement. Inspect representative masked scenes and
failures. Record all exclusions, data hashes, descriptor details and timings.
