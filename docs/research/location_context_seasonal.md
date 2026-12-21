# Separate background classifier across seasons

**A dedicated background model is worth investigating.** The classifier learns
resident-area information that survives holding out entire cat identities.
That is evidence beyond the earlier November-only experiment. It is not yet
an improvement in final cat identification: development selected zero context
weight in every chronological fold, and forcing a small weight caused three
regressions without correcting any identities.

The user's Lot 50 point is valid: area evidence can reject a wrong Lot 50
candidate on another area's photo, even when Lot 50 cat recall is already
high. The evaluation now measures that direction explicitly.

## Corrected area definitions

The user confirms **Ginger and Zee share an area**. Their raw Catabase strings
are Zen Gardens Apartments and Mary Kay Apartments. This experiment merges
both into **Mary Kay / Zen Gardens**, including other cats assigned to those
areas. The source Catabase is unchanged. The previous Ginger-to-Zee prototype
regression should not have been interpreted as proof of a cross-area error;
the original report now has a correction notice.

Bookstore / First Baptist Church remains a shared area. Similar cats living
there receive the same location evidence; identifying one among them still
requires visual identity evidence. No location model is expected to solve
that within-area ambiguity by itself.

## Current data and a genuinely separate model

Production was read only at **9:47 PM CST on November 15, 2026**
(`2026-11-16T03:47:26Z`). A second check at **10:07 PM CST** confirmed the photo
CSV, Catabase export, station definitions, and R7.0.4 gallery still matched
the captured hashes. See [freshness evidence](location_context_seasonal_freshness.json).

The source is the current **15,106-crop, 125-cat** gallery, not a stale local
gallery. Sampled 1,148 primary photos from **21 months, January 2025 through
November 2026**, capped at eight per area/month with identity/date balancing.
Another 444 previously studied recent photos were copied for secondary reuse,
not added to the primary seasonal evaluation. There are no June/July 2026
samples in this saved gallery; this does not establish whether photos were
uploaded during those months.

All 1,592 original-file hashes are distinct. Research copies were verified
against their hashes; 693 reused copies had their original hashes freshly
checked on production. After masking, 118 close-ups had less than 20%
background and abstained, leaving 1,474 descriptors, including 1,083 primary
photos. Two perceptual duplicate unions were found; duplicate groups could
not cross scene train/development/test partitions.

The separate model is **ImageNet-pretrained MobileNetV3 Small**, with its
feature extractor frozen and a newly trained linear area-classification head.
It does not reuse the cat identity encoder. The retained trunk has **927,008
parameters**, and its saved weights occupy about **3.8 MB**. Each head adds
577 parameters per trained area. This is a trained scene readout, not full
backbone fine-tuning. The architecture and available pretrained weights are
documented by [torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).

Every annotated box was expanded by 10% per side and filled with neutral mean
pixels before feature extraction. The control classifier sees uniform images
with identical box-mask geometry and **no actual background pixels**. Both
models use identical head fitting and split rules. Masked-image examples were
visually inspected, but annotation completeness is not independently certified.

## Seasonal scene results

The [fixed protocol](location_context_seasonal_protocol.md) specifies six
chronological assessments, complete-photo/day splits, embargo windows,
training-only normalization and fitting, and development-only temperature and
fusion selection. All numbers below concern **agreement with resident-area
weak labels**, not independently verified capture-location accuracy.

| Held-out season | Trained areas | Supported test photos | Background model | Mask-only control |
| --- | ---: | ---: | ---: | ---: |
| Spring 2025 | 3 | 35 | 57.1% | 54.3% |
| Summer 2025 | 8 | 94 | 50.0% | 25.5% |
| Fall 2025 | 8 | 122 | 40.2% | 23.8% |
| Winter 2025–26 | 10 | 135 | 42.2% | 23.7% |
| Spring 2026 | 10 | 160 | 41.3% | 24.4% |
| Late 2026 | 10 | 208 | 42.3% | 20.7% |

Cold areas absent from fitting are reported separately in the machine report;
the agreement denominator includes supported areas only. The first fold is
particularly small. Late-2026 development has only four retained photos under
the fixed window, so its temperature and weight selection are poorly
supported. No dates/windows were changed after seeing outcomes.

![Seasonal agreement and Lot 50 discrimination](location_context_seasonal_results.png)

For **Lot 50 versus other recorded areas**, the within-fold pair-weighted AUC
is **0.869** for backgrounds and **0.768** for the mask-only control across five
supported seasonal folds. Scores from separately calibrated models are not
pooled into one global AUC. AUC measures ranking discrimination; it is not
an operating accuracy or calibrated confidence.

## Holding out the cat identities themselves

Because masks/framing can carry identity-associated cues, an additional
**post hoc diagnostic** excluded complete cat identities from scene fitting.
Photos containing a held-out cat could not enter training. Test photos had
only held-out cats, and near-duplicate groups could not cross the split.
Unsupported areas were reported explicitly. This diagnostic mixes dates and
is separate from the chronological seasonal tests.

Across **636 supported test photos** in five cat-grouped folds:

| Model input | Resident-area agreement | Lot 50 vs other areas AUC |
| --- | ---: | ---: |
| Masked real backgrounds | 31.1% | **0.831** |
| Mask geometry on blank backgrounds | 9.3% | **0.596** |

This supports learning location-related information from real scene pixels
without requiring the same named cats in training and test. It does not prove
complete removal of identity information, independence from photographer
habits, or accuracy against independently checked photo locations. The
geometry control itself shows why a blacked-out subject is not automatically
free of shortcuts.

## Does location improve identity retrieval?

The six disjoint seasonal test windows yield **1,013 reference-withheld query
crops**. Appearance-only first-pass matching is correct on **957 (94.47%)**.
Reference vectors come only from each fold's earlier training period.
Detection, rotation reranking, multi-cat assignment, and original encoder
training membership remain outside this experiment.

Both a positive resident bonus and signed location evidence were evaluated.
Signed evidence can lower an implausible area's candidates as well as raise
plausible ones; unknown/roaming candidates are neutral. A .06 cap permits at
most .06 relative score change between candidates. The development rule chose
**zero cap for every fold**, so the primary combined result is unchanged at
957/1,013. That result must not be described as a test of a nonzero blend.

A separate **post hoc fixed-cap diagnostic** applied .06 without choosing a
new setting from test outcomes. All thresholds are archived, including the
unfavorable results:

| Setting | Correct identities | False Lot 50 identities on other cats | False church identities on other cats |
| --- | ---: | ---: | ---: |
| Appearance only | 957 | 4 | 8 |
| Fixed .06 signed scene evidence, no confidence cutoff | 954 | 3 | 8 |

The reduction in false Lot 50 identities is real at the category-of-candidate
level, but it did **not** recover the correct identity: Aphrodite changed from
Eden (Lot 50) to Petal (Maintenance), still incorrect. Three correct identities
were lost elsewhere: two Garfield photos changed to Ginger and one Toothless
photo changed to Microwave. Generic vegetation produced highly confident
wrong scene predictions in the Garfield cases, showing that a softmax score
is not reliable evidence that the physical place is known.

Nine primary baseline errors were between cats both recorded at the church
area. Those are a separate appearance-identification problem. No deployment
setting is selected from the post hoc diagnostics.

## SAM masking feasibility

Tested the already installed **SAM2 Small** on 64 balanced source photos,
using annotated boxes, the union of returned masks, and a 9×9 dilation filter.
Median background retained increased from **85.2% with expanded rectangles**
to **93.2% with SAM masks**. Two close-ups crossed from below 20% usable
background to above it. Two tiny-foreground cases were flagged for review;
the flags are geometric checks, not established segmentation failures.
Representative sheets and both flagged cases were visually inspected.

![Original, rectangle-masked, and SAM2-masked examples](location_context_seasonal_mask_examples.jpg)

The SAM shapes clearly retain body outline, pose, and some scene-dependent
framing. More precise removal preserves scene pixels but does not by itself
guarantee less identity leakage. Dilated/irregular masks, mask-only controls,
and held-out-cat evaluation remain useful. This is a **masking feasibility
audit**, not a trained comparison of SAM-masked versus box-masked classifiers.

[SAM3](https://github.com/facebookresearch/sam3) can additionally segment an
open-vocabulary concept such as cats using text/examples. It is an option for
offline data preparation and detecting missed cats, but not a prerequisite
for testing this idea. The installed environment and production pipeline were
not replaced to obtain it. Training and inference masking policies would
need to be tested together before deployment.

## What this establishes

A separate lightweight scene classifier is feasible and has measurable
location-related signal, including for unseen cat identities. Lot 50 is a
useful recognition/exclusion target even when its own ID subset is already
strong. The present model is still too brittle to improve final identity
matching safely in these tests. A stronger location-specific fit, better
uncertainty handling, and checked physical-area labels are natural next
experiments; the current result is not a ceiling on the approach.

All scene labels are current resident profiles, which can be wrong for a
particular photo or historical date. Sampling is balanced by area/month and
does not reproduce the natural upload distribution. Full-corpus duplicate
auditing and end-to-end production evaluation have not been performed. No
production code, settings, encoder, detector, or gallery was changed.

## Reproduction and artifacts

- [Primary seasonal report](location_context_seasonal_report.json),
  [season summary](location_context_seasonal_summary.csv), and
  [1,013 paired query records](location_context_seasonal_per_query.csv).
- [Fixed-cap diagnostics](location_context_seasonal_diagnostics.json) and
  [changed cases](location_context_seasonal_fixed_cases.csv).
- [Cat-identity holdout diagnostic](location_context_seasonal_identity_holdout.json).
- [SAM feasibility records](location_context_seasonal_sam_audit.json).
- [Hashes and local model artifact locations](location_context_seasonal_provenance.json).

The separate backbone and twelve fitted seasonal/control heads remain under
ignored `cache/location_context/seasonal_20261116/`. They are research
artifacts, not activated models. Primary fitting can be reproduced with:

```powershell
.\.venv\Scripts\python.exe scripts\study_seasonal_location_context.py prepare
.\.venv\Scripts\python.exe scripts\fetch_location_context_photos.py --work cache\location_context\seasonal_20261116 --reuse-work cache\location_context\study_20261116
.\.venv\Scripts\python.exe scripts\study_seasonal_location_context.py extract
.\.venv\Scripts\python.exe scripts\study_seasonal_location_context.py run
```

`diagnose_seasonal_location_context.py` reuses saved heads without fitting new
ones. `audit_background_identity_shortcuts.py` performs the separate post hoc
cat-held-out fit. `study_seasonal_location_context.py sam-audit` reproduces
the SAM2 mask audit. Twelve integrity checks pass for area correction,
masking, negative evidence, abstention, nonoverlapping seasonal windows,
balanced metrics, paired regressions, and AUC edge cases.
