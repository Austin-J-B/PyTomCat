# Preliminary location-context study

**User correction, November 15:** Ginger and Zee share an area. The original
experiment treated Mary Kay Apartments and Zen Gardens Apartments separately,
following raw profile strings. The Ginger-to-Zee ranking change below is a
real prototype regression, but its interpretation as a cross-area error was
unsupported. The seasonal follow-up merges those area labels and separately
tests positive and negative location evidence. See its
[fixed protocol](location_context_seasonal_protocol.md). Historical results
below are preserved rather than silently recomputed under new labels.

Location is worth investigating, but the first background prototype does not
improve held-out identity accuracy. A correct resident-area hint has modest
potential; extracting that hint reliably from arbitrary backgrounds remains
the unresolved part. No production code, settings, weights, or galleries were
changed by this study.

## Fresh production data

Captured production read-only on **November 15, 2026 at 9:18 PM CST**
(`2026-11-16T03:18:15Z`). The snapshot contains:

- Current auto-selected on-disk **R7.0.4** gallery: **15,106 crops, 125 cats**.
- **14,348 photo CSV rows**, with the newest timestamp November 15 at
  `22:55:34.912Z`. This row count includes blank/duplicate metadata rows.
- The current Catabase export: 179 named profiles with current resident areas.
- Current station definitions and 329 Discord feedback records. Feedback
  records were inventoried, but excluded from retrieval because their gallery
  entries lack aligned source-photo timestamps.

All transferred input files passed SHA-256 verification. A second production
check at **9:37 PM CST** confirmed that the photo CSV, Catabase export, station
definitions, and R7.0.4 gallery still matched the captured bytes. See the
[freshness check](location_context_freshness.json). Raw data remains in ignored
`cache/location_context/production_20261116/`; credentials were not copied.
The gallery selection is verified from configuration and disk; the worker's
in-memory gallery was not independently inspected.

## Evaluation

The [protocol](location_context_protocol.md) was written before inspecting
scores. Identity references use 13,960 existing production crop embeddings
dated through September 30. Development uses **375 crops from 45 cats** on
October 15–31; test uses **204 crops from 36 cats** on November 1–12. Newer
photo records were captured, but have no vectors in this saved gallery and
therefore are not part of this evaluation.

Queries and references are separated in time, with a 14-day embargo before
development. Source URL/message overlaps are excluded. Twelve duplicate CSV
serial rows were found; four serials with conflicting annotations were
excluded. No remaining query had reference cosine >= .9999. All 125 candidate
cats have at least one reference. Within the 787 exported research photos,
there were no repeated original-file hashes. This is not a complete
perceptual-duplicate audit of the full photo archive.

The baseline takes the maximum cosine over each cat's reference vectors,
matching the production **first-pass** aggregation. It bypasses detection,
rotation reranking, and multi-cat joint assignment. The encoder is unchanged;
its original training membership is unknown. These results are not estimates
of live bot accuracy or evaluation on entirely unseen encoder-training data.

## Results on November test crops

| Method | Correct / 204 | Top-1 | Cat-macro top-1 | Corrected / regressed |
| --- | ---: | ---: | ---: | ---: |
| Appearance only | 189 | 92.65% | 86.56% | — |
| Optimistic recorded-area hint | 191 | 93.63% | 87.24% | 2 / 0 |
| Masked background, excluding same-cat scene references | 189 | 92.65% | 85.63% | 1 / 1 |
| Masked background, all scene references | 189 | 92.65% | 85.63% | 1 / 1 |

**The optimistic area-hint arm is not an observed location result.** It looks
up the true query cat's current Catabase area, assumes that area is the right
hint, and then adjusts every resident candidate equally. This measures
sensitivity to a correct hint; it must not be presented as background
recognition accuracy or a deployable gain. Multi-area and roaming profiles
abstain in this arm. Even this favorable arm changes one incorrect identity
to another incorrect identity in addition to its two corrections.

The largest area bonus was capped at .06 cosine-score units. The strict
background arm selected .02, and the all-reference background arm selected
.04. Caps came from a fixed five-value grid including zero, selected on
development cat-macro accuracy, with ties preferring smaller caps. Nothing
was retuned after viewing test outcomes. Cat-bootstrap intervals include zero
for all reported test differences; the sample is too small for a firm claim
of improvement.

Seven of the 15 baseline test mistakes are between cats sharing a recorded
area. An equal area bonus cannot distinguish those pairs. Among the eight
cross-area mistakes, the correct identity is not always close enough in
appearance score for a mild bonus to recover it.

## Lot 50

The Catabase mapping exists and is usable: **38 of the 125 gallery identities
are recorded at Lot 50**. In this particular November subset, **43 crops from
nine Lot 50 cats were already correct** with appearance alone. All arms retain
43/43, so this subset offers no Lot 50 test errors to fix. This does not imply
perfect recognition of all 38 cats, all viewpoints, or all production photos.

The October development subset does contain Lot 50 mistakes, but those are
development observations, not independent evidence of a gain. Full counts for
every area are in the [area table](location_context_areas.csv), and the
[candidate roster](location_context_roster.csv) preserves the actual mapping
used. Unknown/missing areas and "All over!" profiles are not hard-filtered.

## Background prototype and case review

Downloaded **787 resized research copies** from production. All annotated cat
boxes were expanded 10% per side and filled with the ImageNet mean before
feature extraction. Sixty-six photos with less than 20% background remaining
abstained, leaving **721 scene descriptors**. Original-file and research-copy
hashes are retained in the ignored photo transfer manifest.

The frozen local R6 DINOv3 backbone produced normalized 1024-dimensional
descriptors at 224 px. No model was trained. Each area score is the mean of
its top three reference similarities, using **244 reference scenes across 12
weakly labeled areas**. The area bonus shrinks when the top two scene scores
are close. Its strength is a heuristic, not a calibrated probability.

The stricter diagnostic removes reference scenes sharing any annotated cat
with the query. The true identity is used only for this exclusion, never to
choose a predicted area. The ordinary all-reference arm is also reported.
Single-cat areas lose reference support under the strict exclusion; for
example, removing Microwave's reference scenes removes the main Chemistry
examples. Among test crops with a usable scene and unique weak area, strict
scene-to-roster agreement is 46/169 (27.2%); when the weak true area still has
eligible reference support it is 46/131 (35.1%). The all-reference arm agrees
on 93/169 (55.0%). **These are agreements with resident-area labels, not
accuracy against independently verified photo locations.**

Representative outcomes:

| Photo | Labeled cat | Appearance result | Background-assisted result | Interpretation |
| --- | --- | --- | --- | --- |
| sn15984 | Atzi | Twix | Twix | A correct recorded-area hint fixes this; the scene hint does not. |
| sn15987 | Mazatl | Faye | Mazatl | Background context resolves a close cross-area match. |
| sn16128 | Ginger | Ginger | Zee | A Mary Kay scene hint overrides a correct close match. |
| sn15996 | Faye | Faye | Faye | Lot 50 context is recognized; identity was already correct. |

![Original photos and masked background inputs for representative cases](location_context_cases.jpg)

The masks and cases were visually inspected. Scene recognition remains hard
when the image shows generic grass, pavement, a wall, darkness, or a close-up.
The scene descriptor was trained for cat identity rather than location, the
reference set is small, and location labels are only roster-derived. This
experiment does not establish that a dedicated scene model would fail.

## Practical implication

The direct next pilot is an optional **known location hint** applied only as a
bounded adjustment. Automatic background-based boosting is not supported for
deployment by this prototype. Improving background recognition needs a
separate location task and independently checked photo-area examples; current
resident lists can supply weak training labels, but cannot certify where
every photo was taken. The frozen detector and identity encoder need no
change for either experiment.

## Reproduction and artifacts

- [Machine-readable results](location_context_report.json)
- [All 579 paired development/test query outcomes](location_context_per_query.csv)
- [Area counts](location_context_areas.csv) and [candidate roster](location_context_roster.csv)
- `scripts/snapshot_location_context.py`: read-only, hash-verified SSH capture.
- `scripts/fetch_location_context_photos.py`: resized, hash-audited photo copies.
- `scripts/evaluate_location_context.py`: prepare, extract, and evaluate commands.
- `scripts/test_location_context.py`: six checks for masking, annotation
  alignment, ambiguous areas, cat-balanced metrics, and paired regressions.

From the repository root, the three evaluation stages are:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_location_context.py prepare
.\.venv\Scripts\python.exe scripts\fetch_location_context_photos.py
.\.venv\Scripts\python.exe scripts\evaluate_location_context.py extract
.\.venv\Scripts\python.exe scripts\evaluate_location_context.py evaluate
```

The archived report additionally includes descriptive area-overlap and
reference-support diagnostics added after the fixed evaluation. Re-running
`evaluate` reproduces the primary metrics in ignored cache; these extra
descriptive summaries do not alter selected caps or predictions. Input,
descriptor, checkpoint, and script hashes are recorded in the report.
