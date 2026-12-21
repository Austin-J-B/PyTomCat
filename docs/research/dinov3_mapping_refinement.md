# Mapping refinement: stability, TNR dates, and ear regions

The newer [distinctive-identifier study](dinov3_distinctive_identifiers.md) shifts priority toward differences among similar-coated cats, adds tail-region and posture experiments, and preserves the completed generic forehead occlusion check. Shared tabby markings are broad descriptive cues, not individual identifiers.

This follow-up uses the unchanged production description snapshot and R7.0.3 gallery source, whose hashes were rechecked on the server. It adds 1,000 bootstrap resamples per photo-derived trait, score-variation checks over 15,433 additional logged crops from 121 cats, and three TNR-related experiments. No new user annotations or production behavior changes were required.

## Which coordinates repeat?

| Photo-derived feature | Leading coordinate | Coordinate appears among top five in bootstrap samples | Median direction cosine to original fit |
|---|---|---:|---:|
| Forehead M | d144 | 70.8% | 0.811 |
| Fine body stripes | d131 | 64.7% | 0.842 |
| Mostly white body | d90 | 49.3% | 0.845 |
| Large body patches | d97 | 49.0% | 0.817 |
| Above-paw white socks | d278 | 45.5% | 0.797 |
| Long coat | d294 | 19.2% | 0.773 |

The forehead and fine-stripe findings are more repeatable than the long-coat coordinate. Even the stronger concepts do not have one unique axis: the full direction across 512 coordinates remains the useful representation. Resampling conditions on the automated labels, and ranges for axes selected on this same dataset are not post-selection-corrected confidence intervals.

For each repeatability check, the direction was trained without the target cat and used to score its other logged crops. Score agreement across images is descriptive, not trait accuracy: a body part may be hidden, view and lighting can change, and identity or background shortcuts can also be stable. In particular, poor traits sometimes have high repeated-photo agreement, so consistency must not be used to rescue a failed trait detector.

See [full stability report](dinov3_stability.md), [JSON](dinov3_stability.json), [axis statistics](dinov3_axis_stability.csv), and [1,299 cat–trait repeatability comparisons](dinov3_photo_repeatability.csv). The [full 53-concept summary](dinov3_full_trait_summary.csv) now includes these audit columns for photo-derived concepts.

## TNR records provide targeted ear examples

Eartipping is an established visible marker used in TNR programs. The physical marker is often on the left ear, but side conventions can vary, so the review accepts either visible side and records image side separately. [Alley Cat Allies protocol](https://www.alleycat.org/resources/feral-cat-protocol-eartipping/), [ASPCA community-cat guidance](https://www.aspca.org/helping-shelters-people-pets/closer-look-community-cats)

The dataset contains 56 cats recorded Yes for TNR. Those records plus 32 randomly selected No controls yielded 88 targeted inspection images. For the 56 Yes cats' selected images:

- 40 photos follow the latest possible recorded TNR date.
- Three photos precede the recorded procedure and must not inherit a post-TNR label.
- Thirteen have insufficient date information to establish a post-TNR label.

Dates are compared in America/Chicago. Same-day photos remain unknown because procedure time is unavailable. A year-only date is an uncertainty interval; a “before/by” date provides only an upper bound. Blank/unparseable dates stay unknown. A current No record supplies a weak historical expectation, not an observation of intact ears.

Luna agents localized heads without seeing names or TNR records. A different agent reviewed each enlarged head view, using the original when needed. A positive requires an apparent missing distal apex or straight/oblique truncation; a negative requires both tip silhouettes resolved. Rounded, folded, blurry or hidden ears remain uncertain. This created 85 head crops. The zoom reviewers marked two apparent tips, 38 intact cases, and 48 unresolved cases. There were 16 conflicts between usable dated expectations and definite automated observations. These are model-review disagreements, not evidence that the TNR records are wrong. Automated ear judgment is currently a major limitation.

## Whole-cat versus head-only embeddings

The active production R6 encoder embedded the head crops without changing its weights. The comparison uses the same cats for each input region and keeps probe artifacts separate. The target below is **date-aware record expectation**, not verified visible ear anatomy.

| Cohort | Cats, expected positive / negative | Whole-cat CAV / ridge AUC | Head CAV / ridge AUC |
|---|---:|---:|---:|
| Common crops with known date expectation | 40 / 34 | 0.618 / 0.608 | 0.625 / 0.651 |
| Heads judged usable by zoom reviewer | 32 / 26 | 0.536 / 0.522 | 0.593 / 0.600 |

Cross-colony CAV results are weak: 0.544 for whole-cat and 0.465 for head inputs in the first cohort. Thus the small head-crop gain does not establish a transferable ear-tip mapping. The directly observed label cohort has only two positives, below the minimum to fit a visual probe. The ear-tip entry remains insufficiently supported in the general map.

Research artifacts explicitly mark record-proxy targets as unvalidated. The runtime scorer now rejects a head-specific probe when the caller declares a whole-cat input region, despite both being 512-dimensional. Crop scope must accompany future models.

See [ear experiment](dinov3_tnr_refinement.md), [full metrics and provenance](dinov3_tnr_refinement.json), [observations](dinov3_ear_observations.csv), and [separate regional candidate coordinates](dinov3_ear_candidate_coordinates.csv). These candidate correlations have not undergone multiplicity-adjusted testing and are not merged into the established full map. The [source manifest](tnr_labels/tnr_review_manifest.json) folder also preserves original head localizations, independent reviews, and exact head-crop manifests.

## Same-cat before/after comparison

Eighteen TNR cats have at least three logged crops on both sides of an exact procedure date within a ±90-day window. Each was matched with a different current-No control photographed around the same calendar date, preferring a shared recorded colony. Same-day images were excluded. Pre/post prototypes are subtracted to reduce static identity differences.

Holding out all pairs sharing each of seven procedure dates yielded AUC 0.630 for the simple direction and 0.747 for ridge. This is an exploratory TNR-associated temporal signal. It does not isolate the ear: camera, pose, age, season, and other changes can remain. Controls also have current records rather than certified lifetime histories. The 36 cats and all contributing crop indices are saved in the [transition report](dinov3_tnr_transition.md) and [JSON](dinov3_tnr_transition.json).

## Reusable implementation

- `scripts/audit_trait_stability.py`: coordinate bootstrap stability and descriptive cross-photo score variation.
- `scripts/prepare_tnr_trait_review.py`: date-aware candidate selection with weak expectations kept separate from observations.
- `scripts/build_head_trait_review.py`: head inspection copies, source hashes, and contact sheets.
- `scripts/embed_trait_review.py`: supports explicit input regions and embeds saved crops through the configured production backend.
- `scripts/evaluate_tnr_trait.py`: source-identity checks, matched-region evaluation, independent-observation audit, and research-only regional artifacts.
- `scripts/probe_tnr_transition.py`: longitudinal prototypes with unique date-matched controls and procedure-date holdouts.
- `tomcat/vision/trait_probes.py`: enforces input-region compatibility during scoring, comparison, and description previews.

Validation covered local-date boundaries, uncertain date ranges, same-day exclusion, missing dates, region mismatch rejection, unvalidated proxy metadata, and uniqueness of longitudinal cats. Existing whole-cat artifact compatibility is preserved. All raw annotations and study outputs remain separate from production data.
