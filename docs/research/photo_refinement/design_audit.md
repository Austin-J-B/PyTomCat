# Photo-specific appearance head: independent design audit

Status: pre-fit review. This is a post hoc exploratory analysis because these photos, labels, and profile-derived targets have already appeared in prior research. It is not an independent confirmatory evaluation.

## Frozen sources and cohort accounting

The photo rubric is the frozen ten-target rubric in `docs/research/profile_appearance/annotation_rubric.md`. Labels are visible-photo observations; null means unknown. The two reviewed label exports are partially blind exploratory annotations, as recorded in their source metadata.

Source-row audit:

- The full two manifests contain 99 rows from 29 cats. Canonical `(serial, crop)` identity yields 98 unique source photos; `(12575, 1)` is the single repeated key.
- The label exports contain 76 annotated photo records (33 distinctive and 43 corrected-coat). Their rows map to 75 unique `(serial, crop)` source photos and 28 cats with a good labeled photo. The 29th manifest cat has no good labeled photo row in these exports; it must not be counted as an observed labeled cat.
- The repeated source-photo pair has no conflicting known 0/1 labels on any of the ten targets. If any future duplicate source key has conflicting known labels, exclude that key for that target and report it; never resolve the conflict using a model score or majority vote.
- A photo record is not a cat. All row counts, unique source-photo counts, and unique cat counts should be named and reported separately.

Hashes for the audited inputs:

| Input | SHA-256 |
|---|---|
| Frozen rubric | `adf9e69199db90a8e0e2c8d14209f921a073d0c58dedbae918cc3f76fa382a4b` |
| Distinctive labels | `de59e6180752fafb3326450ac33c6f6052a42d895e867d66e68ba32071598ff2` |
| Corrected-coat labels | `b5772dd4ad0401994d5473c1ef332096a4afdcbcd1cd8e84aa0354bc1ff6b892` |
| Distinctive manifest | `f7ddf0a45097c98102e6ec02546a7d79e4211f08397c97623265dac0288d36f8` |
| Corrected-coat evaluation manifest | `bbeea12caa4c29d2a09220e3e46e2d470c4c47ccec0b8d2da54c1f98f0a7a707` |
| Profile label evidence | `0f7f490373326fcb6e82b7390856552a22a1956c93d10ae6aa75a7f17cae917c` |

## Matched outer-fold comparison

Use deterministic cat-grouped outer folds and save their membership. For every held-out cat, exclude that cat's profile-derived labels, profile feature rows, and all photo features/labels from fitting every arm. Any data-dependent preprocessing must be fit on the outer training partition only. There must be no threshold selection, hyperparameter search, or family selection using held-out results.

The primary comparison is between matched photo-feature arms, using the same training cats, the same canonicalized photo rows, the same 130 non-external profile training rows, and the same fixed head configuration:

1. **Profile-label baseline on photo features:** train on the outer-training cats' photo feature rows, assigning each row that cat's explicit profile-derived target where known.
2. **Photo-specific supervision with fixed profile fallback:** use the visible-photo target where known; for unknown visual labels use a known profile target at the predeclared 0.1 reliability weight; omit rows unknown from both sources. Do not tune 0.1 or any other weight on outer-fold performance.

The existing 130-cat profile-only head may be reported as a contextual reference, but it is not the matched baseline because its external photo rows and external training cats differ. State per target how many training photo rows/cats receive profile labels, known visible labels, fallback labels, or no target in each arm. If target masks differ, do not claim the comparison changes only the label values.

For loss weighting, first allocate each cat's view-count-normalized contribution (`1 / number of eligible views for that cat and target`); then multiply profile-fallback rows by 0.1. Do not renormalize a cat's weights after applying the 0.1 factor, because that would cancel the declared reliability down-weight. Any class-balancing factor must preserve this relative source-reliability weight and be documented. The 130 base profile rows and their weights must be identical in both matched arms.

Report all ten frozen targets. Primary evaluation is equal-cat-weighted photo-level AUC on known held-out visible labels, retaining mixed-label cats. Add per-target photo and cat counts, positive/negative counts, number of cats with both labels across views, and null AUC where held-out support is insufficient. A within-cat mixed-view diagnostic can be reported separately for cats with both visible labels; it is descriptive and likely very small. Stable-cat-only scores are secondary. Do not call these outputs probabilities or certified visibility estimates.

## Interpretation limits

The labels are exploratory visual judgments with known partial-blinding limitations. Reusing these previously studied photos makes the analysis post hoc. A small number of positive cats for rare patterns can make an outer-fold AUC unavailable or unstable even when the aggregate photo count appears larger. Mixed labels may reflect real view-dependent visibility or annotation disagreement; preserve both views in the primary metric and report conflicts at the duplicate-source level separately. This design can compare research heads on this cohort but cannot establish generalization to new cats or causal benefit from changing label source.
