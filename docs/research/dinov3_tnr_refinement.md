# Ear-tip refinement using dated TNR records

TNR status selects candidates; date-aware expectations remain weak labels. Missing procedure dates stay unknown. Same-day and year-only uncertainty are handled conservatively. Visual reviewers did not see status or identity names.

Visual review counts: {'None': 48, '0': 38, '1': 2}. Record/automated-observation agreements: 18; conflicts: 16. Conflicts do not establish incorrect TNR records: reviewers can miss a subtle tip, an image can obscure an ear, and localization can be wrong.

| Cohort | Input region | Positive / negative | CAV AUC | Ridge AUC | Colony-held-out CAV AUC |
|---|---|---:|---:|---:|---:|
| date_known_common_crops | whole_cat | 40 / 34 | 0.618 | 0.608 | 0.544 |
| date_known_common_crops | head | 40 / 34 | 0.625 | 0.651 | 0.465 |
| date_known_usable_heads | whole_cat | 32 / 26 | 0.536 | 0.522 | 0.537 |
| date_known_usable_heads | head | 32 / 26 | 0.593 | 0.600 | 0.506 |
| visual_labels | whole_cat | 2 / 37 | insufficient data | — | — |
| visual_labels | head | 2 / 37 | insufficient data | — | — |

These cohorts are targeted by TNR records and are not a population prevalence sample. Each input-region comparison uses the same cats within a cohort. Head embeddings use the same R6 encoder on a different crop distribution and require separate probe artifacts. Record-target accuracy does not validate an ear-tip detector. Whole-cat and head coordinate associations must not be merged.

Candidate coordinate correlations are exploratory, without a permutation/multiplicity correction. Bootstrapped AUC intervals and full colony folds are in JSON. No production behavior was changed.
