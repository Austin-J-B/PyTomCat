# Frozen coat-trait transfer evaluation

This research-only evaluation asks whether a frozen R6 visual representation separates the corrected blind cohort's visible coat annotations. It compares a linear head trained on original annotations with a concept activation vector (CAV) fit to the same retained training cats. The backbone is unchanged; all 16 cats in the corrected external cohort were removed from training by canonicalized cat name. The fixed head used 800 optimization steps and a 0.01 L2 penalty.

## Cohort and annotation

The original source contains 159 active cats. Excluding the 16 external cats left 143 training cats. The corrected cohort contains 48 photos of 16 cats: 43 photos were marked good quality and 5 poor. For each trait, only good photos with a known 0/1 label entered metrics. Cat-level labels were averaged only for cats whose known photo labels agreed; cats with conflicts were excluded from the cat-level scores. The counts and source hashes are in the machine-readable [report](dinov3_coat_transfer.json), with photo and cat score tables and the fitted head under `cache/trait_poc/coat_review_corrected/results/`.

The annotation process was not fully blind throughout: the reviewer for labels_1.json also prepared the selection, so that batch is only partially blind. The 16-cat cohort was also selected during earlier work, so this is not a prospective holdout. These results measure transfer plus rubric sensitivity, not certified appearance truth.

## Primary results

AUCs use cat-averaged scores; repeated-view AUCs include only cats with at least two good, known, label-consistent photos. `—` means there were not both positive and negative cats in that subset.

| Trait | Good labeled photos | External positive / negative cats | Conflicting cats excluded | Head AUC | Backbone CAV AUC | Repeated-view head / CAV AUC |
|---|---:|---:|---:|---:|---:|---:|
| Long coat | 37 | 2 / 11 | 3 | 0.909 | 0.909 | 0.909 / 0.909 |
| Fluffy neck ruff | 27 | 3 / 8 | 4 | 0.833 | 0.875 | 0.750 / 1.000 |
| Bushy tail | 16 | 3 / 7 | 1 | 0.238 | 0.190 | 1.000 / 0.667 |

The apparent high repeated-view results for bushy tail are based on only four cats, including one positive; the all-cat ranking is poor. Long coat has only two stable positive cats, so its AUC is highly sensitive to individual examples.

## Seed and pairing diagnostics

Among stable cats with a known long-coat label, 2 of 6 description-seeded candidates were labeled long-coated, while 0 of 7 palette controls were. This offers limited confirmation that the seed selected some visible long coats, but the remaining seeded candidates were not confirmed in these photos.

Palette diagnostics use only recorded non-empty color palettes and pairs where both cats have stable known labels. They do not assume the description-seeded side is positive. For long coat, both label-discordant pairs (2 of 4 stable palette-matched pairs) were ranked correctly by both head and CAV. For ruff, both discordant pairs (2 of 3) were ranked correctly. For bushy tail, one discordant pair (of 2) was ranked correctly. These counts are too small for broad conclusions.

## Feature projection diagnostic

For the three requested traits, CAVs were also fit in the 512-D identity embedding to compare with the 1024-D backbone-output CAV. Cat-averaged AUCs (identity / backbone) were: long coat 0.818 / 0.909; ruff 0.792 / 0.875; bushy tail 0.190 / 0.190. Repeated-view values were 0.727 / 0.909, 0.500 / 1.000, and 1.000 / 0.667 respectively. The tiny cat counts make this only a projection-loss diagnostic.

## All shared traits

| Trait | Good labeled photos | Positive / negative cats | Conflicts | Head AUC | CAV AUC |
|---|---:|---:|---:|---:|---:|
| asymmetric_face | 18 | 1 / 11 | 1 | 0.727 | 0.727 |
| broad_face | 17 | 10 / 2 | 1 | 0.400 | 0.450 |
| bushy_tail | 16 | 3 / 7 | 1 | 0.238 | 0.190 |
| dark_tail_tip | 5 | 2 / 2 | 0 | 1.000 | 1.000 |
| fluffy_neck_ruff | 27 | 3 / 8 | 4 | 0.833 | 0.875 |
| large_body_patches | 37 | 5 / 5 | 6 | 1.000 | 1.000 |
| large_ears | 16 | 2 / 9 | 1 | 0.167 | 0.222 |
| long_coat | 37 | 2 / 11 | 3 | 0.909 | 0.909 |
| pink_nose | 22 | 6 / 7 | 0 | 0.952 | 0.952 |
| ringed_tail | 14 | 2 / 7 | 1 | 0.929 | 0.857 |
| white_muzzle | 26 | 9 / 2 | 2 | 0.722 | 0.778 |
| white_nose_blaze | 23 | 7 / 5 | 1 | 0.743 | 0.743 |

Several traits have very few cats on one side, so their AUCs are descriptive only. Scores are uncalibrated, and no thresholds or captions were changed.
