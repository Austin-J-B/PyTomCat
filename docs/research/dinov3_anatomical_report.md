# Anatomically aligned appearance research

## Held-out-cat trait comparisons

| Part | Trait | Representation | Positive / negative cats | CAV AUC | BH q |
|---|---|---|---:|---:|---:|
| aligned_face | cheek_dark_spot | whole_cat | 0 / 11 | insufficient | — |
| aligned_face | cheek_dark_spot | aligned_face | 0 / 11 | insufficient | — |
| aligned_face | chin_dark_patch | whole_cat | 0 / 14 | insufficient | — |
| aligned_face | chin_dark_patch | aligned_face | 0 / 14 | insufficient | — |
| aligned_face | nose_bridge_dark_patch | whole_cat | 0 / 14 | insufficient | — |
| aligned_face | nose_bridge_dark_patch | aligned_face | 0 / 14 | insufficient | — |
| aligned_face | white_nose_blaze | whole_cat | 6 / 8 | 0.521 | 0.339 |
| aligned_face | white_nose_blaze | aligned_face | 6 / 8 | 0.625 | 0.339 |
| aligned_face | split_face_colors | whole_cat | 3 / 11 | insufficient | — |
| aligned_face | split_face_colors | aligned_face | 3 / 11 | insufficient | — |
| aligned_muzzle | chin_dark_patch | whole_cat | 0 / 14 | insufficient | — |
| aligned_muzzle | chin_dark_patch | aligned_muzzle | 0 / 14 | insufficient | — |
| aligned_muzzle | nose_bridge_dark_patch | whole_cat | 0 / 14 | insufficient | — |
| aligned_muzzle | nose_bridge_dark_patch | aligned_muzzle | 0 / 14 | insufficient | — |
| aligned_muzzle | white_nose_blaze | whole_cat | 6 / 8 | 0.521 | 0.339 |
| aligned_muzzle | white_nose_blaze | aligned_muzzle | 6 / 8 | 0.792 | 0.124 |

## Curated retrieval comparison

| Part | Cohort | Representation | Queries | Cats | Correct | Cat macro top-1 |
|---|---|---|---:|---:|---:|---:|
| aligned_face | all_eligible | whole_cat | 5 | 4 | 5 | 1.000 |
| aligned_face | all_eligible | aligned_face | 5 | 4 | 5 | 1.000 |
| aligned_face | same_recorded_palette | whole_cat | 2 | 2 | 2 | 1.000 |
| aligned_face | same_recorded_palette | aligned_face | 2 | 2 | 2 | 1.000 |
| aligned_muzzle | all_eligible | whole_cat | 5 | 4 | 5 | 1.000 |
| aligned_muzzle | all_eligible | aligned_muzzle | 5 | 4 | 5 | 1.000 |
| aligned_muzzle | same_recorded_palette | whole_cat | 2 | 2 | 2 | 1.000 |
| aligned_muzzle | same_recorded_palette | aligned_muzzle | 2 | 2 | 2 | 1.000 |

## Limits

- Automated landmarks, labels and crop QA remain provisional.
- Curated identity comparisons are not production accuracy; R6 training exposure is unknown.
- Whole and regional methods use identical cohorts and references; no fusion is fitted.
- Named trait labels apply to the full inspected photo; only face/muzzle traits are fitted regionally.
- AP-10K left/right side assignment and mirrored photos are not independently verified.
- Only small cohorts; permutation q values do not remove annotation or selection bias.
- A region association is not proof that it caused the original whole-cat decision.
