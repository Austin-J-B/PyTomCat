# Tail appearance and photo posture

Exploratory automated labels; one image per cat. No identity accuracy improvement demonstrated.

| Trait | Cohort | Region | Positive / negative | CAV AUC | Ridge AUC | CAV BH q |
|---|---|---|---:|---:|---:|---:|
| plume_tail | all_reviewed | whole_cat | 8 / 39 | 0.615 | 0.596 | 0.427 |
| plume_tail | matched_tail | whole_cat | 5 / 21 | 0.267 | 0.648 | 0.848 |
| plume_tail | matched_tail | tail | 5 / 21 | 0.381 | 0.371 | 0.848 |
| plume_tail | striped_matched_tail | whole_cat | 1 / 12 | — | — | — |
| plume_tail | striped_matched_tail | tail | 1 / 12 | — | — | — |
| thin_tail | all_reviewed | whole_cat | 8 / 39 | 0.683 | 0.699 | 0.349 |
| thin_tail | matched_tail | whole_cat | 5 / 21 | 0.419 | 0.552 | 0.848 |
| thin_tail | matched_tail | tail | 5 / 21 | 0.286 | 0.286 | 0.848 |
| thin_tail | striped_matched_tail | whole_cat | 3 / 10 | — | — | — |
| thin_tail | striped_matched_tail | tail | 3 / 10 | — | — | — |
| tail_terminal_white | all_reviewed | whole_cat | 3 / 22 | — | — | — |
| tail_terminal_white | matched_tail | whole_cat | 2 / 12 | — | — | — |
| tail_terminal_white | matched_tail | tail | 2 / 12 | — | — | — |
| tail_terminal_white | striped_matched_tail | whole_cat | 1 / 5 | — | — | — |
| tail_terminal_white | striped_matched_tail | tail | 1 / 5 | — | — | — |
| tail_terminal_dark | all_reviewed | whole_cat | 5 / 20 | 0.600 | 0.470 | 0.499 |
| tail_terminal_dark | matched_tail | whole_cat | 4 / 10 | 0.675 | 0.250 | 0.349 |
| tail_terminal_dark | matched_tail | tail | 4 / 10 | 0.850 | 0.875 | 0.207 |
| tail_terminal_dark | striped_matched_tail | whole_cat | 3 / 3 | — | — | — |
| tail_terminal_dark | striped_matched_tail | tail | 3 / 3 | — | — | — |
| tail_rings | all_reviewed | whole_cat | 16 / 26 | 0.630 | 0.697 | 0.417 |
| tail_rings | matched_tail | whole_cat | 9 / 14 | 0.683 | 0.635 | 0.349 |
| tail_rings | matched_tail | tail | 9 / 14 | 0.897 | 0.675 | 0.090 |
| tail_rings | striped_matched_tail | whole_cat | 8 / 3 | — | — | — |
| tail_rings | striped_matched_tail | tail | 8 / 3 | — | — | — |
| hooked_tail | all_reviewed | whole_cat | 4 / 40 | 0.037 | 0.037 | 0.980 |
| curled_tail | all_reviewed | whole_cat | 7 / 41 | 0.383 | 0.380 | 0.848 |
| tail_upright | all_reviewed | whole_cat | 12 / 35 | 0.364 | 0.367 | 0.848 |
| seated | all_reviewed | whole_cat | 18 / 40 | 0.408 | 0.410 | 0.848 |
| lying | all_reviewed | whole_cat | 12 / 46 | 0.580 | 0.692 | 0.502 |
| standing | all_reviewed | whole_cat | 28 / 30 | 0.482 | 0.481 | 0.848 |

## Limits

- Model-generated labels; no independent ground truth
- One photo per cat; cross-photo identity benefit not measured
- Tail crops rescaled into encoder trained on whole cats
- Production square resize distorts tail aspect ratio; no physical width or length measurement established
- Bootstrap ranges condition on held-out scores, not complete training resamples
- Coordinates are descriptive associations without axis significance tests
- Coat conditioning uses previous automated stripe labels; small cohorts can be unevaluable
- Pose is transient; tail appearance requires cross-photo confirmation
