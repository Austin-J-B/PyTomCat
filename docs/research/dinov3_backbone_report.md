# R6 feature-stage comparison

Exploratory; same inspected photos and leave-one-cat-out fits. Unadjusted uncertainty ranges.

| Trait | Positive / negative | 512-D identity CAV AUC | 1024-D backbone CAV AUC | Block 12 class token CAV AUC |
|---|---:|---:|---:|---:|
| asymmetric_face | 14 / 23 | 0.767 | 0.876 | 0.612 |
| broad_face | 14 / 20 | 0.461 | 0.579 | 0.407 |
| broad_swirl_markings | 8 / 89 | 0.358 | 0.598 | 0.232 |
| bushy_tail | 10 / 35 | 0.531 | 0.720 | 0.606 |
| dark_tail_tip | 4 / 14 | 0.714 | 0.768 | 0.821 |
| fine_body_stripes | 61 / 52 | 0.840 | 0.969 | 0.675 |
| fluffy_neck_ruff | 13 / 97 | 0.626 | 0.784 | 0.533 |
| forehead_M | 46 / 14 | 0.840 | 0.967 | 0.644 |
| frontal_head | 48 / 74 | 0.578 | 0.606 | 0.590 |
| high_white_body | 12 / 83 | 0.866 | 0.876 | 0.649 |
| large_body_patches | 46 / 91 | 0.788 | 0.943 | 0.748 |
| large_ears | 5 / 41 | 0.259 | 0.298 | 0.698 |
| long_coat | 18 / 116 | 0.617 | 0.746 | 0.542 |
| pink_nose | 41 / 16 | 0.697 | 0.788 | 0.601 |
| resting_body | 47 / 95 | 0.583 | 0.642 | 0.515 |
| ringed_tail | 22 / 14 | 0.633 | 0.925 | 0.666 |
| tail_upright | 11 / 43 | 0.486 | 0.444 | 0.702 |
| white_lower_legs | 23 / 57 | 0.735 | 0.724 | 0.689 |
| white_muzzle | 63 / 30 | 0.676 | 0.824 | 0.667 |
| white_nose_blaze | 21 / 47 | 0.615 | 0.853 | 0.659 |

## Limits

- Existing automated visual labels remain uncertain and are not independent ground truth.
- Bootstrap intervals condition on fitted held-out scores, not complete training resamples.
- Intervals are unadjusted for the full comparison family; no confirmed discoveries are claimed.
- One selected photo per cat; new-stage cross-photo generalization is not established.
- 1024-D backbone/intermediate features are not the 512-D identity embedding.
- Coordinate correlations are descriptive, not individual axis significance tests.
- Recorded palette matching is incomplete and may not control all color or pattern differences.
- Secondary automated annotation sensitivity is not independent certified ground truth.
- No deployment, encoder retraining, or causal explanation.
