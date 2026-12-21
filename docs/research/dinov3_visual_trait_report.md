# Photo-visible appearance dimensions

159 cats, one inspected crop each; 20 traits mapped from 22 attempted.

Labels come from Luna agents viewing numbered crops, with a second automated reviewer for 12 traits on 96 crops. Unknown/hidden regions are excluded. Identity names and catabase descriptions were hidden during labeling. These are model-generated labels, not independent human ground truth.

| Trait | Positive / negative | CAV AUC [95% CI] | Ridge AUC | Color-span-removed ridge AUC | Agreement | Agreement-subset CAV AUC | Top dimension (r) | Axis scan q |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| asymmetric_face | 14 / 23 | 0.767 [0.584, 0.913] | 0.820 | 0.366 | 14/17 | — | d102 (+0.599) | 0.196 |
| broad_face | 14 / 20 | 0.461 [0.257, 0.672] | 0.457 | 0.479 | — | — | d340 (+0.572) | 0.344 |
| broad_swirl_markings | 8 / 89 | 0.358 [0.157, 0.583] | 0.358 | 0.301 | — | — | d132 (+0.274) | 0.919 |
| bushy_tail | 10 / 35 | 0.531 [0.317, 0.743] | 0.520 | 0.471 | 21/23 | — | d421 (-0.489) | 0.450 |
| dark_tail_tip | 4 / 14 | 0.714 [0.321, 1.000] | 0.661 | 0.679 | 9/10 | — | d382 (+0.726) | 0.559 |
| fine_body_stripes | 61 / 52 | 0.840 [0.766, 0.912] | 0.864 | 0.706 | — | — | d131 (-0.432) | 0.020 |
| fluffy_neck_ruff | 13 / 97 | 0.626 [0.434, 0.799] | 0.630 | 0.623 | — | — | d42 (+0.299) | 0.656 |
| forehead_M | 46 / 14 | 0.840 [0.711, 0.938] | 0.857 | 0.703 | 24/25 | 0.748 | d144 (-0.565) | 0.050 |
| frontal_head | 48 / 74 | 0.578 [0.472, 0.680] | 0.566 | 0.578 | 55/69 | 0.574 | d503 (+0.322) | 0.322 |
| high_white_body | 12 / 83 | 0.866 [0.707, 0.977] | 0.902 | 0.833 | 46/50 | 0.990 | d90 (+0.406) | 0.160 |
| large_body_patches | 46 / 91 | 0.788 [0.708, 0.873] | 0.834 | 0.509 | — | — | d97 (+0.361) | 0.060 |
| large_ears | 5 / 41 | 0.259 [0.102, 0.449] | 0.259 | 0.234 | — | — | d192 (+0.427) | 0.783 |
| long_coat | 18 / 116 | 0.617 [0.446, 0.766] | 0.618 | 0.645 | — | — | d294 (-0.256) | 0.743 |
| pink_nose | 41 / 16 | 0.697 [0.483, 0.886] | 0.701 | 0.579 | 14/22 | 0.667 | d198 (+0.469) | 0.322 |
| resting_body | 47 / 95 | 0.583 [0.479, 0.680] | 0.591 | 0.525 | 71/82 | 0.784 | d313 (-0.288) | 0.363 |
| ringed_tail | 22 / 14 | 0.633 [0.438, 0.795] | 0.769 | 0.432 | — | — | d131 (-0.504) | 0.656 |
| tail_upright | 11 / 43 | 0.486 [0.292, 0.679] | 0.436 | 0.539 | — | — | d115 (-0.408) | 0.728 |
| white_lower_legs | 23 / 57 | 0.735 [0.589, 0.860] | 0.741 | 0.666 | 34/45 | 0.846 | d278 (+0.416) | 0.210 |
| white_muzzle | 63 / 30 | 0.676 [0.555, 0.795] | 0.653 | 0.398 | 41/52 | 0.772 | d494 (+0.345) | 0.450 |
| white_nose_blaze | 21 / 47 | 0.615 [0.470, 0.756] | 0.587 | 0.335 | 30/34 | 0.471 | d159 (+0.426) | 0.322 |

The color-span check projects out five existing coarse-color CAV directions before fitting each new trait. It does not establish independence from all color information. Cat-held-out AUC evaluates traits on different cats; it does not validate new camera conditions, all photos of a cat, or the truth of the automated labels. The agreement subset reruns training/evaluation only on examples where both automated reviewers supplied the same label; a smaller and easier sample can inflate this score. Different traits use different visible subsets.

Ridge uses a regularized linear direction. Each outer fold selects its shrinkage using only training cats via exact inner leave-one-out regression error. The held-out cat never selects the hyperparameter. Both CAV and ridge are reported to expose method sensitivity; selecting the larger observed AUC is not a new validation.

Axis scans use 1000 max-stat permutations over 512 dimensions, then BH correction across 20 evaluated traits. Coordinates are correlations, not pure feature neurons. Confidence intervals resample cats and do not include label uncertainty. Traits with fewer than eight examples on either side are especially tentative.

## Insufficient labels

- ear_tip_flat: 0 positive / 0 negative / 159 unknown.
- white_eye_outline: 0 positive / 23 negative / 136 unknown.

Source provenance, every coordinate, labels, descriptions, and held-out margins are saved alongside this report. Final probe directions are fitted to all known labeled crops and are only for exploratory previews.
