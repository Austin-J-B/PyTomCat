# Photo-visible appearance dimensions

159 cats, one inspected crop each; 20 traits mapped from 22 attempted.

Labels come from Luna agents viewing numbered crops, with a second automated reviewer for 12 traits on 96 crops. Unknown/hidden regions are excluded. Identity names and catabase descriptions were hidden during labeling. These are model-generated labels, not independent human ground truth.

| Trait | Positive / negative | CAV AUC [95% CI] | Ridge AUC | Color-span-removed ridge AUC | Agreement | Agreement-subset CAV AUC | Top dimension (r) | Axis scan q |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| asymmetric_face | 14 / 23 | 0.767 [0.587, 0.913] | 0.696 | 0.357 | 14/17 | — | d102 (+0.626) | 0.100 |
| broad_face | 14 / 20 | 0.507 [0.303, 0.714] | 0.511 | 0.511 | — | — | d340 (+0.561) | 0.371 |
| broad_swirl_markings | 8 / 89 | 0.397 [0.188, 0.635] | 0.397 | 0.348 | — | — | d146 (+0.283) | 0.862 |
| bushy_tail | 10 / 35 | 0.551 [0.349, 0.749] | 0.531 | 0.480 | 21/23 | — | d421 (-0.506) | 0.371 |
| dark_tail_tip | 4 / 14 | 0.661 [0.304, 0.964] | 0.679 | 0.696 | 9/10 | — | d382 (+0.757) | 0.403 |
| fine_body_stripes | 61 / 52 | 0.832 [0.757, 0.907] | 0.866 | 0.709 | — | — | d131 (-0.441) | 0.020 |
| fluffy_neck_ruff | 13 / 97 | 0.616 [0.427, 0.797] | 0.614 | 0.618 | — | — | d42 (+0.285) | 0.791 |
| forehead_M | 46 / 14 | 0.848 [0.720, 0.941] | 0.818 | 0.710 | 24/25 | 0.739 | d144 (-0.562) | 0.067 |
| frontal_head | 48 / 74 | 0.574 [0.472, 0.667] | 0.561 | 0.566 | 55/69 | 0.567 | d503 (+0.316) | 0.371 |
| high_white_body | 12 / 83 | 0.865 [0.709, 0.975] | 0.909 | 0.835 | 46/50 | 0.990 | d90 (+0.397) | 0.160 |
| large_body_patches | 46 / 91 | 0.783 [0.697, 0.868] | 0.837 | 0.484 | — | — | d97 (+0.358) | 0.067 |
| large_ears | 5 / 41 | 0.254 [0.102, 0.439] | 0.254 | 0.205 | — | — | d246 (+0.415) | 0.862 |
| long_coat | 18 / 116 | 0.631 [0.466, 0.777] | 0.626 | 0.638 | — | — | d294 (-0.263) | 0.724 |
| pink_nose | 41 / 16 | 0.684 [0.463, 0.875] | 0.684 | 0.578 | 14/22 | 0.667 | d198 (+0.486) | 0.211 |
| resting_body | 47 / 95 | 0.605 [0.505, 0.700] | 0.607 | 0.554 | 71/82 | 0.785 | d74 (+0.291) | 0.371 |
| ringed_tail | 22 / 14 | 0.656 [0.454, 0.815] | 0.636 | 0.464 | — | — | d131 (-0.535) | 0.455 |
| tail_upright | 11 / 43 | 0.478 [0.277, 0.677] | 0.455 | 0.579 | — | — | d115 (-0.391) | 0.856 |
| white_lower_legs | 23 / 57 | 0.734 [0.596, 0.861] | 0.684 | 0.667 | 34/45 | 0.846 | d278 (+0.437) | 0.112 |
| white_muzzle | 63 / 30 | 0.682 [0.565, 0.798] | 0.771 | 0.394 | 41/52 | 0.810 | d490 (+0.330) | 0.558 |
| white_nose_blaze | 21 / 47 | 0.620 [0.478, 0.763] | 0.541 | 0.345 | 30/34 | 0.487 | d475 (+0.434) | 0.270 |

The color-span check projects out five existing coarse-color CAV directions before fitting each new trait. It does not establish independence from all color information. Cat-held-out AUC evaluates traits on different cats; it does not validate new camera conditions, all photos of a cat, or the truth of the automated labels. The agreement subset reruns training/evaluation only on examples where both automated reviewers supplied the same label; a smaller and easier sample can inflate this score. Different traits use different visible subsets.

Ridge uses a regularized linear direction. Each outer fold selects its shrinkage using only training cats via exact inner leave-one-out regression error. The held-out cat never selects the hyperparameter. Both CAV and ridge are reported to expose method sensitivity; selecting the larger observed AUC is not a new validation.

Axis scans use 1000 max-stat permutations over 512 dimensions, then BH correction across 20 evaluated traits. Coordinates are correlations, not pure feature neurons. Confidence intervals resample cats and do not include label uncertainty. Traits with fewer than eight examples on either side are especially tentative.

## Insufficient labels

- ear_tip_flat: 0 positive / 0 negative / 159 unknown.
- white_eye_outline: 0 positive / 23 negative / 136 unknown.

Source provenance, every coordinate, labels, descriptions, and held-out margins are saved alongside this report. Final probe directions are fitted to all known labeled crops and are only for exploratory previews.
