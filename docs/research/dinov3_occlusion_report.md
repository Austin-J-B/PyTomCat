# Controlled forehead-versus-torso occlusion

25 cats: 18 with forehead-M labels, 7 without; 125 inputs embedded by active R6.

Each cat is excluded from fitting its trait directions. Forehead and torso rectangles have identical pixel dimensions. Both local-mean fill and blur are tested; fresh baseline inputs share the same JPEG pipeline. Positive controlled effect means the forehead edit reduced the trait score more than the torso edit. Both margin and unit-projection effects are retained; projection avoids amplification by tiny training-class scales.

| Probe | Edit | Forehead label | Units | Cases | Controlled mean effect [bootstrap 95% range] | Two-sided sign-flip p | BH q, primary family |
|---|---|---:|---|---:|---:|---:|---:|
| cav | mean | 1 | margin | 18 | +0.04841 [+0.00506, +0.09627] | 0.053 | 0.171 |
| cav | mean | 1 | projection | 18 | +0.00475 [+0.00054, +0.00944] | 0.052 | 0.171 |
| cav | mean | 0 | margin | 7 | -0.00608 [-0.03306, +0.02393] | 0.734 | 0.800 |
| cav | mean | 0 | projection | 7 | -0.00056 [-0.00330, +0.00249] | 0.750 | 0.800 |
| cav | blur | 1 | margin | 18 | +0.03517 [-0.00128, +0.07584] | 0.101 | 0.202 |
| cav | blur | 1 | projection | 18 | +0.00346 [-0.00021, +0.00755] | 0.100 | 0.202 |
| cav | blur | 0 | margin | 7 | +0.00360 [-0.02670, +0.03301] | 0.703 | 0.800 |
| cav | blur | 0 | projection | 7 | +0.00037 [-0.00272, +0.00337] | 0.703 | 0.800 |
| ridge | mean | 1 | margin | 18 | +1.54023 [+0.26476, +3.13220] | 0.032 | 0.171 |
| ridge | mean | 1 | projection | 18 | +0.00580 [+0.00233, +0.00930] | 0.005 | 0.080 |
| ridge | mean | 0 | margin | 7 | -1.01754 [-3.05828, +0.08844] | 0.422 | 0.675 |
| ridge | mean | 0 | projection | 7 | -0.00040 [-0.00177, +0.00133] | 0.672 | 0.800 |
| ridge | blur | 1 | margin | 18 | +1.17192 [+0.05555, +2.59718] | 0.082 | 0.202 |
| ridge | blur | 1 | projection | 18 | +0.00443 [+0.00138, +0.00759] | 0.013 | 0.107 |
| ridge | blur | 0 | margin | 7 | -0.94696 [-3.04327, +0.17549] | 0.922 | 0.922 |
| ridge | blur | 0 | projection | 7 | +0.00076 [-0.00074, +0.00224] | 0.391 | 0.675 |

The primary family includes both probe types, both edit types, both label cohorts and both effect units. Projection effects were added after initial inspection of fold scale variation, so both analyses are preserved and corrected together. Sign-flip tests assume symmetric paired differences under the null. Bootstrap ranges resample cats and do not account for label/region uncertainty or shared training sets. Other trait effects are diagnostics, not additional corrected discovery claims.

Identity CSV uses cosine-prototype comparisons rather than production's reference aggregation. An identity score changing when forehead pixels are modified does not prove an M marking caused the original match. Artificial edits can affect neighboring features, texture statistics and the embedding distribution.
