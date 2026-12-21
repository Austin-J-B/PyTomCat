# Anatomical features and a proposed trait-anchored encoder

Research snapshot: 2026-10-22 local time. No encoder training or production behavior changes in this study.

## Freshness and provenance

Production R6 gallery SHA256: `41777f2c88cdf22c9df810df438251fd0a79211006c29805ed7c19d79562d2c5`.
Current catabase SHA256: `043e1c3be8a78842261f69d430ad9d400b6c74f8231b0488d0b6825d1c76e262`.
Current photo metadata contains 13,828 rows; latest timestamp `2026-10-23T00:07:33.823Z`.
All 51 selected multiview source labels and boxes agree with that metadata. Physical descriptions were unchanged from the prior snapshot.

The local R6 checkpoint SHA256 is `c88e7bc9fb2bdc065201aeef662c262f717fcd6aeec953068b051b094b2eec22`.
Its reproduced identity outputs match the production reference on all 161 inspected crops, minimum cosine greater than 0.99999999. This supports using the local backbone features for this comparison.

## Read appearance before the identity projection

Compared the existing 512-D identity projection, 1024-D final backbone output, and 1024-D class token after block 11 (the twelfth block). These are separate feature spaces: coordinate 100 in one does not mean coordinate 100 in another.

Same existing photo annotations, 159 cats after excluding two non-cats, leave-one-cat-out fitting, and identical per-trait cohorts. Twenty traits were evaluable. Existing automated labels remain uncertain; these results are exploratory, with one selected photo per cat.

| Trait | Positive / negative cats | Identity AUC | Backbone AUC | Backbone AUC within recorded palette |
|---|---:|---:|---:|---:|
| White nose blaze | 21 / 47 | .615 | .853 | .717 |
| Large body patches | 46 / 91 | .788 | .943 | .922 |
| Facial asymmetry | 14 / 23 | .767 | .876 | 1.000 (only 8 cats) |
| White muzzle | 63 / 30 | .676 | .824 | .625 |
| Long coat | 18 / 116 | .617 | .746 | .530 |
| Bushy tail | 10 / 35 | .531 | .720 | .417 |
| Neck ruff | 13 / 97 | .626 | .784 | .485 |
| Ringed tail | 22 / 14 | .633 | .925 | .667 (only 5 cats) |

The full results include conditional comparisons within stripe-positive photos and sensitivity to a secondary automated annotation set. Palette matching is incomplete and does not eliminate every appearance confound. Hair/fluff gains weaken sharply under this check; do not treat them as established hair-specific mappings. Forehead M remains deprioritized because it is common among tabbies.

Artifacts: [report](dinov3_backbone_report.md), [complete metrics and limitations](dinov3_backbone_report.json), [held-out scores](dinov3_backbone_held_out_scores.csv), [feature-space-specific coordinate map](dinov3_backbone_coordinate_map.csv), [secondary annotation scores](dinov3_backbone_secondary_review_scores.csv). The [full trait summary](dinov3_full_trait_summary.csv) now includes backbone and intermediate metrics without adding duplicate concepts. The older full dimension map remains a 512-D map; use this separate backbone map for the new representations.

## Anatomical alignment

Blind freehand boxes from the three Luna reviewers often missed the requested body part. Their raw proposals are preserved in `anatomical_labels/rejected_freehand_regions_*.json`; they were not accepted for embedding analysis.

Used pretrained RTMPose AP-10K animal keypoints as an auxiliary local research model. Eye alignment defines face crops, with nose geometry, source coverage, and root visual review filtering unreliable poses. Keypoint scores are not probabilities. Approved 19 faces and 19 muzzle crops; front-leg candidates remain too sparse for a useful matched retrieval cohort. No user labeling was required.

Fresh production R6 embeddings were obtained for accepted regional inputs. On the same 6 positive and 8 negative cats, white nose blaze CAV AUC was .521 whole-cat, .625 aligned face, and .792 aligned muzzle. BH q for muzzle was .124: promising but inconclusive. Other localized traits lacked enough positive cats. Curated retrieval had only five queries across four cats and was perfect for both whole-cat and regional embeddings; it establishes no retrieval improvement.

Artifacts: [anatomical report](dinov3_anatomical_report.md), [metrics](dinov3_anatomical_report.json), [coordinates](dinov3_anatomical_dimension_map.csv), and `anatomical_labels/` for pose source, source audit, geometry selection, approved face/muzzle manifests, and visual QA.

## Proposed anchoring design

1. Attach roughly 30 named trait outputs to the 1024-D backbone. Initially freeze R6 and train only this small head. Initialize reliable linear outputs from the discovered CAV directions where appropriate. Scores need calibration before being described as probabilities.
2. Use existing descriptions and automated visual observations as weak supervision. Missing or hidden traits have masked loss, not negative labels. Weight labels and traits by reliability; require the relevant body part to be visible. Per-cat descriptions cannot establish that a feature is visible in every photo.
3. Start with the stronger traits; reserve uncertain outputs until evidence improves. Thirty named outputs need not imply thirty equally reliable concepts. Long/short coat should ordinarily be one continuum rather than two forced independent axes.
4. If the frozen head generalizes, gently train adapters or final backbone blocks using identity loss plus confidence-weighted trait loss and distillation toward the original R6 embeddings. This is a proposal, not an implemented training result. Keep the original checkpoint for comparison.
5. To make traits contribute to matching, use an explicit trait contribution to the identity score plus a residual identity branch for details absent from the trait list. A parallel descriptive head alone does not show why the existing ID score was chosen. Only the explicit contribution can be explained as such; the residual remains partially unexplained.
6. Before deployment, compare held-out cats, later photos, same-color lookalikes, visibility/occlusion cases, and actual identity retrieval. Calibration and abstention matter alongside AUC. Training on uncertain labels can reinforce errors and shortcuts.

Related established approaches:

- [Concept Bottleneck Models](https://proceedings.mlr.press/v119/koh20a.html) make named concept predictions mediate the task decision. A strict 30-trait bottleneck could discard individual details needed here.
- [Concept Whitening](https://arxiv.org/abs/2002.01650) explicitly aligns latent axes with concepts. It is a candidate for stronger internal alignment; correlated cat traits make thirty independent, pure axes an unrealistic default assumption.
- [Concept Embedding Models](https://proceedings.neurips.cc/paper_files/paper/2022/hash/867c06823281e506e8059f5c13a57f75-Abstract-Conference.html) retain richer representations for concepts. Our proposed hybrid is not an implementation of that paper.

Runtime artifact scoring now checks both input region and feature space, with legacy artifacts defaulting to the identity projection. Backbone probe outputs are blocked from the existing identity-cosine contribution helper to avoid presenting a different representation as an explanation of the production score.
