# Frozen DINOv3 trait-head experiment

## Summary

This research experiment trains lightweight linear trait heads on frozen DINOv3 backbone features. The encoder itself was not fine-tuned, its coordinates were not changed, and no model was deployed to production.

The head has **20 trained outputs**. In the original audit, only **two traits** had compatible external labels. A later blind visual review expanded the transfer audit to **12 traits**; **7 had estimable cat-level AUCs**. These are two phases of the same exploratory study, with the expanded review adding trait coverage.

Both reports use 159 cats for full training and 142 cats for transfer training after excluding all 17 external cats. External cats were held out at the cat level. The broader cohort was assembled during earlier exploratory research, so it is not a pristine prospective holdout. The expanded audit uses a new blind photo-review label batch; its results should not be treated as directly comparable to the original two-trait audit because annotation batches and rubric sensitivity can change labels.

## Original transfer results

| Trait | Positive / negative cats | Usable photos | Cat-level head AUC | CAV AUC | Notes |
|---|---:|---:|---:|---:|---|
| White nose blaze | 7 / 8 | 26 | 0.982 | 0.964 | One conflicting cat label; repeated-view head AUC 1.000 across 8 cats; palette-restricted AUC 1.000 across 8 cats and 16 matched pairs. |
| Dark tail tip | 1 / 6 | 8 | Not estimable | Not estimable | One positive cat is too few for a meaningful AUC. Cat accuracy at a zero-logit threshold was 0.857, but is unstable on this tiny set. |

## Expanded transfer results

| Trait | Positive / negative cats | Head AUC | Interpretation |
|---|---:|---:|---|
| Asymmetric face | 3 / 10 | 0.700 | Weak separation in a small cohort. |
| Broad face | 9 / 1 | Not estimable | One negative cat; denominator too sparse. |
| Bushy tail | 0 / 8 | Not estimable | No positive examples; transfer cannot be established. |
| Dark tail tip | 0 / 4 | Not estimable | No positive examples in this review. |
| Fluffy neck ruff | 1 / 10 | Not estimable | One positive and four cats with conflicting labels; insufficient to establish transfer. |
| Large body patches | 10 / 4 | 1.000 | Strong exploratory separation; palette-restricted AUC 1.000 across only 7 cats and 10 pairs, with 2 conflicting cats. |
| Large ears | 4 / 8 | **0.063** | Strongly reversed AUC: failed mapping. Do not use this output as a large-ear score. |
| Long coat | 0 / 14 | Not estimable | No positive examples; transfer cannot be established. Two cats had conflicting labels. |
| Pink nose | 7 / 4 | 0.857 | Palette-restricted AUC falls to 0.667 across 6 cats and 9 pairs. |
| Ringed tail | 3 / 3 | 1.000 | Only 6 cats; palette-restricted result uses 4 cats and 4 pairs. Too small to support a robust claim. |
| White muzzle | 13 / 2 | 0.846 | Only 2 negative cats; one conflicting cat label. |
| White nose blaze | 7 / 7 | 0.980 | One conflicting cat; repeated-view AUC 0.950 across 9 cats; palette-restricted AUC 1.000 across 8 cats and 16 pairs. |

AUCs are estimable for seven traits, but the denominators remain small, sparse, or imbalanced. In particular, one or zero positive examples cannot establish transfer, and the large-ear result is a clear reverse mapping. Repeated photos do not create additional independent cats.

The palette-restricted comparison offers a useful check, but does not eliminate color confounding. Its subsets are small, and traits such as body patches, nose blaze, and nose color are directly tied to coat or feature color. A head may still use local color, face shape, lighting, or correlated appearance. These results do not establish a causal or uniquely localized representation.

Labels for the training corpus and external review were generated automatically from photos. They are uncertain labels rather than certified ground truth; further automated consistency checks may help characterize that uncertainty. The head outputs are raw logits, **not calibrated probabilities**, and do not estimate whether a trait is visible in a particular photo. The source annotation rubric is [frozen-head annotation protocol](frozen_head_annotation_protocol.md).

## Runtime preview

The next development step now has a [working description preview](frozen_head/descriptions/README.md) with training-only thresholds and explicit visibility requirements. The [production freshness audit](frozen_head/freshness_audit.md) rechecked all 51 study inputs and embeddings.

A research-only preview applied the trained head to 51 photos, returning 20 logits per photo. It used the production-matched backbone and recorded guards for encoder revision and weight hash, feature-space, input region, feature normalization/shape, and checkpoint hashes. The verified production-match cosine was 0.9999999999960493.

The preview does **not** include automatic caption-based visibility gating, calibrated scores, or production deployment. Logits for traits that are occluded or not visible in a photo remain uninterpretable as evidence of absence.

An experimental visibility-gated description preview and its training-only OOF threshold policy are documented in [frozen_head/descriptions](frozen_head/descriptions/README.md). It emits only supported visible features, abstains on uncertain visibility, and makes no absence or identity claims.

## Research limits and interpretation

- The encoder was frozen: there was no encoder fine-tuning or change to production identity behavior.
- Twenty outputs were trained; the original audit tested two, and expanded external transfer evaluated twelve, seven of which had estimable AUCs.
- The original cohort was selected during prior research and is exploratory, not a pristine prospective holdout.
- Automatically generated visual labels are uncertain; the cohorts are not certified ground truth.
- External sample sizes are small. Sparse and imbalanced labels make several AUCs unestimable and others unstable.
- Class-balanced logits are not calibrated probabilities or visibility estimates.
- Palette matching reduces one source of confounding but cannot isolate a feature from correlated visual cues.
- No causal explanation is supported, and the research head has not been deployed.

## Preserved artifacts

Files are kept under [frozen_head](frozen_head/). The `original/` subfolder contains the original report, external cat/photo score CSVs, original review labels, transfer labels, compact heads, runtime preview, and annotation protocol. The `expanded/` subfolder contains the expanded report, cat/photo score CSVs, expanded transfer labels, compact heads, and the protocol. Bulky feature arrays are intentionally omitted.
