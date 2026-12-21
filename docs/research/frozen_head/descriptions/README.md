# Research trait descriptions

This experiment turns a small supported subset of frozen-head logits into short research descriptions. The Python entry point is `tomcat.vision.trait_descriptions.describe_visible_traits`; the command-line preview is `scripts/preview_trait_descriptions.py`.

The [production freshness audit](../freshness_audit.md) rechecked the cohort against the current server and reproduced all 51 identity embeddings with fresh production inference.

## Policy

The policy in [policy.json](policy.json) is tied to the expanded transfer head SHA-256 and marked `research_only`. It was selected from training-only, cat-held-out out-of-fold (OOF) scores using an empirical precision floor of 0.90, at least 8 predicted positive cats, and maximum recall among thresholds that passed both rules.

Only `large_body_patches` received an active threshold (0.31477447842088035); its training OOF selection statistic was precision 1.00 and recall 0.333 (12 predicted positive cats out of 36 labeled positive cats). The threshold is a decision rule on signed logits, not a probability. `white_nose_blaze` is included in the policy as inactive because no candidate threshold passed the selection rule. Unsupported and failed traits are excluded.

The threshold came only from training cats. The external blind review was not used to adjust or choose it.

## Visibility-gated preview

[description_preview.json](description_preview.json) was generated from the expanded runtime logits for 51 photos. The visibility mapping in [visibility.json](visibility.json) came from the expanded blind visual review: a trait is marked visible whenever its reviewed label is non-null, whether that label is 0 or 1. This is an automated review-derived visibility gate, **not** autonomous image visibility detection and not trait truth.

Seven descriptions were emitted, all for large body patches. Against the same automated external labels, these seven visible emitted cases were labeled positive (7/7 photo-level precision); 7 of 24 visible positive photos were described (29.2% photo-level recall). Photos are not independent cats, and the labels remain uncertain; this is a small descriptive check, not a calibration estimate or deployment metric. The white-blaze rule abstained for all photos because it is inactive.

Each output includes structured abstentions, including unknown/not-visible inputs, scores below threshold, inactive policy traits, and the max-traits limit. Omitted traits are never described as absent. Empty outputs say “Insufficient supported visible traits to describe.” There are no probability claims or identity explanations.

The preview output records SHA-256 hashes for the policy, wrapped runtime preview, and visibility JSON. It also declares `research_only: true`, `actual_ID_explanation: false`, and `calibrated: false`. The wrapped expanded runtime input and source hashes are preserved as [runtime_preview.json](runtime_preview.json); the OOF fold and score artifacts are preserved as [folds.json](folds.json) and [oof_logits.csv](oof_logits.csv).

Run from the repository root:

```powershell
python scripts/preview_trait_descriptions.py --preview docs/research/frozen_head/descriptions/runtime_preview.json --policy docs/research/frozen_head/descriptions/policy.json --visibility docs/research/frozen_head/descriptions/visibility.json --output docs/research/frozen_head/descriptions/description_preview.json --max-traits 2
```
