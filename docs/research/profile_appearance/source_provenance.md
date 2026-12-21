# Profile appearance review provenance

The external appearance review contains 76 photo-label records: 33 in `visual_labels_distinctive.json` and 43 in `visual_labels_coat.json`. After one repeated source-photo key is deduplicated, these cover 75 unique source photos across 28 cats with at least one good labeled photo. The external holdout union contains 29 cats by manifest, with one cat having no good labeled photo; this distinction is preserved in the model report.

The labels come from visible photo appearance under the frozen ten-key rubric in `frozen_rubric.json`. Both cohorts are marked partially blind and exploratory. For the 33-photo distinctive cohort, an earlier broad search exposed truncated prior annotation/report snippets and a CSV name; its reviewer states these materials were not used to construct labels. For the 43-photo coat cohort, the reviewer had prepared the selection and previously seen broad contact sheets and quality flags, but states identity, selection seeds, description seeds, and model predictions were not intentionally consulted while labeling.

The visible coat annotations and the profile-text target are different measurements. A short profile description may omit visible colors or patterns, while including traits not resolved in one crop. Any evaluation against profile text should be described as transfer to noisy textual records, not direct validation of physical appearance.

SHA-256 of the preserved label exports:

- `visual_labels_distinctive.json`: `de59e6180752fafb3326450ac33c6f6052a42d895e867d66e68ba32071598ff2`
- `visual_labels_coat.json`: `b5772dd4ad0401994d5473c1ef332096a4afdcbcd1cd8e84aa0354bc1ff6b892`

Preprocessing evidence is preserved alongside these exports. See `preprocessing_transfer.md` for the fixed-box experiment, settings provenance, and interpretation limits.

## Model transfer results

The profile-derived R6 head was fit on 130 cats after excluding the 29 external cats. The refreshed primary measure is an equal-cat-weighted photo-level AUC across all deduplicated known photo labels, retaining cats whose labels vary across photos. This is an exploratory measure from uncalibrated logits, not probabilities or physical-visibility estimates. Primary AUCs and per-trait cats with at least one known photo label / deduplicated known photos: gray 0.782 (28/73), white 0.778 (28/72), black 0.768 (28/71), orange 0.962 (28/69), brown 0.826 (26/65), tabby 0.922 (26/58), calico 1.000 (27/66), tortoiseshell 1.000 (27/67), tuxedo 0.707 (27/67), and solid 0.810 (26/65). Calico and tortoiseshell each have just one cat with any positive photo label; their AUCs are especially sparse. Stable-cat-only AUCs are secondary because they omit mixed-label cats, which may contain hard examples. Full details are in `profile_head_report.json`, `external_photo_scores_combined_deduplicated.csv`, and `external_cat_scores_combined_deduplicated.csv`.

Within-cat diagnostics are weak on some colors despite the cross-cat AUCs: black mean within-cat AUC 0.50 across 4 mixed cats, brown 0.25/4, white 0.60/5, and gray 0.75/4. These tiny subsets are noisy, but they do not establish reliable photo-level grounding for individual cats. Keep this profile head research-only; the results do not support activating new English appearance phrases.

For comparison with the existing trait summary, scoped profile-head transfer fields were added only to canonical gray, white, black, orange, brown, tabby, calico, tuxedo, and solid-coat rows in `dinov3_full_trait_summary.csv`. Primary photo-level results and clearly marked stable-cat secondary results are separate fields. Existing ranks and confidence values were left intact. `pattern_tortoiseshell` has no exact canonical row and is recorded separately in `profile_head_trait_mapping.csv`; it is not aliased to a color-combination row.
