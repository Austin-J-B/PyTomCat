# Corrected coat cohort: annotations and transfer results

The corrected cohort contains 48 photos from 16 cats (8 description-seeded candidates and 8 same-palette controls), with three separated-date photos per cat. Image quality was rated good for 43 photos and poor for 5. The annotation files, protocol, manifests, private selection provenance, exact transfer report, score tables, palette-pair diagnostics, and compact trained head are preserved in this folder. The `selection_private.json` and `evaluation_manifest.json` contain the private identity mapping and should be treated as research provenance; inference uses the blind manifest.

The first annotation batch (IDs 1–16, `labels_1.json`) was completed by the reviewer who prepared the selection and was partially blind to selection context. IDs 17–48 were assigned to other reviewers without that context. This is partial blinding and one label record per photo, not repeated consensus annotation. The rejected cohort under `cache/trait_poc/coat_review/` is not used: the crop builder treated normalized center coordinates as top-left coordinates. The corrected images use center-x/center-y/width/height to compute the crop corners; selection notes document the formula and provenance.

## Frozen transfer results

The head and backbone CAV were evaluated on known labels from good-quality photos, using cat-level scores for the main AUC. The 16 external cats were excluded from the 159-cat original training set, leaving 143 training cats. Cats with conflicting labels across views were excluded from cat-level AUCs.

| Trait | Positive / negative cats | Conflicting cats excluded | Head AUC | Backbone CAV AUC |
|---|---:|---:|---:|---:|
| Long coat | 2 / 11 | 3 | 0.909 | 0.909 |
| Fluffy neck ruff | 3 / 8 | 4 | 0.833 | 0.875 |
| Bushy tail | 3 / 7 | 1 | 0.238 | 0.190 |

These are small exploratory cohorts, not a prospective holdout or certified appearance truth. The long-coat AUC depends on only two positive cats; the ruff result uses three positive cats and excludes four cats with conflicting views. Bushy-tail performance is poor across all stable cats. Its repeated-view AUC looks high (1.000 for the head) but represents only four cats, including one positive, so it does not override the weak all-cat result. Both eligible non-empty-palette discordant pairs were ordered correctly for long coat and ruff, but each comparison is based on only two pairs.

The labels measure transfer plus rubric sensitivity. Scores are uncalibrated; no encoder fine-tuning or production changes were made. The full trait results, repeat-view metrics, palette diagnostics, detailed limitations, and source hashes are in [`transfer_evaluation.md`](transfer_evaluation.md) and [`transfer_evaluation.json`](transfer_evaluation.json). The wider frozen-head and automatic-description limits are in [`../dinov3_frozen_trait_head.md`](../dinov3_frozen_trait_head.md) and [`../frozen_head/automatic_descriptions/README.md`](../frozen_head/automatic_descriptions/README.md).
