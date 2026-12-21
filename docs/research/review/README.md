# 73-concept index: how to read it

[`concept_index.csv`](concept_index.csv) preserves all 73 concepts and their historical rank/confidence labels from the prior research summary. The `profile_auc_*` columns come from text-derived profile labels; `profile_head_external_photo_equal_cat_weighted_auc` is an earlier photo-review transfer study, not the latest matched B/C refinement. It is paired with known-photo/cat and positive/mixed-cat counts. Empty cells mean there is no matching metric in that analysis. They do not mean a negative result.

The historical rank and `Higher` confidence were assigned in the earlier profile-mapping work. They are not fresh validation labels, calibrated probabilities, or a confidence measure for the runtime head. Do not read high historical rank as evidence that the current runtime supports a phrase. For example, calico ranked highly in profile-based analysis but had only one positive cat in the photo transfer set. The original [`dinov3_full_dimension_map.csv`](../dinov3_full_dimension_map.csv) contains 512-D identity-embedding coordinates only; its source/cohort variants are all named in the CSV. Separate backbone, region, and multiview coordinate maps use different spaces and should not be compared by coordinate number.

## Current evidence snapshot

- **Most supported current phrase candidate:** `large_body_patches` is the sole active runtime phrase. Its expanded transfer AUC was 1.00, but used only 10 positive and 4 negative cats (palette-restricted: 7 cats/10 pairs). This is narrow exploratory evidence.
- **Photo-visible color/pattern readouts:** recent equal-cat-weighted photo metrics vary by trait; several are useful directions to review, but outputs are uncalibrated and mixed-label views are retained. Sparse colors/patterns should not inherit confidence from older profile AUCs.
- **Sparse pattern evidence:** calico had 1 positive cat in the earlier external photo transfer summary; tortoiseshell evidence is also extremely sparse. A nominal AUC of 1.0 on one positive cat is not robust support.
- **Explicit failure:** `large_ears` reversed strongly (AUC .063) and is not a usable readout.
- **Not established:** bushy tail performed poorly; long coat and neck ruff transfer use only a few positive cats; forehead M has substantial overlap with general tabby markings. TNR/ear-tip, posture, and tail-region work remains weak or underpowered.

The concepts span multiple sources: text-derived profiles, full-cat photo labels, head/tail/anatomical crops, and frozen-backbone or linear-head scores. These feature spaces and label rubrics are not interchangeable. See the source reports linked from [`../REVIEW.md`](../REVIEW.md) before interpreting any individual row.
