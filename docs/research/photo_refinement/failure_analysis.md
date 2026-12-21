# Qualitative audit of mixed-view photo labels

## Scope and selection

This is a fixed qualitative audit of the prior profile-head photo scores, not a new model run and not a relabeling pass. Before looking at the images, I enumerated cats with mixed 0/1 labels for gray, white, black, and brown. Each trait had at most five mixed-label cats. I selected one opposite-label photo pair per mixed cat, choosing pairs that cover more than one mixed trait when available. The 10 pairs cover all 17 mixed cat-trait groups across 10 anonymous cat keys. The pre-visual selection, source keys, existing photo labels, raw logits, source review IDs, image hashes, and head hashes are in `failure_analysis_selection.json` and `failure_analysis.json`.

Images were the numbered detector crops used by the review cohorts, not uncropped original photographs. I did not inspect any new refinement outputs or alter existing labels. I also produced the 43-photo coat labels earlier, so this is not an independent visual audit for those images; treat the observations as exploratory critique.

## Findings

| Pair | Trait focus | Visual assessment |
|---|---|---|
| distinctive 37 / 3 | gray, black | Back-facing gray-white crop versus close dark face crop supports visibility-driven label changes. Black logits rank the positive face below the negative back crop. |
| coat 30 / 35 | brown | Gray tabby crop versus warmer brown-tabby crop supports the label change; brown is subtle in the first image. |
| distinctive 33 / 23 | gray, white | Dark mottled crop versus gray-white tabby supports label differences; gray logits are close and slightly reversed. |
| coat 33 / 17 | gray, black | Gray-white bicolor versus shadowed, fenced dark crop. The latter is ambiguous between black and deep gray; logits move in the label direction but only modestly. |
| distinctive 21 / 36 | gray, black | Gray-white cat versus black-white tuxedo look markedly different; labels follow the visible coat, but this raises a possible cat-to-photo association issue that images alone cannot resolve. |
| coat 25 / 40 | white | No clear white patch in the first crop; pale muzzle/toes in the second. This is a plausible crop-visibility difference, although both white logits are positive. |
| coat 23 / 45 | brown | Rear black coat versus shadowed face with warm brown tones. Brown presence is plausible but lighting-sensitive; the model logit is higher on the label-negative crop. |
| coat 15 / 26 | white, black, brown | Blurry gray-brown crop versus long-haired dark tabby with light forepaw tips. The existing white=0 label on the latter looks questionable because light/white paw fur is visible; no label was changed. |
| distinctive 41 / 34 | white, brown | Gray tabby with a light chest versus a warmer, partly obscured tabby. Crop and warm light make color differences plausible but ambiguous; brown logits are higher for the label-negative crop. |
| coat 1 / 16 | white | Rear/top crop versus face crop with a pale muzzle. The white label difference is strongly supported by the different visible regions, and the logit increases on the positive crop. |

Across these selected pairs, many conflicts are consistent with which body regions the crop shows; others are vulnerable to blur, shadow, warm color cast, or obstruction. Two cases merit source-level follow-up: the strong gray-white versus black-white appearance contrast in distinctive 21/36, and the visible light paw fur labeled white=0 in coat 26. Neither observation establishes an identity error or a definitive annotation error. The audit does not establish physical coat color for the whole cat, and the within-cat groups are small.

## Limits

The reported outputs are raw, uncalibrated profile-head logits. Selection deliberately targets mixed labels, so this is a failure analysis set and cannot estimate general performance. Visual evidence supports appearance in a crop; it does not validate whether two photos truly depict the same individual. No predictions, annotations, weights, thresholds, or production configuration were changed.

## Read-only source association check

The possible association concern for distinctive review 21 (serial 3861, crop 4) versus review 36 (serial 7592, crop 1) was checked against the current production photo metadata snapshot and CatDatabase snapshot. Both metadata rows assign the selected crop to the same canonical cat entry (Bruno, ID 43); the review-manifest center-format box matches the corresponding box in the metadata row for each source key. This does not prove biological identity, but it provides no evidence of a serial/crop/BoxCatIDs mismatch. The visual contrast remains a view or appearance ambiguity.

The current R6 gallery artifact was also queried by serial and crop. Its records identify sn3861_c04 and sn7592_c01 as Bruno, and sn12045_c01 as Scringle; integer labels resolve through `class_to_idx` to the same gallery classes. Thus the available gallery class records agree with BoxCatIDs and the current CatDatabase. The separate white-forepaw concern (coat review 26, serial 12045, crop 1) also has a consistent source mapping: metadata crop 1 is assigned to Scringle and its box matches the corrected-cohort manifest. The white-paw observation remains a qualitative label-consistency flag only; labels were not changed. Full source keys, snapshot hashes, exact box values, and limits are recorded in `source_association_audit.json`.
