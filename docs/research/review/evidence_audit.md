# Independent evidence audit

Audit date: 2026-10-23. This read-only review checked the final research handoff, saved source reports, model artifact metadata, and local Markdown links. No labels, model code, configuration, or production state were changed. The machine-readable findings and source hashes are in [evidence_audit.json](evidence_audit.json).

## Current system boundary

Production was last verified as Modal R6 with gallery SHA `afc61112bc53426025463b79a1d8172655450f69e231c7647f48d7b635d9ec8a` in the saved SSH audit at 2026-10-23 05:19:20 UTC. Appearance integration remains local, opt-in, default-off, and absent from the deployed worker snapshot. The runtime checkpoint has 20 outputs and one active phrase policy (`large_body_patches`); the expanded profile transfer research head has 29 fitted outputs, and the separate full-fit head has 30 outputs and was not used for external evaluation. The annotation-assessability gate does not establish physical visibility.

The summary’s 73 concepts are logical concepts consolidated across studies. The full coordinate map has 51,200 rows across 57 trait strings and seven source variants, with coordinate indices from the 512-D identity-embedding representation. Other backbone and region maps use different spaces. These are not 73 independent embedding dimensions or causal detectors.

## External profile-to-photo transfer

The primary report contains 75 deduplicated good photo records from 28 cats; the holdout union contains 29 cats, one without a good labeled row, and the transfer training pool contains 130 cats. The table reports equal-cat-weighted photo-level AUCs from uncalibrated logits. Counts are shown to prevent sparse positives from being mistaken for stable support.

| Readout | AUC | Cats with known photos | Positive / negative photos | Mixed-label cats |
|---|---:|---:|---:|---:|
| Gray | .782 | 28 | 51 / 22 | 4 |
| White | .778 | 28 | 59 / 13 | 5 |
| Black | .768 | 28 | 23 / 48 | 4 |
| Orange | .962 | 28 | 6 / 63 | 0 |
| Brown | .826 | 26 | 4 / 61 | 4 |
| Tabby | .922 | 26 | 26 / 32 | 1 |
| Calico | 1.000 | 27 | 2 / 64 | 0 |
| Tortoiseshell | 1.000 | 27 | 1 / 66 | 1 |
| Tuxedo | .707 | 27 | 15 / 52 | 3 |
| Solid | .810 | 26 | 6 / 59 | 2 |

Sparse one-positive-cat cases (calico and tortoiseshell) do not support strong conclusions. Visual review is partially blind exploratory annotation, and photo-visible targets can vary across views of one cat.

## Matched photo refinement and adapter

The matched B/C refinement is a five-fold cat-grouped comparison on the same 75 photos and 28 cats. C adds fixed-weight photo labels to the profile-label arm. Results are mixed: gray `.777 → .717`, white `.773 → .804`, black `.789 → .831`, orange `.971 → .973`, brown `.820 → .809`, tabby `.924 → .939`, calico `1.000 → 1.000`, tortoiseshell `1.000 → 1.000`, tuxedo `.700 → .813`, solid `.793 → .789`. C-minus-B changes are not a pure causal label-only effect because known-label masks differ. Within-cat means also conflict with some global gains: gray `.625 → .375`, white `.600 → .400`, black `.500 → .750`, brown `.250 → .500`, tuxedo remains `.500`. Those diagnostics use only 3–5 mixed-view cats each.

The rank-16 residual adapter optimized only black and tabby; other readouts were diagnostics. AUC changes were small and mixed: black +.004, tabby −.006; gray +.022, white −.005, brown +.011, solid −.025, with the remaining readouts unchanged or nearly unchanged. On 52 eligible queries from 26 cats against a fixed 159-reference research gallery, all 52 top-1 predicted names and ranks were unchanged. Mean margin changed +.000117 (27 up, 25 down). This is a bounded neutral result, not production retrieval validation or proof of identity preservation.

## Final handoff checks

The final [REVIEW.md](../REVIEW.md) correctly separates production R6 from undeployed local integration, distinguishes the 20-output runtime head from the 29-output transfer research head, and distinguishes 73 summary concepts from coordinate tables. Its matched B/C values and implementation paths were checked against the final source report and local files. All 31 relative links resolved during the audit.

The production snapshot comes from the saved host audit rather than live daemon introspection during this review. This check validates report arithmetic/units and file presence; it does not validate calibration, prospective performance, physical grounding, or production behavior. Source report and artifact SHA-256 values are recorded in [evidence_audit.json](evidence_audit.json).
