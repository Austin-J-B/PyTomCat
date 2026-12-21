# Anchored residual adapter: preregistration and audit

## Scope

This study asks whether a small residual adapter can improve two fixed appearance readouts while retaining the frozen R6 identity path. It is not a 29-axis model, full-backbone fine-tuning, calibrated trait model, or production change. The only named appearance targets in this candidate are `pattern_tabby` and `coat_color_black`; any additional output must be listed, counted, and reported as trained, unsupported, or failed rather than silently omitted.

## Preregistered candidate (before fit)

Agent1 preregistered a rank-16 down/up residual adapter with zero-initialized output. It consumes the cached **raw, unnormalized 1024-D final-backbone output before the existing identity projection**. The residual is capped at L2 norm 0.02 in the unit-feature space; the adjusted direction is then restored to the original raw feature norm. The frozen photo-C trait readout sees an L2-normalized adapted vector. The exact frozen R6 identity projector receives the norm-restored adapted raw vector. All batch-normalization layers remain in eval mode with their parameters frozen; only the adapter is trainable.

The candidate objective is fixed class/cat-weighted binary cross-entropy for the two targets, plus 10× cosine distillation to the original R6 identity embedding and 0.01× squared normalized residual penalty. Candidate optimizer is Adam at 1e-3 for 800 steps. No outer-fold tuning is planned. These values are a preregistration, not a claim of success.

For each of five existing cat-grouped outer folds, the adapter must use only that fold's frozen photo-C readout from `photo_refinement/fold_heads.npz`, whose fit excluded that fold's held-out cats. It must not use the all-data `transfer_head.npz` to train an adapter evaluated on the same held-out cats. The ID teacher for a training row is computed from its original raw cached feature through the exact frozen R6 projector. No held-out row may enter the objective. Identity references in the existing gallery remain their original saved vectors and must not be re-embedded or adapted.

## Required audit and evidence

Before accepting any result, record hashes for the backbone checkpoint, fold-head artifact, source features, manifests, labels, adapter outputs, frozen projector, and unchanged gallery. Show that feature arrays are finite raw 1024-D features and not pre-normalized vectors; report raw and unit norms and the exact transforms at the adapter, trait, and ID interfaces. Confirm that every source key is unique across fold train/test and that every held-out cat is absent from adapter fitting and the corresponding fold readout support.

Report every target, including insufficient-support, numerical, or retrieval failures. Include fold-level support and failures; fixed photo-C score changes; held-out trait metrics; residual norms; ID cosine drift and rank/margin retrieval before/after against the unchanged references; and exact comparisons to the unadapted R6 baseline. Measurements are now archived below; do not equate unchanged rank on this small fixed set with general identity preservation. Do not describe adapter rank 16 as 29 literal feature axes.

The fixed fit and retrieval artifacts have now been independently reviewed and archived below. This audit changed documentation only; no production configuration was changed.

## Method context

Residual adapters are a parameter-efficient way to specialize a shared representation while leaving most network parameters fixed; the original visual multi-domain adapter work studies residual adapter constructions and parameter allocation ([Rebuffi et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Rebuffi_Efficient_Parametrization_of_CVPR_2018_paper.html)). Knowledge distillation transfers teacher behavior to a student, but a distillation loss alone does not prove preservation of downstream identity retrieval; that requires the separate unchanged-gallery evaluation specified above ([Hinton, Vinyals & Dean, 2015](https://arxiv.org/abs/1503.02531)). These papers motivate the method family, not the selected hyperparameters or any expected outcome.
## Independent prerequisite verification (2026-10-23)

Agent2 reconstructed the exact R6 projection from the checkpoint and verified it against 260 cached raw-feature/embedding pairs. The projection contract is raw unnormalized pooled 1024-D backbone output → Linear(1024,512) → BatchNorm in eval mode → scalar PReLU → L2 normalization. Across the inspected cohorts, the maximum absolute output difference was 8.94e-8 and the minimum cosine was at least 0.99999982. The verified evidence snapshot is `identity_projection_verification.json` (SHA-256 `d3421d5d259dc74a65e958d1bab2900ab121f4fe78253aa61c5d4a00f0eec132`). A float64 recheck reports minimum cosine at least 0.9999999999999575 and maximum coordinate delta no greater than 1.03e-7. The adapter and retrieval behavior are audited separately below.

Agent1 specified use of the per-fold frozen C readout from `fold_heads.npz`, not the all-data transfer head. Each corresponding C readout excludes that outer fold's held-out cat group. ID distillation targets use training rows only; gallery references remain saved vectors. The fixed fit and same-fold split checks are recorded in the run report; the unchanged-gallery evaluation below is a separate, limited fixed-set comparison. These results do not prove generalization or identity preservation.

The fixed retrieval baseline artifacts are archived here as `identity_retrieval_catalog.npz`, `identity_retrieval_queries.npz`, and `identity_retrieval_baseline.json`/`.csv`. They represent a deliberately limited 159-reference gallery (130 unchanged original nonexternal references plus 29 earliest external references), not the full production gallery. Of 75 unique good photo queries, 52 from 26 cats qualify after same-source exclusion and a 14-day minimum from each selected reference; all 52 have one same-cat reference retained. The unchanged-old-embedding baseline is top-1 0.885, top-5 0.962, mean rank 1.692. These are the baseline for adapted-query comparison, not production retrieval claims.

A source audit confirms zero `(serial,crop)` intersections between the 130 base training references and external photo inputs, and source-deduplicated external photos map to one canonical cat/fold. The adapter script now checks the exact external feature-space declaration, nonzero finite raw vectors, R6/checkpoint metadata, stored C arm and trait ordering, and fixes one Torch seed per fold. The report and artifact hashes are archived in `artifact_provenance.json`; the bounded held-out outcomes are summarized below.

## Adapter fit and held-out photo traits

The single fixed five-fold fit completed with all preregistered scales unchanged. The archived `report.json` covers all ten readouts in both baseline and adapted modes with matching support counts; unsupported heads remain visibly unsupported. For the two optimized readouts, black photo AUC changed only +.004 (0.831→0.835), while tabby decreased by .006 (0.939→0.933). Across all readouts, changes were gray +.022, white −.005, black +.004, orange 0, brown +.011, tabby −.006, calico 0, tortoiseshell 0, tuxedo −.002, and solid −.025. Within-cat diagnostics did not change for any readout. These tiny effects are not evidence of useful adaptation.

The raw-feature identity projection check passed for 161 original rows (minimum cosine .99999988 in the report). Across 75 query rows, mean old-versus-adapted identity embedding cosine was .999898 (5th percentile .999779; minimum .999698). The capped residual was approximately .02 for every row. These are drift measurements only, not proof of preserved retrieval. The fixed-gallery comparison is now archived in `identity_retrieval_adapter_comparison.json` with paired and per-query CSVs. Across 52 eligible queries and 26 cats, top-1/top-5/rank/MRR did not change at all (no rank changes and all 52 top-1 predicted cat names were identical); mean margin increased only 0.000117, with 27 per-query margins up and 25 down. This limited post hoc comparison shows no rank changes or predicted-name changes on this cohort, but it is not evidence of general identity preservation or production retrieval gains.

The full fit report, five adapter fold weights, adapted raw query features, and all per-photo trait scores are archived here. Their hashes and the frozen R6/readout/fold hashes are in `artifact_provenance.json`. The same file records hashes for the fixed-gallery baseline, paired retrieval audit, and source verification.


**Conclusion:** the candidate is neutral to negative for these targets: black improved only +.004 AUC while tabby decreased .006, with no within-cat diagnostic changes and no top-1 prediction changes in the limited retrieval set. No useful broader gain is demonstrated; do not promote or activate this adapter.
