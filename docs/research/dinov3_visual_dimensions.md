# Additional visual dimensions from Luna descriptions

See the newer [distinctive-identifier study](dinov3_distinctive_identifiers.md) for localized tail experiments and the shift toward marking placement and persistent individual differences. The generic forehead M below offers little discrimination among tabbies that share it.

The later [mapping refinement](dinov3_mapping_refinement.md) adds coordinate stability, cross-photo score audits, and date-aware TNR/ear experiments. Those audits qualify the candidate mappings below rather than treating every fitted direction as established.

Three Luna agents described numbered photos without names or catabase text. They labeled 22 appearance features in 161 crops. An opossum and a squirrel were excluded, leaving **159 cats**, one crop each, using fresh 512-dimensional embeddings of the exact inspected crops from the active production R6 encoder. No additional user labeling was needed. A second automated reviewer inspected 12 features on the first 96 crops. Hidden/uncertain regions stay unknown; these labels are not human ground truth.

## New candidate directions

Each evaluated trait has a fitted direction across 512 coordinates. “Mapped” means fitted and evaluated, not established as a reliable detector.

| Feature | Positive / negative cats | Simple direction AUC | Regularized direction AUC | Strongest coordinate associations |
|---|---:|---:|---:|---|
| M-shaped forehead marking | 46 / 14 | 0.840 | 0.857 | d144 -0.565; d249 -0.541; d352 -0.530 |
| Asymmetric facial patches | 14 / 23 | 0.767 | 0.820 | d102 +0.599; d465 +0.588; d97 +0.491 |
| Large contrasting body patches | 46 / 91 | 0.788 | 0.834 | d97 +0.361; d102 +0.346; d465 +0.338 |
| White muzzle / chin | 63 / 30 | 0.676 | 0.653 | d494 +0.345; d490 +0.328; d506 -0.320 |
| White socks above the paws | 23 / 57 | 0.735 | 0.741 | d278 +0.416; d240 +0.379; d133 +0.378 |
| White covers half or more of visible body | 12 / 83 | 0.866 | 0.902 | d90 +0.406; d343 +0.386; d373 -0.357 |
| Fine body / leg stripes | 61 / 52 | 0.840 | 0.864 | d131 -0.432; d388 -0.398; d249 -0.370 |

These coordinates are **candidate associations**, not pure feature neurons. Fine body stripes scored q = 0.020 in the coordinate scan; forehead M was borderline at q = 0.04995. Other coordinates did not pass q < 0.05. Distributed directions can carry information without any one coordinate clearing that stronger scan. The full-direction AUCs evaluate held-out cats against automated labels, with uncertainty detailed in the full report.

Projecting out five existing broad color directions leaves regularized AUCs of 0.703 for forehead M and 0.666 for above-paw socks. Large patches, facial asymmetry, and white muzzle lose much of their ranking. Those scores use shared color information; this does not isolate their spatial geometry. This projection is an imperfect diagnostic and can remove genuine correlated appearance information along with shortcuts.

## Unproven features

Pink noses (simple AUC 0.697; interval includes chance), long body hair (0.617), neck ruffs (0.626), bushy tails (0.531), broad faces (0.461), and upright tails (0.486) lack convincing single-crop evidence. Ringed tails are method-sensitive: simple AUC 0.633 versus ridge 0.769 [0.578, 0.912], falling to 0.432 after color-span removal. This does not isolate tail-ring geometry. Broad swirls and large ears performed poorly. Dark tail tips have only four positive crops. Ear clipping and pale eye outlines lack definite positive labels.

The single-crop long-coat result is weaker than the earlier profile/prototype experiment. Labels, cats, visibility, and averaging differ; the earlier result does not establish coat-length accuracy on arbitrary photos. Frontal view and resting posture were evaluated as visible image properties. Personality probing has been removed from the discovery script.

## Artifacts

- [Full evaluation](dinov3_visual_trait_report.md) and [JSON metrics](dinov3_visual_trait_report.json): all 22 attempted traits, counts, intervals, both methods, agreement, and scan corrections.
- [Coordinate map](dinov3_visual_dimension_map.csv): **10,240 rows**, all 512 coordinates for 20 evaluable traits.
- [Descriptions and labels](dinov3_visual_annotations.csv) and [held-out scores](dinov3_visual_held_out_scores.csv): source crop IDs, timestamps, identity, unknowns, and predictions.
- [Annotation manifest](visual_labels/manifest_all.json): the same folder holds nine original Luna JSON files, independent reviewer labels, and logged corrections. Originals are preserved.
- `scripts/build_trait_review_sheets.py` creates numbered inspection copies without modifying source photos.
- `scripts/probe_visual_annotations.py` fits simple mean-difference and ridge directions. Each ridge outer fold chooses regularization by exact inner leave-one-cat-out regression error on training cats only. DINOv3 stays frozen.
- `tomcat/vision/trait_probes.py` now supports the new visual phrases; `scripts/preview_trait_explanation.py --traits ...` selects features for offline captions and candidate comparisons.

The model artifacts are `cache/trait_poc/visual_review/results_exact/visual_trait_probes.npz` and `visual_trait_ridge_probes.npz`. Both load through the existing sidecar. Final directions use all known labels; evaluate using the separate held-out score CSV, not final-artifact predictions on training crops.

One Dumpster crop previews as: “Visual cues suggest an M-shaped forehead marking, fine stripes on the body or legs, a white muzzle or chin, large contrasting patches on the body.” This is an uncalibrated gallery demonstration, not a verified caption or new-photo accuracy result. Discord output is not connected.

## Reproduce

First use `scripts/embed_trait_review.py` on the production host against the inspection crop directory and save `review_embeddings.npz` locally. It validates the active encoder revision and records a SHA-256 for every crop. From the repository root, with that file, the existing gallery, and prior color probes:

```powershell
$visualLabels = 'docs/research/visual_labels'
$visualAnnotations = @('luna_1.json','luna_2.json','luna_3.json','luna_extra_1.json','luna_extra_2.json','luna_extra_3.json','luna_additional_1.json','luna_additional_2.json','luna_additional_3.json') | ForEach-Object { Join-Path $visualLabels $_ }
python scripts/probe_visual_annotations.py --gallery cache/trait_poc/expanded/R7.0.3_cat_DINOv3_gallery_expanded_10k.npz --manifest "$visualLabels/manifest_all.json" --reviewer "$visualLabels/annotations.txt" --color-probes cache/trait_poc/results_traits_min4_10k/trait_probes.npz --annotations @visualAnnotations --corrections "$visualLabels/corrections.json" --exclude-id 56 83 --review-embeddings cache/trait_poc/visual_review/review_embeddings.npz --output-dir cache/trait_poc/visual_review/results_exact
```

The first 96 cats were sampled with seed 20261022; the remaining available cats were added afterward. Each cat uses the newest resolvable crop among its 20 nearest crops to its gallery prototype. This favors typical inspection examples and is not an unbiased future-photo test. The manifest fixes exact rows/timestamps; report metadata preserves source hashes.

All 159-cat evaluations completed. A numerical check confirmed the analytic inner ridge selection matches brute-force leave-one-out fitting with an intercept. Normalized cosine derivative and abstention checks also passed. Production models, data, and bot responses were not modified.

The exact-crop re-embedding check had median cosine 0.9921 to the corresponding gallery vectors (minimum 0.9459). The fresh-crop results above supersede the [stored-gallery baseline](dinov3_visual_trait_report_gallery.md). Appearance probes can still be wrong or use color shortcuts; grounding a phrase in a probe score does not make it ground truth.
