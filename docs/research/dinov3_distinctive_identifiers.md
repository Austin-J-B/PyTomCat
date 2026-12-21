# Distinguishing similar-looking cats

The subsequent [repeated-view and local-feature study](dinov3_multiview_and_local_features.md) implements three-view checks, distinctiveness-aware evidence ranking, and foreground patch comparisons from a production-matching local R6 checkpoint. It also preserves failed and contradictory results.

## Change in priority

A forehead M is a broad tabby cue. CFA's [coat pattern reference](https://cfa.org/wp-content/uploads/2024/02/ColorsAbridged.pdf) describes this marking as part of tabby patterns. Its presence offers little distinction among cats that share it. A useful next question is whether an attribute separates the query's closest lookalikes and persists across independent photos.

Keep broad coat cues for description and coarse comparison. Prioritize these finer candidates for identity evidence:

| Candidate | Existing record example | Evidence needed |
|---|---|---|
| Cheek spot position and shape | Microwave; Rubber also has a facial spot | Side, location and contour; presence alone may be shared |
| Chin marking plus isolated shoulder patch | Ariel's dark chin spot and right shoulder island | Separate localized regions; confirm side despite mirrored images |
| Muzzle marking boundaries | Paquini's dark nose blaze and muzzle/chin markings | Placement, shape and asymmetry rather than overall black/white color |
| Sock arrangement | Faye and Bruno: rear socks with smaller front markings | Front/rear and left/right height, uneven boundaries |
| Tail anatomy and markings | Bobbie: short tail; Eraser: slender tail; Cassie/Friga: white tip | Full visible tail, comparable view, repeated photos |
| Tail band structure | Dumpster, Ahua, Mayatl; Tepi versus Tonalli's stated tip difference | Band spacing, width, terminal dark fraction; control for tabby coat |
| Persistent facial asymmetry | Scraggle's recorded left-eye asymmetry | Repeated visible anatomy, not squinting in one image |
| Patch and stripe geometry | Candidate discovery from unlabelled local regions | Flank swirl branches, broken dorsal stripe, bib boundary and patch placement |

These are research targets from descriptions, **not newly validated embedding dimensions**. Existing text supplies hypotheses without user labeling. Automated visual reviewers must abstain when a region is hidden. Changes over time, mirrored photos and camera perspective need explicit handling.

Standing, sitting, lying, a raised tail and a temporary tail hook describe the current photo. They may help compare views or explain superficial similarity; they cannot establish a persistent identifying trait. No behavior or temperament is inferred.

## Tail experiment completed

Three blind Luna reviewers inspected 59 existing selected cat photos for eleven appearance/pose features. The selection was enriched for previously recorded tail visibility, not a random population sample. After root visual inspection, localization corrections and exclusions, 26 tail rectangles were embedded through the active production R6 encoder. The source photographs and production weights were unchanged.

Root review found substantial automated localization errors, including proposed tail crops containing legs and background. Original annotations, corrections made before encoder scoring, crop sizes, source hashes and excluded cases are preserved under [tail_labels](tail_labels/selection.json). This review is still automated evidence rather than independently certified truth.

The [complete results](dinov3_tail_report.md) and [machine-readable provenance](dinov3_tail_report.json) include leave-one-cat-out CAV and nested ridge evaluation, fixed-cohort label permutation tests, and BH adjustment across all evaluated trait/region/cohort combinations. No adjusted q is below .05. AUC estimates are not confidence percentages.

| Feature | Same cats: positive / negative | Whole-cat CAV / ridge AUC | Tail CAV / ridge AUC | Interpretation |
|---|---:|---:|---:|---|
| Dark terminal marking | 4 / 10 | .675 / .250 | .850 / .875 | Interesting regional candidate; very small sample, q .207 |
| Tail rings | 9 / 14 | .683 / .635 | .897 / .675 | Localized signal; q .090; does not prove uniqueness within tabbies |
| Plume/fluffy tail | 5 / 21 | .267 / .648 | .381 / .371 | Regional crop approach did not recover useful evidence |
| Slender tail | 5 / 21 | .419 / .552 | .286 / .286 | Regional crop approach did not recover useful evidence |

The same-coat experiment was deliberately included: among stripe-positive cats, each matched-tail appearance cohort had fewer than four examples of at least one class. Those rows remain **insufficient**, rather than using the overall ring AUC to claim discrimination among tabbies. White terminal markings also had too few positive examples.

Whole-cat posture results were weak: seated CAV/ridge .408/.410, standing .482/.481, lying .580/.692, upright tail .364/.367. No pose mapping is promoted. Scores below .5 are retained as failures; their signs are not reversed after examining held-out outcomes.

Tail crops are resized by the current encoder's square-image preprocessing. This distorts aspect ratio, and cropping removes the body scale needed for relative tail length or thickness. The experiment tests localized representation association, not anatomical measurements. Fluff, tail thickness, foreshortening, image scale and background remain difficult to separate.

## Implementation and full map

`scripts/probe_tail_traits.py` builds research crops, verifies source/encoder provenance, evaluates identical regional cohorts, writes complete coordinate correlations and held-out scores, and exports separate whole-cat and tail probe artifacts. Existing runtime input-region checks prevent tail directions being applied to whole-cat embeddings. These research artifacts are not wired into bot descriptions.

The [full concept summary](dinov3_full_trait_summary.csv) now contains 60 logical concepts, including unsupported and insufficient candidates. Existing mappings remain with their original metrics; separate tail-study columns record new evidence. Related labels are explicitly linked: plume tail to bushy tail, terminal dark marking to dark tail tip, and tail rings to ringed tail. Seven new concepts are slender tail, white terminal marking, temporary hook, temporary curl, seated, lying and standing. They are candidates, not seven successful discoveries.

The [full coordinate map](dinov3_full_dimension_map.csv) includes the new study with explicit cohort and input-region source tags. Tail-crop and whole-cat coordinates must not be interpreted interchangeably. [Regional coordinate data](dinov3_tail_dimension_map.csv) are descriptive correlations, with no individual-axis significance claim.

## Next useful method

Use localized, identity-specific comparisons against the closest same-coat cats: does a cheek spot, shoulder patch or sock boundary occur in the same place and have similar shape across independent images? Rank evidence by rarity among those lookalikes, jointly with visibility and cross-photo repeatability. A trait shared by all those cats should contribute little explanatory distinction.

DINOv3's official implementation supports [dense and sparse patch matching](https://github.com/facebookresearch/dinov3). Those local backbone features are a promising separate experiment for patch geometry. The current Modal API exposes the projected 512-D global identity embedding; this turn did not expose dense patch tokens or establish that detail survives its projection. Tail-crop probes alone do not implement dense matching.

Before claiming identification benefit, use at least two independent views per cat, avoid near-duplicate/adjacent-frame leakage, fit any fusion weights on separate cats, and measure retrieval specifically among same-coat alternatives. Labels or descriptions from one selected photo cannot demonstrate that benefit.

## Production freshness

On 2026-10-22 the production backend reported active R6, and the gallery SHA256 remained `41777f2c88cdf22c9df810df438251fd0a79211006c29805ed7c19d79562d2c5`. The refreshed catabase SHA256 was `7149dfa357d6ea0a0bce287e3bebaf59a53ccdc9dd4c64137de30983d8c2900f`. Compared with the previous snapshot, only sighting/count fields for Faye and Boots changed; physical descriptions were unchanged. The new snapshot was retained separately so prior study hashes remain reproducible.

## Previous generic-trait mechanism check

The completed [forehead-versus-torso occlusion audit](dinov3_occlusion_report.md) is preserved for methodological context. It used 25 cats, equal-size control regions, two edit methods and held-out-cat probe fits. The direction of several effects was encouraging, but none passed the joint multiple-comparison check. It is not spatial validation and does not make the M useful for separating tabbies. Further M-specific expansion is deprioritized in favor of distinctive local anatomy and marking geometry.
