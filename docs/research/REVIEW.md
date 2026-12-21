# Cat appearance research: review and handoff

## At a glance

The current system is an identity-matching pipeline using the production R6 DINOv3 encoder and gallery. Appearance analyses are separate research work: they probe frozen image features, train small readouts, and test whether short appearance phrases can be emitted with abstention. **No appearance readout or adapter is deployed, and the bot’s default behavior is unchanged.** The local opt-in integration is dormant because the current production Modal worker does not return the required backbone features.

The evidence supports a few useful research directions, not 29 independent visual dimensions or 29 dependable English traits. The latest 10-target photo-visible refinement showed mixed results; the residual adapter produced negligible changes and no rank changes on a small, fixed identity retrieval set. Description phrases are separate appearance cues, not explanations for why an identity match occurred.

```mermaid
flowchart LR
  photo[Cat photo] --> enc[Frozen R6 encoder]
  enc --> raw[1024-D pooled backbone feature]
  raw --> idproj[Frozen identity projection]
  idproj --> idemb[512-D identity embedding]
  idemb --> match[Existing identity matching]
  raw --> readouts[Experimental frozen appearance readouts]
  raw --> gate[Annotation-assessability gate]
  readouts --> phrase[Research phrase policy]
  gate --> phrase
  phrase --> abstain[Possible cue or abstention]
  raw -. evaluated candidate only .-> adapter[Small residual feature adapter]
  adapter -. no production route .-> readouts
```

The appearance branch is research-only; the adapter is an evaluated candidate and is not part of the active path.

### What the evidence says

| Area | Current read | Scope |
|---|---|---|
| Large contrasting body patches | Best supported phrase candidate; sole active phrase | One small exploratory transfer cohort; not a verified caption |
| Black / white / tabby photo cues | Black and white improved in the profile-to-photo arm; tabby improved modestly | 75 photos / 28 cats; mixed outcomes across other colors and patterns |
| Long coat / neck ruff | Transfer AUCs look promising | Only 2 and 3 positive cats; highly uncertain |
| Large ears / bushy tail | Large ears is reversed; bushy-tail transfer is poor | Treat both as failed/unsupported |
| Residual feature adapter | Neutral for identity rank and nearly neutral for trait scores | 52 eligible retrieval queries; no retrieval rank changed |

### What to inspect or run now

1. Browse the concise [73-concept index](review/concept_index.csv) and the fuller [coordinate/dimension map](dinov3_full_dimension_map.csv). The index is a summary across studies, not a ranked list of 73 independent coordinates or equally supported traits.
2. Read the [frozen-head and transfer summary](dinov3_frozen_trait_head.md), [photo-refinement report](photo_refinement/README.md), and [adapter review](trait_adapter/README.md).
3. Review a confirmed positive local CLI result: [review 019 output](frozen_head/image_service/positive_functional_review_019.json), with the matching comparison [here](frozen_head/image_service/positive_functional_review_019_comparison.json). It emitted “Possible appearance cues: large contrasting coat patches on the body.” This is a functional example, not an accuracy claim.
4. Use the [offline quickstart](review/QUICKSTART.md) for the exact one-cat crop CLI command, archived positive example, checkpoint requirement, observed environment versions, and preprocessing caveats. The CLI does not detect cats. Model artifacts are preserved in the workspace under `docs/research/frozen_head/automatic_descriptions/`, independent of ignored `cache/` defaults.

## Index legend and evidence strength

The [concept index](review/concept_index.csv) combines profile-derived traits, photo-reviewed cues, and follow-up studies. Its confidence/rank fields are research prioritization, **not calibrated confidence or probabilities**. The [full dimension map](dinov3_full_dimension_map.csv) is the original **512-D identity-embedding** coordinate-correlation table: 51,200 rows across 57 concepts and its named source/cohort variants. Separate backbone, multiview, tail, and anatomical maps use their own representations/regions; coordinate numbers must not be compared across those maps as if they were the same feature space. A large correlation in any map does not mean a coordinate is a unique or causal detector. The compact index carries the original 73 concepts, historical profile AUC columns where available, and the later photo-visible equal-cat-weighted AUC where available.

Keep the feature spaces separate when comparing results: profile-based analyses use cat-level text-derived labels projected onto image embeddings; photo-visible studies use per-photo review labels; backbone and CAV/Ridge analyses use their stated frozen feature representations; head logits are raw signed scores. Whole-cat, head, tail, patch, and resized-region crops are distinct input distributions. AUCs describe ranking within the named cohort and split, not confidence that an individual phrase is true.

## Current readouts and latest results

The expanded transfer head has **29 fitted research outputs**; a separate profile-appearance head has 30. The archived runtime trait head has **20 outputs**. Only `large_body_patches` currently has an active phrase policy; `white_nose_blaze` is inactive. The 51-photo automatic preview emitted 5 phrases and abstained on 46. Of those 5 emissions, 4 had an expanded review label and 1 was among the 18 unlabeled photos. This is coverage evidence, not five verified descriptions. The assessability gate predicts whether training annotations were known versus missing; it does not detect physical visibility. Its positive rate also varied with trait labels, limiting interpretation. See [automatic preview notes](frozen_head/automatic_descriptions/README.md).

The latest profile-to-photo refinement used 75 deduplicated good photos from 28 cats, with grouped folds and 130 nonexternal profile cats. The matched profile-only/photo-label arms produced mixed results: equal-cat-weighted photo AUC for gray decreased (.777→.717), white rose (.773→.804), black rose (.789→.831), tabby rose slightly (.924→.939), tuxedo rose (.700→.813), while brown decreased (.820→.809); calico/tortoiseshell remained too sparse for stable conclusions. These labels measure visible coat appearance and can vary between views of one cat. Read the [full matched comparison](photo_refinement/README.md) for counts, within-cat results, and caveats.

The small residual feature adapter trained only for black and tabby, while evaluating all 10 fixed photo readouts. Black changed +.004 AUC (.831→.835); tabby changed −.006 (.939→.933); all other readout changes were small and mixed. Across 52 eligible queries/26 cats against an unchanged 159-reference gallery, no retrieval ranks changed (top-1 .885, top-5 .962); mean margin moved only +.000117, with 27 queries up and 25 down. This is a neutral result on a limited curated gallery, not evidence of general identity preservation or benefit. See the [adapter report](trait_adapter/README.md).

## Earlier lines of evidence

- **Coat and profile traits:** broad color and pattern rankings were repeatedly measurable in profile-derived analyses, including colony-held-out checks, but text labels are imperfect ground truth and some traits degrade across colonies. These findings are candidate directions, not per-photo truth. See [trait probe report](dinov3_trait_probe_poc.md), [10k cohort](dinov3_discovery_10k.md), and [122.5k cohort](dinov3_discovery_122500.md).
- **Coat appearance transfer:** long-coat and neck-ruff readouts had encouraging AUCs but only 2 and 3 positive cats respectively; bushy-tail performance was poor (.238) despite a tiny repeated-view subset. See [corrected coat review](coat_review/README.md).
- **Tail and posture:** local tail-region studies did not produce stable support for plume, rings, tip color, or posture. Pose is transient, and the resized tail crop differs from the whole-cat training distribution. See [tail report](dinov3_tail_report.md).
- **TNR/ear tips:** visual evidence was sparse and disagreed with date-informed TNR weak labels; head-region models were weak and colony-held-out performance near chance. This does not establish either an ear-tip detector or errors in TNR records. See [TNR refinement](dinov3_tnr_refinement.md).
- **Patch and occlusion work:** patch contrasts and occlusion experiments are exploratory controls. They do not show that a specific visual patch causally drove identity retrieval. See [patch contrasts](dinov3_patch_contrasts.json) and [occlusion report](dinov3_occlusion_report.md).
- **Anatomical / multiview studies:** region-specific and repeat-photo comparisons offer useful diagnostics but use small, selected cohorts and different crop geometry. See [anatomical report](dinov3_anatomical_report.md) and [multiview report](dinov3_multiview_report.md).

Several earlier candidates failed or remain unsupported. `large_ears` was strongly reversed (AUC .063), so it should not be used. Bushy tail did not transfer. Forehead M should not be treated as a separate reliable cue when it overlaps ordinary tabby markings. The profile mapping may capture color/pattern covariation, image composition, or other correlated signals; none of these studies establishes a causal “why this cat matched” explanation.

## Runtime status and implementation map

The latest production check confirmed the Modal encoder is R6. The gallery and production identity path were not changed. Local code adds a default-off optional feature-return path, but the deployed Modal source snapshot lacks it; the bot therefore cannot emit these phrases in production. The feature-return path fails closed if required feature/checkpoint contracts are unavailable. The integration remains default-off and undeployed.

Useful entry points:

- `tomcat/vision/trait_descriptions.py` and `tomcat/vision/trait_assessability.py`: research phrase policy and annotation-assessability gate.
- `tomcat/vision/appearance_description.py`: guarded raw-feature scoring API.
- `scripts/describe_cat_image.py`: standalone cropped-image research CLI.
- `scripts/preview_automatic_trait_descriptions.py`: archived-feature batch preview.
- `tomcat/vision/vision.py`, `cloud/modal/cv_inference.py`, and `tomcat/vision/backend.py`: local opt-in feature plumbing; changes are not in the deployed production snapshot.
- `docs/research/frozen_head/automatic_descriptions/`: archived head, policies, gate, preview, and audit artifacts.

The standalone CLI preprocesses an already-cropped cat image as RGB JPEG quality 92, then square 448 with ImageNet normalization. The worker route receives a max-edge-limited whole-photo JPEG, then detects/crops and resizes the cat. Those preprocessing paths differ; worker results carry a covariate-shift warning, and training thresholds were not validated for that path. Details and hashes are in [service notes](appearance_description_service.md) and the [archived contract examples](frozen_head/image_service/preprocessing_contract_examples.json).

## Compared with a multimodal caption model

A frozen readout is cheap after the identity backbone has run and constrained to a small, auditable vocabulary: the model hash, feature contract, signed score, threshold, and abstention reason can be recorded. It cannot invent a detailed caption or easily add new traits, and it can still be wrong because weak labels and correlated cues shape its scores. A local multimodal caption model can describe more details and propose unfamiliar traits, but its wording and grounding may vary between runs and require their own evaluation. A hybrid could use captions to suggest new research targets and keep bounded readouts as separately identified cues; neither approach explains why an identity match occurred or establishes causality.

## Review checklist

1. **Scope and production:** Confirm the first-page distinction between R6 identity matching and research-only appearance outputs is clear, and that local code is not represented as deployed.
2. **Metric interpretation:** Check whether the photo refinement’s mixed per-trait changes and the adapter’s neutral retrieval comparison support any particular next research decision. Do not infer a general gain from individual positive deltas.
3. **Description policy:** Decide whether a single active phrase with this level of evidence is useful enough to keep as a research preview. The gate is annotation assessability, not visual visibility; no negative/absence phrase is emitted.
4. **Next validation:** If continuing, choose between acquiring more independently reviewed photos per rare trait, improving automated annotation consistency checks, or stopping appearance descriptions. Any worker deployment would need a separate release review after validation and confirmation of the deployed source contract.

## Evidence files

The linked study pages lead to source reports, label protocols, maps, and compact model artifacts. Frozen-head reports and transfer CSVs are preserved in the workspace under [frozen_head/original](frozen_head/original) and [frozen_head/expanded](frozen_head/expanded). Profile and photo refinement artifacts are under [profile_appearance](profile_appearance) and [photo_refinement](photo_refinement); corrected coat records and provenance are under [coat_review](coat_review). The independent [evidence audit](review/evidence_audit.md) records metric/source checks and link validation. Bulk feature arrays remain outside this review archive where noted in those reports.
