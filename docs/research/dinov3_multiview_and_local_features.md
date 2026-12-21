# Repeated views and local feature comparisons

## What changed

This study follows the [shift toward distinctive identifiers](dinov3_distinctive_identifiers.md). It adds repeated photographs, a visibility-aware evidence ranker, and access to the active R6 model's local patch representations. No new user annotations were requested, and no production bot behavior or weights were changed.

The corpus contains **51 photos of 17 cats**, three photos per cat separated by at least 14 days. Selection starts with cats whose descriptions mention distinguishing markings and adds their closest gallery-prototype neighbors. Each cat contributes one previously reviewed reference and two embedding-diverse views among its 80 most central, resolvable gallery records. Cats without enough separated dates are excluded. This is a curated research corpus, not a random sample or a production accuracy benchmark.

The source [manifest](distinctive_labels/manifest.json), [selection and hashes](distinctive_labels/selection.json), and original numbered [Luna labels](distinctive_labels/labels_1.json) are preserved. Review IDs were randomized, and agents did not receive names, descriptions, or repeated-identity groupings. The production gallery and catabase hashes were rechecked and remained the same as in the preceding tail study. Photo selection uses the existing photo-metadata snapshot identified by hash; it is not a claim to include every subsequently uploaded photo.

## Finer trait evaluation

Reviewers labeled 18 visible appearance features. Eighteen photos were marked poor and excluded from trait fitting. Among the 33 remaining photos, several labels disagreed across views. Conflicting cats are excluded independently for each fitted trait. Hidden features remain unknown; unknown values are never negatives.

Root inspection corrected twelve toe/sock definition inconsistencies: small white toe ends and white extending above the ankle had sometimes both been marked positive. The original annotations and [corrections](distinctive_labels/corrections.json) remain separate. These corrections happened after preliminary exploratory results; the subsequent metrics are not confirmatory evidence.

Each cat has equal training weight. A trait direction is fitted to normalized means of that cat's known labeled photos. All photos of the evaluated cat are excluded from fitting, and its known photo scores are averaged for the primary cat-level AUC. At least four positive and four negative cats are required. The four evaluable traits also receive 999 cat-level label permutations with BH correction across those four comparisons.

| Feature | Positive / negative cats | Held-out-cat CAV AUC | BH q |
|---|---:|---:|---:|
| High white front socks | 6 / 8 | .833 | .080 |
| Small white front toe markings | 7 / 4 | .714 | .216 |
| White nose blaze | 7 / 8 | .643 | .216 |
| High white rear socks | 8 / 4 | .219 | .710 |

No new finding passes corrected q < .05. The front-sock result is a useful candidate, not a validated attribute detector. Most isolated spots, shoulder patches, tail peculiarities and ear notches lacked enough clearly observed positive cats. This does not establish their absence from the embeddings. It establishes insufficient evidence in this selected corpus.

See [all 18 traits](dinov3_multiview_report.md), [metrics/provenance](dinov3_multiview_report.json), [per-cat observation support](dinov3_multiview_observations.csv), and [held-out photo scores](dinov3_multiview_held_out_scores.csv). Correlations in the [coordinate map](dinov3_multiview_dimension_map.csv) are descriptive, without individual-axis significance claims.

## Distinctiveness-aware description previews

`tomcat/vision/distinctive_traits.py` adds two reusable research functions:

- `consistent_trait_profile`: retains an observation only when at least two known reference views agree and no known view contradicts it.
- `rank_distinctive_observations`: keeps positive query/candidate agreements that differ from at least one known lookalike. At least three peers must have known observations. Rank is the fraction of **all** peers known to differ; unknown peers add no support. It is a descriptive score, not a match probability or statistical confidence bound.

Candidate and peer identities come from the curated global-embedding rank, excluding the query and exact duplicate crop hashes from references. Source photo IDs and shared/different/unknown peers remain in every [evidence card](dinov3_distinctive_evidence_cards.json).

Only **one of 51** description previews retained a distinguishing observed cue under these requirements. It describes different face-half colors in an Itzel photo. This low coverage is a constraint to improve, not a reason to turn hidden features into negatives or relax agreement after seeing results.

These previews use automated **visible query labels**, not captions predicted solely from the encoder. The held-out embedding probes are evaluated separately. The curated retrieval demonstration returned the recorded identity for 41/51 queries; this is neither production accuracy nor proof that the stated markings caused the identity match.

## Local R6 features are now accessible

The available local R6 checkpoint was loaded without training. Its global outputs were compared against fresh active-production embeddings for all 51 exact input crops, reproducing the actual quality-92 JPEG transport, square 448 resize, normalization and 512-D projection. Minimum cosine exceeded **0.99999997**. The checkpoint SHA256 is `c88e7bc9fb2bdc065201aeef662c262f717fcd6aeec953068b051b094b2eec22`.

`scripts/extract_trait_patch_features.py` now exports **28×28 spatial patch tokens, 1024 values per patch**, excluding the class/register prefix tokens. It supports both final tokens and intermediate blocks while still checking the final global output against production. This uses the existing fine-tuned R6 backbone; it does not substitute a different pretrained encoder. See [final extraction metadata](distinctive_labels/patch_features_metadata.json) and [intermediate extraction metadata](distinctive_labels/patch_features_block11_metadata.json).

The official [DINOv3 repository](https://github.com/facebookresearch/dinov3) demonstrates dense/sparse matching. The local implementation was also checked against the installed timm model's token and intermediate-feature behavior. Access to tokens provides a new tool, not a guarantee that each token is a pure local visual concept.

## Foreground and contrastive matching

`scripts/segment_trait_review.py` produces SAM2 foreground hypotheses. Root inspected all 33 overlay candidates and excluded four inverted or fragmented masks, leaving 29 research-approved masks. The [mask manifest](distinctive_labels/mask_manifest.json) and [visual QA record](distinctive_labels/mask_visual_qa.json) preserve the decisions. These are approximate automated masks, not certified segmentation ground truth.

`scripts/contrast_trait_patches.py` compares each query's foreground patches with foreground patches from other candidate and rival photos. It requires at least two candidate reference views and at least one rival view. For every query patch:

1. Find its greatest cosine similarity in each reference view.
2. Use the **minimum** across candidate views, requiring repeated support.
3. Subtract the **maximum** across rival views, allowing the rival its strongest match.

Eight raw final-layer comparisons passed the reference-view requirements. The raw maps favored almost the entire cat, indicating a strong image-wide identity component rather than an isolated marking. Thus these maps must not be used as a localized “why.”

Two exploratory refinements were applied: subtract the foreground-token mean within each image before normalization, and restrict rivals to the same explicitly recorded color palette. Only three comparisons met those requirements; all three are views of Ariel against Alaska. They are **not three independent cat-pair demonstrations**. A second extraction from zero-based block 11 compared an intermediate layer on that identical pair.

| Query ID | Final tokens, mean removed: foreground average | Block 12, mean removed: foreground average |
|---|---:|---:|
| 3 | −.018 | −.039 |
| 37 | −.062 | −.116 |
| 51 | −.036 | −.063 |

Negative values favor the rival under this local diagnostic, even though the global rank selected the recorded cat. Selected positive windows must not conceal this contradictory overall evidence.

![Raw and adjusted local correspondence for one query](dinov3_patch_locality_comparison.jpg)

Red favors candidate local matches; blue favors rival matches. Yellow rectangles are selected positive windows. The raw panel's broad red response and the adjusted panels' mixed evidence show why a bright region alone is insufficient to claim a distinctive marking or a decision cause.

The [raw comparison report](dinov3_patch_contrasts.json), [centered same-palette report](dinov3_patch_contrasts_centered.json), and [intermediate report](dinov3_patch_contrasts_block11.json) retain counts, source hashes, reference IDs and numeric region scores. Intermediate and final 1024-D patch coordinates are separate representations and are not appended to the 512-D concept map.

## Remaining work

Fine-grained captioning is still unproven. The next useful work is better region correspondence across comparable views and better automated visibility/label agreement—not additional names for unsupported axes. A cheek spot or shoulder island needs a visible matched region in several photos and a comparison with same-coat alternatives. Token matching also needs checks for anatomical alignment: an unconstrained nearest neighbor can match a white paw to a white chest.

Mean removal does not guarantee disentanglement. Transformer patch tokens still contain global context, SAM may retain occlusions, palette descriptions can be incomplete, and the reference counts/views differ. No region is claimed to have caused the bot's decision, and no new captions are enabled in the production bot.

The [full concept summary](dinov3_full_trait_summary.csv) now includes 73 logical concepts with explicit unsupported/insufficient entries and separate multi-view columns. This is the extent of the research vocabulary, not 73 validated mappings.
