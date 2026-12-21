# Profile and photo appearance refinement evidence

## Archived run

This is a deterministic, research-only, five-fold cat-grouped comparison. The R6 encoder remained frozen; the run trained linear appearance readouts on fixed 1024-D final-backbone features. The 29-cat external review union was excluded from base profile training. Evaluation uses 75 deduplicated good-quality photo rows across 28 cats (one cat in the 29-cat manifest union had no good-quality labeled row). Matched B/C arms use identical folds, profile fallback rows, class weights, and training settings; C adds a reliability-weighted photo-label fallback. The profile-only arm is contextual and not the matched comparison.

Primary quantities are held-out photo-level ROC AUC with equal cat weighting, as archived in `report.json`. These are exploratory results on a small, partially blinded external review set; they do not establish calibrated probabilities, reliable per-cat identity explanations, or deployment readiness. Photos can legitimately expose different colors/patterns within one cat. The within-cat mixed-view diagnostic therefore reports only a small subset and is highly uncertain.

## Matched B/C results

B is `profile_labels_on_photo_features`; C is `photo_labels_with_profile_fallback`. Changes are C minus B. The primary AUC results are mixed: black and white improve (+.042 and +.031), tuxedo improves (+.113), tabby improves slightly (+.015), while gray decreases (-.060), brown decreases slightly (-.011), solid decreases slightly (-.004), and orange changes little (+.002); calico and tortoiseshell remain unchanged with very sparse positives.

| Trait | B photo AUC | C photo AUC | Delta C−B | B within-cat mean AUC | C within-cat mean AUC | Cats scored |
|---|---:|---:|---:|---:|---:|---:|
| coat_color_gray | 0.777 | 0.717 | -0.060 | 0.625 | 0.375 | 28 |
| coat_color_white | 0.773 | 0.804 | +0.031 | 0.6 | 0.4 | 28 |
| coat_color_black | 0.789 | 0.831 | +0.042 | 0.5 | 0.75 | 28 |
| coat_color_orange | 0.971 | 0.973 | +0.002 | — | — | 28 |
| coat_color_brown | 0.820 | 0.809 | -0.011 | 0.25 | 0.5 | 26 |
| pattern_tabby | 0.924 | 0.939 | +0.015 | 1.0 | 1.0 | 26 |
| pattern_calico | 1.000 | 1.000 | +0.000 | — | — | 27 |
| pattern_tortoiseshell | 1.000 | 1.000 | +0.000 | 1.0 | 1.0 | 27 |
| pattern_tuxedo | 0.700 | 0.813 | +0.113 | 0.5 | 0.5 | 27 |
| pattern_solid | 0.793 | 0.789 | -0.004 | 0.5 | 0.5 | 26 |

The within-cat diagnostics are notably mixed: black moves .50→.75 and brown .25→.50, while gray moves .625→.375 and white .60→.40; tuxedo stays .50. These are based on only 4, 4, 4, 5, and 3 mixed-view cats respectively. Do not interpret the apparent gains as proof of photo grounding; the worsening gray/white diagnostics and small sample argue for continued research-only use.

## Source association and qualitative critique

`failure_analysis.md` and `failure_analysis.json` record a preregistered qualitative review of 10 opposing-label photo pairs. The source audit in `source_association_audit.json` checked the flagged serial/crop keys against current photo metadata, CatDatabase, and R6 gallery (gallery SHA `afc61112bc53426025463b79a1d8172655450f69e231c7647f48d7b635d9ec8a`). It found no source association mismatch. The review 26 white-forepaw observation remains a qualitative label-consistency concern; no labels were modified. Reviewer partial-blinding limitations are documented in the qualitative audit.

## Artifacts

- `report.json`: complete metrics, support counts, run metadata, and limitations.
- `folds.json`: fold assignments.
- `fold_heads.npz`: compact trained fold readouts.
- `outer_photo_scores.csv`: held-out photo scores.
- `artifact_provenance.json`: artifact hashes and key source/run hashes.
