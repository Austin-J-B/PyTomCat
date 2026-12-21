# Seasonal background classifier: fixed preliminary protocol

Recorded November 15, 2026 (America/Chicago), before fitting/scoring the new
seasonal classifiers. Research only; do not activate a model or change the
production gallery or ranking.

## Corrections and question

The user confirms Ginger and Zee share an area. Merge the Catabase labels
`Mary Kay Apartments` and `Zen Gardens Apartments` into **Mary Kay / Zen
Gardens** for this experiment. Keep the original Catabase export unchanged.
The previous Ginger-to-Zee example used an overly narrow area split and must
not be treated as evidence of a genuine cross-area error.

A background classifier can be useful through both presence and absence of
location evidence. Report false Lot 50 identities on non-Lot-50 cats, not just
accuracy on Lot 50 cats. Also report church-area outsiders and confusions
between cats sharing the church area. Area evidence cannot distinguish
identities that share the same area.

## Data and masking

Use a fresh, hash-verified production snapshot. Use current profile locations
as **weak labels**, not independent capture-location truth. Include records
from January 2025 onward; report missing months and cold areas explicitly.
Select at most eight photos per area/month, balancing cats and dates with a
fixed deterministic rule. Include all otherwise eligible prior November-study
photos as a secondary historical diagnostic, not a selection criterion.

Mask every annotated cat box, expanded 10% per side, with neutral mean pixels;
abstain when less than 20% background remains. Independently evaluate a
mask-geometry-only control: all actual image pixels replaced by a uniform
background, retaining the same mask pattern. Exact/perceptually matching
selected photos cannot cross training/development/test boundaries. Inspect
representative masks. Background labels and masks remain imperfect.

A precise SAM silhouette can retain cat shape/pose cues even when fur pixels
are gone. For a feasibility audit, try the already available SAM2 on a small
balanced subset; compare visible area and inspect masks rather than assuming
segmentation removes identity. SAM3 is a possible later implementation, not a
prerequisite or a reason to replace the installed environment.

## Separate lightweight classifier

Use torchvision ImageNet-pretrained **MobileNetV3 Small**, frozen, at square
224 pixels. Train a linear softmax head on its normalized 576-D pooled
background features. This model is separate from the cat identity encoder.
The first experiment tests learned location supervision without changing a
large backbone. A geometry-only classifier uses the same head fitting recipe.

Fit each head with deterministic full-batch cross-entropy, balanced by area
and month, L2 penalty .01, zero initialization, and at most 200 L-BFGS steps.
Fit only on the training split; standardization, if any, must be training-only.
Use development only for temperature {0.5,1,2,4} and fusion cap
{0,.01,.02,.04,.06}, with confidence threshold {0,.5,.7}. Prefer the smaller
cap/greater abstention on equal development cat-macro then micro accuracy.
Keep primary background and geometry-control fits separate.

## Chronological seasonal assessments

| Fold | Training through | Development | Test |
| --- | --- | --- | --- |
| Spring 2025 | Feb 28, 2025 | Mar 15–31, 2025 | Apr 15–May 31, 2025 |
| Summer 2025 | Apr 30, 2025 | May 15–31, 2025 | Jun 15–Aug 31, 2025 |
| Fall 2025 | Jul 31, 2025 | Aug 15–31, 2025 | Sep 15–Nov 30, 2025 |
| Winter 2025–26 | Sep 30, 2025 | Oct 15–Nov 30, 2025 | Dec 15, 2025–Feb 28, 2026 |
| Spring 2026 | Dec 31, 2025 | Jan 15–Feb 28, 2026 | Mar 15–May 31, 2026 |
| Late 2026 | Apr 30, 2026 | May 15–31, 2026 | Aug 1–Nov 15, 2026 |

The test periods are disjoint and include early years rather than treating
November as representative. Split complete photos and calendar days; preserve
at least 14 days before development/test where data permits. References for
identity retrieval use only saved gallery vectors through each training end.
Exclude reference/query source URL/message overlaps and suspected duplicate
query/reference vectors >= .9999. Report query identities missing references.
Do not claim encoder-training independence; original training membership is
unknown. Identity results remain first-pass max-cosine, without detector or
rotation-reranking evaluation.

## Fusion and outputs

Evaluate both:

1. A positive resident bonus from the strongest predicted area.
2. Signed area evidence: bounded log scene support relative to uniform-area
   support, permitting penalties for implausible areas. Use half the selected
   cap in each direction, so the largest relative adjustment stays within
   the selected cap. Unknown/roaming candidates get no area adjustment.

Confidence is the maximum scene softmax score after the development-selected
temperature; this is a heuristic, not certified calibration. Include a zero
fusion cap and abstention. The classifier never receives the query's true cat
identity, and no true area is supplied when ranking.

Report each season and the pooled disjoint test set: first-pass top-1/top-5,
cat-macro accuracy, corrections and regressions, false Lot 50/church identities
on other cats, within-area errors, weak scene-label agreement, cold-area
coverage, geometry-control outcomes, and source hashes. The November result
is historical and does not serve as an independent fresh test after the
taxonomy correction. Any later diagnostics must be marked post hoc.
