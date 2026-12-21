# CCC language research, round two

**Follow-up:** [recurrent size and pretraining experiments](ccc_model_scaling_pretraining.md)
compare 568K and approximately 1M parameters and test actual GRU pretraining.

Date: 2026-11-15. Research only. No checklist, router behavior, Discord messages,
reactions, provider settings, or production dependencies were changed.

## Findings that change the direction

- A **568K-parameter bidirectional GRU** deserves further testing alongside the
  small transformer. It performs well on unseen authored wording when supplied
  an explicit station pointer. It is not yet a production winner.
- **Pointing at the station matters.** An averaged message representation can
  lose which clause belongs to which station. Target-mention pooling helps in
  the authored experiment, but does not transfer uniformly to natural messages.
- **CCC pretraining has no consistent downstream advantage yet.** Better text
  reconstruction is not sufficient evidence of better feeding decisions.
- **Variable-noise pretraining gives a small positive signal**, not enough to
  establish a diffusion advantage or justify iterative generation at runtime.
- A compact entailment model is useful for draft labeling, with substantial
  sensitivity to wording. Teacher scores are not gold labels.
- Recent messages with timestamps and reply links are now available through
  the bot's existing read access. This improves the next context experiment.

## Implemented architecture comparison

The backbones are a four-layer transformer, a two-layer bidirectional GRU
(hidden size 96 per direction), and a six-layer dilated CNN (dilations 1, 2, 4,
8, 16, 32). They share the CCC training-only BPE tokenizer and predict binary
completion per station. Dates, images, and actual checklist writes are excluded.

Two heads are compared: global mean pooling, and global mean concatenated with
the target mention's contextual representation. Synthetic inputs explicitly
mark target/other mentions; this supplies oracle entity positions rather than
testing real alias extraction.

The supervision contains **32 training, 12 validation, and 16 test wording
families**, with completion, future intent, negation scope, questions, uncertainty,
irrelevant filling/visiting, and mixed station clauses. No family or marked text
crosses splits. Both targets from a message stay together. The generator creates
3,072/1,152/1,536 instances, but only **964/368/498 unique marked texts**. Repeated
prefix/suffix variants are not independent observations. The earlier 41 router
challenges are not used as supervised examples.

Each classifier gets 700 updates, batch 32, seeds 42 and 43. Checkpoints are
chosen by authored validation loss. Supervised updates match, but total compute
does not: the CCC transformer has additional pretraining.

| Model | Parameters with station-aware head | Mean-pool test F1 | Station-aware test F1 |
| --- | ---: | ---: | ---: |
| Transformer, random | 1,669,538 | 0.565 | 0.681 |
| Transformer, CCC MLM | 1,669,538 | 0.627 | 0.689 |
| Bidirectional GRU, random | 567,842 | 0.413 | 0.814 |
| Dilated CNN, random | 900,770 | 0.529 | 0.557 |

F1 averages two seeds at threshold 0.5 on target-present cases, excluding trivial
target-absent negatives. GRU station-aware F1 varies from 0.770 to 0.858. These
are small, exposed authored experiments, not operational accuracy estimates.
Remaining failures include unfamiliar negation, rumors, and the second station
in a mixed clause. Several models make confident errors. A high threshold chosen
on authored validation does not reliably retain precision on new wording.

## Diffusion-adjacent objective ablation

A new pretraining option samples a per-sequence mask rate uniformly from 0.05
to 0.95, predicts masked tokens only, and weights sequence loss by 1/rate,
normalized by eligible length. Empty-mask rows contribute zero; forcing a target
would distort this estimator on short messages.

This is **clipped variable-noise denoising**, motivated by the masked diffusion /
MLM connection [1]. It is not a full-range MDLM likelihood or an implemented
diffusion sampler. It reuses the exact tokenizer, splits, random initialization,
backbone, batch size, 3,000 update budget, and fixed-corruption evaluation.

| Initialization/objective | Fixed-mask validation loss | Station-aware authored test F1 |
| --- | ---: | ---: |
| No pretraining | Not applicable | 0.681 |
| Ordinary CCC MLM | 3.449 | 0.689 |
| Variable-mask CCC denoising | 3.675 | 0.718 |

The denoising run reconstructs ordinary masked text less well but performs a
little better on this task. The 0.029 F1 gain over ordinary MLM needs replication
with more seeds and reviewed real examples. Reconstruction loss should not be
the final bot model-selection target.

## Additional real-message review

I reviewed **80 June messages**: 40 uniformly sampled unique feeding messages and
40 enriched for relevant language. First-pass judgments: 17 completion messages,
15 plans/requests, 38 without completion evidence, and ten needing context.
Combined with the earlier 44, there are now **124 agent-reviewed draft messages**.
None is independently human-adjudicated gold or automatically ingested as a
training target. Dates remain unresolved.

A panel from 25 of these messages supplies **32 station decisions**, 23 positive
and nine negative, including aliases, typos, unrelated mentions, plans, and
delayed reports. It supplies oracle station spans. June text was excluded from
CCC pretraining; classifiers were not fine-tuned or threshold-tuned on this
panel. July-August real held-out data has not been evaluated.

| Station-aware model | Extra positives, seeds 42 / 43 | Missed completions, seeds 42 / 43 |
| --- | --- | --- |
| Random transformer | 1 / 1 | 6 / 9 |
| CCC MLM transformer | 2 / 1 | 1 / 5 |
| GRU | 0 / 0 | 2 / 3 |
| CNN | 0 / 0 | 3 / 1 |
| Variable-mask transformer | 0 / 2 | 3 / 1 |

Nine negatives cannot establish a low operational false-positive rate, especially
in an enriched panel. Entity extraction, station eligibility, dates, photo
contents, and physical truth are excluded. Several mean-pooled models do better
on this tiny natural panel; the synthetic station-aware advantage is not uniform.
Other station aliases remain in natural wording here, unlike the fully marked
synthetic inputs. That normalization gap needs explicit training coverage.

The [annotation protocol](feeding_annotation_protocol.md) now separates activity,
factuality, time, reporter, station identity, and station/date edges. It flags
food-present/water-only observations, missing aliases, third-party reports,
late posts, and photo conventions instead of forcing them into one global label.

## Teacher diagnosis

SmolLM2 loads and runs normally: arithmetic/opposite-word checks succeed with
finite logits, but some simple completion statements still fail. Its earlier
forced-choice experiment also used a raw completion prompt with an instruction-
tuned model. That setup should not supply gold; this is not a claim that every
possible SmolLM2 labeling method fails.

A second local teacher, **MoritzLaurer/ModernBERT-base-zeroshot-v2.0**, is pinned
to `d421c4545a438fd006fb43f8b981c5d908faa1e1` [2]. It scores whether a message
supports a hypothesis. It is an annotation aid, not the deployed CCC backbone.

On 64 exposed text-only station decisions, verbose "The speaker reports that
feeding at X has already been completed" finds seven positives with zero extra
positives and twelve misses at score 0.5. Short "X has already been fed" finds
fourteen positives, two extras, and five misses at 0.5; at 0.9 it finds eleven
positives with zero extras and eight misses. Hypothesis wording matters.

On the June panel, the short version finds nineteen of 23 positives with zero of
nine negatives predicted positive at 0.5. At 0.9 it finds only six positives.
Scores are not calibrated feeding probabilities; no teacher outputs were promoted
to gold. Weak supervision can organize sources [3], but model/regex agreement is
correlated evidence, not independent verification. Keep natural evaluation
samples while using disagreement/diversity to select additional review cases.

## CPU feasibility

Local Windows CPU, one thread, batch one, float32, warm inference including the
classifier head. Tokenization, queues, aliases, dates, and concurrent bot work
are excluded. Background load/thermals are uncontrolled; these are exploratory
measurements, not Hetzner latency or production headroom guarantees.

| Station-aware model | 128-token p50 / p95 | Warm RSS increase after torch import |
| --- | ---: | ---: |
| GRU, 568K parameters | 9.08 / 10.46 ms | about 10.0 MiB |
| CNN, 901K parameters | 3.02 / 4.51 ms | about 16.5 MiB |
| Transformer, 1.67M parameters | 5.19 / 6.07 ms | about 19.7 MiB |

The GRU is not automatically fastest despite fewer parameters. All remain
plausible resource candidates; no provider upgrade is proposed.

## Recent history recovered

A bounded **GET-only export of 1,000 feeding-team messages** succeeds using the
bot's existing access. It covers **October 15–November 15, 2026 in America/Chicago**,
superseding the earlier local-archive-only August cutoff. It does not establish
the earliest history available through Discord.

The export contains 856 human and 144 bot messages, 127 human replies (125 parent
messages are in the sample), 321 human messages with images, and eleven edited
human messages. All human messages have precise timestamps. Thirty-two image
messages lack text and 289 have both text and images. No images were downloaded,
source text uploaded, messages/reactions sent, or Gateway presence opened.

This sample is separate from existing training/evaluation splits. No semantic
labels or model inference have been run on its content. Current content includes
edits; deleted messages and earlier edit versions are unavailable. This was a
bounded export, not a continuous channel monitor.

## Non-model failure paths

`on_message_edit` says it re-runs routing, but its body only logs the edit. A
change from a plan to a completion would not trigger a fresh router invocation
through that handler. This is code-inspection evidence, not a measured frequency
of production errors. No event-handler change was made.

A separate four-case offline date audit, anchored to Sunday 2026-11-15, confirms
overlapping date rules: "fed Lot 50 on Thursday" proposes November 12 AND 19,
and "fed Lot 50 Saturday" proposes November 14 AND 21. Each should propose only
the past date under the authored interpretation. "last night" and "today" pass.
The date parser also anchors to processing time rather than explicitly to the
source message timestamp.

End-to-end evaluation must therefore distinguish event/edit receipt, entity
extraction, factuality, date binding, photo association, and actual writes. A
larger language model alone will not repair every failure in those paths.

## Artifacts, verification, and next experiment

Scripts implement backbones, semantic families, comparisons, June diagnostics,
CPU benchmarks, entailment scoring, and bounded history export. Private source
windows, annotations, teacher inputs, and weights remain in ignored cache.
Aggregate/synthetic results are in [ccc_pretraining/round2](ccc_pretraining/round2/).

Nine checks pass: split separation, archive provenance, tokenizer fallback,
attention/padding invariance, GRU/CNN target pooling, variable masking, teacher
schema validation, and rejection of all-negative threshold behavior.

Keep the GRU and small transformer as primary candidates, with CNN as a cheap
comparison. Continue variable-noise pretraining as an experiment. The next large
investment should be reviewed conversation/context labels and consistent entity
normalization, followed by a preregistered recent-data evaluation. These results
do not justify expanding to 600M parameters yet.

References:

1. https://arxiv.org/abs/2406.07524 — masked diffusion / MLM connection.
2. https://huggingface.co/MoritzLaurer/ModernBERT-base-zeroshot-v2.0 — entailment teacher.
3. https://arxiv.org/abs/1711.10160 — organizing weak supervision sources.
