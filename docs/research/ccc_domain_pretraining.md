# CCC domain pretraining: data, architecture, and first experiments

**Round-two update:** [new architecture and data experiments](ccc_language_round2.md)
add GRU/CNN comparisons, variable-noise pretraining, real-message diagnostics,
and a current October-November history export. The earlier archive-only cutoff
and no-classifier-trained statements below describe the first investigation.

Investigation date: 2026-11-15. Research runs only. Nothing is deployed, no
checklist state is changed, no Discord messages are sent, and the provider plan
is unchanged. This supersedes the earlier statement that no model had yet been
trained: domain pretraining pilots now exist, but no completion classifier is
trained or production-ready.

## Actual history available locally

The active machine logs contain message events from **2025-08-17 through
2026-05-21**. A backup, `backups/logs-archive-full-20260831.tgz`, adds production
records through **2026-08-31**. Thus the accessible message history spans just
over a year, not three months. It is incomplete: April 2026 is absent, and some
other months have partial coverage. The latest message evidence found is August
31; date-named active files extending into October contain other events and do
not establish newer conversation coverage. September-November conversations
have not been found or exported.

The backup includes both production and local-mirror logs. They are not separate
conversations. `collect_ccc_research_logs.py` reads date-named production members
without extracting tar paths. Six local files with no message events were
superseded by production records. Divergent files that both contain messages
cause an error instead of being silently concatenated. Runtime logs are never
restored or overwritten; staging is under ignored cache.

The merged source contains **219,237 message events** across all channels. The
first CCC training selection contains **207,209 messages**, **1,607,719 whitespace
words**, and **8,673 feeding-team messages**. This selection includes ordinary
chatter, cat discussion, relevant committee channels, and TomCat command channels.
DM, administrative logging, finance/dues, and executive-board material are outside
the initial channel allowlist. Twenty-one code-block/auth-command messages were
excluded. These are design filters, not a claim that all retained text is clean,
English-only, factual, or useful to the model.

Corpus contents and pseudonym key stay in ignored `cache/feeding_language/`.
URLs, email addresses, structured user mentions, and custom emoji IDs are
normalized; arbitrary personal details are not fully anonymized. No private
messages are uploaded to a model service. Public model weights were downloaded
for local inference only.

## Split design and missing information

The CCC pilot uses fixed chronological boundaries, grouped by channel/day:

| Split | Period | Unique nonempty messages | Scrubbed whitespace words |
| --- | --- | ---: | ---: |
| Train | Through 2026-05-31 | 106,491 | 1,011,020 |
| Validation | June 2026 | 22,278 | 197,172 |
| Test | July-August 2026 | 39,579 | 347,250 |

38,860 normalized repeated texts were excluded from the unique-message splits;
15,242 repeats crossed split boundaries. The all-message file preserves repeat
frequency for a later natural-distribution evaluation. Unique-message evaluation
is a separate, harder distribution; do not substitute it for operational error
rates. Exact deduplication is checked. Paraphrase/near-duplicate families still
need review. Whole-day grouping prevents a same-day context window crossing the
chronological boundary, but does not prove conversations stop at midnight.

Only **8,646 of the selected messages have precise timestamps** and only **766
have an explicit Discord message ID**. Older labels and newer IDs do not reliably
establish identity continuity. No explicit reply ID was found. Context windows
preserve same-channel/day ordering, with timing marked unknown. They are not
five-minute windows and are not proof of a reply. Missing attachment metadata
remains null rather than being converted to "no attachment".

A 300-message feeding review queue combines 180 uniformly selected unique
messages with 120 linguistic-enrichment examples. Keyword enrichment is sampling,
not semantic labeling. It must remain separate from prevalence estimates.

I also created **44 first-pass agent-reviewed draft annotations** from actual
training messages: nine explicit completion reports, sixteen plans/requests,
four questions, seven unrelated messages, and eight context-dependent cases.
These are NOT human-adjudicated gold labels and their dates are unresolved. The
annotations intentionally flag difficult policies: a bowl already containing
food with only water replenished; a third-party feeding; a late report without a
date; and station-name-plus-photo without inspecting image contents. No model
was trained on these draft labels.

## What "no wasted knowledge" can mean in practice

We can choose English/domain data, a small vocabulary, a small backbone, and
structured tasks. We cannot allocate isolated parameter ranges to Chinese,
programming, or individual facts and cleanly remove them from a general model.
Representations are shared; grammar, temporal reasoning, and unrelated factual
associations are not independently removable modules.

The current prototype starts with random weights. Its vocabulary is fitted only
to CCC training text, and it uses no Qwen weights or broad web corpus. UTF-8 byte
fallback handles unseen spellings; the ability to encode bytes is not learned
multilingual understanding. Station rosters, schedules, permissions, and current
feeding status should remain external data, not memorized model facts.

The corpus is useful for a small specialist. It does not establish that a 600M
model trained from scratch will generalize well. Increasing parameters cannot
create missing examples of negation, corrections, dates, or cross-message
references. Repeating a million words does not produce a billion independent
training observations. Chinchilla-style compute-optimal results concern large
generative language models and are not a strict token requirement for a narrow
supervised encoder [1]. BabyLM demonstrates the value of data-efficient research
but its 10M/100M-word tracks are still substantially larger than our corpus [2].

## Implemented custom architecture

`scripts/feeding_domain_model.py` implements a randomly initialized,
bidirectional encoder:

- 1,024-token byte-BPE vocabulary trained on the training split only.
- Four transformer blocks, width 192, four attention heads, FFN width 512.
- Pre-normalization, GELU feedforward layers, dropout, and learned positions.
- Tied input/output embeddings for masked-token pretraining.
- **1,632,384 parameters**; checkpoint **6,546,807 bytes** including metadata.
- No autoregressive response decoder or pretrained base model.

The constructor permits 256 positions, but these pilots train on windows of at
most **128 tokens**. Positions beyond that are not pretrained. The 256-token CPU
measurement is a compute measurement, not evidence of reliable 256-token context.
Long messages are explicitly chunked for pretraining rather than silently
truncated. Downstream span/context windows still need their own design.

Final parser heads are not implemented yet. The proposed outputs are per-station
completion/factuality labels, evidence spans, and station/date associations.
They should be predicted directly, then passed through deterministic policy.
One global message label is insufficient for "fed A, will feed B later".
All direct and photo-pairing routes must use the same semantic decision.

## Actual pretraining results

The objective is ordinary masked language modeling: 15% target positions, with
80/10/10 mask/random/unchanged corruption. The student is trained from random
initialization; this is not continued pretraining of SmolLM or Qwen. A first
feeding-only run and a later CCC run each use 3,000 optimizer steps, batch 32,
AdamW, seed 42, and the same architecture. They fit separate domain tokenizers,
so their losses should not be directly compared as a model ranking.

| Pilot | Training messages | Training content tokens | Unigram validation loss | Final model validation loss |
| --- | ---: | ---: | ---: | ---: |
| Feeding-only, older active logs | 4,521 | 103,913 | 4.3774 | 3.3029 |
| CCC, merged logs | 106,491 | 2,617,461 | 4.5257 | 3.4492 |

Loss is mean masked-token cross entropy, in nats; lower is better. The frequency
baseline is fitted on training tokens only. CCC validation uses a fixed-seed
sample of 1,024 June messages, not the July-August test split. Fixed corruption
makes checkpoints comparable, but repeated selection on this sample can overfit
validation. Exact text separation does not rule out near-duplicate leakage.

These improvements establish that the implementation learns contextual text
statistics beyond unigram frequency. They DO NOT establish correct feeding
classification, calibrated action confidence, temporal reasoning, or photo
association. Masked-token accuracy is not feeding accuracy; easy whitespace and
frequent tokens contribute to it. Supervised, station-level evaluation remains
the acceptance criterion.

Training ran on the local RTX 4050 laptop GPU. The CCC optimizer/evaluation loop
took about 77 seconds, excluding corpus staging, tokenizer fitting, imports,
and initialization. This is a small feasibility run, not a full training recipe.

## CPU measurements and limits

The deployment target remains the existing Hetzner host. Local Windows CPU
benchmarks used one thread and batch size one. They exclude tokenization,
queueing, parser heads, and concurrent bot work. They cannot establish Hetzner
latency or available production RAM. The `tomcat-bot` SSH alias does not resolve
in this environment, so live production measurements remain unavailable.

| Tokens | Float32 p50 / p95 | Dynamic int8 linear layers p50 / p95 |
| ---: | ---: | ---: |
| 32 | 1.84 / 2.58 ms | 2.03 / 3.76 ms |
| 64 | 6.39 / 16.18 ms | 3.28 / 8.80 ms |
| 128 | 7.44 / 24.96 ms | 6.09 / 11.22 ms |
| 256 | 24.48 / 55.42 ms | 14.04 / 21.23 ms |

Runs were exploratory, on different checkpoints with the same architecture;
thermal/background load was not controlled. Treat this as feasibility evidence,
not a rigorous speedup comparison. Float32 loaded RSS increased by about 15.4 MiB
over a process that had already imported torch; post-warmup increase was about
21.9 MiB. The int8 run had roughly 19.6 MiB loaded increase and 13.5 MiB after
warmup. Working-set movement and temporary allocations make these approximate;
they are not full-process memory or cold-start peak guarantees.

A small numerical regression check on 64 June messages gave masked-token loss
3.597408 in float32 versus 3.597648 with dynamically quantized linear layers.
That checks this MLM sample only, not downstream feeding decisions. Embeddings
remain floating point. The already-installed torch runtime can host the model;
ONNX is optional rather than an assumed memory saving.

## Downloaded teacher and labeling result

SmolLM2-1.7B-Instruct was downloaded for LOCAL annotation experiments, pinned to
revision `31b70e2e869a7173562077fd711b654946d38674` [3]. Its general knowledge is
not copied into the deployed student. Research-only packages live under ignored
cache/vendor; production requirements and the bot environment were not upgraded.

The first JSON-output prompt produced schema-valid responses on 40/41 exposed
challenges but exact station/date sets on only 15/41, with 24 extra and five
missing station/date pairs. A shorter forced-choice prompt also failed, strongly
overpredicting completion. These are results of THESE model/prompt setups, not a
claim about all possible uses of SmolLM2. The diagnostic prompt was revised
after inspecting the public challenge; it is not blind held-out evaluation.

**Do not use these teacher outputs as gold labels or train the student on them.**
The next labeler should be assessed on independently reviewed examples first.
Possible paths are a stronger local teacher, a task-tuned English NLI/encoder
teacher, or human-reviewed drafts. A small teacher that shares the router's
false positives would reproduce the original problem at scale.

## Data recipe worth pursuing next

1. Adjudicate real feeding reports at station/date level, separately from
   unrelated CCC chatter. Keep missing references, unknown dates, and image
   uncertainty explicit. Aim first for 500-1,000 reviewed station decisions,
   with deliberately represented hard negatives, rather than treating this
   number as a proven sufficiency threshold.
2. Build controlled semantic contrasts from reviewed training examples: tense,
   negation scope, different station in each clause, changed date, speaker swap,
   correction, and unrelated photo. Keep an originating example and ALL its
   paraphrases/counterfactuals within one split. Station-name replacement must
   preserve offsets and target relations. Grammar or factuality edits can
   invalidate labels and require review.
3. Mix CCC conversational pretraining with feeding-focused supervision. Chatter
   supplies wording and discourse patterns, not free feeding labels. Domain/task
   adaptation has prior empirical support, but its benefit here must be measured
   against supervised-only and no-pretraining controls [4].
4. Train the same small parser from random initialization and from the CCC
   checkpoint. Compare both at matched action precision/coverage; include an
   n-gram baseline and a small recurrent/convolutional model. Hold July-August
   examples out of tokenizer fitting, pretraining, teacher tuning, and threshold
   selection. The actual July-August inference set has not been evaluated here.
5. Test explicit reports without photos, delayed reports, legitimate station/
   photo pairs, plans followed by unrelated photos, and wrong-speaker context.
   Contrastive behavioral suites are important because high aggregate accuracy
   can hide word-overlap heuristics [5,6].

## Architecture alternatives, including diffusion

These are experimental priorities, not measured downstream winners:

| Approach | Why it may help | Main limitation for this task | Priority |
| --- | --- | --- | --- |
| Small bidirectional transformer | Direct relations across clauses and station spans; one-pass parser | Data quality and calibration still matter | Primary reference |
| Small bidirectional GRU | Few parameters, familiar CPU kernels, natural sequence ordering | Sequential execution; long-distance relations may be weaker | Strong comparison |
| Dilated temporal CNN | Cheap phrase features, parallel short-message encoding | Negation scope and station/date binding need testing | Strong comparison |
| Message encoder plus small recurrent context layer | Reuse bounded message summaries instead of rereading channel history | Speaker attribution and missing old timing/reply data | Later context experiment |
| Mamba / selective state-space model | Compact sequential state; possible value for long streams | Published kernel gains do not establish CPU gains for our short inputs | Exploratory |
| Masked diffusion pretraining plus parser heads | Vary corruption severity, learn to reconstruct from partial context | No evidence yet that it beats ordinary MLM for completion parsing | Objective ablation |
| Iterative diffusion JSON/text generation | Can refine generated outputs in parallel | Adds denoising passes and schema/date failure modes to a task with tiny outputs | Low priority |

Diffusion is not necessarily a different backbone. LLaDA uses a vanilla
transformer as its mask predictor [7]. MDLM relates its objective to a mixture
of masked-language-model losses and uses encoder-only models [8]. A diffusion
experiment could therefore reuse our encoder, change the training objective,
and still predict feeding labels in ONE inference pass. That is different from
iteratively sampling generated text. The current implementation is ordinary
MLM; it is not a mathematically faithful MDLM implementation.

Likewise, a bidirectional encoder has access to the full message without needing
diffusion sampling to look ahead. Many diffusion generation speed comparisons
are against autoregressive token generation, not a one-pass classifier. A fair
experiment must keep data, parameter count, compute, and downstream task fixed.
Mamba-2's published efficiency results do not automatically transfer to a small
CPU parser [9]. A modest GRU/CNN comparison is more immediately informative.

Recommendation: use the custom CCC encoder as the reference, compare a small
GRU/CNN, and test variable-noise pretraining only after reviewed labels can
measure downstream benefit. Increase model size if error analysis shows a
capacity problem; do not choose 600M parameters merely because it fits a download.

## Reproduction and artifacts

```powershell
python scripts/collect_ccc_research_logs.py
python scripts/prepare_feeding_corpus.py --logs cache/feeding_language/merged_logs --scope ccc --train-before 2026-06-01 --validation-before 2026-07-01 --output cache/feeding_language/ccc_corpus
.\.venv\Scripts\python.exe scripts/pretrain_feeding_encoder.py --corpus cache/feeding_language/ccc_corpus --output cache/feeding_language/ccc_pretrain --steps 3000 --validation-limit 1024
.\.venv\Scripts\python.exe scripts/test_feeding_research.py
```

Aggregate inventory, training metrics, CPU measurements, and teacher diagnostic
summaries are archived beside this report. Tokenizers, weights, source windows,
and draft labels remain in ignored cache because they derive from private text.
The original source logs/backup are required to reproduce the corpus; no public
dataset can be substituted while claiming the same result.

## Primary references

1. https://arxiv.org/abs/2203.15556 — compute-optimal generative model scaling.
2. https://babylm.github.io/guidelines.html — limited-data language-model research.
3. https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct — local annotation teacher candidate.
4. https://aclanthology.org/2020.acl-main.740/ — domain/task adaptive pretraining.
5. https://aclanthology.org/P19-1334/ — misleading lexical heuristics in inference.
6. https://aclanthology.org/2020.acl-main.442/ — behavioral testing with CheckList.
7. https://arxiv.org/abs/2502.09992 — LLaDA masked diffusion.
8. https://arxiv.org/abs/2406.07524 — masked diffusion language modeling.
9. https://proceedings.mlr.press/v235/dao24a.html — Mamba-2 / structured state-space duality.
