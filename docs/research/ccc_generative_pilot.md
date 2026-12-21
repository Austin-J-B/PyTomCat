# CCC-only generative language model pilot

This is a local research experiment, not a production bot or a feeding parser.
It starts from random weights and learns from CCC server text without a general
pretrained model or outside language corpus. Its objective is to predict the
next subword in each message. Unlike the earlier bidirectional masked-token
encoder, this causal decoder can also generate text. It is not instruction
tuned and has not learned to call bot functions.

The train-only CCC byte/subword tokenizer has 1,024 entries. The source training
split contains 106,491 unique nonempty messages, about 1.01 million words,
from August 2025 through May 2026, with known gaps. Mentions, URLs, emails and
some other content had already been scrubbed; stable person pseudonyms are
further replaced by a common marker for this experiment. Scrubbing is partial,
so both the corpus and weights remain private in ignored local cache. June is
validation; July and August are a later held-out split. Replacing pseudonyms
created ten newly identical train/June texts; those validation records were
removed before training or scoring. Near-duplicates remain possible.

The original pilot tokenizer also case-folds text before encoding and normalizes
curly apostrophes; custom Discord emoji were replaced during corpus preparation.
That discards some expressive capitalization and emoji detail.
For a model intended to reproduce CCC's style, compare a train-only tokenizer
that preserves safe expressive features. Loss per token is not directly
comparable across different tokenizers, so evaluate common text, bytes, and
downstream behavior as well as deployment cost.

### Custom emoji recovery

The source logs retain Discord custom-emoji tags, but the original derived
corpus collapsed all of them to `[EMOJI]`. A source audit found 2,738 selected
historical messages with custom-emoji markup. A separate research corpus now
preserves a stable placeholder keyed by emoji ID. Because distinct emoji no
longer collapse into identical text, its training split has 248 more unique
messages than the earlier corpus. It remains in ignored local storage.

A prototype tokenizer reserves one indivisible token per custom emoji seen in
training: 300 known IDs plus one explicit unknown token, alongside the existing
1,024-token ordinary byte-BPE budget. The vocabulary totals 1,325 tokens; the
1.24M architecture grows to 1,293,869 parameters. The validation and test
splits include 19 and 36 distinct IDs absent from training, respectively, so an
unknown path is necessary. Emoji names and animation metadata aren't encoded in
the placeholder; IDs allow a future renderer to look up
currently available emoji and check permissions. Bare `:name:` text is not
assumed to be a resolved custom emoji. No real Discord output path was added.

Unicode emoji currently retain their text but still pass through byte-BPE;
they are not yet guaranteed to be one token. A future tokenizer should account
for complete [Unicode emoji sequences and grapheme clusters](https://www.unicode.org/reports/tr51/),
including modifiers and joined sequences, while retaining a fallback for
previously unseen characters. The earlier conversational models and results in
this note were trained with the generic-emoji tokenizer, not this new one.

Two 2,500-step, single-seed emoji-aware pretraining pilots used the same corpus
and tokenizer. A control sampled messages normally; the other prioritized
emoji-bearing targets for 10% of draws and randomly replaced 5% of known emoji
tokens with the unknown marker during training. On 93 June custom-emoji target
tokens (72 known and 21 unseen), the prioritized run's mean token loss was
9.13 / 6.81 nats for known / unknown, versus 11.63 / 13.36 in the control.
Those are tiny, non-independent samples and reflect changed token frequencies,
not evidence that the model understands each emoji's meaning. The overall June
loss on a 512-message sample was 3.108 versus 3.059 for the control; that
sample may overlap the emoji-specific examples.
Both results require more seeds and reviewed semantic examples; neither has
been tested as an operational parser. See the
[control](ccc_pretraining/causal_pilot/ccc_causal_emoji_control_2500.json) and
[prioritized run](ccc_pretraining/causal_pilot/ccc_causal_emoji_2500.json).

Training samples are currently drawn uniformly over eligible messages, not
balanced by channel. In the original train split, approximately 71% of unique
messages came from two high-volume channels and about 5% came from
feeding-team. This may underweight feeding-specific language; it should be
tested through channel-stratified scores and measured mixing experiments, not
silently corrected based on frequency alone.

Each target message can have up to three immediately preceding available
messages in the same channel and day as context. Missing or ineligible
predecessors break the chain; examples never import messages from a different
split, day, or channel. Most historical messages have no precise timestamps,
and the logs contain no reply IDs, so these are **weak channel neighbors, not
established replies**. Duplicates removed by the original corpus preparation
are not available as context. This limits what the experiment can establish
about conversation. Targets too long to fit the 128-token window are excluded;
the target is never truncated to fit.

Two otherwise matched 1,261,504-parameter models were trained for 1,500 and
4,000 updates: one sees neighboring text, and the other sees only the target
message prefix. Both see the same sampled target messages and use batch size
24. They share the same architecture, optimizer settings, and one seed; the
context model spends more compute per update. The 4,000-step run draws 96,000
examples with replacement from 105,723 eligible training targets, so it is an
early pilot, not exhaustive training. Cross entropy below is in nats per target
token, including the message-end token; lower is better. Each row scores the
same 512 June target messages, all selected for having usable neighbor context.
Validation is checked repeatedly and selects the saved checkpoint, so these
numbers are exploratory rather than a blind final comparison.

| Model | Updates | June loss |
| --- | ---: | ---: |
| Training-frequency unigram baseline | — | 4.474 |
| 1.26M, trained with neighbors | 1,500 | 3.503 |
| 1.26M, trained without neighbors | 1,500 | 3.432 |
| 1.26M, trained with neighbors | 4,000 | 3.152 |
| 1.26M, trained without neighbors | 4,000 | 3.010 |
| 4.65M classic, trained with neighbors | 4,000 | 2.977 |
| 1.24M modern, trained with neighbors | 4,000 | 2.902 |
| 1.24M modern, trained with neighbors | 8,000 | 2.679 |

The no-neighbor model is evaluated without neighbors, matching its training;
the neighbor model is evaluated with neighbors. Removing context from the
4,000-step neighbor model changed its loss from 3.152 to 3.159 on exactly the
same target tokens. This small ablation gain does not establish genuine
dialogue understanding, and it is smaller than the difference between the two
separately trained models. Weak historical context, optimization, token
positions, and training length are possible contributors.

A separate agent reviewed 12 private outputs from the 4,000-step neighbor model
using six synthetic prompts. It judged none a usable response; the outputs had
malformed text or broken syntax. Two hit the 80-token cap, while ten emitted a
message-end token. Separate blind screens of 12 outputs each from the 4.65M
classic and 1.24M modern models also found no coherent, plausibly responsive
answers. These are tiny subjective agent screens, not estimates of real
user-facing quality; no generated text is published. More pretraining and the
modern architecture improved prediction loss, but have not yet shown useful
joking or conversation. A blind agent review of 12 outputs from the 8,000-step
run likewise judged none coherent and plausibly responsive. The 8,000-step run
restarts from random initialization with a longer learning-rate schedule; it
is not a continuation of the 4,000-step checkpoint. It uses 192,000 sampled
training examples, around 1.81 draws per eligible message on average, with
replacement.

## Later months and local CPU

After the experiments above were fixed, the saved models were evaluated on a
seeded sample of 1,024 July–August targets. A separate October–November check
uses 286 human, nonempty feeding-channel messages from a bounded 1,000-event
export, not a full server history. Recent contexts require consecutive message
gaps of at most 30 minutes and the same Central day; they are not confirmed
replies. Both checks filter exact privacy-normalized overlaps with earlier
periods. The recent check removed 296 such repeated target messages, so it does
not represent the natural frequency of ordinary repeated feeding reports. Only
targets with available context and within the input window are scored. The
October–November export was previously used for feeding-classifier research,
so it is not an untouched holdout for the project as a whole.

| Model | June validation | July | August | October feeding | November feeding |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.26M classic, with neighbors | 3.152 | 3.138 | 3.177 | 3.089 | 3.159 |
| 4.65M classic, with neighbors | 2.977 | 2.967 | 3.005 | 2.880 | 2.973 |
| 1.24M modern, with neighbors | 2.902 | 2.884 | 2.932 | 2.800 | 2.904 |

The periods contain different data and shouldn't be compared as though they
were the same test. Within each column, the modern bundle outperformed the
classic context model on these samples. At 4,000 steps the modern model also
beat the separately trained classic no-neighbor model, which scored 3.017 on
July–August and 2.947 on the recent feeding sample when evaluated without
neighbors. All are single-seed results; the architecture bundle includes
multiple differences and its training compute differs. The
[aggregate report](ccc_pretraining/causal_pilot/heldout_aggregates.json)
contains sample sizes, controls, and exact counts by period.

The subsequently chosen 8,000-step model scored 2.686 on the same July–August
targets and 2.651 on the same recent feeding targets. These periods had already
been inspected before the longer run was chosen, so this is a reused exploratory
comparison, not a fresh blind test. The
[follow-up report](ccc_pretraining/causal_pilot/modern_8000_reused_periods.json)
contains per-month counts and the no-context ablation. A new natural-volume
period is needed for final evaluation.

On this Windows machine, a single-thread, batch-one, warm CPU test of the
1.24M modern model generated 20 greedy tokens from a 64-token synthetic prompt
in a median 179 ms across ten runs, approximately 112 tokens per second. This
initial test recomputed the whole context for each token and excluded
tokenization and Discord. The standalone process used about 382 MiB RSS after
warmup, including Python and PyTorch; the increase measured after imports was
about 18 MiB. These figures are approximate local measurements, not a Hetzner
or concurrent-load capacity assessment. Precomputing the rotary factors
produced identical outputs in the numerical check, and the
[benchmark report](ccc_pretraining/causal_pilot/modern_cpu_cached.json)
records the timing details. A separate research-only KV cache has since been
implemented and checked against full recomputation. After the training job
finished, a repeat on the 8,000-step model measured a median 33.7 ms for the
same 20-token greedy generation, including 64-token prefill: about 594 tokens
per second with KV caching, versus about 200 without in that run. This is based
on ten timed generations. The greedy tokens matched; the maximum observed logit
difference was about 0.0000067. A concurrent-training run was substantially
slower, showing that these short measurements vary with load. The
[KV benchmark](ccc_pretraining/causal_pilot/modern_cpu_kv.json) has the details.

The training, held-out evaluation, local private sampler, and CPU benchmark
scripts are `scripts/pretrain_ccc_causal.py`, `scripts/evaluate_ccc_causal.py`,
`scripts/sample_ccc_causal.py`, `scripts/ccc_causal_cached.py`, and
`scripts/benchmark_ccc_causal.py`.
Twenty-four research checks pass, including causal masking, padding, target-only
loss, temporal and channel context isolation, pseudonym normalization,
long-target exclusion, and cached-versus-uncached generation.

## Modern architecture and data-constrained methods

The classic decoder above is an experimental baseline, not a claim that 2017
architecture is optimal. A new variant bundles **rotary positional embeddings,
RMS normalization, bias-free attention/MLP projections, and SwiGLU**. Its gated
hidden width is reduced to approximately two-thirds of the classic feed-forward
width to keep the parameter counts close. It retains pre-normalization, tied
token embeddings, and causal attention. We compare it with the classic variant
using the same data, 4,000 updates, batch size, and validation targets; this is
a bundled ablation, so it cannot attribute a result to any one change and does
not match total floating-point compute. The implementation's future-token mask,
padding invariance, backpropagation, and rotary norm preservation are tested.

The components are motivated by published work rather than a claim about the
undisclosed internal design of a particular proprietary model. The
[SmolLM2 report](https://arxiv.org/html/2502.02737) describes RoPE, SwiGLU and
tied embeddings; the [Llama 3 report](https://arxiv.org/html/2407.21783)
describes a modern dense transformer and emphasizes data quality and training
scale. Its post-training discussion also distinguishes predicting text from
learning assistant behavior. The [ModernBERT paper](https://arxiv.org/abs/2412.13663)
is relevant to a separate bidirectional feeding classifier, although its reported
results do not establish performance for a tiny CCC-only model.

Future experiments should compare more training on the limited corpus and
better conversation data, while separately tracking generalization and
memorization. A [2026 data-constrained pretraining study](https://arxiv.org/abs/2606.06888)
reports improvements from an auxiliary masked-input objective on models much
larger than ours; it is a testable idea, not evidence that it will work here.
[Research on domain/data mixtures](https://arxiv.org/abs/2605.12715) also
shows that the right amount of repetition depends on the data mix and scale.
Neither paper establishes an optimal repetition count for CCC. Grouped-query
attention remains a potential inference optimization to benchmark if generation
becomes useful; the research demo now uses a tested KV cache.
Distillation is worth testing once a teacher actually demonstrates a useful
advantage over the smaller candidate.
