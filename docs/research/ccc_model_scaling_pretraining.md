# CCC recurrent model: size and pretraining

Research date: 2026-11-15. These are offline experiments. No live bot routing,
checklist writes, provider configuration, Discord actions, or production
dependencies were changed.

## What pretraining means here

The model starts with random language weights. We take CCC messages, select
some subword tokens, hide or alter most selected tokens, and train the model to
predict the original tokens using the surrounding text. This is self-supervised:
the original words supply the answers, so no feeding labels are required.

The model's 1,024-token vocabulary was fitted on the CCC training split. Each
message window is at most 128 tokens; a token can be a word piece rather than a
whole word. The recurrent models use a bidirectional GRU, so their masked-token
predictions can use text on both sides of a missing token. Approximately 15% of
positions are selected, with at least one per short sequence; 80% of selected
tokens are masked, 10% randomly replaced, and 10% left visible.

This teaches patterns in wording and context. It does not label a completed
feeding, prove that food was delivered, predict the correct date, or keep current
station records. A separate supervised task trains the station classifier.

The pretraining corpus has **106,491 unique training messages**, about **1.01M
whitespace words**, or **2.62M fitted subword tokens**. It contains 107,610
training windows. A step draws 32 windows randomly with replacement: 3,000 steps
draw 96,000 windows and 6,000 steps draw 192,000. Some are repeated and some may
not be drawn. June validation is separate; the July-August real test split and
the October-November export were not used in pretraining or model evaluation.
Exact duplicates are removed across the CCC time splits; near duplicates are
not fully audited. The random-weight supervised baseline uses the same
CCC-trained tokenizer but has no pretrained recurrent language weights.

## Does moving to approximately one million parameters help?

The small classifier has **567,842 parameters**. Increasing GRU hidden width
from 96 to 153 per direction yields **997,394 parameters**, including the
token embeddings, recurrent backbone, and station classifier head. The count
is close to one million with no dummy parameters. Exactly one million would not
by itself provide a capability benefit.

Both sizes use the same tokenizer, authored training families, 700 supervised
updates, and three fine-tuning seeds (42, 43, 44). Target-mention positions are
supplied to isolate language classification from station extraction.

| Random backbone | Authored target-present test F1, three seeds | Mean |
| --- | --- | ---: |
| 568K | 0.770, 0.858, 0.722 | 0.783 |
| 997K | 0.781, 0.873, 0.801 | 0.818 |

This is a modest signal that more capacity can help. The test has only 16
authored wording families and 498 unique marked texts; generated variants are
not independent. The same challenge has been inspected in previous experiments,
so these numbers are not a blind estimate of production performance.

On the independent-in-training but previously inspected June draft panel, which
has 23 positive and nine negative station decisions, the 568K seeds make
0/0/1 extra positive decisions and miss 2/3/3. The 997K seeds make 0/0/1 extras
and miss 4/4/3. Labels are first-pass agent drafts, mention spans are supplied,
and the panel is too small to settle the real-world comparison.

## New recurrent pretraining runs

Unlike the earlier CCC pretraining, which trained a transformer, these runs
pretrain the **actual GRU backbone** from scratch. The pretraining-only token
decoder is removed when the supervised classifier is built. The 997K classifier
therefore uses a 1,252,720-parameter training scaffold but 997,394 parameters at
classification time.

| Recurrent pretraining run | Fixed-mask June validation loss | Authored classifier test F1 |
| --- | ---: | ---: |
| 568K classifier, no language-weight pretraining | Not applicable | 0.783 |
| 568K classifier, 3,000 MLM steps | 3.453 | 0.724 |
| 997K classifier, no language-weight pretraining | Not applicable | 0.818 |
| 997K classifier, 3,000 MLM steps | 3.249 | 0.556 |
| 997K classifier, 6,000 MLM steps | 2.875 | 0.643 |

Loss is mean masked-token cross entropy in nats, lower is better. Validation
uses 3,704 selected tokens from a fixed-seed sample of 1,024 June messages. The
same sample selects the pretraining checkpoint repeatedly, so it is not a blind
test. Classifier F1 is the mean of three fine-tuning seeds, all sharing one
pretraining seed. Different model sizes also have different pretraining-only
decoders, so this is a full-scaffold comparison, not an isolated backbone test.

The 6,000-step run restarts its learning-rate schedule after step 3,000; its
3,000-step prefix is saved before the restart. Longer training improves both
held-out masked-token loss and this authored classifier F1 relative to its
3,000-step checkpoint, but still trails the randomly initialized classifier in
this setup. A gentler backbone learning rate and 1,400 fine-tuning steps gave
mean authored F1 **0.634**; a random 997K model trained for the same 1,400 steps
retained **0.818** after validation checkpoint selection. This does not establish
that recurrent pretraining is inherently harmful; the objective, limited
synthetic supervision, optimization, and evaluation design all matter.

## Real-message supervision and station-marked continuation

An exploratory supervision mix was built from the existing first-pass reviews:
**35 station decisions from 32 training messages**, including ten positives.
One decision exceeded the 128-token training window and was excluded rather
than truncated. Fifteen percent of supervised draws came from the remaining 34
draft decisions. They are agent-reviewed first passes, not human-adjudicated
gold; repeated draws are not new independent labels.

This mixture yielded authored F1 **0.737** for the random 997K backbone and
**0.592** for the 6,000-step pretrained backbone. It does not establish that
real labels are unhelpful: this tiny, skewed draft set and the sampling ratio
are not a representative or independently reviewed training corpus. Source
message IDs are all verified in the CCC training period. No June panel IDs or
exact normalized station-marked texts overlap the training panel.

A matched continuation tested whether pretraining should also see station
markers. Both arms start from the same 6,000-step checkpoint, reset their
optimizers, and train for 1,500 more steps with the same tokenizer, corpus,
source-message sampling, and seed. Thirty percent of draws come from **1,010
train-only feeding messages** with recognizable station mentions. The control
uses their raw text; the other arm replaces the first station's mentions with
`[target]` and other identified station mentions with `[other]`. Matching is
only used to construct unlabelled context, never to claim a station was fed.
Tokenization and mask positions can differ between arms.

The final continuation step was selected in advance. Raw continuation achieved
authored test F1 **0.651** across three classifier seeds; marked continuation
achieved **0.603**. On the 32-decision June draft panel, raw seeds made 1/1/1
extra positives and missed 5/2/3; marked seeds made 1/0/0 extras and missed
4/2/3. These small mixed results do not establish a benefit from markers during
pretraining. One pretraining seed and this small real panel leave substantial
uncertainty. An exact marked-text audit found no identical authored-test text
in the raw CCC train messages, marked feeding subset, or agent training panel;
semantic/near-duplicate overlap remains possible.

## CPU and memory

Repeated local Windows CPU measurements use one thread, batch one, warm float32
inference including the station head, 150 timed repetitions, and 128 tokens.
They exclude tokenization, queueing, station/date resolution, cold-start peaks,
and competing bot work. These are not Hetzner measurements.

| Classifier | Local p50 / p95 | Warm RSS increase after torch import |
| --- | ---: | ---: |
| 568K float32 | 9.35 / 10.89 ms | about 10.0 MiB |
| 997K float32 | 11.56 / 13.10 ms | about 14.4 MiB |
| 997K dynamic int8 GRU/linear layers | 13.86 / 16.79 ms | about 19.3 MiB |

The quantized version leaves embeddings in float32; dynamic conversion can add
temporary memory and these are approximate working-set changes. In this one
local run, int8 was slower and used more measured warm RSS. Do not assume it is
better on Hetzner. One checkpoint's float/int8 decisions matched at threshold
0.5 on 1,536 authored instances and 32 June draft decisions, but that is not a
complete numerical or production acceptance test.

An earlier float32 measurement taken while other training was active produced
a 29.44 ms p95 at 128 tokens. The runs were not a controlled load experiment,
but the difference illustrates why an idle-laptop measurement cannot establish
latency alongside the production bot's other work.

## Recommendation and reproduction

Keeping a roughly 1M-parameter recurrent model in the candidate pool is
reasonable: it adds modest local cost and slightly improves the authored test.
The real panel is inconclusive. The current masked-token pretraining recipe is
not yet a demonstrated improvement on the feeding task. The best next work is
more independently reviewed, station/date-level real conversations and better
context/entity handling, then repeating the pretraining comparisons against an
untouched natural-distribution test set. No threshold here should be used to
authorize a real checklist write.

Code: `scripts/pretrain_feeding_gru.py`,
`scripts/continue_gru_station_pretraining.py`,
`scripts/compare_feeding_architectures.py`, and
`scripts/check_gru_quantization.py`. The 997K classifier is built with
`--gru-hidden 153`; the 568K model uses 96. All source text, reviewed draft
panels, and weights stay in ignored `cache/feeding_language/`. Aggregate
reports are in [ccc_pretraining/round3](ccc_pretraining/round3/).

Fourteen research checks pass, including model sizes and padded-input behavior,
pretraining transfer, tokenizer compatibility, train/validation leakage guards,
station marker behavior, and absence of all-negative threshold acceptance.
