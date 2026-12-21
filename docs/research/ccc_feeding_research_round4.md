# Feeding-language research: recent draft-panel evaluation

This research compares a small station-targeted classifier with the existing
router. Nothing here changes the running bot. The new labels are local,
agent-reviewed drafts, not independently adjudicated gold; source and target
span validation establishes provenance, not semantic correctness. Private
messages, labels, and model weights remain in ignored `cache/feeding_language/`.

## What was tested

Two previously trained 997,394-parameter bidirectional GRU classifiers were
frozen before evaluating recent messages: one trained from random initialization
and one initialized from the 6,000-step CCC masked-token checkpoint. Both use
the same synthetic supervised data, three classifier seeds, and a fixed 0.5
threshold. The pretrained classifiers share **one** pretrained backbone seed.
No threshold or model was selected on the recent results.

The model sees text with the relevant station already replaced by `[target]`:
the target is supplied by the evaluation rather than found by the model. It
does not resolve dates, read photos, handle message edits, or write a checklist.
Inputs over 128 tokens cause abstention rather than truncation.

The new June validation panel contains 80 station decisions from 70 messages,
72 labeled complete and eight incomplete. Only 22 distinct station-marked
texts occur; 64 decisions were duplicate messages excluded from the original
pretraining corpus. Across seeds, the random backbone made one or two errors;
the pretrained one made two or three. On the 16 pretraining-eligible June
decisions, those counts were the same. These are too few independent examples
to support a strong comparison.

The separate recent panel was labeled without seeing model predictions. It
contains 120 decisions from 113 messages: 34 decisions from a uniform sample,
61 enriched for likely feeding reports, and 25 enriched for difficult
negatives. Two long decisions abstained; the other 118 comprised 94 draft
positives and 24 draft negatives. There are only 59 distinct normalized
station-marked texts among the 120. None of the 118 covered texts exactly
matched normalized supervised synthetic training text; that check does not rule
out paraphrases or overlap with unlabelled pretraining text. This selected and
filtered panel cannot estimate a full-channel false-positive rate.

A second agent independently reviewed 30 of these decisions, sampled evenly
across the three strata, without seeing the first labels or model predictions.
It agreed with the first reviewer on 27 and marked three uncertain (one first
reviewer positive and two negatives). One uncertainty concerns feeding an
individual cat versus completing the station. This is useful label-quality
evidence, but agreement between agents is not human adjudication; the reported
model and router counts still use the original draft labels, including those
three uncertain cases.

| Frozen candidate, recent 118 decisions | False positives | Missed positives |
| --- | ---: | ---: |
| Random initialization, seeds 42 / 43 / 44 | 2 / 3 / 2 | 4 / 7 / 3 |
| CCC pretraining, seeds 42 / 43 / 44 | 1 / 0 / 2 | 6 / 6 / 5 |

There is a possible precision/recall tradeoff in this sample, but the data,
labels, repeated phrasing, and shared pretraining seed do not establish that
pretraining improves the task. Selection strata and per-seed confusion counts
are in the [aggregate report](ccc_pretraining/round4/recent_model_aggregates.json).
Two of the 26 draft-negative decisions exceeded the input limit and abstained.

## Current router comparison

The actual router's `handle_message` path was run offline on the same 113
isolated messages, with a cached station fixture, frozen clock, network blocked,
and dispatch and feeding writes intercepted. For the 118 model-covered labeled
station decisions, ignoring dates, the router made four extra positives and
missed none; all four extras were in the 23 covered hard-enriched decisions.
Across all 120 decisions, including the two classifier abstentions, it made
five extra positives and missed none. This is a comparison against draft labels,
not proof that the actual station was or was not fed.

The comparison is **not a controlled end-to-end replay**: the router received
known image-attachment presence (not image content), resolved stations using a
frozen fixture, and ran each message without preceding conversational state;
the classifier received text plus the oracle target. The fixed clock means
dates are explicitly ignored. Other unlabeled stations in each message were
not scored. On this panel the classifiers can miss completions that the router
detects, so replacing it would not be supported. The router results are in the
[aggregate report](ccc_pretraining/round4/recent_router_aggregates.json).

## Practical next step

Separately, Luna reviewed train-period messages and produced 153 draft station
decisions from 135 messages (85 positive, 68 negative), all source and span
checked. Their meaning has not been independently validated. A provisional
future-training file contains 143 decisions after removing three duplicate
marked texts, six exact marked-text overlaps with either June panel, and one
ambiguous individual-cat report. This is a conservative leakage filter, not a
complete near-duplicate or semantic audit. The new drafts were not used to fit
the classifiers in this report. Two messages also overlap an older train draft
panel, so a future experiment that combines panels must deduplicate across them.

Independently adjudicate a representative sample and a deliberately difficult
sample, especially single-cat versus whole-station reports, photo-only posts,
plans, negation, replies, and past or future dates. Measure complete
message-to-station-and-date decisions against the current router, including
misses where no station was extracted. Preserve a new untouched, natural-volume
test period. A task-trained lightweight encoder remains a candidate, but this
experiment does not justify production writes, a provider upgrade, a 1M-size
claim over smaller models, or a claim that CCC pretraining beats random
initialization. CPU latency still needs measurement on the actual Hetzner host
alongside the bot's other work.

The validator and evaluator are `scripts/prepare_reviewed_feeding_panels.py`
and `scripts/evaluate_reviewed_feeding.py`; offline routing uses
`scripts/audit_feeding_parser.py`. The 16 research checks include exact source
span reconstruction, long-input abstention, train/validation leakage guards,
and padding behavior.
