# Feeding completion: lightweight language parsing

Research updated 2026-11-15. Priority is reducing incorrect fed marks AND missed
completion reports. Substitute request behavior is deferred. No runtime routing,
checklist writes, dependencies, provider settings, or Discord behavior changed.

**Follow-up:** [CCC domain pretraining](ccc_domain_pretraining.md) now documents
the recovered summer backup, broader corpus, actual custom-model pretraining
pilots, CPU measurements, and diffusion/recurrent architecture comparisons.
The earlier no-model-trained statements below describe the initial audit stage.

## What the initial audit establishes

`scripts/audit_feeding_parser.py` runs the actual `handle_message` entry point
against 41 synthetic, hand-labeled challenge cases. It captures both normal
dispatch and the early photo-pairing path without calling Sheets or Discord.
The clock and two-station alias table are fixed, logs go to a temporary directory,
and outbound network connections are blocked (loopback is allowed for Windows
asyncio's internal socketpair). Router exceptions abort the audit rather than
being counted as correct silence.

Run from the repository root with the bot's environment:

```powershell
.\.venv\Scripts\python.exe scripts/audit_feeding_parser.py --output docs/research/feeding_completion_baseline.json
```

Initial working-tree baseline: **18/41 cases match exactly**, with **18 extra
station/date pairs** and **6 missing pairs**. These are challenge results, NOT
production precision, recall, or prevalence. Some cases contain multiple pairs.
The current working tree includes pre-existing user edits; this measures that
snapshot, not an independently verified production revision. Captured proposals
do not establish whether a production sheet write would succeed.

Confirmed examples:

| Message / sequence | Expected | Current captured proposal |
| --- | --- | --- |
| Lot 50 will be fed tonight | No completion | Lot 50 today |
| Lot 50 has not been fed | No completion | Lot 50 today |
| Has anyone fed Lot 50? + photo in same message | No completion | Lot 50 today |
| Finished feeding Microwave | Microwave today | None |
| I fed Microwave but not Lot 50 | Microwave today | Both stations today |
| I fed Microwave but I haven't fed Lot 50 | Microwave today | None |
| I fed Microwave yesterday and Lot 50 today | Separate station/date pairs | Both stations on both dates |
| I'll feed Lot 50 later; then a cat photo | No completion | Lot 50 today |

Important: filtering only the final `feed_update` intent is insufficient. The
photo-fulfillment paths can bypass normal analysis and dispatch. A semantic
decision must govern pending-photo creation, recent-station/photo matching,
and final writes as well as direct text reports.

## Smallest useful learned task

Use a station-conditioned completion classifier. For each candidate station
mention, provide the local clause, its surrounding message, and a small context
window with speaker boundaries, relative times, and attachment presence. Return
one label for that station:

- completed: an affirmed completion report;
- planned: future intent or commitment;
- negated: explicit non-completion;
- question: asking whether feeding occurred;
- uncertain: hypothetical, tentative, quoted, or unresolved;
- unrelated: incidental mention or ordinary conversation.

Keep date resolution and aliases explicit. Store a date for each completed
station, rather than creating the Cartesian product of every station and date
in the message. Preserve source spans so contradictory clauses can be reviewed.
For mixed clauses and unresolved references, allow abstention rather than forcing
a global yes/no verdict. Do not require a photo for an explicit text completion.

Normalize identified mentions to markers such as `[TARGET_STATION]` and
`[OTHER_STATION]`, preserving the original spans for the deterministic resolver.
This reduces memorization of station names. Ambiguous common-word aliases still
need classification; fuzzy matching alone must not establish completion.

Keep a separate learned/contextual decision for conventional station-plus-photo
reports. Merely mentioning a station and later uploading any image is not proof
of feeding. Attachment presence is a feature; this language model cannot inspect
image pixels or prove the photo is current. Preserve legitimate photo/text
separation in the labeled data rather than disabling all pairing.

## CPU and RAM constraints

The checked-in deployment targets Hetzner, with documentation sized for a CPX21
4 GB host. `deploy/tomcat.service` sets MemoryHigh=2.2G and MemoryMax=2.8G; the
labeler/image workload shares the same process budget. These are configuration
values, not current free memory. Read-only live checks failed because the
`tomcat-bot` SSH alias did not resolve in this environment. No live CPU/RAM
measurement has been obtained and no provider upgrade is proposed.

Prioritize candidates in this order:

1. A word/character n-gram linear classifier as the inexpensive learned baseline.
   It tests whether semantic supervision helps before adding a transformer.
   Phrase order and cross-clause negation are known reasons it may be inadequate.
2. A compact pretrained encoder, then distillation to a small task-specific
   student. BERT-tiny (2 layers, hidden size 128) is a minimum-size reference;
   MiniLM-L6 is a stronger 22.7M-parameter comparison. Their age does not disqualify
   them: the acceptance criterion is completion accuracy per CPU/RAM cost.
3. A custom byte/subword student in roughly the 1–5M parameter range, trained or
   distilled on reviewed domain examples. This is an experiment, not an existing
   model or a claim that that size will retain enough contextual understanding.

A 5M-parameter model has about 20 MB of float32 weights or about 5 MB if every
weight were int8; these are arithmetic weight-storage estimates, NOT runtime
RSS. Tokenizers, activations, runtime allocation, unquantized tensors, and model
loading can dominate. Do not treat an adapter's small trainable parameter count
as the deployed base model size.

Initial engineering budgets to test: at most 100 MiB incremental steady-state
RSS, one inference worker, and p95 below 25 ms for a typical message with up to
128 input tokens per station. These are proposed acceptance targets, not measured
performance or proof of available headroom. Also measure cold-start peak memory,
whole-message cost for multiple station mentions, concurrent labeler activity,
and Discord event-loop delay. Do not silently truncate decisive negation or dates
past 128 tokens; route long input through bounded windows or abstain.

Use a bounded inference queue outside the event loop, with a fixed CPU thread
limit. An ONNX int8 export is a candidate when export compatibility and measured
accuracy justify it. Compare it against reusing the already-installed CPU torch
runtime; adding ONNX has its own memory cost. A 0.6B generative model is not the
initial deployment target under this budget.

Primary references:

- https://huggingface.co/prajjwal1/bert-tiny
- https://huggingface.co/prajjwal1/bert-tiny/blob/main/config.json
- https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html

## Data and acceptance before runtime changes

The 41 challenges are an exposed diagnostic suite, not training material or an
unbiased held-out test. The inspected historical sample also includes real
completion reports without photos, short station aliases, misspelled station
names, delayed reports after Discord delivery trouble, and unrelated uses of
"filled". Keep those phenomena in the annotation rubric. Raw personal channel
messages are not included in the committed research artifacts.

Next, annotate station/date-level outcomes in real conversation windows sampled
both uniformly and for difficult constructions. Include photo-first and
text-first sequences, other users' messages, negation, future plans, mixed
clauses, corrections, edited/deleted messages, and local-midnight boundaries.
Avoid treating current bot output or attachment presence as ground truth. Old
logs may lack message/reply IDs or precise times; flag those limits and avoid
inventing links between messages.

Split by entire conversation and time before training, keeping duplicate messages
and paraphrase families together. Report extra and missing station/date writes
separately, and compare precision/recall and abstention at matched coverage.
An all-negative model must fail acceptance even if it eliminates false positives.
Measure photo-only, explicit text, mixed-clause, and delayed-report groups
separately. Choose thresholds on validation data, then freeze them for the test.

No model has been trained or timed in this investigation. The next deliverable is
a reviewed real-data split and an offline learned baseline, followed by the tiny
student if its quality/size tradeoff warrants it. Only after those results should
an optional shadow observer be considered. This investigation does not activate
monitoring or alter what gets marked fed.

## Deferred substitution interaction preference

Use a same-channel message specifying station/date, with check-mark and X
reactions. Only the original requester can decide. Approval creates the request
once; denial does not. Delete the bot prompt once handled. No DMs. This is recorded
for later; no substitution interaction implementation is included in this work.
