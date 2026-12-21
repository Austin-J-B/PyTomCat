# Downstream feeding and substitution tasks

The CCC model's contextual hidden states can serve as features for specialized
decisions, but untrained embeddings or similarity scores alone do not establish
intent. The actual architecture should be selected by held-out task results;
the present generative model is not yet a reliable parser. A bidirectional
encoder, a task head on the causal model, and a small distilled classifier are
all candidates.

For a causal decoder, the state at the **end** of the relevant input has seen
the preceding text; a state at the beginning cannot look forward through a
causal mask. A trained classification head can use the end state or other
explicitly designed pooling to score an intent. The full model may be fine-tuned,
or the backbone may be frozen and only the head trained; those are experiments,
not assumed equivalents. For multiple stations, a target-conditioned decision
should be evaluated for each candidate station, including cases where station
extraction fails or the reference is implicit. Outputs need an abstain or
uncertain option; apparent model confidence is not automatically calibrated.

Feeding is the first priority. Review examples with labels that distinguish
reports of completed feeding from future plans, negation, questions, quotations,
uncertainty, and unrelated conversation. Bind the decision to the correct
station and date, and include corrections, edits, replies and photo-only
messages when ground truth is available. One cat eating does not necessarily
prove the whole station is complete. Record a decision's evidence and use
current station definitions and timezone-aware date rules; never invent a
missing station or date.

A later substitution head could distinguish a genuine request for coverage
from discussing substitutes, offering to help, hypothetical wording, or
canceling an earlier request. A separate resolver would combine the message,
relevant conversation, current assignment, and a concrete date, and decline or
ask for clarification when those conflict or are missing. On an actionable
request, the user's desired interaction is an in-channel confirmation naming
the station and date; only the original requester can approve or deny via the
specified reactions, and the prompt is removed after the decision. A robust
implementation also needs idempotent request creation and handling of edits,
expired prompts, deleted messages and duplicate reactions. This is a design,
not implemented behavior.

Reviewers should label representative messages and deliberately difficult
counterexamples separately, with an explicit unknown category. Protect a later
natural-volume chronological test period and report station/date-level false
positives and misses against the existing router, not just intent F1 with
oracle entities. Synthetic examples can support research only when their source
and applicable terms permit the intended model-training use; keep model-made
drafts separate from independently adjudicated labels. See
[synthetic pilot provenance](ccc_synthetic_pilot_hold.md).
