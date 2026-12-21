# Feeding-team language parser research

Initial investigation: 2026-11-15. Research only; no runtime behavior changed,
Discord messages sent, or substitute requests submitted.

**Revised priority:** completion accuracy comes first. See
[feeding_completion_research.md](feeding_completion_research.md) for the current
audit and CPU plan. Substitute requests are deferred; the DM proposal has
been superseded by the user's same-channel reaction preference.

## Scope and evidence

Prioritize ordinary messages in feeding-team, without requiring a TomCat wake
word. Distinguish completed feeding reports, future plans, requests for coverage,
offers to cover, questions, negation, corrections, and unrelated conversation.

A read-only scan of local `logs/machine/**/*.ndjson` found 6,957 message events
whose channel label contains `feeding-team`, across log dates 2025-08-17 through
2026-05-21. These are historical local records, not live channel access or a
complete export. Dates use the log filename when an event has no timestamp.
There was one malformed JSON line across the scanned logs.

Keyword screening found 156 messages containing sub/subs/substitute/cover/coverage,
1,694 containing feed/fed/filled/feeding, and 357 containing
will/later/gonna/going to/tomorrow. Groups overlap. These counts are retrieval
counts, not labeled intent totals or model accuracy measurements.

Manual inspection of a small sample found all of these actual patterns:

- Requests for coverage that explicitly say the sender has no time to use the form.
- Requests for multiple stations with one station only tentatively included.
- Offers to cover that must not become requests or completed feeding reports.
- Questions about how to ask for a substitute.
- Recurring requests covering several weekdays over multiple weeks.
- Incidental uses of "cover" unrelated to feeding.

Do not commit raw message exports or personal explanations. The companion seed
cases are synthetic examples, not quotations or a representative test set.

## Existing integration points

- `tomcat/intent_router.py`: `_analyze_with_context` currently recognizes feeding
  reports with `FEED_VERB`, limited negation, question filtering, station aliases,
  and photo pairing. Unaddressed substitute requests currently have no active
  automatic route; addressed commands return the form link. Bare station names
  with photo context can also become feeding updates.
- `IntentEvent` already holds station(s), dates, user/message IDs, and evidence
  message IDs. Extend with semantic labels rather than overloading confidence.
- `ClarifyView` is an existing author-restricted Yes/No view. Reuse the interaction
  pattern, but inspect its lifecycle before reuse: `stop()` alone does not remove
  visible buttons or provide durable, atomic duplicate protection.
- `tomcat/handlers/feeding.py`: `_resolve_schedule_for_date` and
  `_read_schedule_for_weekday` resolve the schedule effective on the target date.
  `_assignees_for_station` and substitute claim records also matter when a person
  is covering rather than regularly assigned.
- `tomcat/main.py`: nested `submit_subrequest` implements the current form write
  and batch notification. Extract a shared service for form and confirmation use;
  do not have the model invoke an HTTP route with forged session data.
- `handle_sub_request_event` is an older silent writer with a different record
  shape and authorization behavior; do not assume it matches the current form.

The feed-verb rule is not a semantic tense classifier. Future messages containing
"fed" in another clause, mixed positive/negative reports, quotations, and corrected
stations need explicit benchmark coverage. This inspection does not establish
their observed failure rates.

## Private confirmation feasibility

Discord ephemeral responses belong to interactions. An ordinary incoming channel
message does not supply an interaction token, so TomCat cannot spontaneously
reply to it with a private ephemeral channel message.

User-selected future flow: post a same-channel confirmation naming the station
and date, with check-mark and X reactions. Accept only the original requester's
reaction. On approval, submit the request once; on denial, do not submit it.
Delete the bot's prompt after the choice is handled. Do not DM the requester.
This is a deferred feature, not part of the current completion-parser work.

Sources checked during this investigation:

- https://github.com/discord/discord-api-docs/blob/main/developers/interactions/receiving-and-responding.mdx
- https://discordpy.readthedocs.io/en/stable/interactions/api.html
- https://github.com/discord/discord-api-docs/discussions/3291

Suggested copy after resolving station and date:

> Did you mean to formally request a substitute for **Lot 50** on **Sunday,
> November 15, 2026**? If you choose Yes, TomCat will submit the request and
> announce it in feeding-team.

Use the actual resolved date, not this example date. Resolve relative dates from
the source message timestamp in America/Chicago. Never shift "today" because the
confirmation was clicked after midnight. Show every proposed station/date.

## Parsing contract

Return a list of clause-level events, since one message can report one station
completed and another needing coverage. Each event should include:

- Kind: completed_feeding, planned_feeding, coverage_request, coverage_offer,
  coverage_question, correction, cancellation, other, or uncertain.
- Actor and beneficiary references; never assume a report about another person
  authorizes an action on their behalf.
- Explicit station text spans, canonical station candidates, and certainty per
  station. Separate explicit mentions from schedule-inferred proposals.
- Date expression spans, resolved candidate dates, and certainty per date.
- Polarity and factuality: affirmed, negated, hypothetical, quoted, or uncertain.
- Evidence message IDs and spans; unresolved references and missing fields.

Keep intent and action policy separate. A coverage offer is not a completed
feeding, and explicit confirmation is required to file a detected coverage
request. A bare "I can't make it" is insufficient unless the conversation clearly
identifies the feeding obligation; ambiguous cases should abstain or ask.

Schedule inference may propose a single known assignment for an explicitly
identified date. Multiple assignments require selection, not guessing. Missing
dates require clarification unless a separately validated contextual rule settles
them. Explicit stations conflicting with assignments require resolution.

## Confirmation and write behavior

1. Check current open requests before prompting, to avoid suggesting the form
   after the user already submitted it. Suppress repeats and apply a per-user
   cooldown. No response, No, or timeout means no submission.
2. Persist a proposed request tied to the source message, author, station/date
   set, expiry, and status. Treat model output as a proposal only.
3. Only the requester can confirm. Edit opens a selection/form flow when fields
   are uncertain. Recheck the source message and invalidate proposals after edits
   or deletion that change the request.
4. On Yes, recheck identity, current authorization, assignment/claim state, dates,
   and existing requests. Use an atomic pending-to-submitted transition and a
   durable idempotency key. Concurrent clicks and form submissions must not
   create duplicate open requests for the same requester/station/date.
5. Create through the shared form service. Record the source message and
   confirmation interaction as provenance. Announce only a successfully stored
   request; notification retry must not repeat the write.

## CPU model experiment

Compare the current router, a fine-tuned encoder (ModernBERT-base is one
candidate), and a small generative parser (Qwen3-0.6B is one candidate). Neither
candidate has been trained or benchmarked here. Newer architecture alone is not
evidence of superiority to a tuned DeBERTa baseline.

- https://huggingface.co/answerdotai/ModernBERT-base
- https://huggingface.co/Qwen/Qwen3-0.6B

Start with manually labeled real conversation windows; retain speaker boundaries,
message timestamps, replies, attachment presence, and schedule context. Give
synthetic teacher-generated cases a separate provenance and review them. Do not
treat existing bot decisions as ground truth.

Sample whole conversations before keyword filtering, so the evaluation measures
ordinary chatter and implicit requests too. Enrich a separate challenge split
with negation, future tense, offers, mixed clauses, uncertain stations, midnight,
edits, and photo/text separation. Split by conversation and time, and keep
near-duplicates and synthetic paraphrase families in one split.

Measure exact event/station/date accuracy, false completed-feeding writes,
coverage prompt precision/recall, false prompts per 1,000 channel messages,
abstention rate, and calibration. Benchmark p50/p95 end-to-end latency, peak RAM,
and concurrency on the production CPU with representative context lengths.
Choose acceptance thresholds before evaluating the held-out set.

First deployment stage should be a separately enabled shadow observer: no new
messages or state changes. This document does not implement or activate it.
Historical logs alone cannot establish current language patterns; a fresh bounded
feeding-team sample is still needed. Continuous monitoring has not been set up.
