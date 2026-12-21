# Feeding language annotation protocol — research draft

Goal: label what the message supports about each station, separately from deciding
whether the bot should update a checklist. A language annotation is not proof of
what physically happened. Text, photo metadata, schedules, and existing bot marks
are different evidence sources and must not be substituted for each other.

## Unit of annotation

Annotate a message with its bounded, explicitly linked context. Preserve source
message ID, author ID/pseudonym, channel, created timestamp, edited timestamp,
reply target, and attachment presence. Record whether each field is known. Do not
reconstruct a five-minute interval from file order when timestamps are missing.

For each station mention, record its exact character span, surface text, canonical
candidate(s), and station-definition version/effective date. Unknown canonical
identity is a valid result. A familiar cat nickname is not automatically a station
alias. Do not force a spelling such as "José" or "lot freaky" into a station
without evidence from a dated roster, aliases, or explicit context.

Within a message, create one event per relevant clause/station relationship.
Each event should carry these independent fields:

| Field | Values / meaning |
| --- | --- |
| Activity | food delivered/refilled, water serviced, supplies moved, station visited, feeding responsibility, other |
| Factuality | affirmed, negated, hypothetical, uncertain, quoted, question |
| Time relation | completed, ongoing, planned, habitual, unknown |
| Reporter relationship | first-person report, direct observation, third-party report, unknown |
| Station reference | explicit span, resolved reply/context reference, unresolved |
| Date reference | explicit expression span and resolved date candidate(s), or unknown |
| Evidence | source message IDs and text spans; metadata features used |
| Review status | proposed, first-pass agent review, independently reviewed, adjudicated |

This avoids inventing a single global intent for mixed messages. A station/date
edge must be explicit: never assign every extracted date to every extracted
station.

## Examples and boundaries

- "I fed A but not B": A affirmed/completed, B negated; preserve clause scope.
- "A will be fed later": future passive, not completion even though "fed" appears.
- "I didn't take a picture, but A was fed": negation applies to photography.
- "A wasn't fed yesterday, so I put food out": past non-completion followed by
  an affirmed delivery. Resolve the latter's date separately; the word
  "yesterday" does not necessarily modify both events.
- "I can cover A": future offer/responsibility, not completed feeding.
- "I visited A and petted the cat": visit, not a food-delivery report.
- "I filled my bottle near A": another object was filled, not the station bowl.
- "Food restocked": station versus central supply storage is unresolved without
  context. Do not invent a station from the user's schedule.
- "Food was already there, so I changed the water": food-present observation plus
  water service. Whether this counts as the club's completed feeding obligation
  is a policy/adjudication question; do not collapse it into a new food delivery.
- "A fed" without a photo remains an explicit completion report.
- A bare station name with a photo is a club convention that needs its own label,
  such as conventional photo report. The language model does not inspect pixels.
- A station plan followed by an image does not become a completion solely because
  both came from the same author. Reply links, content, timing, and contradictions
  matter. Other users' photos must not silently attach to a pending report.
- A quoted "I fed A" in a discussion about the bot is not a new first-person
  report by the current author.

## Dates and edits

Use the source message timestamp converted to America/Chicago as the reference
clock for relative dates. Preserve creation and edit times separately. If an edit
changes a plan into a completion, retain that change as an event revision rather
than creating two independent examples with contradictory labels.

"Forgot to post", "last night", and "on Thursday" need distinct treatment.
Annotate date uncertainty when necessary rather than treating every delayed
report as today. Old day-only logs cannot support precise midnight or pairing
tests. A current Discord history export contains the edited version, not every
historical version; the original edit sequence may be unavailable.

## Data separation and quality checks

- Keep all related messages, duplicates, paraphrases, and synthetic descendants
  together when assigning splits. Where a thread crosses a date boundary, move
  or embargo the whole group rather than splitting its context.
- Keep naturally sampled channel windows separate from keyword-enriched challenge
  windows. Report both; enrichment changes class prevalence and apparent precision.
- Source labels from independent review. Existing bot reactions/checklist state
  and teacher predictions are proposals or retrieval signals, not ground truth.
- Review agreement on station identity, factuality, and date edges independently.
  Aim for an overlapping second-review sample before training the final parser;
  adjudicate disagreements instead of averaging labels. No second human review
  has been completed in the current pilots.
- Weak labels must retain source/model/prompt version, score, and abstention.
  Agreement among correlated models or regexes is not proof of correctness.
- Include unknown station aliases, unsupported requests, unrelated photo uploads,
  late reports, and messages with no feeding topic. A model must be allowed to
  decline a station/date decision without labeling all messages as negative.

The current 44 training-message drafts and 80 June-message drafts are first-pass
agent annotations, not adjudicated gold. The small June station panel supplies
oracle mention spans to isolate classification. It does not evaluate alias
extraction, station eligibility, date resolution, or end-to-end checklist writes.

## Next labeling batch

Use the recent October-November export to build conversation examples with real
reply IDs and timestamps. First define split groups and the rubric, then select a
mix of ordinary conversations and disagreements among the current models. Keep
an untouched evaluation partition. Prioritize disagreements involving completion
versus future intent and incorrect station/date binding, rather than selecting
only the model's lowest softmax margins. Softmax certainty is not calibrated
action reliability.

Substitution requests can be tagged as non-completion/request language within
these examples; implementing their confirmation flow remains deferred.
