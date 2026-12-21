# Data and artifacts

All paths below are relative to the repository root. `cache/feeding_language/`
is ignored by Git and contains private material. Corpus scrubbing replaces some
mentions, URLs, emails, and custom emoji, but is **not anonymization**. Generated
text and trained weights can also reproduce private material. Keep source text,
message IDs, draft labels, private tokenizer tables, weights, and samples out of
tracked reports and unapproved external services.

## Historical corpus

`cache/feeding_language/merged_logs/` contains the locally staged machine logs
from active files and an archive. `ccc_corpus/` contains the derived, generic-
emoji CCC corpus and `inventory.json`. Its train split has 106,491 distinct
nonempty messages and approximately 1.01 million whitespace words, from
2025-08-17 through 2026-05-31 with coverage gaps. June 2026 is validation;
July–August 2026 is test. The calendar split is by day, and exact normalized
duplicates are kept only at their earliest occurrence. Near-duplicates are not
fully addressed. The test period was used in generative evaluation and is no
longer untouched for the broader research.

Most historical records have only a day, not a precise timestamp. The corpus
records up to three earlier messages in the same channel/day as approximate
neighbors; they are not verified replies or guaranteed to be close in time.
No reply IDs were found in this historical corpus. Empty messages and duplicate
filtering can further limit context. Actor pseudonyms do not establish reliable
identity continuity. Keep the corpus and its `pseudonym.key` together when
preserving the local research state; do not publish the key.

`cache/feeding_language/recent_history/events.jsonl` is a bounded read-only
export of 1,000 feeding-team events from October–November 2026, with timestamps
and reply metadata. It is not continuous monitoring or a complete archive.
Parts have been used in feeding and generative evaluations; they are not a fresh
final holdout. Images were not downloaded for these language experiments.

The collection and preparation code lives in
[collect_ccc_research_logs.py](../../scripts/collect_ccc_research_logs.py),
[prepare_feeding_corpus.py](../../scripts/prepare_feeding_corpus.py), and
[export_feeding_research_history.py](../../scripts/export_feeding_research_history.py).
The export script accesses Discord; it is not part of the offline test suite.
Creating or refreshing a local corpus into an existing output directory can
overwrite research files. Preserve existing state and use a new output path.

## Emoji-preserving corpus

`ccc_corpus_emoji/` was rebuilt from the original staged logs using
`--custom-emoji-mode identity`. It maps a custom Discord emoji to a placeholder
containing its stable ID, rather than conflating all custom emojis. The rebuild
changes duplicate decisions: its train/validation/test sizes are 106,739 /
22,291 / 39,599 unique messages. It must not be silently mixed with the older
corpus in a claimed matched-data comparison.

`ccc_emoji_tokenizer/tokenizer.json` uses a 1,024-token ordinary byte-BPE
vocabulary plus 300 training-observed custom-emoji tokens and one unknown token.
The tokenizer table is private. An unknown emoji ID does not acquire its meaning
automatically; validation/test included 19/36 distinct IDs not seen in train.
The prioritized pilot randomly replaced 5% of known emoji tokens with unknown
during training. Unicode emoji still pass through byte-BPE, and neither emoji
semantics nor valid output rendering has been established. The default demo uses
the **older** tokenizer and cannot distinguish individual custom emojis.

## Draft labels and holdouts

`luna_train_all_validated.jsonl` contains 153 train-period draft station
decisions. `luna_train_future_draft.jsonl` contains 143 after removing exact
validation overlaps, duplicate marked texts, and one ambiguous individual-cat
report. They are agent drafts, not human gold. Two messages overlap an older
training draft panel, so any future merge must deduplicate across panels.

`luna_june_all_validated.jsonl` has 80 draft decisions with many repeated texts.
The recent draft test files are under `recent_history/`; their 120 selected
station decisions are enriched and cannot estimate a full-channel false-positive
rate. Source/span validation checks provenance, not whether the label is true.
The semantic labels, station/date binding, photo interpretation, and context
need independent adjudication. For sampling details and the exact limits, see
the [feeding evaluation](../../docs/research/ccc_feeding_research_round4.md).

`synthetic_dialogue_pilot/RESEARCH_HOLD.txt` identifies the Luna-authored
generative training pairs and their `synthetic_only/` and `mixed/` derived
checkpoints. Do not train with, deploy, or distribute them unless independently
authorized under applicable terms. See [provenance and hold](../../docs/research/ccc_synthetic_pilot_hold.md).

## Artifact fingerprints

These SHA-256 hashes identify the local artifacts at handoff. They do not make
the contents public or ensure a future training run will reproduce exact bytes.

| Local file | SHA-256 |
| --- | --- |
| `ccc_causal_modern_8000/model.pt` | `38d4bb823288ebf6a2f3c8cdffef9c39154afe5e682561a8895b4b9b3b0a09fe` |
| `ccc_pretrain/tokenizer.json` | `4e9fddf905ddb44ef36138fe6bd7aea5b21cbbeacc10cec63bc39407c85990c8` |
| `ccc_causal_emoji_2500/model.pt` | `bd895ba242553021edd8b1264823a6ceb5c0cd5a12582105c077d7adad08fe99` |
| `ccc_emoji_tokenizer/tokenizer.json` | `aa6936f62629dc14ba6004cdec317dc315da09878af9139ef9329e51b3fad508` |

All four paths are under `cache/feeding_language/`. Check the accompanying
`report.json` and tokenizer provenance before using a checkpoint. The demo
verifies the generic tokenizer's hash against its report. Cache files are not
backed up by a Git commit; a separate private backup of authorized artifacts is
needed if the environment may be lost.
