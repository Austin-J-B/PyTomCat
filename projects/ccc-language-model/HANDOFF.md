# CCC language model handoff

See the [experiment index](EXPERIMENTS.md) for conversational model work.
Treat goals and next-step instructions in this older file as historical.

Status as of November 16, 2026. This project is experimental and local. Do not
wire a model into the live bot, post in Discord, change checklists, or alter
provider settings as a consequence of these experiments.

## What the user wants

- A genuinely CCC-specific language foundation that learns the club's normal
  phrasing, slang, conversational context, and potentially lighthearted text
  generation. They are interested in custom models and current techniques, and
  are open to training a larger research model and later compressing it.
- A lightweight CPU deployment that ideally fits the existing Hetzner host.
  No claim about that host's actual headroom or inference speed has been verified.
- First improve feeding-team accuracy: distinguish a station actually fed from
  future plans, negation, questions, partial feeding, and unrelated mentions;
  bind correct stations and dates. Preserve an uncertain/abstain path.
- Substitution parsing is later. The intended UX is an in-channel confirmation
  naming station and date, with check and X reactions restricted to the original
  requester; act only on confirmation, then remove the prompt. No DMs.
- CCC custom emoji have individual meanings and should retain their identities.
  The user would like meaningful, valid emoji behavior rather than invented codes.
- They offered an OpenRouter key if useful. None is needed currently; do not ask
  them to paste a secret into chat. Review data privacy and the actual model and
  hosting terms before any external inference.

## Where things stand

**Autocomplete demo.** `scripts/ccc_autocomplete_demo.py` loads the CCC-only
`cache/feeding_language/ccc_causal_modern_8000/model.pt` checkpoint and its
train-only tokenizer from `cache/feeding_language/ccc_pretrain/tokenizer.json`.
It predicts a continuation of the same message on CPU; it does not talk to
Discord. The user tried it and confirmed the outputs are mostly gibberish. It
uses the older generic-custom-emoji corpus, not the newer emoji-aware model.

**Generative model.** The 1,235,776-parameter causal transformer uses rotary
position embeddings, RMSNorm, SwiGLU, tied embeddings and a 128-token window.
It was trained from random initialization for 8,000 updates on CCC messages.
Its June next-token loss reached 2.679 nats; it generated mostly incoherent,
irrelevant responses in a very small blind review. Lower prediction loss does
not prove useful dialogue. Its model artifacts are private and Git-ignored.
See [generative findings](../../docs/research/ccc_generative_pilot.md).

**Later-period evaluation.** June was repeatedly used to select checkpoints.
July–August next-token results and an October–November feeding-channel sample
were subsequently inspected; the 8,000-step follow-up reused those periods.
None is now an untouched final test for this research. Recent data is bounded,
filtered and selected, not a natural-volume channel error-rate estimate.

**Emoji.** The original corpus collapsed all custom emoji to `[EMOJI]`. A
separate corpus and tokenizer preserve 300 train-observed custom emoji IDs as
individual tokens, plus an unknown token; the model has 1,293,869 parameters.
Two 2,500-step pilots compared ordinary sampling with prioritizing emoji-bearing
messages and unknown-token augmentation. Emoji-token prediction improved in the
prioritized run, while overall validation loss worsened slightly. Samples are
small; this does not show semantic understanding. Unicode emoji still use byte
BPE and are not necessarily grapheme-atomic. Rendering must eventually check
actual Discord availability and permissions. See [DATA.md](DATA.md).

**Feeding parser.** Smaller 568K and roughly 997K bidirectional GRU candidates
were tested on authored challenges and natural-message draft labels. Actual
CCC masked-token pretraining improved its own loss but has not demonstrated a
reliable downstream improvement over a random backbone. On 118 selected recent
station decisions, the frozen experimental models had both false positives and
missed completions; the offline current-router comparison missed none but made
four extras. The comparison used agent drafts, oracle station spans for models,
and different inputs for the router, so it is not production accuracy or a fair
end-to-end replay. See [feeding results](../../docs/research/ccc_feeding_research_round4.md).

**Synthetic-data hold.** A GPT-6 Luna agent authored 120 fictional training
pairs that were used in two local generative fine-tunes before applicable terms
were checked. Those pairs and derived `synthetic_only` / `mixed` checkpoints are
on a research hold in `cache/feeding_language/synthetic_dialogue_pilot/` and
must not be used for further training, deployment, or distribution unless
independently authorized under the applicable terms. The CCC-only checkpoints
are separate. Preserve the files and hold marker for provenance. The complete
history is in [synthetic pilot provenance](../../docs/research/ccc_synthetic_pilot_hold.md).

**Performance.** A local Windows, single-thread, batch-one, warm test of the
1.24M model measured a median 33.7 ms for a 64-token prompt plus 20 greedy tokens
with a KV cache, roughly 594 generated tokens/second. Only ten timed samples;
no tokenization, Discord, cold start or Hetzner measurement. The standalone
Python/PyTorch process used roughly 382 MiB RSS before the cached benchmark;
allocator and existing process imports affect interpretation. Do not infer
production capacity or a required provider upgrade from this measurement.

## Recommended next work

1. **Build a reviewed, representative feeding evaluation first.** Human-adjudicate
   station/date decisions and ambiguous cases, including photos and messages
   with no extracted station. Separate the natural-distribution sample from a
   targeted challenge set. Protect a new future chronological period and avoid
   training on or selecting against it.
2. **Measure whole-system behavior against the existing router.** Include
   station aliases, dates/timezones, edits, replies, ambiguous context, photos,
   and both missed completions and extra marks. The present oracle-span results
   are not enough to authorize writes.
3. **Improve the conversational foundation.** The logs lack reliable historical
   reply links; adjacent messages are weak context, not confirmed conversations.
   Consider a more expressive, case-preserving tokenizer and high-quality
   conversation data with clear provenance. Compare same-byte and downstream
   results when tokenizers differ. Test training duration, data mixture, and
   context use without assuming a lower language loss means good responses.
4. **Use permitted supervision.** Human-authored or appropriately licensed
   model-produced examples can teach task and response structure, subject to the
   source's actual terms. Keep held-out examples independent and measure both
   conversation quality and loss of CCC language performance. Do not use the
   held synthetic pilot as a shortcut.
5. **Only then optimize deployment.** Compare a causal task head, a
   bidirectional encoder, and/or a smaller student with realistic task tests;
   benchmark CPU, RAM and concurrency on the actual host. Character/token rates,
   parameter counts, and local CPU timings alone are not interchangeable.

## Commands from the repository root

```powershell
# Interactive CPU autocomplete; /quit exits.
.\.venv\Scripts\python.exe scripts\ccc_autocomplete_demo.py

# One-shot smoke test, fixed sampling seed.
.\.venv\Scripts\python.exe scripts\ccc_autocomplete_demo.py --prompt "the cat is" --seed 42 --max-tokens 8

# Research checks; no production state or Discord access.
.\.venv\Scripts\python.exe scripts\test_feeding_research.py

# Local CPU timing. Output stays in ignored cache; requires psutil and torch.
.\.venv\Scripts\python.exe scripts\benchmark_ccc_causal.py --checkpoint cache\feeding_language\ccc_causal_modern_8000\model.pt --output cache\feeding_language\ccc_causal_modern_8000\cpu_benchmark_new.json
```

For training and evaluation recipes, see [EXPERIMENTS.md](EXPERIMENTS.md).
Use new output directories: existing caches contain prior results, labels,
models, and holdout materials and should not be overwritten casually.

## Workspace and handoff safety

The worktree already contains many unrelated modified and untracked files. Do
not reset, clean, or overwrite them. The project code and research docs were
untracked at the time of this handoff; make sure they are included when the
user intentionally saves the work. `cache/*`, model weights, local logs and
`.venv` are ignored by Git. A normal commit or clone will not include the
private dataset, tokenizer, model checkpoint, samples, or environment. The
corpus and generated text are only partially scrubbed and can contain private
information; do not put them in tracked docs, public repos, or external model
requests. See [DATA.md](DATA.md) for what must be retained or rebuilt.
