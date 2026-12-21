# MuonKahuna: data plan (draft for AJ, 2026-11-21)

MuonKahuna is meant to be the last big training run: a ~54M transformer that reads and understands chat
well, trained with Muon. Facts about cats come from Catabase cards at answer time, not from memory.
Nothing below has been downloaded. Each new source needs AJ's OK first.

## What we have now (measured)

| stage | data | size |
|---|---|---|
| 0 basic English | smol-smoltalk chats + 2 of 104 Cosmopedia v2 shards, cleaned (fluff, "delve", sex talk, slurs, em dashes removed) | 265k chats + 678k docs, ~1.3B tokens |
| 1 public chat | Discord-Dialogues, cleaned (`corpus_clean`) | 7.04M chats, 16.2M messages, ~490M tokens |
| 2 server | real member text (`style/ccc_corpus`) | 88.6k sessions, 889k messages; 4.4% (39k) name or picture a cat |
| cards | Catabase (`catabase/catabase_lines.jsonl`) | 179 cats, 4,420 words |

BigKahuna read stage 0 once, stage 1 once (twice after tonight's run) and the server text about 6-10 times.

## Proposed stages

**Stage 0, basic English (~2.5-3B tokens).** Mix styles instead of more of one kind:
- Keep the current 1.3B synthetic set.
- **BabyLM 100M** (~100M words): spoken transcripts, movie subtitles, child-directed speech, children's
  stories, Simple Wikipedia. Built for teaching small models plain English; lots of real speech.
- **TinyStories** (~470M tokens): very simple short stories, written by GPT-3.5/4. Synthetic, so it gets the
  same AI-talk filter as Cosmopedia.
- **FineWeb-Edu** slice (~1B tokens from its 10B sample; ODC-By license): real human web text, filtered for
  educational quality. More formal than chat, but real writing.
- If more is needed: more Cosmopedia v2 shards (102 unused; the cleaner already handles them).

**Stage 1, chat (~2B tokens).** Discord-Dialogues is fully used, so more chat means repeats or a new source:
- Repeats: research finds repeated text is nearly as good as new for about 4 passes, then drops off.
  Tonight's second pass tests that here; if reply-pick goes up, 3-4 passes are justified.
- Fresh option: **OpenSubtitles English** (movie/TV dialogue from OPUS). Real, short, back-and-forth lines.
  Needs dedupe and the sex-talk filter; exact English size not confirmed yet.
- Not recommended: **Discord Unveiled** (2B scraped Discord messages, 2025). It was collected against
  Discord's terms and drew privacy criticism. Reddit dumps: license changed and heavy NSFW cleanup.
- Proposal: Discord-Dialogues x3 plus ~0.5B of subtitles, or x4 if you'd rather skip subtitles.

**Stage 2, server.** Same real member text, same 25% public replay, plus Catabase cards:
- A cat's card goes before real chat windows that mention it, with the card as context only (the model is
  never trained to write card text). Already built: `lm_train.py --catabase-cards --card-rate`.
- Human Catabase only. `catabase_draft` (LLM-written, ~15 of 179 rows spot-checked) only after AJ reviews it.
- Known issue: cat names that are everyday words ("stop", "butter", "rubber", "stove") make false matches.
  Fix in `cat_mentions` before card training (e.g. require a capital letter or nearby cat context).

## Decision (AJ, 2026-11-21 late)

- BigKahuna's second pass (`big2_syn2_ccc`, reply-pick 55.7% vs 53.2%) is the current BigKahuna. No control run
  to separate "second public pass" from "longer server stage".
- MuonKahuna passes per dataset (AJ, after seeing the cost of 4 everywhere: ~110 units vs ~105 on hand):
  synthetic set (smol-smoltalk + Cosmopedia, ~1.3B tokens) **2 passes**; real stage 0 text (BabyLM,
  TinyStories, FineWeb-Edu, ~1.8B) **4 passes**; public Discord chat (~0.49B) **4 passes**. The server and
  group chat stage stays as before.
- Size: ~2.6B + ~7.2B + ~2B = ~11.8B tokens. At Muon batch 128 (323k tokens/s on the A100) ~10 h, ~90 units.
- Build note: `stage0/corpus_all` gets the real stage 0 text twice (two shuffles, separate ids) and the synthetic
  set once (`lm_stage0_corpus.py --merge-only --stage0-copies 2`); training stage 0 for 2 epochs of that gives
  synthetic 2 passes and the real text 4.

## Model and compute

- Shape: keep 640x10 (54M), or go a little bigger. AJ doesn't need a powerful model, so 54M is fine.
- Muon (`--optimizer muon`) + `--compile`. Compile measured 0.029 s/update on the A100 (was 0.049).
- Size of the job at batch 32: ~5B tokens is ~600k updates, ~5 hours on the A100, ~45 compute units at
  8.9/hour. AJ bought 100 more units on 2026-11-21.
- Batch test (A100, see handoff): with AdamW the GPU is already ~93% busy at batch 32; batch 256 reads only
  1.34x more text per second and learned less per token in a short run. Memory sits mostly unused, but the
  compute isn't. Muon's per-update step was slow (2.2x AdamW at batch 32); it is now batched, recheck pending.

## Production: answering cat questions from the card

The bot looks the facts up before the model answers (retrieval):
1. **Find the cat.** `tomcat/aliases.py` already resolves names, nicknames (hardcoded list plus the
   Catabase nickname column) and typos (fuzzy match). Use it first. For "he"/"that cat", use the last cat
   named in the conversation (same rule as the trainer's `cats_before`). Log misses so new nicknames get
   added to the Catabase. The model itself is weak at this today: on the Catabase rank test, chat models
   ranked the right cat ~23-27 of ~71.
2. **Fetch the card.** `cat_query`/`catsheets` already read the Catabase; `card_text()` turns a row into a card.
3. **Answer with the card in the prompt.** Card-trained, the model repeats what the card says in the
   conversation's context. For "what does X look like", the bot can also attach a gallery photo.
4. **No cat found:** answer without a card, so it doesn't make up facts.
