# CCC Language Model

An offline research project for a small language model that learns CCC's
vocabulary, knowledge and conversational style from scratch. The active goal
is plausible, coherent replies in context at the current 2.86M parameter count.
It is **not connected to the production bot**. Earlier experiments also study reliable feeding
parsing: distinguishing completed reports from plans, negation and questions.

## Start here

See the [experiment index](EXPERIMENTS.md) for the conversational model.
Detailed training notes, chat samples and model weights stay local.
The demo requires a prepared local checkpoint.

1. Read the [earlier pilot handoff](HANDOFF.md) for the earlier generation and
   feeding-parser experiments. For current conversational work, start above.
2. Try the current local autocomplete by double-clicking [demo.cmd](demo.cmd),
   or run this from the repository root in PowerShell:

   ```powershell
   .\.venv\Scripts\python.exe scripts\ccc_autocomplete_demo.py
   ```

   Type the beginning of a sentence and press Enter. Type `/quit` to leave.
   The model is an early experiment; its completions are often incoherent.
3. For the full evidence, see the [generative research](../../docs/research/ccc_generative_pilot.md),
   [feeding evaluation](../../docs/research/ccc_feeding_research_round4.md), and
   [downstream task design](../../docs/research/ccc_downstream_tasks.md).

## Project map

| Location | Contents |
| --- | --- |
| [HANDOFF.md](HANDOFF.md) | Historical pilot and feeding-parser handoff. |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Research code and result index. |
| [DATA.md](DATA.md) | Corpus, split, privacy, emoji, and provenance details. |
| [scripts/](../../scripts/) | Canonical training, evaluation, tokenizer, and demo code. |
| [docs/research/](../../docs/research/) | Detailed reports and aggregate-only results. |
| `cache/feeding_language/` | Private local logs, corpora, labels, model weights, and generated samples; Git-ignored. |

The scripts and detailed reports remain in their existing locations so their
imports, reproducibility commands, and links continue to work. This directory
is the single navigation and handoff point for the project, not another copy of
the data or weights. The local model files and Python environment are ignored by
Git, so cloning the repository alone does not reproduce the demo.
