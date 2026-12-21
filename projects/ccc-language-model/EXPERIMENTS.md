# Experiment index

## Active full-history conversational model

- Code: [exact-reply sampler](../../scripts/lm_exact_replies.py),
  [joint trainer](../../scripts/lm_train_exact_replies.py), and
  [paired evaluation and private review](../../scripts/lm_eval_exact_replies.py).

The remaining entries preserve earlier generation and parsing research.

The handoff in [HANDOFF.md](HANDOFF.md) states what is currently known and what
is safe to conclude. Detailed reports below preserve historical experiment
status; an older note saying a holdout has not been used may have been true at
the time but superseded by later research.

## Generative foundation

- [Generative pilot and modern architecture](../../docs/research/ccc_generative_pilot.md):
  CCC-only next-token pretraining, 1.24M vs 4.65M, context ablations, longer
  training, emoji, per-period validation and local CPU timings.
- [Aggregate causal reports](../../docs/research/ccc_pretraining/causal_pilot/):
  numeric-only metrics, including the 8,000-step follow-up and KV benchmark.
- [Tiny 2.1 comparison](../../docs/research/tiny21_comparison.md): the supplied
  DOS reference, differences in data and model, and unverified author claims.
- Code: [pretraining](../../scripts/pretrain_ccc_causal.py),
  [evaluation](../../scripts/evaluate_ccc_causal.py),
  [tokenization](../../scripts/feeding_domain_model.py),
  [custom emoji](../../scripts/ccc_emoji_tokenizer.py),
  [emoji tokenizer training](../../scripts/train_ccc_emoji_tokenizer.py),
  [KV cache](../../scripts/ccc_causal_cached.py),
  [private sampling](../../scripts/sample_ccc_causal.py),
  [CPU benchmark](../../scripts/benchmark_ccc_causal.py), and
  [interactive demo](../../scripts/ccc_autocomplete_demo.py).

## Feeding parsing

- [Feeding draft-panel and router comparison](../../docs/research/ccc_feeding_research_round4.md).
- [Recurrent model size and actual CCC pretraining](../../docs/research/ccc_model_scaling_pretraining.md).
- [Architecture and denoising round](../../docs/research/ccc_language_round2.md).
- [Earlier corpus and pretraining research](../../docs/research/ccc_domain_pretraining.md).
- [Annotation protocol](../../docs/research/feeding_annotation_protocol.md) and
  [downstream task design](../../docs/research/ccc_downstream_tasks.md).
- Code: [classifier experiments](../../scripts/compare_feeding_architectures.py),
  [classifier backbones](../../scripts/feeding_architecture_models.py),
  [recurrent MLM](../../scripts/pretrain_feeding_gru.py),
  [draft panel validation](../../scripts/prepare_reviewed_feeding_panels.py),
  [reviewed-panel evaluation](../../scripts/evaluate_reviewed_feeding.py), and
  [offline router audit](../../scripts/audit_feeding_parser.py).

## Synthetic supervision

The small Luna-authored generative training experiment and derived checkpoints
are on hold. Read [provenance and hold](../../docs/research/ccc_synthetic_pilot_hold.md)
before touching its local artifacts. Code remains for future appropriately
sourced research: [fine-tuning](../../scripts/finetune_ccc_synthetic.py) and
[blind review preparation](../../scripts/prepare_synthetic_blind_review.py).
The script refuses datasets with a `RESEARCH_HOLD.txt` marker.

## Example training recipes

These commands run locally, do not change the bot, and require the already
prepared private corpus and matching tokenizer. The training default is CUDA;
the original runs used a local NVIDIA RTX 4050 laptop GPU. They are not required
to run the CPU demo. Pick **new** output directory names; these scripts may
overwrite files in an existing output directory. The checkpoint is selected on
reused June validation, so it is not a fresh blind result.

```powershell
# CCC-only modern causal model; use a new output name for each run.
.\.venv\Scripts\python.exe scripts\pretrain_ccc_causal.py --steps 8000 --training-context nearby --variant modern --output cache\feeding_language\my_new_ccc_run

# Emoji-aware research model, prioritizing emoji-bearing messages and
# training an unknown-emoji fallback; this is not a production parser.
.\.venv\Scripts\python.exe scripts\pretrain_ccc_causal.py --corpus cache\feeding_language\ccc_corpus_emoji --tokenizer cache\feeding_language\ccc_emoji_tokenizer\tokenizer.json --steps 2500 --variant modern --emoji-fraction 0.1 --emoji-unknown-dropout 0.05 --output cache\feeding_language\my_new_emoji_run
```

The two corpora/tokenizers differ; per-token losses across them are not directly
comparable. Compare on common examples, bytes and meaningful downstream labels.
No training command above automatically creates a fresh held-out test period.
