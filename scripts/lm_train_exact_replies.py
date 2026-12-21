"""Continue our own CCC checkpoint with source-linked, explicitly targeted replies.

All three streams share one model. Each stream gets a fixed fraction of loss,
so short cat excerpts retain their intended contribution at longer contexts.
The full-window control and response-only arm draw identical windows at a
fixed step budget. Their supervised token counts differ and are reported.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import time

import torch

import lm_exact_replies as exact
import lm_train as lm
from lm_tokenizer import Tokenizer


def initialize(checkpoint, base_path, tokenizer, seed):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    settings = saved.get("run_settings", {})
    config = settings.get("config", saved.get("config"))
    hashes = settings.get("input_sha256", saved.get("input_sha256", {}))
    if hashes.get("tokenizer") != lm.sha256_file(base_path):
        raise ValueError("Initial checkpoint does not match the original tokenizer")
    if config["vocab_size"] != len(tokenizer.vocab) - 1:
        raise ValueError("Only the reply-target token may extend the checkpoint vocabulary")
    untied = settings.get("untied", saved.get("output_embeddings") == "untied")
    cfg = replace(lm.pilot.CausalConfig(**config), vocab_size=len(tokenizer.vocab))
    torch.manual_seed(seed)
    model = lm.build_model(cfg, tokenizer.id["<pad>"], untied)
    state = model.state_dict()
    for name, value in saved["state_dict"].items():
        if name in {"token.weight", "output.weight", "bias"}:
            state[name][:len(value)].copy_(value)
        else:
            state[name].copy_(value)
    model.load_state_dict(state)
    return model, untied, saved.get("step")


def training_batch(regular, dense, replies, rng, counts, objective, tokenizer, device):
    rows, groups, ignore = [], [], []
    for name, count in counts.items():
        for _ in range(count):
            if name == "reply":
                ex = replies.sample(rng)
                row = ex["prefix"] + ex["target"]
                masked = range(1, len(ex["prefix"])) if objective == "response" else []
            else:
                row = next(regular if name == "conversation" else dense)
                masked = []
            rows.append(row)
            groups.append(name)
            ignore.append(masked)
    x, y = lm.make_batch(rows, tokenizer.id["<pad>"], device, ignore)
    raw = {name: sum(len(row) - 1 for row, group in zip(rows, groups) if group == name)
           for name in counts}
    return x, y, groups, raw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--initial-checkpoint", type=Path, required=True)
    ap.add_argument("--base-tokenizer", type=Path, default=lm.PRIVATE / "corpus/tokenizer_4000.json")
    ap.add_argument("--source", type=Path, default=lm.PRIVATE / "corpus_with_reply_ids/sessions.jsonl")
    ap.add_argument("--pairs", type=Path, default=lm.PRIVATE / "reply_pairs_v1")
    ap.add_argument("--artifacts", type=Path, default=lm.PRIVATE / "exact_replies_v1")
    ap.add_argument("--dense-lines", type=Path, default=lm.PRIVATE / "corpus/cat_lines_train.jsonl")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--objective", choices=("response", "full-window"), default="response")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--learning-rate", type=float, default=0.0001)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--decay-steps", type=int, default=4000)
    ap.add_argument("--conversation-rows", type=int, default=8)
    ap.add_argument("--dense-rows", type=int, default=2)
    ap.add_argument("--reply-rows", type=int, default=4)
    ap.add_argument("--dense-loss-fraction", type=float, default=0.05)
    ap.add_argument("--reply-loss-fraction", type=float, default=0.20)
    ap.add_argument("--response-reserve", type=int, default=128)
    ap.add_argument("--panel-size", type=int, default=64)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    private = lm.PRIVATE.resolve()
    for name in ("initial_checkpoint", "base_tokenizer", "source", "pairs", "artifacts", "dense_lines", "output"):
        if not getattr(args, name).resolve().is_relative_to(private):
            ap.error(f"{name} must be inside cache/tomcat_lm")
    if min(args.steps, args.conversation_rows, args.dense_rows, args.reply_rows, args.panel_size) < 1:
        ap.error("steps, all stream row counts and panel size must be positive")
    if args.checkpoint_every < 0 or args.warmup_steps < 0 or args.decay_steps <= args.warmup_steps:
        ap.error("invalid checkpoint/warmup/decay settings")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        ap.error("learning rate must be finite and positive")
    if not (0 < args.dense_loss_fraction < 1 and 0 < args.reply_loss_fraction < 1
            and args.dense_loss_fraction + args.reply_loss_fraction < 1):
        ap.error("dense/reply loss fractions must be positive and sum to less than one")
    if args.output.exists() and not args.resume and any(args.output.iterdir()):
        ap.error("choose a new output directory, or --resume")
    if args.resume and not (args.output / "checkpoint.pt").is_file():
        ap.error("resume requires checkpoint.pt")
    torch.set_num_threads(2)
    base = Tokenizer.load(args.base_tokenizer)
    tokenizer = exact.extended_tokenizer(base)
    model, untied, initial_step = initialize(args.initial_checkpoint, args.base_tokenizer, tokenizer, args.seed)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters >= 10_000_000:
        ap.error("model including the target marker must remain below 10M parameters")
    data = exact.prepare_data(args.source, args.pairs, args.base_tokenizer, args.artifacts,
        model.cfg.max_length, args.response_reserve, args.panel_size)
    tokenizer = data["tokenizer"]
    paths = {"initial_checkpoint": args.initial_checkpoint, "base_tokenizer": args.base_tokenizer,
             "tokenizer": data["tokenizer_path"], "sessions": args.source, "dense_lines": args.dense_lines,
             "reply_pairs_train": args.pairs / "train.jsonl", "reply_pairs_val": args.pairs / "val.jsonl",
             "reply_manifest": args.pairs / "manifest.json", "panel": data["panel_path"],
             "trainer_code": Path(__file__), "exact_reply_code": Path(exact.__file__),
             "base_trainer_code": Path(lm.__file__), "model_code": Path(lm.pilot.__file__),
             "tokenizer_code": Path(__file__).with_name("lm_tokenizer.py")}
    hashes = {name: lm.sha256_file(path) for name, path in paths.items()}
    counts = {"conversation": args.conversation_rows, "dense": args.dense_rows, "reply": args.reply_rows}
    weights = {"conversation": 1 - args.dense_loss_fraction - args.reply_loss_fraction,
               "dense": args.dense_loss_fraction, "reply": args.reply_loss_fraction}
    fmt = {"version": exact.FORMAT_VERSION, "marker": exact.TARGET, "response_reserve": args.response_reserve}
    settings = {"config": asdict(model.cfg), "untied": untied, "input_sha256": hashes,
                "seed": args.seed, "objective": args.objective, "rows": counts, "loss_weights": weights,
                "learning_rate": args.learning_rate, "schedule": args.lr_schedule,
                "warmup_steps": args.warmup_steps, "decay_steps": args.decay_steps,
                "bf16": args.bf16, "device": args.device, "reply_format": fmt,
                "tokenizer_path": str(data["tokenizer_path"].resolve())}
    device = torch.device(args.device)
    model.to(device)
    rngs = [random.Random(args.seed + i) for i in range(4)]
    regular = lm.SessionSampler(args.source, data["index"], tokenizer, model.cfg.max_length,
        rngs[0], rngs[1], 0.2, cache=data["caches"]["train"], cat_tags=False)
    dense = lm.DenseSampler(args.dense_lines, tokenizer, model.cfg.max_length,
                            data["validation_days"], rngs[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    step, elapsed = 0, 0.0
    raw_totals = dict.fromkeys(counts, 0)
    supervised = dict.fromkeys(counts, 0)
    history = []
    if args.resume:
        saved = torch.load(args.output / "checkpoint.pt", map_location="cpu", weights_only=False)
        if saved["run_settings"] != settings:
            ap.error("resume settings or input hashes changed")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        step, elapsed = saved["step"], saved["elapsed"]
        raw_totals, supervised, history = saved["raw_tokens"], saved["supervised_tokens"], saved["history"]
        for rng, state in zip(rngs, saved["python_rng"]):
            rng.setstate(state)
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {"reply_format": fmt, "tokenizer_path": settings["tokenizer_path"],
                "input_sha256": hashes, "output_embeddings": "untied" if untied else "tied",
                "pad_id": tokenizer.id["<pad>"]}
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    if not args.resume:
        initial = exact.score_panel(model, data["datasets"]["val"], data["panel"], device)
        (args.output / "reply_validation_initial.json").write_text(json.dumps(initial, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "ready", "parameters": parameters, "objective": args.objective,
        "initial_step": initial_step, "resumed_at_step": step,
        "eligible_replies": {s: len(d.references) for s, d in data["datasets"].items()},
        "excluded_replies": {s: dict(d.excluded) for s, d in data["datasets"].items()},
        "panel_events": len(data["panel"]), "loss_weights": weights}), flush=True)
    start = time.monotonic()

    def save():
        duration = elapsed + time.monotonic() - start
        lm.save_checkpoint(args.output / "checkpoint.pt", {**metadata,
            "run_settings": settings, "step": step, "elapsed": duration,
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "python_rng": [rng.getstate() for rng in rngs], "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "raw_tokens": raw_totals, "supervised_tokens": supervised, "history": history})
        lm.save_checkpoint(args.output / "model.pt", {**metadata, "config": asdict(model.cfg),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": step})

    while step < args.steps:
        x, y, groups, raw = training_batch(regular, dense, data["datasets"]["train"], rngs[3],
                                          counts, args.objective, tokenizer, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
            logits = model(x)
        loss, detail = exact.stream_loss(logits, y, groups, weights)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        rate = lm.learning_rate_for_step(args.learning_rate, step + 1, args.warmup_steps,
                                         args.lr_schedule, args.decay_steps)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.step()
        step += 1
        for name in counts:
            raw_totals[name] += raw[name]
            supervised[name] += detail[name]["targets"]
        if step == 1 or step % 100 == 0:
            event = {"step": step, "train_loss": float(loss.detach()), "learning_rate": rate,
                     "seconds": elapsed + time.monotonic() - start,
                     "raw_target_tokens": dict(raw_totals), "supervised_target_tokens": dict(supervised),
                     "streams": detail}
            history.append(event)
            print(json.dumps(event), flush=True)
        if args.checkpoint_every and step % args.checkpoint_every == 0:
            save()
    save()
    duration = elapsed + time.monotonic() - start
    reply_validation = exact.score_panel(model, data["datasets"]["val"], data["panel"], device)
    (args.output / "reply_validation.json").write_text(json.dumps(reply_validation, indent=2) + "\n", encoding="utf-8")
    selected = lm.validation_index(data["index"], 64, "spread")
    others = [Tokenizer.load(args.base_tokenizer)]
    for pieces in (2000, 6000):
        path = args.base_tokenizer.with_name(f"tokenizer_{pieces}.json")
        if path.exists():
            others.append(Tokenizer.load(path))
    byte_validation = lm.evaluate_text_bytes(model, args.source, selected, tokenizer, others,
                                             device, model.cfg.max_length, 64)
    changed = [name for name, path in paths.items() if lm.sha256_file(path) != hashes[name]]
    if changed:
        raise RuntimeError("Inputs changed while training: " + ", ".join(changed))
    report = {"parameters": parameters, "config": asdict(model.cfg), "steps": step,
        "training_seconds": duration, "objective": args.objective, "initial_step": initial_step,
        "seed": args.seed, "batch_size": sum(counts.values()), "device": args.device,
        "bf16": args.bf16, "loss_weights": weights, "raw_target_tokens": raw_totals,
        "supervised_target_tokens": supervised, "byte_validation": byte_validation,
        "reply_validation": {k: v for k, v in reply_validation.items() if k != "events"},
        "input_sha256": hashes,
        "limitations": ["Experimental continuation of our own checkpoint, not teacher distillation.",
            "Control and response arms match sampled windows/compute shape; supervised target counts differ.",
            "Fixed stream loss fractions specify objective weights, not exact gradient norms.",
            "No claim of sentence meaning extraction or improved coherence follows from token loss alone.",
            "Existing validation is reused; newest test and cat quiz are not used for selection."]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "complete", **report}), flush=True)


if __name__ == "__main__":
    main()
