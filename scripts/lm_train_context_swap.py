"""Continue our full-window CCC checkpoint with a same-channel context-swap hinge.

Every real reply row gets one negative twin: the same reply target placed after
the conversation of a different reply from the same channel. A hinge asks the
true conversation to make the target at least `--swap-margin` nats per token
more likely than the swapped one. With `--swap-weight 0` no negative rows are
built (the control); the conversation, dense and reply draws are identical
across arms because the swap partners use their own random stream.
"""
from __future__ import annotations

import argparse
import collections
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

import lm_exact_replies as exact
import lm_sample
import lm_train as lm
from lm_tokenizer import Tokenizer

PARAMETERS = 2_857_597
SWAP = "swap"


def swap_hinge(token_losses, targets, pairs, margin):
    """Mean hinge on (swapped - true) mean target loss, one term per reply.

    `token_losses` and `targets` have shape (rows, positions); `targets` holds
    -100 at unsupervised positions. Each pair is
    (reply_row, first_label_position, target_length, swap_row): the true loss is
    averaged over the reply's target labels, the swapped loss over the
    supervised labels of its negative row (which are only the target labels).
    """
    if not pairs:
        return token_losses.new_zeros(()), 0.0
    gaps = []
    for reply_row, first, length, swap_row in pairs:
        true = token_losses[reply_row, first:first + length].mean()
        supervised = targets[swap_row].ne(-100)
        swapped = token_losses[swap_row][supervised].mean()
        gaps.append(swapped - true)
    gap = torch.stack(gaps)
    loss = F.relu(margin - gap).mean()
    return loss, float(gap.detach().mean())


class SwapPartners:
    """Draws a reply from the same channel but another conversation, from its own RNG."""

    def __init__(self, replies, rng):
        self.replies, self.rng = replies, rng
        self.channel = [replies.cache.channels[ref.session] for ref in replies.references]
        self.by_channel = collections.defaultdict(list)
        for i, channel in enumerate(self.channel):
            self.by_channel[channel].append(i)

    def draw(self, index):
        session = self.replies.references[index].session
        pool = self.by_channel[self.channel[index]]
        for _ in range(20):
            j = pool[self.rng.randrange(len(pool))]
            if self.replies.references[j].session != session:
                return j
        # The channel has no other conversation (or only unlucky draws): any other conversation.
        for _ in range(100_000):
            j = self.rng.randrange(len(self.replies.references))
            if self.replies.references[j].session != session:
                return j
        raise RuntimeError("No reply from a different conversation exists")


def training_batch(regular, dense, replies, rng, partners, counts, swap_weight, tokenizer, device):
    rows, groups, ignore, reply_rows = [], [], [], []
    for name, count in counts.items():
        for _ in range(count):
            if name == "reply":
                index = rng.randrange(len(replies.references))
                ex = replies.example(replies.references[index])
                reply_rows.append((len(rows), index, ex))
                row = ex["prefix"] + ex["target"]
            else:
                row = next(regular if name == "conversation" else dense)
            rows.append(row)
            groups.append(name)
            ignore.append([])
    pairs = []
    if swap_weight:
        for reply_row, index, ex in reply_rows:
            other = replies.example(replies.references[partners.draw(index)])
            pairs.append((reply_row, len(ex["prefix"]) - 1, len(ex["target"]), len(rows)))
            rows.append(other["prefix"] + ex["target"])
            groups.append(SWAP)
            # Only the reply's target positions are supervised in the negative row.
            ignore.append(range(1, len(other["prefix"])))
    x, y = lm.make_batch(rows, tokenizer.id["<pad>"], device, ignore)
    raw = {name: sum(len(row) - 1 for row, group in zip(rows, groups) if group == name)
           for name in counts}
    return x, y, groups, raw, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--initial-checkpoint", type=Path, required=True)
    ap.add_argument("--base-tokenizer", type=Path, default=lm.PRIVATE / "corpus/tokenizer_4000.json")
    ap.add_argument("--source", type=Path, default=lm.PRIVATE / "corpus_with_reply_ids/sessions.jsonl")
    ap.add_argument("--pairs", type=Path, default=lm.PRIVATE / "reply_pairs_v1")
    ap.add_argument("--artifacts", type=Path, default=lm.PRIVATE / "exact_replies_v1")
    ap.add_argument("--dense-lines", type=Path, default=lm.PRIVATE / "corpus/cat_lines_train.jsonl")
    ap.add_argument("--output", type=Path, required=True)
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
    ap.add_argument("--swap-weight", type=float, default=0.5)
    ap.add_argument("--swap-margin", type=float, default=0.5, help="nats per target token")
    ap.add_argument("--response-reserve", type=int, default=128)
    ap.add_argument("--panel-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()
    private = lm.PRIVATE.resolve()
    for name in ("initial_checkpoint", "base_tokenizer", "source", "pairs", "artifacts", "dense_lines", "output"):
        if not getattr(args, name).resolve().is_relative_to(private):
            ap.error(f"{name} must be inside cache/tomcat_lm")
    if min(args.steps, args.conversation_rows, args.dense_rows, args.reply_rows, args.panel_size) < 1:
        ap.error("steps, all stream row counts and panel size must be positive")
    if args.warmup_steps < 0 or args.decay_steps <= args.warmup_steps:
        ap.error("invalid warmup/decay settings")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        ap.error("learning rate must be finite and positive")
    if not (0 < args.dense_loss_fraction < 1 and 0 < args.reply_loss_fraction < 1
            and args.dense_loss_fraction + args.reply_loss_fraction < 1):
        ap.error("dense/reply loss fractions must be positive and sum to less than one")
    if not (math.isfinite(args.swap_weight) and args.swap_weight >= 0):
        ap.error("swap weight must be finite and non-negative")
    if not (math.isfinite(args.swap_margin) and args.swap_margin >= 0):
        ap.error("swap margin must be finite and non-negative")
    if args.output.exists() and any(args.output.iterdir()):
        ap.error("choose a new output directory")
    torch.set_num_threads(2)

    saved = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
    untied = saved.get("output_embeddings") == "untied"
    data = exact.prepare_data(args.source, args.pairs, args.base_tokenizer, args.artifacts,
        saved["config"]["max_length"], args.response_reserve, args.panel_size)
    tokenizer = data["tokenizer"]
    model, initial_step = lm_sample.load_model(args.initial_checkpoint, tokenizer, torch.device("cpu"))
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != PARAMETERS:
        raise RuntimeError(f"Expected {PARAMETERS} parameters, found {parameters}")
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
                "seed": args.seed, "objective": "full-window", "rows": counts, "loss_weights": weights,
                "learning_rate": args.learning_rate, "schedule": args.lr_schedule,
                "warmup_steps": args.warmup_steps, "decay_steps": args.decay_steps,
                "swap_weight": args.swap_weight, "swap_margin": args.swap_margin,
                "bf16": args.bf16, "device": args.device, "reply_format": fmt,
                "tokenizer_path": str(data["tokenizer_path"].resolve())}
    device = torch.device(args.device)
    model.to(device)
    rngs = [random.Random(args.seed + i) for i in range(4)]
    regular = lm.SessionSampler(args.source, data["index"], tokenizer, model.cfg.max_length,
        rngs[0], rngs[1], 0.2, cache=data["caches"]["train"], cat_tags=False)
    dense = lm.DenseSampler(args.dense_lines, tokenizer, model.cfg.max_length,
                            data["validation_days"], rngs[2])
    partners = SwapPartners(data["datasets"]["train"], random.Random(args.seed + 10))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    step = 0
    raw_totals = dict.fromkeys(counts, 0)
    supervised = dict.fromkeys(counts, 0)
    history = []
    metadata = {"reply_format": fmt, "tokenizer_path": settings["tokenizer_path"],
                "input_sha256": hashes, "output_embeddings": "untied" if untied else "tied",
                "pad_id": tokenizer.id["<pad>"]}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    initial = exact.score_panel(model, data["datasets"]["val"], data["panel"], device)
    (args.output / "reply_validation_initial.json").write_text(json.dumps(initial, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "ready", "parameters": parameters, "initial_step": initial_step,
        "swap_weight": args.swap_weight, "swap_margin": args.swap_margin,
        "eligible_replies": {s: len(d.references) for s, d in data["datasets"].items()},
        "excluded_replies": {s: dict(d.excluded) for s, d in data["datasets"].items()},
        "panel_events": len(data["panel"]), "loss_weights": weights}), flush=True)
    start = time.monotonic()

    def save_model():
        lm.save_checkpoint(args.output / "model.pt", {**metadata, "config": asdict(model.cfg),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": step})

    while step < args.steps:
        x, y, groups, raw, pairs = training_batch(regular, dense, data["datasets"]["train"], rngs[3],
            partners, counts, args.swap_weight, tokenizer, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
            logits = model(x)
        loss, detail = exact.stream_loss(logits, y, groups, weights)
        total, swap_loss, swap_gap = loss, None, None
        if args.swap_weight:
            token_losses = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(),
                                           ignore_index=-100, reduction="none").view_as(y)
            hinge, swap_gap = swap_hinge(token_losses, y, pairs, args.swap_margin)
            swap_loss = float(hinge.detach())
            total = loss + args.swap_weight * hinge
        if not torch.isfinite(total):
            raise RuntimeError("Nonfinite loss")
        total.backward()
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
            event = {"step": step, "train_loss": float(total.detach()), "stream_loss": float(loss.detach()),
                     "swap_loss": swap_loss, "swap_gap": swap_gap, "learning_rate": rate,
                     "seconds": time.monotonic() - start,
                     "raw_target_tokens": dict(raw_totals), "supervised_target_tokens": dict(supervised),
                     "streams": detail}
            history.append(event)
            print(json.dumps(event), flush=True)
    save_model()
    duration = time.monotonic() - start
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise RuntimeError("Parameter count changed during training")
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
        "training_seconds": duration, "objective": "full-window", "initial_step": initial_step,
        "seed": args.seed, "batch_size": sum(counts.values()), "device": args.device,
        "bf16": args.bf16, "loss_weights": weights, "raw_target_tokens": raw_totals,
        "supervised_target_tokens": supervised, "swap_weight": args.swap_weight,
        "swap_margin": args.swap_margin, "swap_rows_per_step": counts["reply"] if args.swap_weight else 0,
        "byte_validation": byte_validation,
        "reply_validation": {k: v for k, v in reply_validation.items() if k != "events"},
        "input_sha256": hashes,
        "limitations": ["Experimental continuation of our own checkpoint, not teacher distillation.",
            "Swap arms add negative rows that are not counted in the stream loss fractions; supervised reply counts are the real replies only.",
            "Fixed stream loss fractions specify objective weights, not exact gradient norms.",
            "No claim of sentence meaning extraction or improved coherence follows from token loss alone.",
            "Existing validation is reused; newest test and cat quiz are not used for selection."]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "complete", **report}), flush=True)


if __name__ == "__main__":
    main()
