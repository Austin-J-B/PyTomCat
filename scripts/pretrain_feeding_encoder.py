"""Domain-only masked-token pretraining pilot. Does not train an action parser.

Tokenizer and weights see train.jsonl only; validation uses fixed corruption.
Test data is not loaded. Checkpoints/private tokenizer stay in ignored cache.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from feeding_domain_model import BASE_VOCAB, CLS, MASK, PAD, SEP, Config, DomainBPE, FeedingEncoder

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def chunks(rows, tokenizer, length):
    result = []
    for row in rows:
        tokens = tokenizer.encode(row["text"])
        for start in range(0, len(tokens), length - 2):
            result.append([CLS] + tokens[start:start + length - 2] + [SEP])
    return result


def tensor_batch(sequences, device):
    ids = torch.full((len(sequences), max(map(len, sequences))), PAD, dtype=torch.long)
    for index, seq in enumerate(sequences):
        ids[index, :len(seq)] = torch.tensor(seq)
    return ids.to(device)


def corrupt(ids, vocab_size, generator):
    eligible = ids.ne(PAD) & ids.ne(CLS) & ids.ne(SEP)
    draws = torch.rand(ids.shape, generator=generator)
    selected = draws.lt(.15) & eligible
    for index in range(len(ids)):
        if not selected[index].any():
            positions = eligible[index].nonzero().flatten()
            if len(positions):
                selected[index, positions[torch.randint(len(positions), (1,), generator=generator)]] = True
    labels = ids.clone()
    labels[~selected] = -100
    corrupted = ids.clone()
    method = torch.rand(ids.shape, generator=generator)
    corrupted[selected & method.lt(.8)] = MASK
    random_ids = torch.randint(vocab_size, ids.shape, generator=generator)
    # Random replacements are content IDs, not PAD/CLS/SEP/MASK.
    random_ids[(random_ids >= PAD) & (random_ids < BASE_VOCAB)] = 32
    replace = selected & method.ge(.8) & method.lt(.9)
    corrupted[replace] = random_ids[replace]
    return corrupted, labels


def variable_mask(ids, generator):
    """Truncated uniform-noise denoising ablation, not full MDLM training.

    No forced target is added to empty-mask rows: doing so biases the 1/t
    estimator on short messages. Such rows contribute zero to the batch loss.
    """
    eligible = ids.ne(PAD) & ids.ne(CLS) & ids.ne(SEP)
    rates = .05 + .9 * torch.rand((len(ids), 1), generator=generator)
    selected = torch.rand(ids.shape, generator=generator).lt(rates) & eligible
    labels = ids.clone()
    labels[~selected] = -100
    noisy = ids.clone()
    noisy[selected] = MASK
    return noisy, labels, rates.squeeze(1), eligible.sum(1)


@torch.inference_mode()
def evaluate(model, data, device):
    model.eval()
    gen = torch.Generator().manual_seed(90210)
    losses, correct, total = 0.0, 0, 0
    for start in range(0, len(data), 32):
        ids = tensor_batch(data[start:start+32], "cpu")
        noisy, labels = corrupt(ids, model.cfg.vocab_size, gen)
        noisy, labels = noisy.to(device), labels.to(device)
        logits = model.mlm(noisy)
        count = labels.ne(-100).sum().item()
        losses += F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum").item()
        correct += ((logits.argmax(-1) == labels) & labels.ne(-100)).sum().item()
        total += count
    return {"masked_token_cross_entropy": losses / total,
            "masked_token_accuracy": correct / total, "masked_tokens": total}


def unigram_baseline(train, validation, vocab_size):
    counts = torch.ones(vocab_size)  # Add-one smoothing fitted only on training.
    for seq in train:
        for token in seq[1:-1]:
            counts[token] += 1
    log_prob = (counts / counts.sum()).log()
    gen = torch.Generator().manual_seed(90210)
    total, loss, correct = 0, 0.0, 0
    for start in range(0, len(validation), 32):
        ids = tensor_batch(validation[start:start+32], "cpu")
        _, labels = corrupt(ids, vocab_size, gen)
        targets = labels[labels.ne(-100)]
        total += len(targets)
        loss -= log_prob[targets].sum().item()
        correct += targets.eq(counts.argmax()).sum().item()
    return {"masked_token_cross_entropy": loss / total, "masked_token_accuracy": correct / total,
            "masked_tokens": total, "fit": "add-one smoothed training-token frequencies"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "cache/feeding_language/corpus")
    parser.add_argument("--output", type=Path, default=ROOT / "cache/feeding_language/pretrain_pilot")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--validation-limit", type=int, default=0,
                        help="Fixed seed subset for larger corpora; 0 uses the full validation split")
    parser.add_argument("--objective", choices=["mlm", "variable-mask"], default="mlm")
    parser.add_argument("--tokenizer", type=Path, help="Reuse the already fitted train-only tokenizer for objective ablations")
    args = parser.parse_args()
    if args.length < 4 or args.length > 256 or args.steps < 1:
        parser.error("length must be 4..256 and steps positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    random.seed(42)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    train_rows, val_rows = load(args.corpus / "train.jsonl"), load(args.corpus / "validation.jsonl")
    total_val_rows = len(val_rows)
    if args.validation_limit > 0 and len(val_rows) > args.validation_limit:
        val_rows = random.Random(771).sample(val_rows, args.validation_limit)
    train_hashes = {r["text_sha256"] for r in train_rows}
    if train_hashes & {r["text_sha256"] for r in val_rows}:
        raise ValueError("Train/validation exact-text overlap")
    tokenizer = DomainBPE.load(args.tokenizer) if args.tokenizer else DomainBPE.train([r["text"] for r in train_rows], vocab_size=1024)
    tokenizer.save(args.output / "tokenizer.json")
    train, val = chunks(train_rows, tokenizer, args.length), chunks(val_rows, tokenizer, args.length)
    cfg = Config(vocab_size=tokenizer.vocab_size)
    model = FeedingEncoder(cfg).to(device)
    initial = evaluate(model, val, device)
    print(json.dumps({"stage": "initial", "validation": initial, "parameters": sum(p.numel() for p in model.parameters())}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    gen = torch.Generator().manual_seed(123)
    trace, best = [], float("inf")
    clock = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        sequences = random.choices(train, k=32)
        ids = tensor_batch(sequences, "cpu")
        if args.objective == "variable-mask":
            noisy, labels, rates, eligible_count = variable_mask(ids, gen)
        else:
            noisy, labels = corrupt(ids, cfg.vocab_size, gen)
        noisy, labels = noisy.to(device), labels.to(device)
        lr = 3e-4 * min(step / 40, 1) * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        logits = model.mlm(noisy)
        if args.objective == "variable-mask":
            token_loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
            loss = (token_loss.sum(1) / (rates.to(device) * eligible_count.to(device).clamp_min(1))).mean()
        else:
            loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite pretraining loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            validation = evaluate(model, val, device)
            item = {"step": step, "train_batch_loss": loss.item(), "validation": validation,
                    "elapsed_seconds": time.perf_counter() - clock}
            trace.append(item)
            print(json.dumps(item), flush=True)
            if validation["masked_token_cross_entropy"] < best:
                best = validation["masked_token_cross_entropy"]
                torch.save(model.checkpoint(), args.output / "encoder.pt")
    report = {
        "purpose": "Domain-only MLM feasibility pilot; not completion accuracy, not a deployed parser",
        "training_objective": args.objective,
        "initialization": "Random; no pretrained model weights or external text",
        "config": asdict(cfg), "seed": 42,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_unique_messages": len(train_rows), "validation_unique_messages": len(val_rows),
        "validation_total_messages": total_val_rows, "validation_subsample_seed": 771,
        "train_token_windows": len(train), "validation_token_windows": len(val),
        "train_content_tokens": sum(len(tokenizer.encode(r["text"])) for r in train_rows),
        "train_whitespace_words": sum(len(r["text"].split()) for r in train_rows),
        "steps": args.steps, "batch_size": 32, "window_length": args.length,
        "tokenizer_fit": "train.jsonl only", "test_loaded": False,
        "train_file_sha256": hashlib.sha256((args.corpus / "train.jsonl").read_bytes()).hexdigest(),
        "validation_file_sha256": hashlib.sha256((args.corpus / "validation.jsonl").read_bytes()).hexdigest(),
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__, "initial_validation": initial, "trace": trace,
        "train_unigram_validation": unigram_baseline(train, val, cfg.vocab_size),
        "best_checkpoint_bytes": (args.output / "encoder.pt").stat().st_size,
        "limits": ["MLM improvement does not demonstrate tense, negation, station, date or photo-pairing accuracy.",
                   "Variable-mask option is a clipped-rate 1/t-weighted denoising ablation, not an exact full diffusion likelihood or an implemented sampler.",
                   "Validation targets use fixed corruption; repeated model selection can overfit this validation sample.",
                   "Some unchanged masked targets are visible by design under the standard 80/10/10 corruption objective.",
                   "Only exact duplicate separation is enforced; near-duplicate leakage is not fully audited.",
                   "Vocabulary is domain-specific; UTF-8 fallback support is not multilingual semantic training."]
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
