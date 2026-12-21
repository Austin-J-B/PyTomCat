"""LLM2Vec-style encoder branch of a TomCat LM checkpoint (local research, 2026-11-23).

BehnamGhader et al. 2024, "LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders": a left-to-right
model's per-text vectors are weak because each token only sees what came before it. Their unsupervised recipe:
1. bidirectional attention (drop the causal mask);
2. masked next-token prediction (MNTP): mask ~20% of input tokens and predict each masked token from the output at
   the position BEFORE it, so the existing LM head stays aligned while the model learns to use later tokens;
3. unsupervised SimCSE (Gao et al. 2021): encode the same text twice with dropout on; the two mean-pooled vectors are
   a positive pair, other texts in the batch are negatives (InfoNCE, temperature 0.05).

Here on MuonKahuna, full fine-tune (the paper used LoRA on 7B models), server-chat TRAIN split only, so the
understanding card (lm_understanding_card.py) on val stays held out. MNTP uses 256-token conversation windows;
SimCSE uses single messages as the card embeds them (<bos> <s1> text <eom>). The raw checkpoint is never modified;
outputs go to cache/tomcat_lm/experiments/<out>/{mntp,simcse}.pt with "attention": "bidirectional".

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_llm2vec.py --out muon_llm2vec
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.utils.checkpoint
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
import lm_train
from lm_tokenizer import Tokenizer
from pretrain_ccc_causal import rotary, uses_nerman_arch

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
CORPUS = PRIVATE / "corpus_v2"
MUON = PRIVATE / "experiments" / "muon_s2_ccc_12k" / "model_best.pt"


def block_forward(block, x, factors, key_mask):
    """pretrain_ccc_causal.CausalBlock.forward with full (bidirectional) attention; key_mask [b,1,1,n] hides pads."""
    b, n, w = x.shape
    q, k, v = block.project(block.norm1(x))
    if block.modern:
        q, k = rotary(q, factors), rotary(k, factors)
    k, v = block.expand_kv(k), block.expand_kv(v)
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask,
                                       dropout_p=block.dropout.p if block.training else 0.0)
    x = x + block.dropout(block.proj(a.transpose(1, 2).reshape(b, n, w)))
    hidden = block.norm2(x)
    hidden = F.silu(block.gate(hidden)) * block.up(hidden) if block.modern else F.gelu(block.up(hidden))
    return x + block.dropout(block.down(hidden))


def states(model, ids, keep=None, layers=None, bidirectional=False):
    """Hidden states per requested layer (1-based; the last layer is after the final norm). keep: bool [b,n] of real
    tokens, needed when bidirectional (pads would otherwise be attended to)."""
    n = ids.shape[1]
    x = model.embed(ids) if hasattr(model, "embed") else model.token(ids)
    if model.position is not None:
        x = x + model.position(torch.arange(n, device=ids.device))[None]
    factors = (model.rope_cosine[:n], model.rope_sine[:n]) if model.cfg.variant == "modern" else None
    mask = keep[:, None, None, :] if bidirectional else None
    layers = layers or [len(model.blocks)]
    out = {}
    if uses_nerman_arch(model.cfg):  # 2026-11-26 architecture: CausalLM.walk applies skips and value mixing
        def attend(layer, block, q, k, v):
            if not bidirectional:
                return block.causal_attention(q, k, v, factors)
            if block.modern:
                q, k = rotary(q, factors), rotary(k, factors)
            return F.scaled_dot_product_attention(q, block.expand_kv(k), block.expand_kv(v), attn_mask=mask,
                                                  dropout_p=block.dropout.p if block.training else 0.0)

        def each(layer, h):
            if layer + 1 in layers:
                out[layer + 1] = model.norm(h) if layer + 1 == len(model.blocks) else h

        model.walk(x, attend, each)
        return out
    # looped models (2026-11-24): run every loop; requested depths refer to the last loop
    loops = model.loop_count() if hasattr(model, "loop_count") else 1
    offset = len(model.blocks) * (loops - 1)
    for step, block in enumerate(list(model.blocks) * loops, 1):
        depth = step - offset
        if not bidirectional:
            x = block(x, factors)
        elif model.training and torch.is_grad_enabled():  # recompute in backward: fits batch 128 SimCSE in 6 GB
            x = torch.utils.checkpoint.checkpoint(block_forward, block, x, factors, mask, use_reentrant=False)
        else:
            x = block_forward(block, x, factors, mask)
        if depth in layers:
            out[depth] = model.norm(x) if depth == len(model.blocks) else x
    return out


def is_bidirectional(path) -> bool:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    return saved.get("attention") == "bidirectional"


def pad_batch(rows, pad, device):
    width = max(map(len, rows))
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    for r, row in enumerate(rows):
        ids[r, :len(row)] = torch.tensor(row)
    ids = ids.to(device)
    return ids, ids != pad


def load_data(tokenizer, sessions, seed):
    rows = [r for r in lm_train.read_jsonl(CORPUS / "sessions.jsonl") if r["split"] == "train"]
    random.Random(seed).shuffle(rows)
    rows = rows[:sessions]
    windows, messages = [], []
    for row in rows:
        windows += [w[:256] for w in lm_train.windows(lm_train.ids_for_session(tokenizer, row, True), 256) if len(w) >= 16]
        for m in row["msgs"]:
            t = m.get("text", "").strip()
            if len(t.split()) >= 2 and not m.get("photo") and not m.get("img") and not lm_train.is_bot_command(t):
                toks = tokenizer.session_tokens({"year": 2026, "channel": "x", "cats": [],
                                                 "msgs": [{"s": 1, "text": t}]}, tags=False)[2:-1]
                if len(toks) <= 64:
                    messages.append([tokenizer.id["<bos>"]] + [tokenizer.id[x] for x in toks])
    return windows, messages


def schedule(opt, steps, warmup):
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))


def save(model, path, step, extra):
    lm_train.save_checkpoint(path, {"config": dataclasses.asdict(model.cfg),
                                    "state_dict": model.state_dict(), "output_embeddings": "tied",
                                    "step": step, "attention": "bidirectional", **extra})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=MUON)
    ap.add_argument("--out", default="muon_llm2vec")
    ap.add_argument("--sessions", type=int, default=40000)
    ap.add_argument("--mntp-steps", type=int, default=2000)
    ap.add_argument("--mntp-batch", type=int, default=32)
    ap.add_argument("--mntp-lr", type=float, default=5e-5)
    ap.add_argument("--mask-rate", type=float, default=0.2)
    ap.add_argument("--simcse-steps", type=int, default=1000)
    ap.add_argument("--simcse-batch", type=int, default=128)
    ap.add_argument("--simcse-lr", type=float, default=3e-5)
    ap.add_argument("--simcse-dropout", type=float, default=0.1)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--skip-mntp", action="store_true", help="start SimCSE from --checkpoint (already bidirectional)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":  # error out instead of spilling into shared memory (very slow on Windows)
        torch.cuda.set_per_process_memory_fraction(0.9, 0)
    tokenizer = Tokenizer.load(CORPUS / "tokenizer_6000.json")
    model, _ = lm_sample.load_model(args.checkpoint, tokenizer, device)
    pad, unk = tokenizer.id["<pad>"], tokenizer.id["<unk>"]
    out = PRIVATE / "experiments" / args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    windows, messages = load_data(tokenizer, args.sessions, args.seed)
    print(f"{len(windows)} windows, {len(messages)} messages from {args.sessions} train sessions "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)
    rng = random.Random(args.seed)
    log = []
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    if not args.skip_mntp:
        opt = torch.optim.AdamW(model.parameters(), lr=args.mntp_lr, weight_decay=0.01)
        sched = schedule(opt, args.mntp_steps, 100)
        model.train()
        for step in range(1, args.mntp_steps + 1):
            ids, keep = pad_batch(rng.sample(windows, args.mntp_batch), pad, device)
            masked = (torch.rand(ids.shape, device=device) < args.mask_rate) & keep
            masked[:, 0] = False  # never <bos>
            inputs = ids.masked_fill(masked, unk)
            with torch.autocast(**amp):
                h = states(model, inputs, keep, bidirectional=True)[len(model.blocks)]
                logits = F.linear(h[:, :-1], model.token.weight, model.bias)
            target = ids[:, 1:].masked_fill(~masked[:, 1:], -100)  # position i-1 predicts masked token i
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % args.log_every == 0:
                log.append({"phase": "mntp", "step": step, "loss": round(loss.item(), 4),
                            "s": round(time.perf_counter() - t0)})
                print(json.dumps(log[-1]), flush=True)
        save(model, out / "mntp.pt", args.mntp_steps, {"phase": "mntp", "base": str(args.checkpoint),
                                                       "mask_rate": args.mask_rate})

    for block in model.blocks:
        block.dropout.p = args.simcse_dropout
    opt = torch.optim.AdamW(model.parameters(), lr=args.simcse_lr, weight_decay=0.01)
    sched = schedule(opt, args.simcse_steps, 50)
    model.train()
    for step in range(1, args.simcse_steps + 1):
        rows = rng.sample(messages, args.simcse_batch)
        ids, keep = pad_batch(rows + rows, pad, device)  # each message twice: two dropout masks
        pool = keep.clone()
        pool[:, 0] = False  # mean over the message, not <bos>
        with torch.autocast(**amp):
            h = states(model, ids, keep, bidirectional=True)[len(model.blocks)]
        v = (h.float() * pool[..., None]).sum(1) / pool.sum(1, keepdim=True)
        v = F.normalize(v, dim=-1)
        a, b = v[:len(rows)], v[len(rows):]
        loss = F.cross_entropy(a @ b.T / args.temperature, torch.arange(len(rows), device=device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0:
            log.append({"phase": "simcse", "step": step, "loss": round(loss.item(), 4),
                        "s": round(time.perf_counter() - t0), "gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
                        if device.type == "cuda" else 0})
            print(json.dumps(log[-1]), flush=True)
    save(model, out / "simcse.pt", args.simcse_steps, {"phase": "simcse", "base": str(args.checkpoint),
                                                       "temperature": args.temperature})
    (out / "log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "log": log},
                                             indent=1) + "\n", encoding="utf-8")
    print(f"done in {time.perf_counter() - t0:.0f}s; saved {out}")


if __name__ == "__main__":
    main()
