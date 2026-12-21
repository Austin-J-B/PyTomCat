"""Per-token context-gain weights for lm_train.py --token-weights (local research, 2026-11-23).

AJ: train more on what needs the conversation to predict, so the model learns to follow chat rather than memorize
slang. For every token of the main corpus's token cache, a REFERENCE model (default: MuonKahuna's stage-1 public
chat model, which never saw server chat, so memorized member messages don't count as "understood") scores it twice:

  - with context: header + the session's earlier tokens (at least half a window of history, or all of it), and
  - alone: header + only its own message.

gain = nll(alone) - nll(with context), in nats: how much the earlier conversation helped predict this token. Weight
w = 1 + alpha * clip(gain, 0, cap), then scaled so the mean weight over all tokens is 1 (the loss keeps its size;
every token still trains, the easy ones a bit less). Close in spirit to selecting tokens by a reference model's
excess loss (Lin et al. 2024, "Rho-1: Not All Tokens Are What You Need"), but the reference signal here is context
gain, and nothing is dropped.

Writes <out>.weights.npy (float32, aligned with the cache's tokens), <out>.gain.npy (float16) and <out>.json
(aggregate numbers only; no member text).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_context_gain_weights.py --model REF.pt --out PREFIX
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
import lm_train
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"


@torch.inference_mode()
def score(model, jobs, out, device, pad, batch_tokens=40000):
    """jobs: (ids, first scored row position, cache index of that position's token, count). Writes nll into out."""
    order = sorted(range(len(jobs)), key=lambda k: len(jobs[k][0]))
    b = 0
    while b < len(order):
        width = len(jobs[order[min(b + 1, len(order) - 1)]][0])
        group = []
        while b < len(order) and (len(group) + 1) * max(width, len(jobs[order[b]][0])) <= batch_tokens:
            width = max(width, len(jobs[order[b]][0]))
            group.append(order[b])
            b += 1
        if not group:
            group, b = [order[b]], b + 1
        width = max(len(jobs[k][0]) for k in group)
        ids = torch.full((len(group), width), pad, dtype=torch.long)
        for r, k in enumerate(group):
            ids[r, :len(jobs[k][0])] = torch.tensor(jobs[k][0])
        ids = ids.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(ids[:, :-1])
        nll = -logits.float().log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0].cpu().numpy()
        for r, k in enumerate(group):
            _, first, begin, count = jobs[k]
            out[begin:begin + count] = nll[r, first - 1:first - 1 + count]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="reference model (trained at --context)")
    ap.add_argument("--corpus", type=Path, default=PRIVATE / "style" / "ccc_corpus")
    ap.add_argument("--tokenizer", type=Path, default=PRIVATE / "corpus_v2" / "tokenizer_6000.json")
    ap.add_argument("--context", type=int, default=256, help="the reference model's window")
    ap.add_argument("--alpha", type=float, default=0.5)  # 1.0 gave easy tokens 0.64 vs up to 3.2: too steep for noisy per-token gains
    ap.add_argument("--cap", type=float, default=4.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--from-gain", type=Path, default=None,
                    help="raw (unmasked) gain .npy from an earlier run: only redo the weights, no scoring")
    args = ap.parse_args()
    device = torch.device(args.device)
    tok = Tokenizer.load(args.tokenizer)
    with np.load(args.corpus / f"token_cache_{args.tokenizer.stem}.npz", allow_pickle=False) as d:
        cache = lm_train.TokenCache(d["tokens"], d["msg_end"], d["sess_msg"], json.loads(str(d["meta"])))
    if args.from_gain:
        gain = np.load(args.from_gain).astype(np.float32)
        return write(args, cache, tok, gain, np.ones(len(gain), bool), time.perf_counter())
    model, _ = lm_sample.load_model(args.model, tok, device)
    model.eval()
    t0 = time.perf_counter()
    n_tok = len(cache.tokens)
    ctx_nll, alone_nll = np.full(n_tok, np.nan, np.float32), np.full(n_tok, np.nan, np.float32)
    ctx_jobs, alone_jobs = [], []
    tokens = cache.tokens
    sessions = len(cache.sess_msg) - 1
    headers = {}
    for s in range(sessions):
        key = (cache.years[s], cache.channels[s])
        if key not in headers:
            # the header training windows start with (year/channel tags, no cat tags)
            headers[key] = lm_train.ids_for_session(tok, {"year": key[0], "channel": key[1], "msgs": []}, True)[:-1]
        head = headers[key]
        first_msg, last_msg = int(cache.sess_msg[s]), int(cache.sess_msg[s + 1])
        if last_msg == first_msg:
            continue
        a = int(cache.msg_end[first_msg - 1]) if first_msg else 0
        z = int(cache.msg_end[last_msg - 1])
        body = tokens[a:z].tolist()
        cap = args.context - len(head)  # body tokens per window (input length = context)
        half = cap // 2
        start = 0
        while True:
            window = body[start:start + cap]
            lo = 0 if start == 0 else half  # score only tokens with >= half a window of history
            if lo < len(window):
                ctx_jobs.append((head + window, len(head) + lo, a + start + lo, len(window) - lo))
            if start + cap >= len(body):
                break
            start += half
        prev = a
        for e in cache.msg_end[first_msg:last_msg].tolist():
            msg = tokens[prev:e].tolist()[:cap]
            alone_jobs.append((head + msg, len(head), prev, len(msg)))
            prev = e
    print(json.dumps({"sessions": sessions, "tokens": n_tok, "context_rows": len(ctx_jobs),
                      "alone_rows": len(alone_jobs)}), flush=True)
    pad = tok.id["<pad>"]
    score(model, ctx_jobs, ctx_nll, device, pad)
    print(json.dumps({"stage": "context scored", "seconds": round(time.perf_counter() - t0)}), flush=True)
    score(model, alone_jobs, alone_nll, device, pad)
    print(json.dumps({"stage": "alone scored", "seconds": round(time.perf_counter() - t0)}), flush=True)
    ok = ~np.isnan(ctx_nll) & ~np.isnan(alone_nll)
    gain = np.where(ok, alone_nll - ctx_nll, 0.0).astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.with_suffix(".rawgain.npy"), gain.astype(np.float16))
    write(args, cache, tok, gain, ok, t0)


def write(args, cache, tok, gain, ok, t0):
    # Special tokens (speaker tags <s3>, <eom>, reply/quote marks...) keep weight 1. Scored "alone", a message sits
    # right after the header where the model expects the FIRST speaker, so any later speaker's tag looks like a
    # 10-nat surprise (first run: speaker tags were 8% of tokens but over half of those at the cap). That is
    # speaker numbering, not understanding; only text tokens get context-gain weight.
    special = np.array([i for i, v in enumerate(tok.vocab) if v.startswith("<") and v.endswith(">") and len(v) > 2])
    text = ~np.isin(cache.tokens, special)
    print(json.dumps({"special_token_mean_gain": round(float(gain[ok & ~text].mean()), 3),
                      "text_token_mean_gain": round(float(gain[ok & text].mean()), 3)}), flush=True)
    gain = np.where(text, gain, 0.0).astype(np.float32)
    ok = ok & text
    raw = 1 + args.alpha * np.clip(gain, 0, args.cap)
    weights = (raw / raw.mean()).astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.with_suffix(".weights.npy"), weights)
    np.save(args.out.with_suffix(".gain.npy"), gain.astype(np.float16))  # text tokens only (specials 0)
    q = np.quantile(weights, [0.1, 0.5, 0.9, 0.99]).round(3).tolist()
    summary = {"model": str(args.model), "corpus": str(args.corpus), "context": args.context, "alpha": args.alpha,
               "cap": args.cap, "tokens": len(cache.tokens), "text_tokens_scored": int(ok.sum()),
               "mean_gain_nats": round(float(gain[ok].mean()), 4),
               "share_gain_over_0.5": round(float((gain[ok] > 0.5).mean()), 4),
               "share_gain_over_2": round(float((gain[ok] > 2).mean()), 4),
               "share_gain_negative": round(float((gain[ok] < 0).mean()), 4),
               "weight_quantiles_10_50_90_99": q, "weight_max": round(float(weights.max()), 3),
               "seconds": round(time.perf_counter() - t0)}
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
