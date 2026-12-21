"""Interpretability diagnostics for a trained TomCat LM checkpoint (modern variant).

The model's own attention maths is run again here, outside the model, so heads
and whole blocks can be knocked out and attention can be recorded. Before any
ablation the hooked path must reproduce the unhooked loss to 1e-5 (asserted).

Held-out data: the trainer's validation windows. The sessions are the same
seeded sample lm_train.periodic_eval_rows uses (--sessions, default 300, seed
1771), windowed at the checkpoint's context. Only the positions the trainer
scores with --mask-non-chat --mask-placeholders are scored.

  part 1  each head, each layer's attention, each layer's feed-forward block:
          held-out loss change, and change in context benefit. Context benefit =
          loss with each message's history cut to the header plus that message,
          minus loss with the full window (same targets in both).
  part 2  attention destinations per head: same message, previous message,
          older messages, header; and for replies, mass on the replied-to
          speaker's latest older message versus an even-by-token share of older
          messages.
  part 3  linear probes (standardised inputs, AdamW, full batch) on the
          embedding and each block's output: channel of the conversation (8 most
          common channels, from train sessions) and speaker slot of the current
          message (slot tokens inside messages are excluded from the inputs).

Aggregate numbers only: nothing here prints or writes member text.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_interp_heads.py
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import lm_sample
import lm_train as lm
import pretrain_ccc_causal as pilot
from lm_tokenizer import Tokenizer

SEED = 1771
PROBE_CLASSES = 8
PROBE_STEPS = 300
PROBE_POSITIONS = 20000
CHECK_TOLERANCE = 1e-5
CORPUS = lm.PRIVATE / "corpus_v2"
CHECKPOINT = lm.PRIVATE / "sweeps" / "stage_c" / "c05_w320_l6" / "model_best.pt"
TOKENIZER = CORPUS / "tokenizer_6000.json"
DEFAULT_OUTPUT = lm.PRIVATE / "analysis" / "interp_c05.json"


# ---- token structure -------------------------------------------------------

def message_spans(row, info):
    """(opener, eom) index pairs, one per message, in order.

    An opener is a speaker slot not directly preceded by <re>; the replied-to
    slot after <re> is part of the message. A message with no eom in the list
    ends at the last index.
    """
    spans = []
    for i, t in enumerate(row):
        if t in info["slot_num"] and (i == 0 or row[i - 1] != info["re"]):
            end = next((j for j in range(i + 1, len(row)) if row[j] == info["eom"]), len(row) - 1)
            spans.append((i, end))
    return spans


def window_struct(row, start, info):
    """Per-input-position structure of one window (inputs are row[:-1]).

    msg: message index of each position; -1 header (window 0 only), -2 text
    before the first opener in a continuation window, -9 unused. query: inside
    a message (opener through eom). rq/rlen/told: for queries in a reply, the
    index of the replied-to speaker's latest message at least two back, its
    token length, and the number of tokens in messages two or more back plus
    any orphan text (the even-spread denominator). spk: speaker number.
    """
    n = len(row) - 1
    spans = message_spans(row, info)
    first = spans[0][0] if spans else len(row)
    msg = np.full(n, -9, np.int64)
    msg[:min(first, n)] = -1 if start == 0 else -2
    speakers = [info["slot_num"][row[o]] for o, _ in spans]
    spk = np.zeros(n, np.int64)
    for m, (o, e) in enumerate(spans):
        if o < n:
            msg[o:min(e + 1, n)] = m
            spk[o:min(e + 1, n)] = speakers[m]
    lengths = [e - o + 1 for o, e in spans]
    rq = np.full(n, -1, np.int64)
    rlen = np.zeros(n, np.float32)
    told = np.ones(n, np.float32)
    orphan = first if start else 0
    for m, (o, e) in enumerate(spans):
        if o + 2 >= len(row) or row[o + 1] != info["re"] or row[o + 2] not in info["slot_num"]:
            continue
        target = info["slot_num"][row[o + 2]]
        earlier = [k for k in range(m) if speakers[k] == target]
        if not earlier or earlier[-1] > m - 2:  # none, or only the immediately preceding message
            continue
        r = earlier[-1]
        sl = slice(o, min(e + 1, n))
        rq[sl] = r
        rlen[sl] = lengths[r]
        told[sl] = orphan + sum(lengths[:m - 1])
    return {"msg": msg, "spk": spk, "query": msg >= 0, "rq": rq, "rlen": rlen, "told": told,
            "w0": start == 0, "spans": spans, "first": first}


def category_masks(msg):
    """Boolean (B, N, N) masks: query q, key k, for same / previous / header / older messages.

    Only in-message queries count. For a causal row these four partition the keys.
    """
    mq, mk = msg[:, :, None], msg[:, None, :]
    query = mq >= 0
    same = query & (mk == mq)
    prev = (mq >= 1) & (mk == mq - 1)
    header = query & (mk == -1)
    older = query & ((mk == -2) | ((mk >= 0) & (mk <= mq - 2)))
    return same, prev, header, older


def batch_structs(structs, device):
    n = max(len(s["msg"]) for s in structs)

    def pack(key, fill, dtype):
        arr = np.full((len(structs), n), fill, dtype)
        for i, s in enumerate(structs):
            arr[i, :len(s[key])] = s[key]
        return torch.as_tensor(arr, device=device)

    return {"msg": pack("msg", -9, np.int64), "query": pack("query", False, bool),
            "rq": pack("rq", -1, np.int64), "rlen": pack("rlen", 0, np.float32),
            "told": pack("told", 1, np.float32),
            "w0": torch.as_tensor([s["w0"] for s in structs], device=device)}


# ---- hooked forward (the model's attention maths, written out) ------------

def forward_hooked(model, x, knock=None, on_attn=None, on_hidden=None):
    """Same computation as pilot.CausalLM.forward (modern variant), eval mode.

    knock: {"heads": {(layer, head)}, "attn": {layer}, "ffn": {layer}}.
    A knocked head's slice of the attention output is zeroed before the output
    projection; a knocked attention block contributes nothing; a knocked
    feed-forward block is skipped. on_attn(layer, probs) sees the causal
    softmax (B, heads, N, N) before any knockout. on_hidden(i, h) sees the
    embedding (i=0) and each block's output (i=1..layers).
    """
    pilot.require_plain(model, "lm_interp_heads")
    knock = knock or {}
    heads_off, attn_off, ffn_off = knock.get("heads", ()), knock.get("attn", ()), knock.get("ffn", ())
    cfg = model.cfg
    b, n = x.shape
    H, hd = cfg.heads, cfg.width // cfg.heads
    h = model.token(x)
    if on_hidden is not None:
        on_hidden(0, h)
    factors = (model.rope_cosine[:n], model.rope_sine[:n])
    causal = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
    for li, block in enumerate(model.blocks):
        q, k, v = block.project(block.norm1(h))
        q, k = pilot.rotary(q, factors), pilot.rotary(k, factors)
        k, v = block.expand_kv(k), block.expand_kv(v)
        scores = (q @ k.transpose(-1, -2)) * (hd ** -0.5)
        probs = scores.masked_fill(causal, float("-inf")).softmax(-1)
        if on_attn is not None:
            on_attn(li, probs)
        a = probs @ v
        off = [hh for hh in range(H) if (li, hh) in heads_off]
        if off:
            mult = torch.ones(H, device=x.device, dtype=a.dtype)
            mult[off] = 0
            a = a * mult.view(1, H, 1, 1)
        if li in attn_off:
            a = a * 0
        h = h + block.proj(a.transpose(1, 2).reshape(b, n, cfg.width))
        if li not in ffn_off:
            hidden = block.norm2(h)
            h = h + block.down(F.silu(block.gate(hidden)) * block.up(hidden))
        if on_hidden is not None:
            on_hidden(li + 1, h)
    return F.linear(model.norm(h), model.token.weight, model.bias)


# ---- scoring ----------------------------------------------------------------

def scored_mask(row, skip):
    """True for each input index j whose target row[j+1] the trainer scores."""
    mask = np.ones(len(row) - 1, dtype=bool)
    for p in skip:
        if 1 <= p <= len(row) - 1:
            mask[p - 1] = False
    return mask


@torch.inference_mode()
def nll_pass(model, rows, ignores, pad, device, batch, knock=None, on_attn=None, structs=None):
    """Per-window NLL (nats) at every input index (0 where not scored)."""
    out = [None] * len(rows)
    for s in range(0, len(rows), batch):
        e = min(s + batch, len(rows))
        x, y = lm.make_batch(rows[s:e], pad, device, ignores[s:e])
        hook = None
        if on_attn is not None:
            ctx = batch_structs(structs[s:e], device)
            hook = (lambda li, p: on_attn(li, p, ctx))
        logits = forward_hooked(model, x, knock, on_attn=hook)
        nll = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=-100, reduction="none").cpu().numpy()
        for i in range(e - s):
            out[s + i] = nll[i, :len(rows[s + i]) - 1]
    return out


@torch.inference_mode()
def unhooked_loss(model, rows, ignores, pad, device, batch):
    """Trainer-style masked loss from the model's own forward (no hooks)."""
    total, count = 0.0, 0
    for s in range(0, len(rows), batch):
        e = min(s + batch, len(rows))
        x, y = lm.make_batch(rows[s:e], pad, device, ignores[s:e])
        logits = model(x)
        total += F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum").item()
        count += int(y.ne(-100).sum())
    return total / count


def masked_loss(nlls, scored):
    total = sum(float(v[m].sum()) for v, m in zip(nlls, scored))
    return total / sum(int(m.sum()) for m in scored)


# ---- context benefit ---------------------------------------------------------

def truncations(rows, skips, structs, info, context):
    """Each message of each session's first window, alone after the header.

    Returns (rows, ignores, targets). targets: (window, position, row, position)
    for every scored target of those messages, so full and truncated losses
    are compared on the same tokens. Only messages whose eom is in the window
    and whose header-plus-message fits the context are used.
    """
    trunc_rows, trunc_ignores, targets = [], [], []
    for w, (row, skip, st) in enumerate(zip(rows, skips, structs)):
        if not st["w0"] or not st["spans"]:
            continue
        h = st["first"]
        for o, e in st["spans"]:
            if e >= len(row) or row[e] != info["eom"] or h + e - o + 1 > context + 1:
                continue
            ps = [p for p in range(o, e + 1) if p not in skip]
            if not ps:
                continue
            k = len(trunc_rows)
            trunc_rows.append(row[:h] + row[o:e + 1])
            trunc_ignores.append(list(range(1, h)) + [h + p - o for p in range(o, e + 1) if p in skip])
            targets += [(w, p, k, h + p - o) for p in ps]
    return trunc_rows, trunc_ignores, targets


def context_benefit(full, trunc, targets):
    """Mean truncated loss minus mean full-window loss over the same targets (nats/token)."""
    full_vals = np.array([full[w][p - 1] for w, p, _, _ in targets])
    trunc_vals = np.array([trunc[k][q - 1] for _, _, k, q in targets])
    return float(trunc_vals.mean() - full_vals.mean())


# ---- part 2: attention destinations ------------------------------------------

class AttnStats:
    KEYS = ("same", "prev", "older", "header", "reply_obs", "reply_base")

    def __init__(self, layers, heads, device):
        self.sums = {k: torch.zeros(layers, heads, dtype=torch.float64, device=device) for k in self.KEYS}
        self.queries = self.window0_queries = self.replies = 0

    @torch.inference_mode()
    def __call__(self, li, probs, ctx):
        same, prev, header, older = category_masks(ctx["msg"])
        q = ctx["query"].float()[:, None]
        q0 = (ctx["query"] & ctx["w0"][:, None]).float()[:, None]
        rv = ctx["rq"] >= 0
        rmask = ((ctx["msg"][:, None, :] == ctx["rq"][:, :, None]) & rv[:, :, None]).float()[:, None]
        rq = rv.float()[:, None]

        def mass(m):
            return (probs * m[:, None].float()).sum(-1)

        older_mass = mass(older)
        ratio = ctx["rlen"] / ctx["told"]
        base = older_mass * ratio[:, None]
        obs = (probs * rmask).sum(-1)
        s = self.sums
        s["same"][li] += (mass(same) * q).sum((0, 2)).double()
        s["prev"][li] += (mass(prev) * q).sum((0, 2)).double()
        s["older"][li] += (older_mass * q).sum((0, 2)).double()
        s["header"][li] += (mass(header) * q0).sum((0, 2)).double()
        s["reply_obs"][li] += (obs * rq).sum((0, 2)).double()
        s["reply_base"][li] += (base * rq).sum((0, 2)).double()
        if li == 0:
            self.queries += int(ctx["query"].sum())
            self.window0_queries += int(q0.sum())
            self.replies += int(rv.sum())


# ---- part 3: probes ------------------------------------------------------------

def probe_candidates(windows, structs, rank_of, slot_num):
    """(window, input position, label) triples: channel for every position of a top-8 channel
    session; speaker for in-message positions that are not slot tokens."""
    chan, spk = [], []
    slot_list = list(slot_num)
    for w, (win, st) in enumerate(zip(windows, structs)):
        n = len(win["row"]) - 1
        rank = rank_of.get(win["channel"], -1)
        if rank >= 0:
            chan.append(np.stack([np.full(n, w, np.int64), np.arange(n, dtype=np.int64), np.full(n, rank, np.int64)], 1))
        is_slot = np.isin(np.asarray(win["row"][:n]), slot_list)
        pos = np.flatnonzero(st["query"] & ~is_slot)
        if pos.size:
            spk.append(np.stack([np.full(pos.size, w, np.int64), pos.astype(np.int64), st["spk"][pos] - 1], 1))
    empty = np.zeros((0, 3), np.int64)
    return (np.concatenate(chan) if chan else empty), (np.concatenate(spk) if spk else empty)


def sample_candidates(cands, cap, rng):
    if len(cands) > cap:
        cands = cands[rng.choice(len(cands), cap, replace=False)]
    return cands[np.argsort(cands[:, 0], kind="stable")]


@torch.inference_mode()
def probe_features(model, rows, cands_by_task, pad, device, batch):
    """Per task: a list of activations per layer (embedding first) and the labels."""
    layers = model.cfg.layers + 1
    acc = {task: {"x": [[] for _ in range(layers)], "y": []} for task in cands_by_task}
    for s in range(0, len(rows), batch):
        e = min(s + batch, len(rows))
        x, _ = lm.make_batch(rows[s:e], pad, device)
        states = []
        forward_hooked(model, x, on_hidden=lambda li, h: states.append(h))
        for task, cands in cands_by_task.items():
            lo, hi = np.searchsorted(cands[:, 0], [s, e])
            if hi == lo:
                continue
            sel = cands[lo:hi]
            b = torch.as_tensor(sel[:, 0] - s, device=device)
            p = torch.as_tensor(sel[:, 1], device=device)
            for li, h in enumerate(states):
                acc[task]["x"][li].append(h[b, p].float().cpu())
            acc[task]["y"].append(torch.as_tensor(sel[:, 2]))
    return acc


def fit_probe(xtr, ytr, xte, yte, classes=PROBE_CLASSES, steps=PROBE_STEPS, lr=1e-2, wd=1e-2):
    """Multinomial logistic regression on standardised features, full-batch AdamW."""
    mu, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
    a, c = (xtr - mu) / sd, (xte - mu) / sd
    torch.manual_seed(SEED)
    lin = torch.nn.Linear(a.shape[1], classes)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(lin(a), ytr).backward()
        opt.step()
    with torch.no_grad():
        train_acc = (lin(a).argmax(1) == ytr).float().mean().item()
        test_acc = (lin(c).argmax(1) == yte).float().mean().item()
    majority = int(torch.bincount(ytr, minlength=classes).argmax())
    return {"train_acc": train_acc, "test_acc": test_acc,
            "majority_test_acc": (yte == majority).float().mean().item(),
            "n_train": len(ytr), "n_test": len(yte)}


# ---- driver ----------------------------------------------------------------------

def load_windows(path, entries, tokenizer, context):
    """Trainer-style windows (no tag dropout, no cat tags) for the chosen sessions."""
    out = []
    with path.open("rb") as fh:
        for session, (_, offset) in enumerate(entries):
            fh.seek(offset)
            row = json.loads(fh.readline())
            ids = lm.ids_for_session(tokenizer, row, True)
            for i, window in enumerate(lm.windows(ids, context)):
                out.append({"row": window, "start": i * context, "session": session, "channel": row["channel"]})
    return out


def prepare(windows, tokenizer, info, slot_ids):
    rows = [w["row"] for w in windows]
    structs = [window_struct(w["row"], w["start"], info) for w in windows]
    skips = [lm.non_chat_positions(r, tokenizer, slot_ids, placeholders=True) for r in rows]
    scored = [scored_mask(r, s) for r, s in zip(rows, skips)]
    return rows, structs, skips, scored


def knockouts(layers, heads):
    items = [("head", (l, h), {"heads": {(l, h)}}) for l in range(layers) for h in range(heads)]
    items += [("attn", l, {"attn": {l}}) for l in range(layers)]
    items += [("ffn", l, {"ffn": {l}}) for l in range(layers)]
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--sessions", type=int, default=300, help="validation sessions (seed 1771)")
    ap.add_argument("--probe-sessions", type=int, default=1000, help="train sessions for the probes")
    ap.add_argument("--probe-positions", type=int, default=PROBE_POSITIONS)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = ap.parse_args()
    if not args.output.resolve().is_relative_to(lm.PRIVATE.resolve()):
        ap.error("output must be inside cache/tomcat_lm")
    if args.output.exists() and not args.overwrite:
        ap.error("output exists; pass --overwrite or choose another path")

    tokenizer = Tokenizer.load(args.tokenizer)
    device = torch.device(args.device)
    model, step = lm_sample.load_model(args.checkpoint, tokenizer, device)
    cfg = model.cfg
    if cfg.variant != "modern":
        ap.error("this script reproduces the modern (RoPE, RMSNorm, SwiGLU) block only")
    context, pad = cfg.max_length, tokenizer.id["<pad>"]
    slot_num = {tokenizer.id[f"<s{i}>"]: i for i in range(1, 9) if f"<s{i}>" in tokenizer.id}
    info = {"slot_num": slot_num, "re": tokenizer.id["<re>"], "eom": tokenizer.id["<eom>"]}
    slot_ids = list(slot_num)
    sessions_path = args.corpus / "sessions.jsonl"
    index, _ = lm.index_sessions(sessions_path)

    chosen = sorted(random.Random(SEED).sample(index["val"], min(args.sessions, len(index["val"]))))
    windows = load_windows(sessions_path, chosen, tokenizer, context)
    trainer_rows, _ = lm.periodic_eval_rows(sessions_path, index, tokenizer, context, args.sessions)
    assert [w["row"] for w in windows] == trainer_rows, "windows differ from the trainer's validation windows"
    rows, structs, skips, scored = prepare(windows, tokenizer, info, slot_ids)
    n_tokens = sum(int(m.sum()) for m in scored)
    print(json.dumps({"stage": "data", "sessions": len(chosen), "windows": len(rows),
                      "scored_targets": n_tokens, "context": context, "step": step}), flush=True)

    # Hook path: nothing ablated must match the model's own forward.
    base_loss = unhooked_loss(model, rows, skips, pad, device, args.batch)

    layers, heads = cfg.layers, cfg.heads
    stats = AttnStats(layers, heads, device)
    intact_full = nll_pass(model, rows, skips, pad, device, args.batch, on_attn=stats, structs=structs)
    hooked_loss = masked_loss(intact_full, scored)
    diff = abs(hooked_loss - base_loss)
    hooked_intact_check = {"unhooked_loss": base_loss, "hooked_loss": hooked_loss, "abs_diff": diff}
    assert diff < CHECK_TOLERANCE, f"hooked path differs from the model by {diff}"
    print(json.dumps({"stage": "hook_check", **hooked_intact_check}), flush=True)

    trunc_rows, trunc_ignores, targets = truncations(rows, skips, structs, info, context)
    intact_trunc = nll_pass(model, trunc_rows, trunc_ignores, pad, device, args.batch)
    intact_benefit = context_benefit(intact_full, intact_trunc, targets)
    print(json.dumps({"stage": "intact", "loss": hooked_loss, "context_benefit": intact_benefit,
                      "benefit_targets": len(targets), "truncated_sequences": len(trunc_rows)}), flush=True)

    results = []
    for kind, where, knock in knockouts(layers, heads):
        full = nll_pass(model, rows, skips, pad, device, args.batch, knock=knock)
        trunc = nll_pass(model, trunc_rows, trunc_ignores, pad, device, args.batch, knock=knock)
        loss = masked_loss(full, scored)
        benefit = context_benefit(full, trunc, targets)
        results.append({"kind": kind, "where": where if kind == "head" else where,
                        "loss": loss, "delta_loss": loss - hooked_loss,
                        "context_benefit": benefit, "delta_benefit": benefit - intact_benefit,
                        "context_drop": intact_benefit - benefit})
        print(json.dumps({"stage": "knockout", "kind": kind, "where": where if kind == "head" else where,
                          "delta_loss": loss - hooked_loss, "context_drop": intact_benefit - benefit}), flush=True)

    # Part 2 results.
    qn = max(stats.queries, 1)
    q0n = max(stats.window0_queries, 1)
    rn = max(stats.replies, 1)
    attention = []
    for li in range(layers):
        for hh in range(heads):
            g = {k: float(stats.sums[k][li, hh]) for k in AttnStats.KEYS}
            attention.append({"layer": li, "head": hh,
                              "same": g["same"] / qn, "prev": g["prev"] / qn, "older": g["older"] / qn,
                              "header_window0": g["header"] / q0n,
                              "reply_observed": g["reply_obs"] / rn, "reply_even_by_tokens": g["reply_base"] / rn,
                              "reply_ratio": (g["reply_obs"] / g["reply_base"]) if g["reply_base"] else None})
    part2 = {"queries": stats.queries, "window0_queries": stats.window0_queries, "reply_queries": stats.replies,
             "per_head": attention}

    # Part 3 probes.
    train_windows = load_windows(sessions_path, sorted(random.Random(SEED).sample(
        index["train"], min(args.probe_sessions, len(index["train"])))), tokenizer, context)
    counts = collections.Counter()
    for w in train_windows:
        if w["start"] == 0:
            counts[w["channel"]] += 1
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:PROBE_CLASSES]
    rank_of = {name: i for i, (name, _) in enumerate(top)}
    train_rows, train_structs, _, _ = prepare(train_windows, tokenizer, info, slot_ids)
    val_rows, val_structs = rows, structs
    rng = np.random.default_rng(SEED)
    cands_tr = probe_candidates(train_windows, train_structs, rank_of, slot_num)
    cands_te = probe_candidates(windows, structs, rank_of, slot_num)
    tasks_tr = {"channel": sample_candidates(cands_tr[0], args.probe_positions, rng),
                "speaker": sample_candidates(cands_tr[1], args.probe_positions, rng)}
    tasks_te = {"channel": sample_candidates(cands_te[0], args.probe_positions, rng),
                "speaker": sample_candidates(cands_te[1], args.probe_positions, rng)}
    feats_tr = probe_features(model, train_rows, tasks_tr, pad, device, args.batch)
    feats_te = probe_features(model, val_rows, tasks_te, pad, device, args.batch)
    layer_names = ["embedding"] + [f"block{i + 1}" for i in range(layers)]
    probes = {}
    for task in ("channel", "speaker"):
        rows_out = []
        for li, name in enumerate(layer_names):
            xtr = torch.cat(feats_tr[task]["x"][li])
            ytr = torch.cat(feats_tr[task]["y"])
            xte = torch.cat(feats_te[task]["x"][li])
            yte = torch.cat(feats_te[task]["y"])
            rows_out.append({"layer": name, **fit_probe(xtr, ytr, xte, yte)})
        probes[task] = rows_out
    part3 = {"channel_classes": [{"rank": i + 1, "train_sessions": c} for i, (_, c) in enumerate(top)],
             "speaker_classes": "slot s1..s8 (label = slot number - 1)", "probes": probes}

    layer_rows = []
    for li in range(layers):
        attn = next(r for r in results if r["kind"] == "attn" and r["where"] == li)
        ffn = next(r for r in results if r["kind"] == "ffn" and r["where"] == li)
        layer_rows.append({"layer": li, "attn_delta_loss": attn["delta_loss"], "ffn_delta_loss": ffn["delta_loss"],
                           "attn_delta_benefit": attn["delta_benefit"], "ffn_delta_benefit": ffn["delta_benefit"]})

    report = {
        "checkpoint": str(args.checkpoint), "step": step, "config": {k: v for k, v in cfg.__dict__.items()},
        "seed": SEED, "validation_sessions": len(chosen), "validation_windows": len(rows),
        "scored_targets": n_tokens, "intact_loss": hooked_loss, "hook_check": hooked_intact_check,
        "context_benefit": {"intact": intact_benefit, "targets": len(targets),
                            "truncated_sequences": len(trunc_rows),
                            "definition": "mean loss with history cut to header + current message, minus mean loss "
                                          "with the full window, over the same targets (messages in each session's "
                                          "first window with the eom in the window)"},
        "part1_knockouts": results,
        "part1_layers": layer_rows,
        "part2_attention": part2,
        "part3_probes": part3,
        "notes": ["Probe speaker labels exclude slot tokens inside messages, so the input token is not the answer.",
                  "Part 2 header column averages over window-0 queries only (the only windows with a header).",
                  "Reply comparison excludes replies whose replied-to speaker's latest message is the immediately preceding one."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print_summary(report)


def print_summary(report):
    res = report["part1_knockouts"]
    heads = [r for r in res if r["kind"] == "head"]
    print(f"intact loss {report['intact_loss']:.4f} nats/token; hook check diff "
          f"{report['hook_check']['abs_diff']:.2e}; context benefit {report['context_benefit']['intact']:.4f} "
          f"over {report['context_benefit']['targets']} targets")
    print("\nTop 5 heads by loss increase (nats/token)")
    print(" layer head  delta_loss  context_drop")
    for r in sorted(heads, key=lambda r: -r["delta_loss"])[:5]:
        l, h = r["where"]
        print(f" {l:>5} {h:>4}  {r['delta_loss']:+.5f}  {r['context_drop']:+.5f}")
    print("\nTop 5 heads by drop in context benefit")
    print(" layer head  context_drop  delta_loss")
    for r in sorted(heads, key=lambda r: -r["context_drop"])[:5]:
        l, h = r["where"]
        print(f" {l:>5} {h:>4}  {r['context_drop']:+.5f}  {r['delta_loss']:+.5f}")
    print("\nLayer knockouts (delta vs intact; benefit drop = intact - knocked)")
    print(" layer  attn_dloss  ffn_dloss  attn_benefit_drop  ffn_benefit_drop")
    for r in report["part1_layers"]:
        print(f" {r['layer']:>5}  {r['attn_delta_loss']:+.5f}  {r['ffn_delta_loss']:+.5f}  "
              f"{-r['attn_delta_benefit']:+.5f}  {-r['ffn_delta_benefit']:+.5f}")
    print("\nAttention from in-message queries (fractions of mass; header over window-0 queries)")
    print(" layer.head   same   prev  older header  reply_obs reply_even ratio")
    for r in report["part2_attention"]["per_head"]:
        ratio = "  n/a" if r["reply_ratio"] is None else f"{r['reply_ratio']:5.2f}"
        print(f" {r['layer']}.{r['head']:<7} {r['same']:.3f} {r['prev']:.3f} {r['older']:.3f} "
              f"{r['header_window0']:.3f}  {r['reply_observed']:.4f}    {r['reply_even_by_tokens']:.4f}  {ratio}")
    print(f" queries {report['part2_attention']['queries']}, window-0 {report['part2_attention']['window0_queries']}, "
          f"reply {report['part2_attention']['reply_queries']}")
    print("\nLinear probes (test accuracy; majority-class baseline on test)")
    print(" layer           channel  maj     speaker  maj     (n_train/n_test)")
    chan, spk = report["part3_probes"]["probes"]["channel"], report["part3_probes"]["probes"]["speaker"]
    for c, s in zip(chan, spk):
        print(f" {c['layer']:<14} {c['test_acc']:.3f}    {c['majority_test_acc']:.3f}   "
              f"{s['test_acc']:.3f}    {s['majority_test_acc']:.3f}   ({c['n_train']}/{c['n_test']}; "
              f"{s['n_train']}/{s['n_test']})")


if __name__ == "__main__":
    main()
