"""Local, experimental trainer for the TomCat session corpus.

Runs entirely offline. Checkpoints and reports contain private member data and
are restricted to cache/tomcat_lm. No inference or Discord integration.
"""
from __future__ import annotations

import argparse
import array
import bisect
import collections
import itertools
import os
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch.nn import functional as F

import lm_stage2_losses as stage2
import pretrain_ccc_causal as pilot
from lm_tokenizer import BYTE, SP, Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"


def read_jsonl(path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def learning_rate_for_step(base_lr, step, warmup_steps=0, schedule="constant",
                           decay_steps=0, min_lr_ratio=0.1, cooldown_share=0.2):
    """Learning rate for the one-based optimizer update `step`.

    The default (no warmup, constant) reproduces the original trainer. For
    cosine and wsd, decay_steps is the total planned updates, including warmup;
    decay reaches its floor at that update and stays there if training continues.
    wsd (warmup-stable-decay; Hägele et al. 2024, MiniCPM): the peak rate until the
    last cooldown_share of the planned updates, then a straight line to the floor.
    """
    if step < 1 or warmup_steps < 0 or not math.isfinite(base_lr) or base_lr <= 0:
        raise ValueError("step/base learning rate must be positive and warmup nonnegative")
    if schedule not in {"constant", "cosine", "wsd"} or not 0 <= min_lr_ratio <= 1 or not 0 < cooldown_share <= 1:
        raise ValueError("invalid learning-rate schedule, minimum ratio or cooldown share")
    if schedule in {"cosine", "wsd"} and decay_steps <= warmup_steps:
        raise ValueError("cosine/wsd decay needs more total steps than warmup")
    if warmup_steps and step <= warmup_steps:
        return base_lr * step / warmup_steps
    if schedule == "constant":
        return base_lr
    if schedule == "wsd":
        start = max(warmup_steps, decay_steps - round(cooldown_share * decay_steps))
        share = min(1.0, max(0.0, (step - start) / max(1, decay_steps - start)))
        return base_lr * (1.0 - (1.0 - min_lr_ratio) * share)
    progress = min(1.0, max(0.0, (step - warmup_steps) / (decay_steps - warmup_steps)))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def stalled_gain(history, step, window):
    """How much the best validation loss improved over the last `window` updates, or None while the history is
    shorter than that. history is [[step, val_loss], ...]."""
    before = [loss for at, loss in history if at <= step - window]
    if not before:
        return None
    return min(before) - min(loss for _, loss in history)


def cooldown_learning_rate(scheduled_lr, start_lr, floor_lr, start_step, end_step, step):
    """Learning rate during a plateau cooldown: a straight line from start_lr at start_step to floor_lr at
    end_step, never above what the regular schedule gives at that step."""
    share = min(1.0, max(0.0, (step - start_step) / max(1, end_step - start_step)))
    return min(scheduled_lr, start_lr + (floor_lr - start_lr) * share)


class UntiedCausalLM(pilot.CausalLM):
    """Research control with a separate output table, retaining the pilot body."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.output = torch.nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        self._init(self.output)

    def output_weight(self):
        return self.output.weight


def segment_ids(pieces, length):
    """Segment id for each input position (row[:-1]) of a packed row: piece k -> k, padding -> -1.

    pieces are the piece lengths of the row (they sum to len(row)); an unpacked row is one piece.
    """
    ids = [k for k, n in enumerate(pieces) for _ in range(n)][:-1][:length]
    return ids + [-1] * (length - len(ids))


def pack_segments(rows, packed, length, device):
    """--pack-isolate segment ids [rows, length] for a batch; packed maps row index -> piece lengths."""
    return torch.tensor([segment_ids(packed.get(i, [len(row)]), length) for i, row in enumerate(rows)],
                        dtype=torch.long, device=device)


# Config fields added after older runs were saved: left out of run_settings while at their defaults, so those runs
# still resume (resume compares run_settings exactly). Checkpoints always store the full config.
NEW_CONFIG_DEFAULTS = {"kv_heads": 0, "split_qkv": False, "qk_norm": False, "logit_softcap": 0.0,
                       "value_residual": False, "unet_skips": False, "head_gate": False,
                       "single_scale_norm": False, "embed_proj": False}

# --nerman: Nerman's architecture in one switch (nerman_plan.md). Explicit values for these flags win.
NERMAN_PRESET = {"depth_init": True, "kv_heads": 4, "qk_norm": True, "z_loss": 1e-4, "logit_softcap": 30.0,
                 "value_residual": True, "unet_skips": True, "head_gate": True, "single_scale_norm": True,
                 "embed_proj": True}


def settings_config(cfg):
    return {k: v for k, v in asdict(cfg).items() if NEW_CONFIG_DEFAULTS.get(k, object()) != v}


def z_loss_term(logits, targets, lse=None):
    """PaLM's z-loss: mean over target positions of logsumexp(scores)^2. The softmax ignores a shift shared by
    every score, so without this the scores can drift far from zero, where bf16 loses precision. lse: the
    logsumexp, when already computed."""
    z = torch.logsumexp(logits.float(), dim=-1) if lse is None else lse
    keep = targets != -100
    return (z.square() * keep).sum() / keep.sum().clamp(min=1)


def build_model(cfg, pad, untied_output=False):
    """Construct a model with the tokenizer's PAD index without changing the pilot."""
    old_pad = pilot.PAD
    try:
        pilot.PAD = pad
        return (UntiedCausalLM if untied_output else pilot.CausalLM)(cfg)
    finally:
        pilot.PAD = old_pad


def ids_for_session(tokenizer, session, tags, known_cats=None):
    # `session["cats"]` is derived from the entire session, including future
    # messages and photo labels. Do not expose it before predicting those
    # messages. Channel/year remain; inline photos retain their positions.
    # `known_cats` must come only from messages before the ones in `session`.
    # Years outside the tokenizer's year tags (2019-2028; public chat goes back to 2015) take the nearest one.
    # Clamped here, not in lm_tokenizer.py: that file's hash is part of the token cache key. 2026-11-27 Nerman
    # stage 1 crashed on <y2017>.
    causal_session = {**session, "cats": [], "year": min(max(int(session["year"]), 2019), 2028)}
    if known_cats and tags:
        tokens = tokenizer.session_tokens(causal_session, tags=tags, known_cats=known_cats)
    else:
        tokens = tokenizer.session_tokens(causal_session, tags=tags)
    return [tokenizer.id[t] for t in tokens]


MAX_KNOWN_CATS = 4


CARD_FIELDS = ("physical_description", "location", "behavior", "nicknames")


def card_text(cat, fields):
    """One cat's Catabase card as plain text: what it looks like, where, how it acts."""
    parts = [f"{cat}:"]
    for field in CARD_FIELDS:
        if fields.get(field):
            label = {"location": "lives at", "nicknames": "aka"}.get(field)
            text = fields[field].strip().rstrip(".")
            parts.append(f"{label} {text}." if label else f"{text}.")
    return " ".join(parts)


def load_cards(path, tokenizer, max_tokens):
    """{lowercase cat name: card token ids}, cut to max_tokens."""
    fields = collections.defaultdict(dict)
    for row in read_jsonl(path):
        fields[row["cat"]][row["field"]] = row["text"]
    return {cat.lower(): [tokenizer.id[t] for t in tokenizer.tokens(card_text(cat, f))][:max_tokens]
            for cat, f in fields.items()}


def cats_before(session, start, limit=MAX_KNOWN_CATS):
    """Cats named or pictured in messages before `start`, most recent last.

    Uses the session's own cat list as the roster, so detection matches the
    corpus build, but only looks at earlier messages: nothing from the
    messages being predicted can leak into the tag.
    """
    if not start:
        return []
    return recent_cats(cat_mentions(session, start), start, limit)


def recent_cats(mentions, start, limit=MAX_KNOWN_CATS):
    last = {}
    for position, cat in mentions:
        if position < start:
            last[cat] = max(position, last.get(cat, -1))
    return sorted(last, key=lambda c: (last[c], c))[-limit:]


def cat_mentions(session, stop=None):
    """(message position, cat) for every roster cat named or pictured in a message."""
    roster = session.get("cats") or []
    if not roster:
        return []
    found = []
    for position, msg in enumerate(session["msgs"][:stop]):
        text = msg.get("text") or ""
        pictured = {str(c).lower() for c in msg.get("photo", [])}
        for cat in roster:
            if cat in pictured or re.search(r"\b" + re.escape(cat) + r"\b", text, re.I):
                found.append((position, cat))
    return found


class TokenCache:
    """Training sessions tokenized once, so sampling a window is an array slice.

    Tokenizing on the fly in Python is about as slow as the GPU is fast, so it
    would cap training speed. Stored per session: every message's tokens, the
    message boundaries, year/channel/day and the cat mentions needed for cat
    tags. Windows built from it are identical to the uncached path.
    """

    VERSION = 1

    def __init__(self, tokens, msg_end, sess_msg, meta):
        self.tokens, self.msg_end, self.sess_msg = tokens, msg_end, sess_msg
        self.years, self.channels, self.days = meta["years"], meta["channels"], meta["days"]
        self.mentions = {int(k): [(p, c) for p, c in v] for k, v in meta["mentions"].items()}

    @classmethod
    def build(cls, sessions_path, offsets, tokenizer, progress=None):
        if len(tokenizer.vocab) > 65535:
            raise ValueError("vocabulary too large for the token cache")
        empty = {"year": 2020, "channel": "", "msgs": []}
        head = len(tokenizer.session_tokens(empty, tags=False)) - 1
        tokens, msg_end, sess_msg = array.array("H"), array.array("q"), array.array("q", [0])
        meta = {"years": [], "channels": [], "days": [], "mentions": {}}
        with sessions_path.open("rb") as fh:
            for n, offset in enumerate(offsets):
                fh.seek(offset)
                row = json.loads(fh.readline())
                for msg in row["msgs"]:
                    body = tokenizer.session_tokens({**row, "cats": [], "msgs": [msg]}, tags=False)[head:-1]
                    tokens.extend(tokenizer.id[t] for t in body)
                    msg_end.append(len(tokens))
                sess_msg.append(len(msg_end))
                meta["years"].append(row["year"])
                meta["channels"].append(row["channel"])
                meta["days"].append(row["day"])
                found = cat_mentions(row)
                if found:
                    meta["mentions"][n] = found
                if progress and n % 10000 == 0:
                    progress(n, len(offsets))
        return cls(np.frombuffer(tokens, dtype=np.uint16), np.frombuffer(msg_end, dtype=np.int64),
                   np.frombuffer(sess_msg, dtype=np.int64), meta)

    def save(self, path, key):
        tmp = path.with_name(path.stem + ".tmp.npz")
        meta = {"years": self.years, "channels": self.channels, "days": self.days,
                "mentions": {str(k): v for k, v in self.mentions.items()}, "key": key, "version": self.VERSION}
        np.savez(tmp, tokens=self.tokens, msg_end=self.msg_end, sess_msg=self.sess_msg,
                 meta=np.array(json.dumps(meta, ensure_ascii=False)))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, key):
        """Return the cache, or None when it is missing or was made from different inputs."""
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.get("key") != key or meta.get("version") != cls.VERSION:
                return None
            return cls(data["tokens"], data["msg_end"], data["sess_msg"], meta)

    def message_count(self, session):
        return int(self.sess_msg[session + 1] - self.sess_msg[session])

    def body(self, session, start, stop):
        first = int(self.sess_msg[session])
        stop = min(stop, self.message_count(session))
        begin = int(self.msg_end[first + start - 1]) if first + start else 0
        return self.tokens[begin:int(self.msg_end[first + stop - 1])].tolist()

    def body_parts(self, session, start, stop):
        """The same tokens as body(), as one list per message (for message dropout)."""
        first = int(self.sess_msg[session])
        stop = min(stop, self.message_count(session))
        begin = int(self.msg_end[first + start - 1]) if first + start else 0
        parts = []
        for end in self.msg_end[first + start:first + stop].tolist():
            parts.append(self.tokens[begin:end].tolist())
            begin = end
        return parts


def windows(ids, length):
    # Neighboring windows share one boundary token. Each next-token target is
    # scored once; context does not carry over between windows.
    for start in range(0, len(ids) - 1, length):
        window = ids[start:start + length + 1]
        if len(window) > 1:
            yield window


def message_windows(tokenizer, session, length, tags=True, cat_tags=False):
    """Validation windows shaped like the training draws (SessionSampler).

    Every window starts with the session's year/channel header at a message
    boundary and holds whole messages, packed until the next one would not fit.
    Fixed-length cuts (windows()) leave every window after the first without a
    header and starting mid-message, a shape training never shows; on long
    sessions that made validation loss rise while the model kept improving.
    Each message is scored once. A message longer than a whole window is scored
    up to the window's end only. With cat_tags, the header names the cats seen
    in earlier messages, as training does.
    """
    msgs = session["msgs"]
    empty = {**session, "msgs": []}
    head = len(ids_for_session(tokenizer, empty, False)) - 1
    bodies = [ids_for_session(tokenizer, {**session, "msgs": [msg]}, False)[head:-1] for msg in msgs]
    eos = tokenizer.id["<eos>"]
    start = 0
    while start < len(msgs):
        known = cats_before(session, start) if cat_tags and tags and start else None
        ids = ids_for_session(tokenizer, empty, tags, known)[:-1]
        stop = start
        while stop < len(msgs) and len(ids) + len(bodies[stop]) <= length + 1:
            ids += bodies[stop]
            stop += 1
        if stop == start:
            ids = (ids + bodies[start])[:length + 1]
            stop = start + 1
        elif stop == len(msgs) and len(ids) <= length:
            ids.append(eos)
        if len(ids) > 1:
            yield ids
        start = stop


# ---- Training-only augmentations (each off by default). Evaluation never uses them.

AUGMENT_MAX_SPLITS = 3  # a token may be split this many times in a row (BPE dropout depth cap)


def subword_split_table(tokenizer):
    """Map token id -> (left id, right id) for every token made by a BPE merge.

    A merge's result is the concatenation of its two parts, so the parts decode to
    the same text. The space mark stays on the first part because it is glued to
    the first letter (it is never a merge part on its own). Atomic/special tokens,
    byte tokens, placeholders, protected cat names (and their spaced forms), emoji
    and anything not built from word-piece characters are never split.
    """
    protected = tokenizer.protected | {SP + name for name in tokenizer.protected}
    chars = set(tokenizer.chars)
    table = {}
    for left, right in tokenizer.data["merges"]:
        token = left + right
        tid = tokenizer.id.get(token)
        if tid is None or tid in table or token in tokenizer.atomic or token in protected:
            continue
        if left not in tokenizer.id or right not in tokenizer.id or SP in right or BYTE.fullmatch(token):
            continue
        body = token[1:] if token.startswith(SP) else token
        if not body or not all(c in chars for c in body):
            continue
        table[tid] = (tokenizer.id[left], tokenizer.id[right])
    return table


def subword_dropout(ids, table, rate, rng):
    """BPE dropout on token ids: each splittable token is replaced by its two parts with
    probability `rate`, and each part may be split again (at most AUGMENT_MAX_SPLITS
    levels). Decodes to the same text as the input. rate 0 returns `ids` unchanged."""
    if not rate or not table:
        return ids
    out = []

    def emit(token, level):
        pair = table.get(token)
        if pair is not None and level < AUGMENT_MAX_SPLITS and rng.random() < rate:
            emit(pair[0], level + 1)
            emit(pair[1], level + 1)
        else:
            out.append(token)

    for token in ids:
        emit(token, 0)
    return out


def drop_messages(messages, rate, rng):
    """Keep each message with probability 1 - rate; at least one always remains."""
    keep = [rng.random() >= rate for _ in messages]
    if not any(keep):
        keep[rng.randrange(len(messages))] = True
    return [message for message, kept in zip(messages, keep) if kept]


def corrupt_inputs(x, pad, ordinary, rate, generator):
    """Replace each eligible INPUT token with probability `rate` by a uniform ordinary
    token id. Position 0 and padding are never changed; targets are not touched. The
    draws come from `generator`, not the global torch RNG."""
    if not rate:
        return x
    cpu = x.detach().cpu()
    eligible = cpu.ne(pad)
    eligible[:, 0] = False
    chosen = (torch.rand(cpu.shape, generator=generator) < rate) & eligible
    replacement = ordinary[torch.randint(len(ordinary), cpu.shape, generator=generator)]
    x.copy_(torch.where(chosen, replacement, cpu).to(x.device))
    return x


def make_batch(rows, pad, device, ignore=None, return_count=False):
    """`ignore[i]` holds positions in row i whose token is context only, never a target.

    return_count=True also returns the number of targets, counted before the copy to the device.
    """
    length = max(len(row) - 1 for row in rows)
    x = np.full((len(rows), length), pad, dtype=np.int64)
    y = np.full((len(rows), length), -100, dtype=np.int64)
    for i, row in enumerate(rows):
        n = len(row) - 1
        row = np.asarray(row, dtype=np.int64)
        x[i, :n] = row[:-1]
        y[i, :n] = row[1:]
        if ignore is not None and ignore[i]:
            # Same as the old list indexing: position 0 hits targets[-1], the row's last target.
            positions = np.fromiter(ignore[i], dtype=np.int64, count=len(ignore[i])) - 1
            positions[positions < 0] += n
            y[i, positions] = -100
    # Built on the CPU and sent in one copy each; per-row tensors were a profiled hot spot.
    if return_count:
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), int((y != -100).sum())
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def token_weight_matrix(shape, weight_spans, token_weights):
    """Loss weight of every target in a (rows, length) batch: 1, except the body tokens of main-corpus windows,
    which take their entry in token_weights. weight_spans[i] = ([(row offset of piece, sampler last_span), ...],
    row length); last_span = (header length, cache index of the first body token, body length) or None."""
    w = np.ones(shape, dtype=np.float32)
    for i, (spans, row_len) in weight_spans.items():
        for k, (offset, span) in enumerate(spans):
            if span is None:
                continue
            head, begin, body_len = span
            end = spans[k + 1][0] if k + 1 < len(spans) else row_len  # where the next piece starts
            first = offset + head  # row position of the first body token
            n = min(body_len, end - first)
            if n > 0:
                # the token at row position p is the target y[:, p - 1]
                w[i, first - 1:first - 1 + n] = token_weights[begin:begin + n]
    return w


def reply_mixture_loss(logits, targets, reply_rows, reply_share):
    """Combine per-token reply and ordinary-text losses with an explicit share."""
    losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                             ignore_index=-100, reduction="none").view_as(targets)
    valid = targets.ne(-100)
    reply_mask = torch.zeros_like(valid)
    reply_mask[reply_rows] = True
    reply_mask &= valid
    ordinary_mask = valid & ~reply_mask
    reply_count = int(reply_mask.sum())
    ordinary_count = int(ordinary_mask.sum())
    if not reply_count or not ordinary_count:
        return losses[valid].mean(), reply_count, ordinary_count
    reply_loss = losses[reply_mask].mean()
    ordinary_loss = losses[ordinary_mask].mean()
    return reply_share * reply_loss + (1 - reply_share) * ordinary_loss, reply_count, ordinary_count


SPEAKERS = [f"<s{i}>" for i in range(1, 9)]
# Cat names that are everyday words: most matches are the word, not the cat
# ("stop" matches in ~2,300 sessions). Left out of cat-balanced draws.
AMBIGUOUS_CAT_WORDS = {"stop", "chance", "rubber", "butter", "dumpster", "redacted", "stove",
                       "princess", "angel", "pumpkin"}


def is_bot_command(text: str) -> bool:
    """True for a message addressed to the bot, e.g. "tomcat show me boots"."""
    return " ".join(text.lower().split()).lstrip("@!/ ").startswith(("tomcat", "tom cat"))


def shuffle_speakers(ids, slot_ids, rng):
    """Relabel the anonymous speaker slots at random, consistently within one window.

    Slot numbers carry no identity (s1 is just whoever spoke first in the
    session), so this is a label-preserving augmentation, like a flip in vision.
    """
    order = slot_ids[:]
    rng.shuffle(order)
    mapping = dict(zip(slot_ids, order))
    return [mapping.get(t, t) for t in ids]


PLACEHOLDER_TOKENS = frozenset({"<url>", "@user", "#channel"})
WHITESPACE_TOKENS = frozenset({SP, "<nl>"})


def placeholder_only(text_tokens):
    """True when a message's text is only URL/mention placeholders and whitespace.

    `text_tokens` are the message's text tokens as strings (no speaker, reply
    or attachment tokens). At least one placeholder is required.
    """
    return (any(t in PLACEHOLDER_TOKENS for t in text_tokens)
            and all(t in PLACEHOLDER_TOKENS or t in WHITESPACE_TOKENS for t in text_tokens))


def quote_positions(ids, tokenizer):
    """Positions of quoted (replied-to) text: <quote> through <quote_end>, inclusive.

    The quote is always context only, whatever the masking options. A window that
    starts inside a quote has a <quote_end> with no <quote> before it, so everything
    up to that marker is quote text; a window that ends inside one is quote to its end.
    Tokenizers without the quote markers have no quote positions.
    """
    open_id, close_id = tokenizer.id.get("<quote>"), tokenizer.id.get("<quote_end>")
    if open_id is None or close_id is None:
        return set()
    found, start = set(), None
    for i, t in enumerate(ids):
        if t == open_id:
            start = i
        elif t == close_id:
            found.update(range(0 if start is None else start, i + 1))
            start = None
    if start is not None:
        found.update(range(start, len(ids)))
    return found


_CASE_MARKERS = frozenset({"<cap>", "<caps>", "<low>", "<title>", "<mixed>"})
_COMMAND_STRIP = "@!/ "


def _command_start_classes(tokenizer):
    """Per token id: 0 = adds no text that is_bot_command keeps, 1 = decides "not a command",
    2 = could start a command (or is unclear), so decode the message for real.

    Cached on the tokenizer. Used only to skip decoding messages that cannot be
    bot commands; anything unclear is decoded, so results match exactly.
    """
    cached = getattr(tokenizer, "_command_start_classes", None)
    if cached is not None:
        return cached

    def first_kept(text):
        """Class of a piece of text when nothing before it was kept."""
        kept = text.lower().lstrip(_COMMAND_STRIP)
        kept = kept.lstrip() if kept[:1].isspace() else kept
        if not kept:
            return 0
        if kept != kept.lstrip(_COMMAND_STRIP) or kept[0] == "t":
            return 2
        return 1

    atomic = getattr(tokenizer, "atomic", None)
    if atomic is None:
        # Not a real Tokenizer (test stand-ins): no shortcut, decode every message.
        classes = [2] * len(tokenizer.vocab)
        tokenizer._command_start_classes = classes
        return classes
    classes = []
    for t in tokenizer.vocab:
        if BYTE.fullmatch(t):
            classes.append(2)
        elif t in _CASE_MARKERS:
            classes.append(0)
        elif t.startswith("<upper") and t.endswith(">"):
            # Writes nothing after <mixed>; otherwise is written as "<upperN>", not a command.
            classes.append(0)
        elif t in atomic:
            text = {SP: " ", "<nl>": "\n"}.get(t, t)
            classes.append(first_kept(text))
        else:
            body = t[1:] if t.startswith(SP) else t
            if not body or body[0].isspace() or body[0] in _COMMAND_STRIP:
                classes.append(2)
                continue
            # Every way decode can case a word: as is, <cap>, <caps>, <title> (<mixed> is a mix of the first two).
            variants = (body, body[:1].upper() + body[1:], body.upper(), body.title())
            classes.append(max(2 if first_kept(v) == 0 else first_kept(v) for v in variants))
    tokenizer._command_start_classes = classes
    return classes


def maybe_bot_command(body_ids, tokenizer):
    """is_bot_command(decode(body)), skipping the decode when the first kept token rules it out."""
    if not body_ids:
        return False
    classes = _command_start_classes(tokenizer)
    for t in body_ids:
        c = classes[t]
        if c == 1:
            return False
        if c == 2:
            return is_bot_command(tokenizer.decode([tokenizer.vocab[k] for k in body_ids]))
    return False


def non_chat_positions(ids, tokenizer, slot_ids, placeholders=False):
    """Positions that stay visible as context but are not trained as output.

    The header tags (year, channel, cats) are inputs the model is given, and a
    member's command to the bot ("tomcat show me boots") is something the bot
    itself must never write. With placeholders=True, a message whose text is
    only <url>/@user/#channel placeholders (plus whitespace) is also context
    only. Masked positions are the body after the speaker slot through the
    end-of-message token, exactly as for bot commands; the speaker slot itself
    stays a target in both cases, as it always has. Quoted text (quote_positions)
    is always masked too, and is not part of the message text checked here.
    """
    slots, re_id, eom = set(slot_ids), tokenizer.id["<re>"], tokenizer.id["<eom>"]
    attachment_ids = {tokenizer.id[t] for t in ("<photo>", "<img>") if t in tokenizer.id}
    placeholder_ids = {tokenizer.id[t] for t in PLACEHOLDER_TOKENS if t in tokenizer.id}
    whitespace_ids = {tokenizer.id[t] for t in WHITESPACE_TOKENS if t in tokenizer.id}
    quoted = quote_positions(ids, tokenizer)
    skip, first = set(quoted), next((i for i, t in enumerate(ids) if t in slots), len(ids))
    skip.update(range(1, first))
    i = first
    while i < len(ids):
        if ids[i] not in slots or (i and ids[i - 1] == re_id):
            i += 1
            continue
        end = next((j for j in range(i + 1, len(ids)) if ids[j] == eom), len(ids) - 1)

        def content():
            # Lazy, so the checks below stop at the first token that settles them.
            for k in range(i + 1, end):
                if ids[k] != re_id and k not in quoted and not (ids[k] in slots and ids[k - 1] == re_id):
                    yield k

        masked = maybe_bot_command([ids[k] for k in itertools.islice(content(), 8)], tokenizer)
        if not masked and placeholders:
            # placeholder_only() on the text before the first attachment (a photo label is
            # not message text), stopping at the first token that is neither kind.
            seen_placeholder = False
            for k in content():
                t = ids[k]
                if t in attachment_ids:
                    break
                if t in placeholder_ids:
                    seen_placeholder = True
                elif t not in whitespace_ids:
                    seen_placeholder = False
                    break
            masked = seen_placeholder
        if masked:
            skip.update(range(i + 1, end + 1))
        i = end + 1
    return skip


def training_ignore(rows, tokenizer, slot_ids, mask_non_chat=False, placeholders=False):
    """Per-row context-only positions for make_batch, as training and evaluation both use them.

    None when nothing can be masked (no masking option, no quote markers and no name pointers), which
    keeps the original batches exactly. With name pointers, <name_other> (someone outside the chat) is never a
    target, so the model does not learn to bring up absent people.
    """
    other = tokenizer.id.get("<name_other>") if getattr(tokenizer, "names", False) else None
    if not mask_non_chat and "<quote>" not in tokenizer.id and other is None:
        return None
    if mask_non_chat:
        out = [non_chat_positions(row, tokenizer, slot_ids, placeholders) for row in rows]
    elif "<quote>" in tokenizer.id:
        out = [quote_positions(row, tokenizer) for row in rows]
    else:
        out = [set() for _ in rows]
    if other is not None:
        out = [set(found) | {j for j, t in enumerate(row) if t == other} for found, row in zip(out, rows)]
    return out


def packed_ignore(row, pieces, tokenizer, slot_ids, mask_non_chat=False, placeholders=False):
    """make_batch ignore positions for a row made of pieces (lengths) joined by --pack.

    Each piece gets the positions training_ignore gives it alone, shifted to where it sits, and the first
    token of every piece after the first is not a target (nothing before it predicts it). A one-piece row
    gets exactly what training_ignore gives it.
    """
    positions, start = set(), 0
    for n in pieces:
        alone = training_ignore([row[start:start + n]], tokenizer, slot_ids, mask_non_chat, placeholders)
        if alone is not None:
            positions.update(start + p for p in alone[0])
        if start:
            positions.add(start)
        start += n
    return positions


def index_sessions(path):
    """Index by first message snowflake, which orders sessions across channels."""
    index = collections.defaultdict(list)
    validation_days = set()
    with path.open("rb") as fh:
        while True:
            offset = fh.tell()
            line = fh.readline()
            if not line:
                break
            row = json.loads(line)
            first_message = int(row["id"].rsplit("_", 1)[-1])
            index[row["split"]].append((first_message, offset))
            if row["split"] == "val":
                validation_days.add((row["channel"], row["day"]))
    for entries in index.values():
        entries.sort()
    return index, validation_days


def session_stream(path, index, tokenizer, split, length, rng, dropout=0, limit=0, use_context=True, stats=None,
                   windowing="fixed", cat_tags=False):
    # windowing="messages" cuts message_windows() (validation in lm_train); "fixed" is windows().
    entries = index.get(split, [])
    if limit:
        entries = entries[:limit]
    with path.open("rb") as fh:
        for _, offset in entries:
            fh.seek(offset)
            row = json.loads(fh.readline())
            if stats is not None:
                stats["session_visits"] += 1
                day = row["day"]
                stats["first_day"] = min(stats.get("first_day", day), day)
                stats["last_day"] = max(stats.get("last_day", day), day)
            tags = rng.random() >= dropout
            if use_context and windowing == "messages":
                yield from message_windows(tokenizer, row, length, tags, cat_tags)
            elif use_context:
                yield from windows(ids_for_session(tokenizer, row, tags), length)
            else:
                # The control sees the same messages, but each one starts a
                # new sequence; channel/year/cat tags and speaker/reply slots
                # are retained. Session and message traversal stays ordered.
                for message in row["msgs"]:
                    single = {**row, "msgs": [message]}
                    yield from windows(ids_for_session(tokenizer, single, tags), length)


def validation_index(index, limit, sampling):
    """Select a deterministic, chronological validation subset across the period."""
    entries = index.get("val", [])
    if limit >= len(entries):
        selected = entries
    elif sampling == "first":
        selected = entries[:limit]
    elif limit == 1:
        selected = [entries[len(entries) // 2]]
    else:
        selected = [entries[i * (len(entries) - 1) // (limit - 1)] for i in range(limit)]
    return {**index, "val": selected}


def dense_stream(path, tokenizer, length, excluded_days):
    for row in read_jsonl(path):
        # Prevent known validation channel-days from being repeated as dense
        # lines. Cross-channel/thread aliases and near-duplicates may remain.
        if (row["channel"], row["day"]) in excluded_days:
            continue
        session = {"year": int(row["day"][:4]), "channel": row["channel"],
                   "cats": row.get("cats", []), "msgs": [{"s": 1, "text": row["text"]}]}
        yield from windows(ids_for_session(tokenizer, session, False), length)


class SessionSampler:
    """Draw training windows from anywhere in the corpus.

    Chronological traversal means a short run only ever sees the oldest
    sessions. Here each draw picks a session (in proportion to its size, so
    every stretch of chat is about equally likely), then a starting message,
    and returns one window that begins with the session's year/channel header.
    Draws depend only on the two random generators, so saving and restoring
    their state resumes the exact same sequence.
    """

    def __init__(self, path, index, tokenizer, length, rng, tag_rng, dropout=0.0, use_context=True, stats=None,
                 cat_tags=True, cache=None, cat_balance=0.0, cat_rng=None, augment=None, message_rate=0.0,
                 message_rng=None):
        # augment: optional training-only function on the whole id list, applied before the length cut.
        # message_rate: training-only per-message removal inside the window (message_rng).
        self.augment, self.message_rate, self.message_rng = augment, message_rate, message_rng
        self.cache, self.headers = cache, {}
        self.cat_balance, self.cat_rng, self.by_cat = cat_balance, cat_rng, None
        if cat_balance and cache is None:
            raise ValueError("cat balance needs the token cache")
        every = sorted(offset for entries in index.values() for _, offset in entries)
        size = {a: b - a for a, b in zip(every, every[1:] + [path.stat().st_size])}
        self.offsets = [offset for _, offset in index.get("train", [])]
        if not self.offsets:
            raise ValueError("No eligible training examples")
        self.cumulative = list(itertools.accumulate(size[o] for o in self.offsets))
        self.path, self.tokenizer, self.length = path, tokenizer, length
        self.rng, self.tag_rng, self.dropout = rng, tag_rng, dropout
        self.use_context, self.stats, self.fh = use_context, stats, None
        self.cat_tags = cat_tags
        # Optional Catabase cards (set by main): {cat: ids}, placed after the header of a
        # window whose most recent known cat has one. last_card = (start, end) of the
        # card in the window just returned, or None, so the caller can mask it.
        self.cards, self.card_rate, self.card_rng, self.card_tag, self.last_card = None, 0.0, None, None, None
        # (header length, first body token's index in cache.tokens, body length) of the window just returned, for
        # --token-weights; None when the window's body is not one contiguous cache slice.
        self.last_span = None

    def _cat_pick(self, span):
        """A window around a mention of a cat chosen with weight sqrt(sessions it is in).

        Size-proportional sampling mostly shows the few famous cats; this is
        class-balanced oversampling for the rest, still on real member text.
        """
        if self.by_cat is None:
            found = collections.defaultdict(list)
            for session, mentions in self.cache.mentions.items():
                for position, cat in mentions:
                    found[cat].append((session, position))
            cats = sorted(c for c, v in found.items()
                          if len({s for s, _ in v}) >= 3 and c not in AMBIGUOUS_CAT_WORDS)
            weights = [len({s for s, _ in found[c]}) ** 0.5 for c in cats]
            self.by_cat = (cats, list(itertools.accumulate(weights)), found)
        cats, cumulative, found = self.by_cat
        cat = cats[min(bisect.bisect_right(cumulative, self.cat_rng.random() * cumulative[-1]), len(cats) - 1)]
        session, position = found[cat][self.cat_rng.randrange(len(found[cat]))]
        return session, max(0, position - self.cat_rng.randrange(span // 2 + 1))

    def _cached(self):
        # Makes the same random draws, in the same order, as the uncached path below
        # (cat-balanced draws use their own generator and only happen when enabled).
        cache, span = self.cache, (1 if not self.use_context else self.length // 3 + 2)
        while True:
            if self.cat_balance and self.cat_rng.random() < self.cat_balance:
                session, start = self._cat_pick(span)
                tags = self.tag_rng.random() >= self.dropout
                count = cache.message_count(session)
                if self.stats is not None:
                    self.stats["cat_balanced_windows"] = self.stats.get("cat_balanced_windows", 0) + 1
            else:
                pick = bisect.bisect_right(self.cumulative, self.rng.random() * self.cumulative[-1])
                session = min(pick, len(self.offsets) - 1)
                tags = self.tag_rng.random() >= self.dropout
                count = cache.message_count(session)
                start = self.rng.randrange(count)
            year, channel = cache.years[session], cache.channels[session]
            known = (recent_cats(cache.mentions.get(session, ()), start)
                     if self.cat_tags and tags and start else None)
            if known:
                header = ids_for_session(self.tokenizer, {"year": year, "channel": channel, "msgs": []}, tags, known)[:-1]
            else:
                header = self.headers.get((year, channel, tags))
                if header is None:
                    header = ids_for_session(self.tokenizer, {"year": year, "channel": channel, "msgs": []}, tags)[:-1]
                    self.headers[(year, channel, tags)] = header
            if self.message_rate:
                parts = drop_messages(cache.body_parts(session, start, start + span), self.message_rate,
                                      self.message_rng)
                body = [t for part in parts for t in part]
            else:
                body = cache.body(session, start, start + span)
            first = int(cache.sess_msg[session])
            self.last_span = None if self.message_rate else (
                len(header), int(cache.msg_end[first + start - 1]) if first + start else 0, len(body))
            self.last_card = None
            if known and self.cards and self.augment is None and self.card_rng.random() < self.card_rate:
                card = self.cards.get(known[-1])
                if card:  # tag, the cat's Catabase card, tag: context only (never a target)
                    self.last_card = (len(header), len(header) + len(card) + 2)
                    header = header + [self.card_tag] + card + [self.card_tag]
                    if self.last_span:
                        self.last_span = (len(header), *self.last_span[1:])
            ids = header + body
            if start + span >= count:
                ids.append(self.tokenizer.id["<eos>"])
            if self.augment is not None:
                ids = self.augment(ids)
                self.last_span = None
            ids = ids[:self.length + 1]
            if len(ids) < 2:
                continue
            if self.stats is not None:
                self.stats["session_visits"] += 1
                day = cache.days[session]
                self.stats["first_day"] = min(self.stats.get("first_day", day), day)
                self.stats["last_day"] = max(self.stats.get("last_day", day), day)
            return ids

    def __next__(self):
        if self.cache is not None:
            return self._cached()
        if self.fh is None:
            self.fh = self.path.open("rb")
        while True:
            pick = bisect.bisect_right(self.cumulative, self.rng.random() * self.cumulative[-1])
            self.fh.seek(self.offsets[min(pick, len(self.offsets) - 1)])
            row = json.loads(self.fh.readline())
            tags = self.tag_rng.random() >= self.dropout
            msgs = row["msgs"]
            start = self.rng.randrange(len(msgs))
            # A message is at least three tokens (speaker, text, end), so this many always fills a window.
            span = 1 if not self.use_context else self.length // 3 + 2
            kept = msgs[start:start + span]
            if self.message_rate:
                kept = drop_messages(kept, self.message_rate, self.message_rng)
            part = {**row, "msgs": kept}
            known = cats_before(row, start) if self.cat_tags and tags else None
            ids = ids_for_session(self.tokenizer, part, tags, known)
            if start + span < len(msgs):
                ids = ids[:-1]  # the conversation continues; drop the end-of-session mark
            if self.augment is not None:
                ids = self.augment(ids)
            ids = ids[:self.length + 1]
            if len(ids) < 2:
                continue
            if self.stats is not None:
                self.stats["session_visits"] += 1
                day = row["day"]
                self.stats["first_day"] = min(self.stats.get("first_day", day), day)
                self.stats["last_day"] = max(self.stats.get("last_day", day), day)
            return ids


class DenseSampler:
    """Draw dense cat lines at random (same held-out filtering as dense_stream)."""

    def __init__(self, path, tokenizer, length, excluded_days, rng, augment=None):
        self.rows = [row for row in read_jsonl(path) if (row["channel"], row["day"]) not in excluded_days]
        if not self.rows:
            raise ValueError("No eligible dense training lines")
        self.tokenizer, self.length, self.rng, self.augment = tokenizer, length, rng, augment

    def __next__(self):
        row = self.rows[self.rng.randrange(len(self.rows))]
        session = {"year": int(row["day"][:4]), "channel": row["channel"],
                   "cats": row.get("cats", []), "msgs": [{"s": 1, "text": row["text"]}]}
        ids = ids_for_session(self.tokenizer, session, False)
        if self.augment is not None:
            ids = self.augment(ids)
        return ids[:self.length + 1]


class SyntheticSampler:
    """Draw generated cat-fact sessions (AJ's tagged exception), each marked with a tag token after <bos>.

    The tag lets the model keep generated wording apart from real chat; deployment runs without it.
    """

    def __init__(self, path, tokenizer, length, rng, tag):
        self.rows = list(read_jsonl(path))
        if not self.rows:
            raise ValueError("No synthetic sessions")
        if tag not in tokenizer.id:
            raise ValueError(f"synthetic tag {tag} is not in the tokenizer")
        self.tokenizer, self.length, self.rng, self.tag = tokenizer, length, rng, tokenizer.id[tag]

    def __next__(self):
        row = self.rows[self.rng.randrange(len(self.rows))]
        session = {"year": int(row["year"]), "channel": row["channel"], "cats": [], "msgs": row["msgs"]}
        ids = ids_for_session(self.tokenizer, session, False)
        return (ids[:1] + [self.tag] + ids[1:])[:self.length + 1]


class SelfTrainSampler:
    """Judged-good model replies (lm_selftrain.py train.jsonl) after their real conversation.

    Each row is the real conversation (year/channel header, no cat tags, as the reply was
    generated from) then the reply opener and the model's reply tokens. Only the reply is a
    target: next() returns (ids, start) and every position before `start` is context only.
    Rows are drawn in proportion to their weight. An optional tag after <bos> marks the
    slice so it can be switched on at sampling time.
    """

    def __init__(self, paths, tokenizer, length, rng, tag=None):
        if tag is not None and tag not in tokenizer.id:
            raise ValueError(f"self-train tag {tag} is not in the tokenizer")
        self.rng, self.rows, weights, self.skipped = rng, [], [], 0
        for path in paths:
            for r in read_jsonl(path):
                session = {"year": int(r["year"]), "channel": r["channel"], "cats": [], "msgs": r["context"]}
                ids = ids_for_session(tokenizer, session, True)[:-1]  # drop <eos>
                if tag is not None:
                    ids = ids[:1] + [tokenizer.id[tag]] + ids[1:]
                # A row without "re" (lm_style_corpus.py: a message that isn't a Discord reply) opens with the slot only.
                opener = [tokenizer.id[t] for t in ((f"<s{r['speaker']}>", "<re>", f"<s{r['re']}>")
                                                    if r.get("re") else (f"<s{r['speaker']}>",))]
                start = len(ids) + len(opener)
                ids = ids + opener + [tokenizer.id[t] for t in r["tokens"]]
                if len(ids) > length + 1:
                    self.skipped += 1
                    continue
                self.rows.append((ids, start))
                weights.append(float(r["weight"]))
        if not self.rows:
            raise ValueError("No self-train rows")
        self.cumulative = list(itertools.accumulate(weights))

    def __next__(self):
        return self.rng.choices(self.rows, cum_weights=self.cumulative)[0]


def save_checkpoint(path, payload):
    """Write the resumable state without ever leaving a half-written file in its place."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def cycle(factory):
    while True:
        had_rows = False
        for row in factory():
            had_rows = True
            yield row
        if not had_rows:
            raise ValueError("No eligible training examples")


@torch.inference_mode()
def evaluate(model, rows, pad, device, batch_size, ignore=None):
    """Mean loss per scored token. `ignore[i]` (as for make_batch) keeps positions out of the score."""
    model.eval()
    loss, count = 0.0, 0
    for start in range(0, len(rows), batch_size):
        chunk_ignore = None if ignore is None else ignore[start:start + batch_size]
        x, y = make_batch(rows[start:start + batch_size], pad, device, chunk_ignore)
        logits = model(x)
        loss += F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum").item()
        count += y.ne(-100).sum().item()
    if not count:
        raise ValueError("No validation tokens")
    return {"nats_per_token": loss / count, "tokens": count, "windows": len(rows)}


def evaluate_masked(model, rows, pad, device, batch_size, ignore):
    """(masked, unmasked) evaluation results. Without any ignored position both are the same result."""
    masked = evaluate(model, rows, pad, device, batch_size, ignore)
    if ignore is None:
        return masked, masked
    return masked, evaluate(model, rows, pad, device, batch_size)


def text_context(header, earlier, current, piece_length, length):
    """Context for scoring the next `piece_length` text tokens, shaped like a training window.

    Training windows always open with the session's header and then hold whole messages from
    some message on (SessionSampler, message_windows). So the context is the header, then as
    many of the most recent earlier messages (`earlier`: token lists, each ending in <eom>) as
    fit whole, then the current message so far (`current`: its speaker/reply prefix plus the
    text before the piece). Cutting a flat history from the left instead dropped the header
    and started mid-message on long sessions, so scores were not comparable across context
    lengths. Only a current message too long for the window loses its own start; the header
    stays even then. `context + piece[:-1]` is at most `length` tokens.
    """
    limit = length - piece_length + 1
    room = limit - len(header)
    if room <= 0:  # header alone fills the window (tiny test windows only)
        return (header + current)[-limit:]
    if len(current) >= room:
        return header + current[len(current) - room:]
    kept, used = [], len(current)
    for message in reversed(earlier):
        if used + len(message) > room:
            break
        kept.append(message)
        used += len(message)
    return header + [t for message in reversed(kept) for t in message] + current


@torch.inference_mode()
def evaluate_text_bytes(model, path, index, tokenizer, comparison_tokenizers, device, length, limit):
    """Text-only conditional log loss, on text exactly represented by every tokenizer."""
    model.eval()
    count = byte_count = skipped = 0
    loss = 0.0
    paired_loss = paired_no_prior_loss = 0.0
    paired_count = paired_bytes = 0
    forbidden = {"<unk>", "<emoji_rare>", "<xemoji>"}

    def score(target, header, earlier, prefix):
        total = 0.0
        pos = 0
        while pos < len(target):
            piece = target[pos:pos + max(1, length // 2)]
            context = text_context(header, earlier, prefix + target[:pos], len(piece), length)
            x = torch.tensor([context + piece[:-1]], dtype=torch.long, device=device)
            logp = F.log_softmax(model(x)[0, len(context)-1:], dim=-1)
            target_tensor = torch.tensor(piece, dtype=torch.long, device=device)
            total -= logp.gather(1, target_tensor[:, None]).sum().item()
            pos += len(piece)
        return total

    with path.open("rb") as fh:
        for _, offset in index.get("val", [])[:limit]:
            fh.seek(offset)
            row = json.loads(fh.readline())
            empty = {**row, "msgs": []}
            header = ids_for_session(tokenizer, empty, True)[:-1]
            earlier, earlier_tokens = [], 0
            for message_number, message in enumerate(row["msgs"]):
                text = message["text"]
                blank = {**message, "text": ""}
                stub = {**row, "msgs": [blank]}
                # The blank message is [bos, year, speaker/reply, attachment,
                # eom, eos]. Attachments occur after text in normal messages.
                body = ids_for_session(tokenizer, stub, False)[2:-2]
                prefix_length = 3 if message.get("re") else 1
                if tokenizer.id.get("<quote_end>") in body:
                    # A quoted reply: the quote comes before the text, so it is history, not suffix.
                    prefix_length = body.index(tokenizer.id["<quote_end>"]) + 1
                prefix, suffix = body[:prefix_length], body[prefix_length:]
                tokens = tokenizer.tokens(text)
                target = [tokenizer.id[t] for t in tokens]
                exact = bool(text) and tokenizer.decode(tokens) == text and not forbidden.intersection(tokens)
                if exact:
                    for other in comparison_tokenizers:
                        other_tokens = other.tokens(text)
                        if other.decode(other_tokens) != text or forbidden.intersection(other_tokens):
                            exact = False
                            break
                if exact and target:
                    full_loss = score(target, header, earlier, prefix)
                    loss += full_loss
                    byte_len = len(text.encode("utf-8"))
                    byte_count += byte_len
                    count += 1
                    if message_number:
                        # Same model, current message, tags, and target; only
                        # preceding session messages are omitted in this pair.
                        paired_loss += full_loss
                        paired_no_prior_loss += score(target, header, [], prefix)
                        paired_count += 1
                        paired_bytes += byte_len
                elif text:
                    skipped += 1
                earlier.append(prefix + target + suffix + [tokenizer.id["<eom>"]])
                earlier_tokens += len(earlier[-1])
                while earlier_tokens > length:  # the oldest message can no longer fit whole
                    earlier_tokens -= len(earlier.pop(0))
    return {"bits_per_utf8_byte": loss / (math.log(2) * byte_count) if byte_count else None,
            "messages": count, "utf8_bytes": byte_count, "excluded_messages": skipped,
            "comparison_tokenizers": len(comparison_tokenizers) + 1,
            "context_ablation": {"messages": paired_count, "utf8_bytes": paired_bytes,
                "with_prior_bits_per_byte": paired_loss / (math.log(2) * paired_bytes) if paired_bytes else None,
                "without_prior_bits_per_byte": paired_no_prior_loss / (math.log(2) * paired_bytes) if paired_bytes else None,
                "difference_bits_per_byte": (paired_no_prior_loss - paired_loss) / (math.log(2) * paired_bytes) if paired_bytes else None,
                "method": "Same message targets, model, tags and current-message speaker/reply; omit earlier messages only. Positive difference favors prior context."},
            "method": "Text tokens only, conditioned on the session header plus the most recent earlier messages that fit whole (as training windows are built); divide total negative log likelihood by original UTF-8 bytes and ln(2). Include only exact round trips without unknown/folded tokens across every supplied tokenizer. No end marker is scored.",
            "context_rule": "header_whole_messages"}


@torch.inference_mode()
def score_quiz(model, tokenizer, path, device, length, limit):
    model.eval()
    cats = collections.defaultdict(list)
    ties = 0
    n = 0
    items = list(read_jsonl(path))
    if limit and len(items) > limit:
        items = random.Random(1771).sample(items, limit)
    for item in items:
        scores = []
        for text in [item["true"], *item["foils"]]:
            prefix = [tokenizer.id["<bos>"], tokenizer.id.get(f"<y{item['day'][:4]}>", tokenizer.id["<unk>"]),
                      tokenizer.id["<s1>"]]
            targets = tokenizer.encode(text) + [tokenizer.id["<eom>"]]
            sequence = prefix + targets
            score = 0.0
            # Match training's non-overlapping context windows and score each
            # text/end target once, excluding the steering/prefix tokens.
            for start in range(0, len(sequence) - 1, length):
                window = sequence[start:start + length + 1]
                x = torch.tensor([window[:-1]], dtype=torch.long, device=device)
                logp = F.log_softmax(model(x)[0], dim=-1)
                first = max(0, len(prefix) - 1 - start)
                if first < len(window) - 1:
                    targets_tensor = torch.tensor(window[first + 1:], dtype=torch.long, device=device)
                    score += logp[first:].gather(1, targets_tensor[:, None]).sum().item()
            scores.append(score)
        best = max(scores)
        winners = [i for i, value in enumerate(scores) if abs(value-best) < 1e-8]
        ties += len(winners) > 1
        # Fractional credit makes an all-tied model's expected score 25%.
        credit = 1 / len(winners) if 0 in winners else 0.0
        cats[item["cat"]].append(credit)
        n += 1
    return {"items": n, "cats": len(cats), "ties": ties,
            "accuracy": sum(sum(v) for v in cats.values()) / n if n else None,
            "macro_cat_accuracy": sum(sum(v)/len(v) for v in cats.values()) / len(cats) if cats else None,
            "method": "summed log likelihood of full text and end marker; fractional tie credit; sample seed 1771"}


PERIODIC_EVAL_SEED = 1771  # fixed, not --seed: every run in a sweep scores the same sessions


def periodic_eval_rows(path, index, tokenizer, length, count, windowing="fixed", cat_tags=False):
    """Windows for the fixed periodic-evaluation subset of validation sessions.

    Chosen once from the validation sessions with a fixed seed, kept in
    chronological order, and windowed exactly like the end-of-run validation
    (no tag dropout; windowing and cat_tags as for session_stream).
    Returns (rows, number of sessions chosen).
    """
    entries = index.get("val", [])
    chosen = sorted(random.Random(PERIODIC_EVAL_SEED).sample(entries, min(count, len(entries))))
    if not chosen:
        raise ValueError("No held-out validation sessions for periodic evaluation")
    rows = list(session_stream(path, {**index, "val": chosen}, tokenizer, "val", length, random.Random(0),
                               windowing=windowing, cat_tags=cat_tags))
    return rows, len(chosen)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", "--corpus-dir", dest="corpus", type=Path, default=PRIVATE / "corpus",
                    help="Directory holding sessions.jsonl, cat_lines_train.jsonl, cat_quiz.jsonl and the "
                         "validation sessions (a corpus build such as cache/tomcat_lm/corpus_v2)")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--comparison-tokenizer", type=Path, action="append", default=[],
                    help="Other tokenizer(s) whose exact round trips define the shared byte-evaluation subset; pass the same complete set for every trial")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true", help="Allow replacing an existing checkpoint or report")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--cuda-memory-fraction", type=float)
    ap.add_argument("--patience-evals", type=int, default=0,
                    help="Stop after this many validation checks without a new best (0 disables)")
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--feedforward", type=int, default=512)
    ap.add_argument("--loops", type=int, default=1,
                    help="run the block stack this many times with shared weights (looped transformer); eval default")
    ap.add_argument("--loop-max", type=int, default=0,
                    help="if > 0, each training batch draws 1..loop-max loops (eval uses --loops)")
    ap.add_argument("--untie-output-embeddings", action="store_true",
                    help="Research control: use separate input and output token tables")
    ap.add_argument("--depth-init", action="store_true",
                    help="new models: start each block's attention-output and feed-forward-down layers at "
                         "0.02 / sqrt(2 x layers) (GPT-2), so a deep model starts stable. No effect on weights "
                         "loaded with --init-from or --resume")
    ap.add_argument("--kv-heads", type=int, default=0,
                    help="grouped-query attention: this many key/value heads, each shared by heads / kv-heads query "
                         "heads (must divide --heads); 0 = one per query head, as before")
    ap.add_argument("--split-qkv", action="store_true",
                    help="separate query, key and value matrices, so Muon orthogonalizes each on its own "
                         "(implied by --kv-heads)")
    ap.add_argument("--qk-norm", action="store_true",
                    help="RMSNorm on each head's queries and keys before RoPE (stabler deep bf16 training)")
    ap.add_argument("--z-loss", type=float, default=0.0,
                    help="weight on the mean squared log-sum-exp of the output scores at target positions "
                         "(PaLM uses 1e-4): keeps the scores near zero for bf16. Logged train loss excludes it")
    ap.add_argument("--logit-softcap", type=float, default=0.0,
                    help="output scores pass through cap * tanh(score / cap); Gemma 2 uses 30. 0 = off")
    ap.add_argument("--value-residual", action="store_true",
                    help="each later block mixes the first block's attention values into its own, with two "
                         "learned weights (ResFormer)")
    ap.add_argument("--unet-skips", action="store_true",
                    help="block i's output is added, with a learned weight, to the input of block layers-1-i "
                         "(first half of the stack only)")
    ap.add_argument("--head-gate", action="store_true",
                    help="a learned sigmoid gate per attention head on its output (gated attention)")
    ap.add_argument("--single-scale-norm", action="store_true",
                    help="outlier-safe: each block norm and the final norm has one learned gain, not one per channel")
    ap.add_argument("--embed-proj", action="store_true",
                    help="outlier-safe: learned width x width matrices after the token embedding and before the "
                         "output scores, starting orthogonal (Muon trains them)")
    ap.add_argument("--nerman", action="store_true",
                    help="Nerman's architecture: --depth-init --kv-heads 4 --qk-norm --z-loss 1e-4 "
                         "--logit-softcap 30 --value-residual --unet-skips --head-gate --single-scale-norm "
                         "--embed-proj (explicit values win)")
    ap.add_argument("--adam-lr-scale", type=float, default=1.0,
                    help="with --optimizer muon: the AdamW group (embeddings, norm gains) runs at this multiple "
                         "of the learning rate")
    ap.add_argument("--repeat-ul", type=float, default=0.0,
                    help="stage 2: weight on self-repeat unlikelihood, -log(1 - p) of each content word already "
                         "used earlier in the same message (stopwords, laughter, cat sounds, cat names, emoji and "
                         "short words exempt). Logged train loss excludes it")
    ap.add_argument("--flip-weight", type=float, default=0.0,
                    help="stage 2: weight on the flip margin, softplus(gap - (log P real reply - log P flipped "
                         "copy)). One token of the window's last reply is swapped (yes/no, like/hate, :) vs :(, a "
                         "cat named earlier for one not in the chat, or the addressee slot); the flipped copy is "
                         "only pushed down. Costs one extra forward pass of --flip-rows rows per update")
    ap.add_argument("--flip-rows", type=int, default=4, help="flipped copies per update (fixed, so one shape)")
    ap.add_argument("--flip-gap", type=float, default=1.0, help="nats the real reply should beat its flip by")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=0, help="maximum updates; 0 means time limit only")
    ap.add_argument("--seconds", type=float, default=None,
                    help="maximum training seconds (wall clock, including evaluation); 0 means no time limit. "
                         "Default 1200, or no time limit when --target-tokens is given")
    ap.add_argument("--target-tokens", type=int, default=0,
                    help="stop once this many supervised training target tokens have been trained (total across "
                         "resumes; the run may finish the batch that crosses it). 0 disables. With cosine, "
                         "--decay-steps is then required")
    ap.add_argument("--learning-rate", type=float, default=0.0003)
    ap.add_argument("--lr-schedule", choices=["constant", "cosine", "wsd"], default="constant",
                    help="Optimizer learning-rate schedule; constant preserves the original behavior. wsd: "
                         "warmup, the peak rate, then a straight line to the floor over --cooldown-share")
    ap.add_argument("--cooldown-share", type=float, default=0.2,
                    help="wsd: share of the planned updates (--decay-steps) spent cooling down to the floor")
    ap.add_argument("--warmup-steps", type=int, default=0, help="Linear warmup optimizer updates")
    ap.add_argument("--decay-steps", type=int, default=None,
                    help="Total planned updates for cosine/wsd, including warmup; defaults to --steps")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1,
                    help="Cosine/wsd learning-rate floor as a fraction of the peak")
    ap.add_argument("--dropout", type=float, default=0.1, help="dropout inside the transformer blocks")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    ap.add_argument("--decay-matrices-only", action="store_true",
                    help="apply --weight-decay to weight matrices and embeddings only, not norm gains or biases")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="held-out evaluation every N updates, and at the end; 0 turns it off")
    ap.add_argument("--eval-sessions", type=int, default=200,
                    help="validation sessions in the periodic evaluation subset (chosen once with a fixed seed)")
    ap.add_argument("--tag-dropout", type=float, default=0.2)
    ap.add_argument("--dense-fraction", type=float, default=0.2)
    ap.add_argument("--no-conversation-context", action="store_true",
                    help="Train each message separately while retaining session tags and speaker/reply markers")
    ap.add_argument("--validation-sessions", type=int, default=64)
    ap.add_argument("--validation-sampling", choices=["spread", "first"], default="spread",
                    help="Choose validation sessions across the full timeline or take the oldest")
    ap.add_argument("--validation-windows", choices=["messages", "fixed"], default="messages",
                    help="messages: each validation window starts with the header at a message, like the "
                         "training draws (default since 2026-11-20). fixed: back-to-back fixed-length cuts, "
                         "the earlier behavior, for comparing with runs made before then")
    ap.add_argument("--quiz-limit", type=int, default=64, help="0 scores the full quiz")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-parameters", type=int, default=10_000_000,
                    help="refuse models at or above this size (default keeps the 10M deployment cap)")
    ap.add_argument("--order", choices=["sampled", "chronological"], default="sampled",
                    help="sampled draws windows from all years; chronological walks oldest first and cannot resume")
    ap.add_argument("--checkpoint-every", type=int, default=1000,
                    help="save resumable state every N updates (sampled order only); 0 saves only at the end")
    ap.add_argument("--no-cat-tags", action="store_true",
                    help="sampled order: do not tag windows with cats from earlier messages")
    ap.add_argument("--no-token-cache", action="store_true",
                    help="sampled order: tokenize on the fly instead of using the saved token cache (slower, same windows)")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint.pt in the output directory")
    ap.add_argument("--fused-adamw", action="store_true",
                    help="CUDA only: fused AdamW kernel (faster; same rule, float-level differences from the default)")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the training forward (needs Triton, so Linux/Colab); batches are padded to "
                         "--context so the shape never changes. Same math; saves and evaluation use the plain model")
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw",
                    help="muon: Muon on the blocks' weight matrices, AdamW on the rest (scripts/lm_muon.py)")
    ap.add_argument("--pause-file", type=Path, default=None,
                    help="sampled order: when this file exists, save checkpoint.pt and exit with code 75 "
                         "(checked every 50 updates); rerun with --resume to continue the same run")
    ap.add_argument("--shuffle-speakers", action="store_true",
                    help="relabel speaker slots s1-s8 at random in each window (label-preserving augmentation)")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="finishing pass: load this model.pt's weights first (same architecture); fresh optimizer")
    ap.add_argument("--freeze-layers", type=int, default=0,
                    help="freeze token embeddings and the first N blocks (use with --init-from)")
    ap.add_argument("--trainable-pattern", default=None,
                    help="regex: train only parameters whose names match (e.g. '\\.(gate|up|down)\\.' for MLPs)")
    ap.add_argument("--synthetic-sessions", type=Path, default=None,
                    help="AJ-approved tagged slice of generated cat-fact sessions (lm_cat_fact_lines.py)")
    ap.add_argument("--synthetic-fraction", type=float, default=0.0,
                    help="share of training windows drawn from --synthetic-sessions")
    ap.add_argument("--replay-corpus", type=Path, default=None,
                    help="sampled order: a second corpus dir (e.g. public chats) whose train sessions are mixed in "
                         "as ordinary windows, so an earlier stage's skills keep getting practice")
    ap.add_argument("--replay-fraction", type=float, default=0.0,
                    help="share of training windows drawn from --replay-corpus")
    ap.add_argument("--replay2-corpus", type=Path, default=None,
                    help="a second replay corpus (e.g. a slice of the stage 0 English), drawn before --replay-corpus")
    ap.add_argument("--replay2-fraction", type=float, default=0.0,
                    help="share of ALL training windows drawn from --replay2-corpus; --replay-fraction then applies "
                         "to the rest (so its overall share is replay_fraction x (1 - replay2_fraction))")
    ap.add_argument("--token-weights", type=Path, default=None,
                    help="float array (.npy) aligned with the main corpus token cache: each target token's loss weight "
                         "(lm_context_gain_weights.py). Replay, dense and synthetic windows keep weight 1. "
                         "Validation is unweighted")
    ap.add_argument("--selftrain", type=Path, nargs="*", action="extend", default=[],
                    help="lm_selftrain.py train.jsonl file(s): judged-good model replies, reply-only loss")
    ap.add_argument("--selftrain-fraction", type=float, default=0.0,
                    help="share of training windows drawn from --selftrain (by row weight)")
    ap.add_argument("--reply-loss-share", type=float, default=0.0,
                    help="explicit share of the mixed loss assigned to reply targets (0 uses token averaging)")
    ap.add_argument("--reply-validation", type=Path,
                    help="held-out real reply rows used to select the best checkpoint")
    ap.add_argument("--selftrain-tag", default=None,
                    help="optional token inserted after <bos> in self-train windows (e.g. <0x02>)")
    ap.add_argument("--catabase-cards", type=Path, default=None,
                    help="catabase_lines.jsonl: put the latest known cat's card (context only) after the header")
    ap.add_argument("--card-rate", type=float, default=0.0,
                    help="share of windows with a known cat that get its card")
    ap.add_argument("--card-tokens", type=int, default=48, help="longest card, in tokens")
    ap.add_argument("--card-tag", default="<0x03>", help="token around every card; never present in real chat")
    ap.add_argument("--synthetic-tag", default="<0x01>",
                    help="token inserted after <bos> in every synthetic window; never present in real chat")
    ap.add_argument("--cat-balance", type=float, default=0.0,
                    help="sampled order: fraction of conversation windows centred on a cat drawn with weight "
                         "sqrt(sessions), instead of by session size")
    ap.add_argument("--mask-non-chat", action="store_true",
                    help="keep header tags and members' commands to the bot as context but do not train on them "
                         "(quoted reply text is always context only, with or without this option)")
    ap.add_argument("--mask-placeholders", action="store_true",
                    help="with --mask-non-chat: also keep messages whose text is only <url>/@user/#channel "
                         "placeholders (and whitespace) as context but do not train on them")
    ap.add_argument("--bf16", action="store_true",
                    help="run the forward pass in bfloat16 mixed precision (weights and optimizer stay float32)")
    ap.add_argument("--subword-dropout", type=float, default=0.0,
                    help="training only: replace each BPE-merged token by its two parts with this probability "
                         "(recursively, up to 3 levels); sampled order")
    ap.add_argument("--message-dropout", type=float, default=0.0,
                    help="training only: remove each message of a conversation window with this probability "
                         "(at least one stays, header kept); sampled order")
    ap.add_argument("--input-noise", type=float, default=0.0,
                    help="training only: replace this fraction of input tokens (not targets, not position 0, not "
                         "padding) with random ordinary tokens; sampled order")
    ap.add_argument("--pack", action="store_true",
                    help="training only: fill the unused tail of each window with further draws from the same "
                         "source, so every update trains on full contexts (padding is wasted work when --compile "
                         "pads every batch to --context anyway). Each piece is masked as it would be alone and the "
                         "first token of every added piece is never a target. Validation windows are unchanged.")
    ap.add_argument("--pack-isolate", action="store_true",
                    help="with --pack: each packed piece attends only to itself and its positions restart at 0, so "
                         "unrelated sessions never see each other (training only; validation windows are unpacked "
                         "anyway)")
    ap.add_argument("--flat-window", type=int, default=0,
                    help="plateau stop (0 = off): after each validation check, if the best val_loss improved by "
                         "less than --flat-min-gain over the last this-many updates, ease the learning rate down "
                         "to the schedule floor over a short cooldown and finish there (stop_reason flat_cooldown). "
                         "A stopping policy only, so a run can resume with it switched on")
    ap.add_argument("--flat-min-gain", type=float, default=0.01, help="nats; see --flat-window")
    ap.add_argument("--flat-cooldown", type=float, default=0.1,
                    help="cooldown length as a share of the updates done when the plateau is found (at least "
                         "1,000 updates, never past --steps)")
    args = ap.parse_args()
    if args.flat_window and (args.flat_window < args.eval_every or not args.eval_every or args.flat_min_gain <= 0
                             or not 0 < args.flat_cooldown <= 1):
        ap.error("--flat-window needs evaluation, a window of at least one --eval-every, a positive "
                 "--flat-min-gain and --flat-cooldown in (0, 1]")
    if args.pack and args.selftrain:
        ap.error("--pack does not support --selftrain")
    if args.pack and not args.pack_isolate and (args.catabase_cards or args.shuffle_speakers):
        # Sealed pieces make both safe: a card is seen only by its own conversation.
        ap.error("--pack with --catabase-cards or --shuffle-speakers needs --pack-isolate")
    if args.pack_isolate and not args.pack:
        ap.error("--pack-isolate needs --pack")
    if args.nerman:
        defaults = {name: ap.get_default(name) for name in NERMAN_PRESET}
        for name, value in NERMAN_PRESET.items():
            if getattr(args, name) == defaults[name]:
                setattr(args, name, value)
    if args.logit_softcap < 0 or not math.isfinite(args.logit_softcap):
        ap.error("--logit-softcap must be 0 (off) or positive")
    if (args.logit_softcap or args.value_residual or args.unet_skips or args.head_gate or args.single_scale_norm
            or args.embed_proj) and (args.loops > 1 or args.loop_max):
        ap.error("the Nerman architecture options do not support looped models")
    if args.kv_heads < 0 or (args.kv_heads and args.heads % args.kv_heads):
        ap.error("--kv-heads must divide --heads")
    if args.adam_lr_scale != 1.0 and args.optimizer != "muon":
        ap.error("--adam-lr-scale needs --optimizer muon")
    if args.repeat_ul < 0 or args.flip_weight < 0 or args.flip_rows < 1 or args.flip_gap < 0:
        ap.error("--repeat-ul and --flip-weight must be >= 0, --flip-rows >= 1 and --flip-gap >= 0")
    if args.patience_evals < 0 or (args.patience_evals and not args.eval_every):
        ap.error("patience requires a positive evaluation interval")
    if not 0 <= args.reply_loss_share < 1:
        ap.error("reply loss share must be in [0,1)")
    if args.reply_loss_share and (not args.selftrain or not 0 < args.selftrain_fraction < 1):
        ap.error("reply loss share needs self-train examples and a window fraction between 0 and 1")
    if args.reply_validation and not args.eval_every:
        ap.error("reply validation requires periodic evaluation")
    if args.cuda_memory_fraction is not None and not 0 < args.cuda_memory_fraction <= 1:
        ap.error("CUDA memory fraction must be between 0 (exclusive) and 1")
    if args.seconds is None:
        args.seconds = 0 if args.target_tokens else 1200
    if not 0 <= args.cat_balance < 1 or (args.cat_balance and (args.order != "sampled" or args.no_token_cache)):
        ap.error("--cat-balance must be in [0,1) and needs sampled order with the token cache")
    if not args.output.resolve().is_relative_to(PRIVATE.resolve()):
        ap.error("output must be inside cache/tomcat_lm")
    if args.resume and (args.order != "sampled" or not (args.output / "checkpoint.pt").exists()):
        ap.error("--resume needs --order sampled and an existing checkpoint.pt in the output directory")
    if args.checkpoint_every < 0:
        ap.error("--checkpoint-every must be nonnegative")
    if not args.overwrite and not args.resume and any(
            (args.output / name).exists() for name in ("model.pt", "model_best.pt", "report.json", "checkpoint.pt")):
        ap.error("output contains an existing checkpoint or report; choose a new directory, or pass --resume or --overwrite")
    if min(args.width, args.heads, args.layers, args.feedforward, args.context, args.batch_size, args.validation_sessions,
           args.eval_sessions) < 1:
        ap.error("dimensions, batch size and validation sessions must be positive")
    if args.width % args.heads or (args.width // args.heads) % 2:
        ap.error("width must divide evenly into heads and RoPE head width must be even")
    if not 0 <= args.tag_dropout <= 1 or not 0 <= args.dense_fraction < 1:
        ap.error("tag dropout must be in [0,1] and dense fraction in [0,1)")
    if not 0 <= args.dropout < 1 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        ap.error("dropout must be in [0,1) and weight decay must be nonnegative")
    if args.eval_every < 0 or args.target_tokens < 0:
        ap.error("--eval-every and --target-tokens must be nonnegative")
    if args.mask_placeholders and not args.mask_non_chat:
        ap.error("--mask-placeholders needs --mask-non-chat")
    if not (0 <= args.subword_dropout <= 1 and 0 <= args.message_dropout < 1 and 0 <= args.input_noise <= 1):
        ap.error("--subword-dropout and --input-noise must be in [0,1]; --message-dropout must be in [0,1)")
    if (args.subword_dropout or args.message_dropout or args.input_noise) and args.order != "sampled":
        ap.error("the training augmentations need --order sampled")
    if (args.steps < 0 or args.seconds < 0 or not (args.steps or args.seconds or args.target_tokens)
            or args.quiz_limit < 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        ap.error("give a positive step, time or token limit and valid quiz limit/learning rate")
    if args.warmup_steps < 0 or not 0 <= args.min_lr_ratio <= 1:
        ap.error("warmup steps must be nonnegative and minimum LR ratio must be in [0,1]")
    decaying = args.lr_schedule in {"cosine", "wsd"}
    if args.lr_schedule == "constant" and args.decay_steps is not None:
        ap.error("--decay-steps requires --lr-schedule cosine or wsd")
    if decaying and args.target_tokens and args.decay_steps is None:
        ap.error("cosine/wsd with --target-tokens needs an explicit --decay-steps (the step count is not known "
                 "in advance)")
    decay_steps = args.decay_steps if args.decay_steps is not None else args.steps
    if decaying and decay_steps <= args.warmup_steps:
        ap.error("cosine/wsd needs planned --decay-steps (or --steps) greater than --warmup-steps")
    if not 0 < args.cooldown_share <= 1:
        ap.error("--cooldown-share must be in (0, 1]")
    lr_settings = {"schedule": args.lr_schedule, "peak": args.learning_rate,
                   "warmup_steps": args.warmup_steps,
                   "decay_steps": decay_steps if decaying else None,
                   "min_lr_ratio": args.min_lr_ratio if decaying else None}
    if args.lr_schedule == "wsd":
        lr_settings["cooldown_share"] = args.cooldown_share
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    mixture_rng = random.Random(args.seed)
    tag_rng = random.Random(args.seed + 1)
    tokenizer = Tokenizer.load(args.tokenizer)
    comparison_tokenizers = [Tokenizer.load(path) for path in args.comparison_tokenizer]
    pad = tokenizer.id["<pad>"]
    cfg = pilot.CausalConfig(vocab_size=len(tokenizer.vocab), width=args.width, heads=args.heads,
                             layers=args.layers, feedforward=args.feedforward, max_length=args.context,
                             dropout=args.dropout, variant="modern", loops=args.loops, loop_max=args.loop_max,
                             kv_heads=args.kv_heads, split_qkv=args.split_qkv, qk_norm=args.qk_norm,
                             logit_softcap=args.logit_softcap, value_residual=args.value_residual,
                             unet_skips=args.unet_skips, head_gate=args.head_gate,
                             single_scale_norm=args.single_scale_norm, embed_proj=args.embed_proj)
    model = build_model(cfg, pad, untied_output=args.untie_output_embeddings)
    if args.depth_init:
        print(json.dumps({"stage": "depth_init", "residual_output_std": model.scale_residual_init()}), flush=True)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters >= args.max_parameters:
        ap.error(f"model has {parameters:,} parameters; must have fewer than {args.max_parameters:,} "
                 "(raise --max-parameters for research-size runs)")
    print(json.dumps({"stage": "model", "parameters": parameters, "width": args.width, "layers": args.layers,
                      "context": args.context, "dropout": args.dropout}), flush=True)
    if args.init_from:
        # Finishing pass: start from a trained model's weights; optimizer and schedule start fresh.
        saved_init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(saved_init["state_dict"])
        print(json.dumps({"stage": "init_from", "checkpoint": str(args.init_from),
                          "step": saved_init.get("step")}), flush=True)
    if args.freeze_layers or args.trainable_pattern:
        # Freeze the token embeddings (tied with the output) and the first N blocks; with
        # --trainable-pattern, also freeze every parameter whose name does not match it.
        frozen = ("token.",) + tuple(f"blocks.{i}." for i in range(args.freeze_layers))
        pattern = re.compile(args.trainable_pattern) if args.trainable_pattern else None
        for name, p in model.named_parameters():
            if name.startswith(frozen) or (pattern is not None and not pattern.search(name)):
                p.requires_grad_(False)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        if not trainable:
            ap.error("no trainable parameters left")
        print(json.dumps({"stage": "frozen", "layers": args.freeze_layers, "pattern": args.trainable_pattern,
                          "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                          "trainable_names": len(trainable)}), flush=True)
    device = torch.device(args.device)
    if device.type == "cuda" and args.cuda_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, torch.cuda.current_device())
    model.to(device)
    train_forward = torch.compile(model) if args.compile else model
    sessions_path = args.corpus / "sessions.jsonl"
    input_paths = {"sessions": sessions_path, "dense_lines": args.corpus / "cat_lines_train.jsonl",
                   "quiz": args.corpus / "cat_quiz.jsonl", "tokenizer": args.tokenizer,
                   "trainer_code": Path(__file__), "tokenizer_code": ROOT / "scripts" / "lm_tokenizer.py",
                   "model_code": Path(pilot.__file__)}
    for i, path in enumerate(args.comparison_tokenizer):
        input_paths[f"comparison_tokenizer_{i}"] = path
    if args.reply_validation:
        input_paths["reply_validation"] = args.reply_validation
    input_hashes = {name: sha256_file(path) for name, path in input_paths.items()}
    # Use all validation channel-days to prevent direct dense-line overlap,
    # even when only a subset of validation sessions is scored.
    index, validation_days = index_sessions(sessions_path)
    selected_index = validation_index(index, args.validation_sessions, args.validation_sampling)
    # Validation windows carry cat tags exactly when the training draws do.
    val_cat_tags = args.order == "sampled" and not args.no_cat_tags
    val_rows = list(session_stream(sessions_path, selected_index, tokenizer, "val", args.context, random.Random(0),
                                   windowing=args.validation_windows, cat_tags=val_cat_tags))
    if not val_rows:
        raise ValueError("No held-out validation sessions")
    traversal = {"session_visits": 0}
    sample_rng = random.Random(args.seed + 2)
    dense_rng = random.Random(args.seed + 3)
    speaker_rng = random.Random(args.seed + 4)
    cat_rng = random.Random(args.seed + 5)
    # Training-only augmentation streams: separate from every stream above, so with the
    # options off the training trajectory is unchanged.
    subword_rng = random.Random(args.seed + 6)
    message_rng = random.Random(args.seed + 7)
    noise_rng = torch.Generator().manual_seed(args.seed + 8)
    split_table = subword_split_table(tokenizer) if args.subword_dropout else {}
    ordinary_ids = torch.tensor(
        [i for i, t in enumerate(tokenizer.vocab)
         if t not in tokenizer.atomic and t not in tokenizer.protected and not BYTE.fullmatch(t)],
        dtype=torch.long) if args.input_noise else None
    augment = ((lambda ids: subword_dropout(ids, split_table, args.subword_dropout, subword_rng))
               if args.subword_dropout else None)
    slot_ids = [tokenizer.id[s] for s in SPEAKERS if s in tokenizer.id]
    if args.order == "sampled":
        token_cache = None
        if not args.no_token_cache:
            cache_path = args.corpus / f"token_cache_{args.tokenizer.stem}.npz"
            cache_key = "|".join(input_hashes[k] for k in ("sessions", "tokenizer", "tokenizer_code"))
            token_cache = TokenCache.load(cache_path, cache_key)
            if token_cache is None:
                print(json.dumps({"stage": "tokenizing corpus once", "file": cache_path.name}), flush=True)
                token_cache = TokenCache.build(sessions_path, [o for _, o in index.get("train", [])], tokenizer)
                token_cache.save(cache_path, cache_key)
        regular = SessionSampler(sessions_path, index, tokenizer, args.context, sample_rng, tag_rng,
                                 args.tag_dropout, use_context=not args.no_conversation_context, stats=traversal,
                                 cat_tags=not args.no_cat_tags, cache=token_cache,
                                 cat_balance=args.cat_balance, cat_rng=cat_rng, augment=augment,
                                 message_rate=args.message_dropout, message_rng=message_rng)
        if args.catabase_cards:
            if args.card_tag not in tokenizer.id:
                raise ValueError(f"card tag {args.card_tag} is not in the tokenizer")
            regular.cards = load_cards(args.catabase_cards, tokenizer, args.card_tokens)
            regular.card_rate, regular.card_rng = args.card_rate, random.Random(args.seed + 13)
            regular.card_tag = tokenizer.id[args.card_tag]
            print(json.dumps({"stage": "catabase cards", "cats": len(regular.cards), "rate": args.card_rate,
                              "mean_tokens": sum(map(len, regular.cards.values())) / max(1, len(regular.cards))}),
                  flush=True)
        dense = (DenseSampler(args.corpus / "cat_lines_train.jsonl", tokenizer, args.context, validation_days, dense_rng,
                              augment=augment)
                 if args.dense_fraction else None)
    else:
        regular = cycle(lambda: session_stream(sessions_path, index, tokenizer, "train", args.context,
                                               tag_rng, args.tag_dropout, use_context=not args.no_conversation_context,
                                               stats=traversal))
        dense = cycle(lambda: dense_stream(args.corpus / "cat_lines_train.jsonl", tokenizer, args.context, validation_days))
    synthetic, synthetic_rng, synthetic_windows = None, random.Random(args.seed + 9), 0
    if args.synthetic_sessions:
        synthetic = SyntheticSampler(args.synthetic_sessions, tokenizer, args.context, random.Random(args.seed + 10),
                                     args.synthetic_tag)
    selftrain, selftrain_rng, selftrain_windows = None, random.Random(args.seed + 11), 0
    if args.selftrain:
        selftrain = SelfTrainSampler(args.selftrain, tokenizer, args.context, random.Random(args.seed + 12),
                                     args.selftrain_tag)
        print(json.dumps({"stage": "selftrain", "rows": len(selftrain.rows), "skipped_too_long": selftrain.skipped,
                          "fraction": args.selftrain_fraction, "tag": args.selftrain_tag}), flush=True)
    def replay_sampler(corpus, fraction, seed_offset):
        if args.order != "sampled" or not 0 < fraction < 1:
            raise ValueError("a replay corpus needs sampled order and a fraction between 0 and 1")
        replay_path = corpus / "sessions.jsonl"
        replay_index, _ = index_sessions(replay_path)
        replay_key = "|".join([sha256_file(replay_path), input_hashes["tokenizer"], input_hashes["tokenizer_code"]])
        replay_cache_path = corpus / f"token_cache_{args.tokenizer.stem}.npz"
        replay_cache = TokenCache.load(replay_cache_path, replay_key)
        if replay_cache is None:
            print(json.dumps({"stage": "tokenizing replay corpus once", "file": str(replay_cache_path)}), flush=True)
            replay_cache = TokenCache.build(replay_path, [o for _, o in replay_index.get("train", [])], tokenizer)
            replay_cache.save(replay_cache_path, replay_key)
        sampler = SessionSampler(replay_path, replay_index, tokenizer, args.context,
                                 random.Random(args.seed + seed_offset), random.Random(args.seed + seed_offset + 1),
                                 args.tag_dropout, cat_tags=False, cache=replay_cache)
        print(json.dumps({"stage": "replay", "corpus": str(corpus), "fraction": fraction,
                          "sessions": len(replay_index.get("train", []))}), flush=True)
        return sampler

    replay, replay_rng, replay_windows = None, random.Random(args.seed + 14), 0
    if args.replay_corpus:
        replay = replay_sampler(args.replay_corpus, args.replay_fraction, 15)
    replay2, replay2_rng, replay2_windows = None, random.Random(args.seed + 17), 0
    if args.replay2_corpus:
        replay2 = replay_sampler(args.replay2_corpus, args.replay2_fraction, 18)
    token_weights = None
    if args.token_weights:
        if getattr(regular, "cache", None) is None or args.reply_loss_share or args.message_dropout:
            raise ValueError("--token-weights needs the token cache, no --reply-loss-share and no --message-dropout")
        token_weights = np.load(args.token_weights).astype(np.float32)
        if len(token_weights) != len(regular.cache.tokens):
            raise ValueError(f"--token-weights has {len(token_weights)} entries; the token cache has "
                             f"{len(regular.cache.tokens)} tokens")
        print(json.dumps({"stage": "token weights", "file": str(args.token_weights),
                          "mean": round(float(token_weights.mean()), 4),
                          "max": round(float(token_weights.max()), 3)}), flush=True)
    card_windows = packed_pieces = 0
    # Stage-2 terms: vocabulary tables, their own random stream (so the option off leaves the run unchanged),
    # and per-log-interval sums.
    stage2_vocab = stage2.Stage2Vocab(tokenizer) if args.repeat_ul or args.flip_weight else None
    flip_rng = random.Random(args.seed + 19)
    logged_repeat_sum = torch.zeros((), device=device)
    logged_flip_sum = torch.zeros((), device=device)
    logged_flip_updates = 0
    flip_kinds = collections.Counter()
    trainable =[p for p in model.parameters() if p.requires_grad]
    # One fused kernel instead of one launch per tensor; same update rule, tiny float differences.
    fused_option = {"fused": True} if args.fused_adamw and device.type == "cuda" else {}
    if args.optimizer == "muon":
        import lm_muon
        optimizer, muon_count, adam_count = lm_muon.build(model, trainable, args.learning_rate, args.weight_decay,
                                                          adam_lr_scale=args.adam_lr_scale)
        print(json.dumps({"stage": "optimizer", "muon_matrices": muon_count, "adamw_tensors": adam_count}),
              flush=True)
    elif args.decay_matrices_only:
        # Norm gains and biases (1-D) are not shrunk; only weight matrices and embeddings are.
        groups = [{"params": [p for p in trainable if p.ndim >= 2], "weight_decay": args.weight_decay},
                  {"params": [p for p in trainable if p.ndim < 2], "weight_decay": 0.0}]
        optimizer = torch.optim.AdamW([g for g in groups if g["params"]], lr=args.learning_rate,
                                      **fused_option)
    else:
        optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay,
                                      **fused_option)
    args.output.mkdir(parents=True, exist_ok=True)
    # Settings that must match for a resumed run to be the same run.
    run_settings = {"config": settings_config(cfg), "untied": args.untie_output_embeddings, "seed": args.seed,
                    "batch_size": args.batch_size, "learning_rate": lr_settings, "tag_dropout": args.tag_dropout,
                    "dense_fraction": args.dense_fraction, "context": not args.no_conversation_context,
                    "order": args.order, "cat_tags": args.order == "sampled" and not args.no_cat_tags,
                    "input_sha256": input_hashes}
    # Added only when used, so checkpoints from before these options still resume.
    for name, value in (("shuffle_speakers", args.shuffle_speakers), ("cat_balance", args.cat_balance),
                        ("mask_non_chat", args.mask_non_chat), ("bf16", args.bf16),
                        ("mask_placeholders", args.mask_placeholders),
                        ("subword_dropout", args.subword_dropout), ("message_dropout", args.message_dropout),
                        ("input_noise", args.input_noise), ("pack", args.pack),
                        ("pack_isolate", args.pack_isolate), ("depth_init", args.depth_init),
                        ("z_loss", args.z_loss), ("repeat_ul", args.repeat_ul)):
        if value:
            run_settings[name] = value
    if args.adam_lr_scale != 1.0:
        run_settings["adam_lr_scale"] = args.adam_lr_scale
    if args.flip_weight:
        run_settings.update(flip_weight=args.flip_weight, flip_rows=args.flip_rows, flip_gap=args.flip_gap)
    if args.weight_decay != 0.01:
        run_settings["weight_decay"] = args.weight_decay
    if args.decay_matrices_only:
        run_settings["decay_matrices_only"] = True
    if args.optimizer != "adamw":
        run_settings["optimizer"] = args.optimizer
    if args.init_from:
        run_settings["init_from"] = str(args.init_from)
    if args.freeze_layers:
        run_settings["freeze_layers"] = args.freeze_layers
    if args.trainable_pattern:
        run_settings["trainable_pattern"] = args.trainable_pattern
    if args.synthetic_sessions:
        run_settings.update(synthetic_sessions=sha256_file(args.synthetic_sessions),
                            synthetic_fraction=args.synthetic_fraction, synthetic_tag=args.synthetic_tag)
    if args.catabase_cards:
        run_settings.update(catabase_cards=sha256_file(args.catabase_cards), card_rate=args.card_rate,
                            card_tokens=args.card_tokens, card_tag=args.card_tag)
    if args.selftrain:
        run_settings.update(selftrain=[sha256_file(p) for p in args.selftrain],
                            selftrain_fraction=args.selftrain_fraction, selftrain_tag=args.selftrain_tag)
    if args.replay_corpus:
        run_settings.update(replay_corpus=str(args.replay_corpus), replay_fraction=args.replay_fraction)
    if args.replay2_corpus:
        run_settings.update(replay2_corpus=str(args.replay2_corpus), replay2_fraction=args.replay2_fraction)
    if args.token_weights:
        run_settings["token_weights"] = sha256_file(args.token_weights)
    if args.reply_loss_share:
        run_settings["reply_loss_share"] = args.reply_loss_share
    step = dense_windows = regular_targets = dense_targets = supervised_targets = 0
    elapsed_before = 0.0
    resumed_train_loss = None
    # Periodic held-out evaluation. It draws no random numbers and does not
    # touch training state, so enabling it leaves the training trajectory alone.
    # val_loss is scored with the same context-only positions as training; val_loss_unmasked
    # is the old all-positions number, kept so earlier curves stay comparable.
    evaluation = {"history": [], "history_unmasked": [], "best_val_loss": None, "best_step": None, "seconds": 0.0}
    eval_rows = eval_ignore = None
    reply_eval_rows = reply_eval_ignore = None
    if args.eval_every:
        eval_rows, eval_session_count = periodic_eval_rows(sessions_path, index, tokenizer, args.context,
                                                           args.eval_sessions, args.validation_windows, val_cat_tags)
        eval_ignore = training_ignore(eval_rows, tokenizer, slot_ids, args.mask_non_chat, args.mask_placeholders)
        evaluation["sessions"], evaluation["windows"] = eval_session_count, args.validation_windows
        evaluation["tokens"] = sum(len(row) - 1 for row in eval_rows)
        if args.reply_validation:
            heldout = SelfTrainSampler([args.reply_validation], tokenizer, args.context, random.Random(0))
            reply_eval_rows = [ids for ids, _ in heldout.rows]
            reply_eval_ignore = training_ignore(reply_eval_rows, tokenizer, slot_ids,
                                                 args.mask_non_chat, args.mask_placeholders)
            if reply_eval_ignore is None:
                reply_eval_ignore = [set() for _ in reply_eval_rows]
            for ignored, (_, reply_start) in zip(reply_eval_ignore, heldout.rows, strict=True):
                ignored.update(range(1, reply_start))
            evaluation["reply_examples"] = len(reply_eval_rows)
            evaluation["reply_skipped"] = heldout.skipped
            evaluation["reply_history"] = []
    auxiliary_rng = {}
    for source, sampler, selector in (
        ("synthetic", synthetic, synthetic_rng), ("selftrain", selftrain, selftrain_rng),
        ("replay", replay, replay_rng), ("replay2", replay2, replay2_rng),
    ):
        if sampler is not None:
            auxiliary_rng[source + ".selector"] = selector
            auxiliary_rng[source + ".sampler"] = sampler.rng
            if getattr(sampler, "tag_rng", None) is not None:
                auxiliary_rng[source + ".tags"] = sampler.tag_rng
    if getattr(regular, "card_rng", None) is not None:
        auxiliary_rng["cards"] = regular.card_rng

    if args.resume:
        saved = torch.load(args.output / "checkpoint.pt", map_location="cpu", weights_only=False)
        if saved["run_settings"] != run_settings:
            changed = sorted(k for k in run_settings if saved["run_settings"].get(k) != run_settings[k])
            ap.error(f"checkpoint was made with different settings or inputs: {', '.join(changed)}")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        for rng, state in zip((mixture_rng, tag_rng, sample_rng, dense_rng, speaker_rng, cat_rng),
                              saved["python_rng"]):
            rng.setstate(state)
        # Absent from checkpoints made before these options existed; their streams start fresh then.
        if "auxiliary_rng" in saved:
            for name, rng in auxiliary_rng.items():
                rng.setstate(saved["auxiliary_rng"][name])
            (synthetic_windows, selftrain_windows, replay_windows, replay2_windows,
             card_windows, packed_pieces) = saved["auxiliary_counts"]
        elif auxiliary_rng:
            print("Legacy checkpoint has no auxiliary sampler states. These streams restart from seed.")
        if "augment_rng" in saved:
            subword_rng.setstate(saved["augment_rng"][0])
            message_rng.setstate(saved["augment_rng"][1])
            noise_rng.set_state(saved["noise_rng"])
        if "flip_rng" in saved:
            flip_rng.setstate(saved["flip_rng"])
            flip_kinds.update(saved.get("flip_kinds", {}))
        step, elapsed_before = saved["step"], saved["elapsed"]
        dense_windows, regular_targets, dense_targets = saved["counters"]
        # Checkpoints from before this counter existed had no masking, so every target was supervised.
        supervised_targets = saved.get("supervised_targets", regular_targets + dense_targets)
        resumed_train_loss = saved.get("final_train_loss")
        evaluation.update(saved.get("evaluation", {}))
        traversal.update(saved["traversal"])

    def checkpoint_now():
        save_checkpoint(args.output / "checkpoint.pt", {
            "run_settings": run_settings, "step": step, "elapsed": elapsed_before + time.monotonic() - start,
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "python_rng": [r.getstate() for r in (mixture_rng, tag_rng, sample_rng, dense_rng, speaker_rng, cat_rng)],
            "augment_rng": [subword_rng.getstate(), message_rng.getstate()], "noise_rng": noise_rng.get_state(),
            "auxiliary_rng": {name: rng.getstate() for name, rng in auxiliary_rng.items()},
            "auxiliary_counts": [synthetic_windows, selftrain_windows, replay_windows, replay2_windows,
                                 card_windows, packed_pieces],
            "flip_rng": flip_rng.getstate(), "flip_kinds": dict(flip_kinds),
            "counters": [dense_windows, regular_targets, dense_targets], "traversal": dict(traversal),
            "supervised_targets": supervised_targets, "evaluation": evaluation,
            "final_train_loss": final_train_loss()})

    def final_train_loss():
        return float(last_loss) if last_loss is not None else resumed_train_loss

    def save_weights(path, **extra):
        """Final-format weights (as model.pt); `extra` adds keys such as step and val_loss."""
        payload = {"config": asdict(cfg), "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                   "step": step, "input_sha256": input_hashes,
                   "learning_rate_schedule": lr_settings,
                   "output_embeddings": "untied" if args.untie_output_embeddings else "tied",
                   "pad_id": pad, **extra}
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def run_evaluation(at_step, loss_now):
        started = time.monotonic()
        result, unmasked = evaluate_masked(model, eval_rows, pad, device, args.batch_size, eval_ignore)
        reply_result = (evaluate(model, reply_eval_rows, pad, device, args.batch_size, reply_eval_ignore)
                        if reply_eval_rows is not None else None)
        model.train()
        val_loss, val_loss_unmasked = result["nats_per_token"], unmasked["nats_per_token"]
        evaluation["seconds"] += time.monotonic() - started
        evaluation["history"].append([at_step, val_loss])
        evaluation["history_unmasked"].append([at_step, val_loss_unmasked])
        entry = {"step": at_step, "val_loss": val_loss, "val_loss_unmasked": val_loss_unmasked,
                 "val_tokens": result["tokens"], "train_tokens": supervised_targets, "seconds": loss_now}
        if reply_result is not None:
            entry["reply_val_loss"] = reply_result["nats_per_token"]
            entry["reply_val_tokens"] = reply_result["tokens"]
            evaluation["reply_history"].append([at_step, entry["reply_val_loss"]])
        print(json.dumps(entry), flush=True)
        selection = entry["reply_val_loss"] if reply_result is not None else val_loss
        best_selection = (evaluation.get("best_reply_val_loss") if reply_result is not None
                          else evaluation["best_val_loss"])
        if best_selection is None or selection < best_selection:
            evaluation["best_val_loss"], evaluation["best_step"] = val_loss, at_step
            extra = {"step": at_step, "val_loss": val_loss, "val_loss_unmasked": val_loss_unmasked}
            if reply_result is not None:
                evaluation["best_reply_val_loss"] = selection
                extra["reply_val_loss"] = selection
            save_weights(args.output / "model_best.pt", **extra)

    print(json.dumps({"stage": "ready", "parameters": parameters, "validation_windows": len(val_rows),
                      "order": args.order, "resumed_at_step": step if args.resume else None,
                      "eval_sessions": evaluation.get("sessions"), "eval_every": args.eval_every}), flush=True)
    start = time.monotonic()
    current_lr = learning_rate_for_step(args.learning_rate, max(step, 1), args.warmup_steps,
                                        args.lr_schedule, decay_steps, args.min_lr_ratio, args.cooldown_share)
    last_loss = None
    logged_loss_sum = torch.zeros((), device=device)
    logged_target_count = logged_updates = 0
    logged_reply_targets = logged_ordinary_targets = 0
    if args.reply_validation and not args.resume:
        run_evaluation(0, 0.0)
    nonfinite = None

    def check_finite():
        if nonfinite is not None and bool(nonfinite):
            raise RuntimeError("Nonfinite training loss")

    floor_lr = args.learning_rate * (args.min_lr_ratio if decaying else 0.1)

    def reply_trained(ignore, i, span):
        """Every target of the reply is in the loss (not a card, bot command or other masked span)."""
        return ignore is None or not (set(ignore[i]) & set(range(span[0], span[1] + 1)))

    def flip_term(found, weights):
        """The flip margin for `found` (from choose_flips): one extra forward of the flipped copies, scored
        against the real replies' log P from this update's main forward (logits, x, segments of the batch)."""
        nonlocal logged_flip_sum, logged_flip_updates
        index = [f[0] for f in found]
        spans = [f[2] for f in found]
        flip_kinds.update(f[3] for f, w in zip(found, weights) if w)
        rows_at = stage2.to_device(index, device)
        x_flip = x[rows_at]
        for r, (_, flipped, (j, _), _) in enumerate(found):  # spans start at the flipped token
            if j < x_flip.shape[1]:
                x_flip[r, j] = flipped[j]  # the flipped input; the flipped target comes from `flipped`
        cut = x.shape[1] if args.compile else max(end for _, end in spans)  # later positions are never scored
        x_flip = x_flip[:, :cut]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
            flip_logits = (train_forward(x_flip) if segments is None
                           else train_forward(x_flip, segments[rows_at, :cut]))
        real = stage2.span_logprob(logits, None, [rows[i] for i in index], spans, index)
        fake = stage2.span_logprob(flip_logits, None, [f[1] for f in found], spans)
        weight = torch.tensor(weights).pin_memory().to(device, non_blocking=True) if device.type == "cuda" else \
            torch.tensor(weights)
        margin = stage2.flip_margin(real, fake, args.flip_gap, weight)
        logged_flip_sum += margin.detach()
        logged_flip_updates += 1
        return margin

    def scheduled_lr(at_step):
        rate = learning_rate_for_step(args.learning_rate, at_step, args.warmup_steps,
                                      args.lr_schedule, decay_steps, args.min_lr_ratio, args.cooldown_share)
        flat = evaluation.get("flat")
        if flat:
            rate = cooldown_learning_rate(rate, flat["lr"], floor_lr, flat["step"], flat["end"], at_step)
        return rate

    while (not args.steps or step < args.steps) and (
            not args.seconds or elapsed_before + time.monotonic() - start < args.seconds) and (
            not args.target_tokens or supervised_targets < args.target_tokens) and (
            not evaluation.get("flat") or step < evaluation["flat"]["end"]):
        rows, reply_starts, card_spans, packed, weight_spans = [], {}, {}, {}, {}

        def fill(source, row):
            """With --pack, top the row up to context + 1 tokens with further draws from the same source."""
            weighted = token_weights is not None and source is regular
            spans = [(0, regular.last_span)] if weighted else None
            # Catabase card spans of every piece, moved to row positions (each piece may carry its own card).
            carded = source is regular and getattr(regular, "cards", None)
            cards = [regular.last_card] if carded and regular.last_card else []
            if args.pack and len(row) <= args.context:
                pieces = [len(row)]
                while sum(pieces) < args.context:  # at least two free tokens, so an added piece has a target
                    extra = next(source)[:args.context + 1 - sum(pieces)]
                    if weighted:
                        spans.append((len(row), regular.last_span))
                    if carded and regular.last_card:
                        cards.append((len(row) + regular.last_card[0], len(row) + regular.last_card[1]))
                    row = row + extra
                    pieces.append(len(extra))
                packed[len(rows)] = pieces
            if weighted:
                weight_spans[len(rows)] = (spans, len(row))
            if cards:
                card_spans[len(rows)] = cards
            return row

        for _ in range(args.batch_size):
            # Synthetic draws use their own stream, so with the option off the trajectory is unchanged.
            if synthetic is not None and synthetic_rng.random() < args.synthetic_fraction:
                rows.append(fill(synthetic, next(synthetic)))
                synthetic_windows += 1
                continue
            # Self-train draws likewise have their own stream.
            if selftrain is not None and selftrain_rng.random() < args.selftrain_fraction:
                row, reply_starts[len(rows)] = next(selftrain)
                rows.append(row)
                selftrain_windows += 1
                continue
            if replay2 is not None and replay2_rng.random() < args.replay2_fraction:
                rows.append(fill(replay2, next(replay2)))
                replay2_windows += 1
                continue
            if replay is not None and replay_rng.random() < args.replay_fraction:
                rows.append(fill(replay, next(replay)))
                replay_windows += 1
                continue
            use_dense = mixture_rng.random() < args.dense_fraction
            source = dense if use_dense else regular
            row = fill(source, next(source))
            card_windows += len(card_spans.get(len(rows), ()))
            if args.shuffle_speakers:
                row = shuffle_speakers(row, slot_ids, speaker_rng)
            rows.append(row)
            dense_windows += int(use_dense)
            if use_dense:
                dense_targets += len(row) - 1
            else:
                regular_targets += len(row) - 1
        packed_pieces += sum(len(p) - 1 for p in packed.values())
        if packed:
            ignore = [packed_ignore(row, packed.get(i, [len(row)]), tokenizer, slot_ids, args.mask_non_chat,
                                    args.mask_placeholders) for i, row in enumerate(rows)]
        else:
            ignore = training_ignore(rows, tokenizer, slot_ids, args.mask_non_chat, args.mask_placeholders)
        if reply_starts:  # self-train rows: the real conversation is context only, the reply is the target
            ignore = ignore if ignore is not None else [set() for _ in rows]
            for i, reply_start in reply_starts.items():
                ignore[i] = set(ignore[i]) | set(range(1, reply_start))
        if card_spans:  # Catabase card tokens are context only
            ignore = ignore if ignore is not None else [set() for _ in rows]
            for i, spans in card_spans.items():
                for a, b in spans:
                    ignore[i] = set(ignore[i]) | set(range(a, min(b, len(rows[i]))))
        # Target count comes from the CPU copy: reading it off the GPU stalled the pipeline every update.
        x, y, batch_target_count = make_batch(rows, pad, device, ignore, return_count=True)
        supervised_targets += batch_target_count
        if ignore is not None and not batch_target_count:
            continue
        if args.input_noise:
            x = corrupt_inputs(x, pad, ordinary_ids, args.input_noise, noise_rng)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if args.compile and x.shape[1] < args.context:  # one fixed shape, so compile never recompiles
            x = F.pad(x, (0, args.context - x.shape[1]), value=pad)
            y = F.pad(y, (0, args.context - y.shape[1]), value=-100)
        segments = None
        if args.pack_isolate:  # same padded shape as x; -1 marks padding
            segments = pack_segments(rows, packed, x.shape[1], device)
        # Stage-2 inputs are built on the CPU before the forward pass is queued, so they overlap the GPU.
        candidates = (stage2.to_device(stage2.repeat_candidates(stage2_vocab, rows, x.shape[1]), device)
                      if args.repeat_ul else None)
        found = weights = None
        if args.flip_weight:
            found, weights = stage2.choose_flips(stage2_vocab, rows, packed, args.flip_rows, flip_rng,
                                                 lambda i, span: reply_trained(ignore, i, span))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
            logits = train_forward(x) if segments is None else train_forward(x, segments)
        # With z-loss or repeat unlikelihood, one log_softmax serves every term (a second full logsumexp over the
        # vocabulary doubled the loss cost); plain runs keep the fused cross-entropy exactly as before.
        logp = F.log_softmax(logits.float(), dim=-1) if args.z_loss or args.repeat_ul else None
        if token_weights is not None:
            w = token_weight_matrix(tuple(y.shape), weight_spans, token_weights)
            w = torch.from_numpy(w).to(device)
            losses = (F.nll_loss(logp.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none")
                      if logp is not None else
                      F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none"))
            loss = (losses * w.flatten()).sum() / (y != -100).sum().clamp(min=1)
        elif args.reply_loss_share:
            loss, reply_targets, ordinary_targets = reply_mixture_loss(
                logits, y, list(reply_starts), args.reply_loss_share)
            logged_reply_targets += reply_targets
            logged_ordinary_targets += ordinary_targets
        elif logp is not None:
            loss = F.nll_loss(logp.flatten(0, 1), y.flatten(), ignore_index=-100)
        else:
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=-100)
        total = loss
        if args.z_loss:  # logsumexp = score - log-probability, at any one vocabulary entry
            total = total + args.z_loss * z_loss_term(logits, y, logits[..., 0].float() - logp[..., 0])
        if args.repeat_ul:
            repeat = stage2.unlikelihood(logp, None, candidates, y)
            total = total + args.repeat_ul * repeat
            logged_repeat_sum += repeat.detach()
        if found:
            total = total + args.flip_weight * flip_term(found, weights)
        # Checked on the GPU and read every 50 updates and before any save or evaluation, so a
        # bad run still stops before anything is written, without a stall on every update.
        nonfinite = ~torch.isfinite(total.detach()) if nonfinite is None else nonfinite | ~torch.isfinite(total.detach())
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        current_lr = scheduled_lr(step + 1)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        optimizer.step()
        step += 1
        last_loss = loss.detach()
        if step % 50 == 0 or (args.eval_every and step % args.eval_every == 0) or (
                args.checkpoint_every and step % args.checkpoint_every == 0) or (args.steps and step >= args.steps):
            check_finite()
        logged_loss_sum += last_loss * batch_target_count
        logged_target_count += batch_target_count
        logged_updates += 1
        if step % 100 == 0:
            log_entry = {"step": step, "train_loss": loss.item(), "learning_rate": current_lr,
                         "train_loss_mean": logged_loss_sum.item() / logged_target_count,
                         "train_loss_updates": logged_updates,
                         "train_loss_targets": logged_target_count,
                         "seconds": elapsed_before + time.monotonic()-start}
            if args.repeat_ul:
                log_entry["repeat_ul"] = round(logged_repeat_sum.item() / max(logged_updates, 1), 5)
            if args.flip_weight:
                log_entry.update(flip_margin=round(logged_flip_sum.item() / max(logged_flip_updates, 1), 5),
                                 flip_updates=logged_flip_updates)
            if args.reply_loss_share:
                log_entry.update(reply_target_tokens=logged_reply_targets,
                                 ordinary_target_tokens=logged_ordinary_targets,
                                 reply_loss_share=args.reply_loss_share)
            print(json.dumps(log_entry), flush=True)
            logged_loss_sum.zero_()
            logged_repeat_sum.zero_()
            logged_flip_sum.zero_()
            logged_target_count = logged_updates = logged_flip_updates = 0
            logged_reply_targets = logged_ordinary_targets = 0
        if args.eval_every and step % args.eval_every == 0:
            run_evaluation(step, elapsed_before + time.monotonic() - start)
            if args.patience_evals and step - evaluation["best_step"] >= args.eval_every * args.patience_evals:
                break
            gain = stalled_gain(evaluation["history"], step, args.flat_window) if args.flat_window else None
            if gain is not None and gain < args.flat_min_gain and not evaluation.get("flat"):
                end = step + max(1000, round(args.flat_cooldown * step))
                evaluation["flat"] = {"step": step, "end": min(end, args.steps) if args.steps else end,
                                      "lr": current_lr, "gain": gain, "window": args.flat_window}
                print(json.dumps({"stage": "flat", **evaluation["flat"], "floor_lr": floor_lr}), flush=True)
        if args.order == "sampled" and args.checkpoint_every and step % args.checkpoint_every == 0:
            checkpoint_now()
        if args.pause_file and args.order == "sampled" and step % 50 == 0 and args.pause_file.exists():
            checkpoint_now()
            print(json.dumps({"stage": "paused", "step": step, "pause_file": str(args.pause_file)}), flush=True)
            raise SystemExit(75)
    check_finite()
    elapsed = elapsed_before + time.monotonic()-start
    if not step:
        raise RuntimeError("Training limit expired before the first update")
    if evaluation.get("flat") and step >= evaluation["flat"]["end"]:
        stop_reason = "flat_cooldown"
    elif args.steps and step >= args.steps:
        stop_reason = "steps"
    elif args.target_tokens and supervised_targets >= args.target_tokens:
        stop_reason = "target_tokens"
    elif args.patience_evals and evaluation["best_step"] is not None and step - evaluation["best_step"] >= args.eval_every * args.patience_evals:
        stop_reason = "validation_patience"
    else:
        stop_reason = "seconds"
    if args.eval_every and (not evaluation["history"] or evaluation["history"][-1][0] != step):
        run_evaluation(step, elapsed)
    if args.order == "sampled":
        checkpoint_now()
    save_weights(args.output / "model.pt")
    val_ignore = training_ignore(val_rows, tokenizer, slot_ids, args.mask_non_chat, args.mask_placeholders)
    validation, validation_unmasked = evaluate_masked(model, val_rows, pad, device, args.batch_size, val_ignore)
    byte_validation = evaluate_text_bytes(model, sessions_path, selected_index, tokenizer, comparison_tokenizers,
                                          device, args.context, args.validation_sessions)
    quiz = score_quiz(model, tokenizer, args.corpus / "cat_quiz.jsonl", device, args.context, args.quiz_limit)
    if any(sha256_file(path) != input_hashes[name] for name, path in input_paths.items()):
        raise RuntimeError("An input changed during the run; checkpoint retained, but scores are invalid")
    report = {"config": asdict(cfg), "parameters": parameters, "steps": step, "training_seconds": elapsed,
              "output_embeddings": "untied" if args.untie_output_embeddings else "tied",
              "seed": args.seed, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
              "learning_rate_schedule": {**lr_settings, "last": current_lr},
              "device": args.device, "pytorch_version": torch.__version__,
              "dropout": args.dropout, "weight_decay": args.weight_decay,
              "tag_dropout": args.tag_dropout, "dense_fraction": args.dense_fraction,
              "shuffle_speakers": args.shuffle_speakers, "cat_balance": args.cat_balance,
              "mask_non_chat": args.mask_non_chat, "mask_placeholders": args.mask_placeholders, "bf16": args.bf16,
              "subword_dropout": args.subword_dropout, "message_dropout": args.message_dropout,
              "input_noise": args.input_noise,
              "target_tokens": args.target_tokens, "stop_reason": stop_reason,
              "reply_loss_share": args.reply_loss_share,
              "supervised_target_tokens": supervised_targets, "pack": args.pack, "pack_isolate": args.pack_isolate,
              "depth_init": args.depth_init, "z_loss": args.z_loss, "adam_lr_scale": args.adam_lr_scale,
              "repeat_ul": args.repeat_ul, "flip_weight": args.flip_weight,
              "flip_rows": args.flip_rows if args.flip_weight else None,
              "flip_gap": args.flip_gap if args.flip_weight else None, "flip_kinds": dict(flip_kinds),
              "packed_pieces_this_session": packed_pieces, "flat": evaluation.get("flat"),
              "flat_window": args.flat_window, "flat_min_gain": args.flat_min_gain if args.flat_window else None,
              "final_train_loss": final_train_loss(),
              "eval_every": args.eval_every, "eval_sessions": evaluation.get("sessions"),
              "best_val_loss": evaluation["best_val_loss"], "best_step": evaluation["best_step"],
              "best_reply_val_loss": evaluation.get("best_reply_val_loss"),
              "reply_val_loss_history": evaluation.get("reply_history", []),
              "val_loss_history": evaluation["history"],
              "val_loss_history_unmasked": evaluation["history_unmasked"],
              "evaluation_seconds": evaluation["seconds"],
              "quote_context": "<quote>" in tokenizer.id,
              "dense_windows": dense_windows, "synthetic_windows": synthetic_windows,
              "replay_windows": replay_windows, "replay2_windows": replay2_windows,
              "token_weights": str(args.token_weights) if args.token_weights else None,
              "selftrain_windows": selftrain_windows, "card_windows": card_windows,
              "regular_target_tokens": regular_targets,
              "dense_target_tokens": dense_targets, "training_session_traversal": traversal,
              "conversation_context": not args.no_conversation_context,
              "validation_sampling": args.validation_sampling, "validation_windows": args.validation_windows,
              "validation_sessions": len(selected_index["val"]),
              "validation": validation, "validation_unmasked": validation_unmasked,
              "byte_validation": byte_validation, "quiz": quiz,
              "input_sha256": input_hashes,
              "limitations": ["Validation loss per token is not comparable across tokenizers.",
                  "Training windows do not carry prior context across window boundaries.",
                  ("Sampled order draws windows with replacement, weighted by session size; a window starts at a random message with the year/channel header."
                   if args.order == "sampled" else
                   "Chronological session traversal means short trials see the earliest sessions, not a representative sample."),
                  "Session-level cat steering tags are omitted to avoid leaking future mentions or photo labels; causal cat steering is not implemented.",
                  "Byte scores are comparable only when every run uses the same full set of comparison tokenizers, validation sessions and corpus hash.",
                  "Byte score uses each tokenizer's canonical encoding, not a sum over all encodings of the same text.",
                  "Validation channel-day filtering of dense lines cannot guarantee removal of thread aliases or near duplicates.",
                  "Quiz scores use summed likelihood and can favor shorter tokenizations; not a dialogue-quality measure.",
                  "A single seed and time-limited trials do not establish final model quality; GPU operations may be nondeterministic."]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "complete", "steps": step, "validation": validation, "byte_validation": byte_validation, "quiz": quiz}), flush=True)


if __name__ == "__main__":
    main()
