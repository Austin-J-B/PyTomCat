"""Staged trainer for a combined ordinary-conversation and real-reply loss.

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

import pretrain_ccc_causal as pilot
from lm_reply_objective import combined_loss, reply_target_positions
from lm_tokenizer import Tokenizer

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
                           decay_steps=0, min_lr_ratio=0.1):
    """Learning rate for the one-based optimizer update `step`.

    The default (no warmup, constant) reproduces the original trainer. For
    cosine, decay_steps is the total planned updates, including warmup; decay
    reaches its floor at that update and stays there if training continues.
    """
    if step < 1 or warmup_steps < 0 or not math.isfinite(base_lr) or base_lr <= 0:
        raise ValueError("step/base learning rate must be positive and warmup nonnegative")
    if schedule not in {"constant", "cosine"} or not 0 <= min_lr_ratio <= 1:
        raise ValueError("invalid learning-rate schedule or minimum ratio")
    if schedule == "cosine" and decay_steps <= warmup_steps:
        raise ValueError("cosine decay needs more total steps than warmup")
    if warmup_steps and step <= warmup_steps:
        return base_lr * step / warmup_steps
    if schedule == "constant":
        return base_lr
    progress = min(1.0, max(0.0, (step - warmup_steps) / (decay_steps - warmup_steps)))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


class UntiedCausalLM(pilot.CausalLM):
    """Research control with a separate output table, retaining the pilot body."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.output = torch.nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        self._init(self.output)

    def forward(self, ids):
        pilot.require_plain(self, "lm_train_reply_trial")
        if ids.shape[1] > self.cfg.max_length:
            raise ValueError("Context too long")
        x = self.token(ids)
        if self.position is not None:
            x = x + self.position(torch.arange(ids.shape[1], device=ids.device))[None]
        factors = ((self.rope_cosine[:ids.shape[1]], self.rope_sine[:ids.shape[1]])
                   if self.cfg.variant == "modern" else None)
        for block in self.blocks:
            x = block(x, factors)
        return F.linear(self.norm(x), self.output.weight, self.bias)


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
    causal_session = {**session, "cats": []}
    if known_cats and tags:
        tokens = tokenizer.session_tokens(causal_session, tags=tags, known_cats=known_cats)
    else:
        tokens = tokenizer.session_tokens(causal_session, tags=tags)
    return [tokenizer.id[t] for t in tokens]


MAX_KNOWN_CATS = 4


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


def windows(ids, length):
    # Neighboring windows share one boundary token. Each next-token target is
    # scored once; context does not carry over between windows.
    for start in range(0, len(ids) - 1, length):
        window = ids[start:start + length + 1]
        if len(window) > 1:
            yield window


def make_batch(rows, pad, device, ignore=None):
    """`ignore[i]` holds positions in row i whose token is context only, never a target."""
    length = max(len(row) - 1 for row in rows)
    x = torch.full((len(rows), length), pad, dtype=torch.long, device=device)
    y = torch.full((len(rows), length), -100, dtype=torch.long, device=device)
    for i, row in enumerate(rows):
        targets = list(row[1:])
        if ignore is not None:
            for position in ignore[i]:
                targets[position - 1] = -100
        x[i, :len(row)-1] = torch.tensor(row[:-1], dtype=torch.long, device=device)
        y[i, :len(row)-1] = torch.tensor(targets, dtype=torch.long, device=device)
    return x, y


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


def non_chat_positions(ids, tokenizer, slot_ids):
    """Positions that stay visible as context but are not trained as output.

    The header tags (year, channel, cats) are inputs the model is given, and a
    member's command to the bot ("tomcat show me boots") is something the bot
    itself must never write.
    """
    slots, re_id, eom = set(slot_ids), tokenizer.id["<re>"], tokenizer.id["<eom>"]
    skip, first = set(), next((i for i, t in enumerate(ids) if t in slots), len(ids))
    skip.update(range(1, first))
    i = first
    while i < len(ids):
        if ids[i] not in slots or (i and ids[i - 1] == re_id):
            i += 1
            continue
        end = next((j for j in range(i + 1, len(ids)) if ids[j] == eom), len(ids) - 1)
        body = [tokenizer.vocab[t] for k, t in enumerate(ids[i + 1:end], i + 1)
                if t != re_id and not (t in slots and ids[k - 1] == re_id)][:8]
        if body and is_bot_command(tokenizer.decode(body)):
            skip.update(range(i + 1, end + 1))
        i = end + 1
    return skip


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


def session_stream(path, index, tokenizer, split, length, rng, dropout=0, limit=0, use_context=True, stats=None):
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
            if use_context:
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
                 cat_tags=True, cache=None, cat_balance=0.0, cat_rng=None):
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
            ids = header + cache.body(session, start, start + span)
            if start + span >= count:
                ids.append(self.tokenizer.id["<eos>"])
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
            part = {**row, "msgs": msgs[start:start + span]}
            known = cats_before(row, start) if self.cat_tags and tags else None
            ids = ids_for_session(self.tokenizer, part, tags, known)
            if start + span < len(msgs):
                ids = ids[:-1]  # the conversation continues; drop the end-of-session mark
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

    def __init__(self, path, tokenizer, length, excluded_days, rng):
        self.rows = [row for row in read_jsonl(path) if (row["channel"], row["day"]) not in excluded_days]
        if not self.rows:
            raise ValueError("No eligible dense training lines")
        self.tokenizer, self.length, self.rng = tokenizer, length, rng

    def __next__(self):
        row = self.rows[self.rng.randrange(len(self.rows))]
        session = {"year": int(row["day"][:4]), "channel": row["channel"],
                   "cats": row.get("cats", []), "msgs": [{"s": 1, "text": row["text"]}]}
        return ids_for_session(self.tokenizer, session, False)[:self.length + 1]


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
def evaluate(model, rows, pad, device, batch_size):
    model.eval()
    loss, count = 0.0, 0
    for start in range(0, len(rows), batch_size):
        x, y = make_batch(rows[start:start + batch_size], pad, device)
        logits = model(x)
        loss += F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum").item()
        count += y.ne(-100).sum().item()
    if not count:
        raise ValueError("No validation tokens")
    return {"nats_per_token": loss / count, "tokens": count, "windows": len(rows)}


@torch.inference_mode()
def evaluate_text_bytes(model, path, index, tokenizer, comparison_tokenizers, device, length, limit):
    """Text-only conditional log loss, on text exactly represented by every tokenizer."""
    model.eval()
    count = byte_count = skipped = 0
    loss = 0.0
    paired_loss = paired_no_prior_loss = 0.0
    paired_count = paired_bytes = 0
    forbidden = {"<unk>", "<emoji_rare>", "<xemoji>"}

    def score(target, initial_history):
        total = 0.0
        pos = 0
        while pos < len(target):
            piece = target[pos:pos + max(1, length // 2)]
            context = (initial_history + target[:pos])[-(length - len(piece) + 1):]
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
            history = header.copy()
            for message_number, message in enumerate(row["msgs"]):
                text = message["text"]
                blank = {**message, "text": ""}
                stub = {**row, "msgs": [blank]}
                # The blank message is [bos, year, speaker/reply, attachment,
                # eom, eos]. Attachments occur after text in normal messages.
                body = ids_for_session(tokenizer, stub, False)[2:-2]
                prefix_length = 3 if message.get("re") else 1
                prefix, suffix = body[:prefix_length], body[prefix_length:]
                history.extend(prefix)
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
                    full_loss = score(target, history)
                    loss += full_loss
                    byte_len = len(text.encode("utf-8"))
                    byte_count += byte_len
                    count += 1
                    if message_number:
                        # Same model, current message, tags, and target; only
                        # preceding session messages are omitted in this pair.
                        paired_loss += full_loss
                        paired_no_prior_loss += score(target, header + prefix)
                        paired_count += 1
                        paired_bytes += byte_len
                elif text:
                    skipped += 1
                history.extend(target)
                history.extend(suffix)
                history.append(tokenizer.id["<eom>"])
                history = history[-length:]
    return {"bits_per_utf8_byte": loss / (math.log(2) * byte_count) if byte_count else None,
            "messages": count, "utf8_bytes": byte_count, "excluded_messages": skipped,
            "comparison_tokenizers": len(comparison_tokenizers) + 1,
            "context_ablation": {"messages": paired_count, "utf8_bytes": paired_bytes,
                "with_prior_bits_per_byte": paired_loss / (math.log(2) * paired_bytes) if paired_bytes else None,
                "without_prior_bits_per_byte": paired_no_prior_loss / (math.log(2) * paired_bytes) if paired_bytes else None,
                "difference_bits_per_byte": (paired_no_prior_loss - paired_loss) / (math.log(2) * paired_bytes) if paired_bytes else None,
                "method": "Same message targets, model, tags and current-message speaker/reply; omit earlier messages only. Positive difference favors prior context."},
            "method": "Text tokens only, conditioned on available session context; divide total negative log likelihood by original UTF-8 bytes and ln(2). Include only exact round trips without unknown/folded tokens across every supplied tokenizer. No end marker is scored."}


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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, default=PRIVATE / "corpus")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--comparison-tokenizer", type=Path, action="append", default=[],
                    help="Other tokenizer(s) whose exact round trips define the shared byte-evaluation subset; pass the same complete set for every trial")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true", help="Allow replacing an existing checkpoint or report")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--feedforward", type=int, default=512)
    ap.add_argument("--untie-output-embeddings", action="store_true",
                    help="Research control: use separate input and output token tables")
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=0, help="maximum updates; 0 means time limit only")
    ap.add_argument("--seconds", type=float, default=1200, help="maximum training seconds; 0 means step limit only")
    ap.add_argument("--learning-rate", type=float, default=0.0003)
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant",
                    help="Optimizer learning-rate schedule; constant preserves the original behavior")
    ap.add_argument("--warmup-steps", type=int, default=0, help="Linear warmup optimizer updates")
    ap.add_argument("--decay-steps", type=int, default=None,
                    help="Total planned updates for cosine, including warmup; defaults to --steps")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1,
                    help="Cosine learning-rate floor as a fraction of the peak")
    ap.add_argument("--tag-dropout", type=float, default=0.2)
    ap.add_argument("--dense-fraction", type=float, default=0.2)
    ap.add_argument("--reply-weight", type=float, default=1.0,
                    help="Extra weight for text of explicit replies with a visible prior speaker; 1 preserves ordinary loss")
    ap.add_argument("--no-conversation-context", action="store_true",
                    help="Train each message separately while retaining session tags and speaker/reply markers")
    ap.add_argument("--validation-sessions", type=int, default=64)
    ap.add_argument("--validation-sampling", choices=["spread", "first"], default="spread",
                    help="Choose validation sessions across the full timeline or take the oldest")
    ap.add_argument("--quiz-limit", type=int, default=64, help="0 scores the full quiz")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--order", choices=["sampled", "chronological"], default="sampled",
                    help="sampled draws windows from all years; chronological walks oldest first and cannot resume")
    ap.add_argument("--checkpoint-every", type=int, default=1000,
                    help="save resumable state every N updates (sampled order only); 0 saves only at the end")
    ap.add_argument("--no-cat-tags", action="store_true",
                    help="sampled order: do not tag windows with cats from earlier messages")
    ap.add_argument("--no-token-cache", action="store_true",
                    help="sampled order: tokenize on the fly instead of using the saved token cache (slower, same windows)")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint.pt in the output directory")
    ap.add_argument("--shuffle-speakers", action="store_true",
                    help="relabel speaker slots s1-s8 at random in each window (label-preserving augmentation)")
    ap.add_argument("--cat-balance", type=float, default=0.0,
                    help="sampled order: fraction of conversation windows centred on a cat drawn with weight "
                         "sqrt(sessions), instead of by session size")
    ap.add_argument("--mask-non-chat", action="store_true",
                    help="keep header tags and members' commands to the bot as context but do not train on them")
    ap.add_argument("--bf16", action="store_true",
                    help="run the forward pass in bfloat16 mixed precision (weights and optimizer stay float32)")
    args = ap.parse_args()
    if not 0 <= args.cat_balance < 1 or (args.cat_balance and (args.order != "sampled" or args.no_token_cache)):
        ap.error("--cat-balance must be in [0,1) and needs sampled order with the token cache")
    if not args.output.resolve().is_relative_to(PRIVATE.resolve()):
        ap.error("output must be inside cache/tomcat_lm")
    if args.resume and (args.order != "sampled" or not (args.output / "checkpoint.pt").exists()):
        ap.error("--resume needs --order sampled and an existing checkpoint.pt in the output directory")
    if args.checkpoint_every < 0:
        ap.error("--checkpoint-every must be nonnegative")
    if not args.overwrite and not args.resume and any(
            (args.output / name).exists() for name in ("model.pt", "report.json", "checkpoint.pt")):
        ap.error("output contains an existing checkpoint or report; choose a new directory, or pass --resume or --overwrite")
    if min(args.width, args.heads, args.layers, args.feedforward, args.context, args.batch_size, args.validation_sessions) < 1:
        ap.error("dimensions, batch size and validation sessions must be positive")
    if args.width % args.heads or (args.width // args.heads) % 2:
        ap.error("width must divide evenly into heads and RoPE head width must be even")
    if not 0 <= args.tag_dropout <= 1 or not 0 <= args.dense_fraction < 1:
        ap.error("tag dropout must be in [0,1] and dense fraction in [0,1)")
    if not math.isfinite(args.reply_weight) or args.reply_weight < 1:
        ap.error("reply weight must be finite and at least 1")
    if (args.steps < 0 or args.seconds < 0 or not (args.steps or args.seconds) or args.quiz_limit < 0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        ap.error("give a positive step or time limit and valid quiz limit/learning rate")
    if args.warmup_steps < 0 or not 0 <= args.min_lr_ratio <= 1:
        ap.error("warmup steps must be nonnegative and minimum LR ratio must be in [0,1]")
    if args.lr_schedule == "constant" and args.decay_steps is not None:
        ap.error("--decay-steps requires --lr-schedule cosine")
    decay_steps = args.decay_steps if args.decay_steps is not None else args.steps
    if args.lr_schedule == "cosine" and decay_steps <= args.warmup_steps:
        ap.error("cosine needs planned --decay-steps (or --steps) greater than --warmup-steps")
    lr_settings = {"schedule": args.lr_schedule, "peak": args.learning_rate,
                   "warmup_steps": args.warmup_steps,
                   "decay_steps": decay_steps if args.lr_schedule == "cosine" else None,
                   "min_lr_ratio": args.min_lr_ratio if args.lr_schedule == "cosine" else None}
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    mixture_rng = random.Random(args.seed)
    tag_rng = random.Random(args.seed + 1)
    tokenizer = Tokenizer.load(args.tokenizer)
    comparison_tokenizers = [Tokenizer.load(path) for path in args.comparison_tokenizer]
    pad = tokenizer.id["<pad>"]
    cfg = pilot.CausalConfig(vocab_size=len(tokenizer.vocab), width=args.width, heads=args.heads,
                             layers=args.layers, feedforward=args.feedforward, max_length=args.context,
                             dropout=0.1, variant="modern")
    model = build_model(cfg, pad, untied_output=args.untie_output_embeddings)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters >= 10_000_000:
        ap.error(f"model has {parameters:,} parameters; must have fewer than 10 million")
    device = torch.device(args.device)
    model.to(device)
    sessions_path = args.corpus / "sessions.jsonl"
    input_paths = {"sessions": sessions_path, "dense_lines": args.corpus / "cat_lines_train.jsonl",
                   "quiz": args.corpus / "cat_quiz.jsonl", "tokenizer": args.tokenizer,
                   "trainer_code": Path(__file__), "tokenizer_code": ROOT / "scripts" / "lm_tokenizer.py",
                   "model_code": Path(pilot.__file__),
                   "reply_objective_code": ROOT / "scripts" / "lm_reply_objective.py"}
    for i, path in enumerate(args.comparison_tokenizer):
        input_paths[f"comparison_tokenizer_{i}"] = path
    input_hashes = {name: sha256_file(path) for name, path in input_paths.items()}
    # Use all validation channel-days to prevent direct dense-line overlap,
    # even when only a subset of validation sessions is scored.
    index, validation_days = index_sessions(sessions_path)
    selected_index = validation_index(index, args.validation_sessions, args.validation_sampling)
    val_rows = list(session_stream(sessions_path, selected_index, tokenizer, "val", args.context, random.Random(0)))
    if not val_rows:
        raise ValueError("No held-out validation sessions")
    traversal = {"session_visits": 0}
    sample_rng = random.Random(args.seed + 2)
    dense_rng = random.Random(args.seed + 3)
    speaker_rng = random.Random(args.seed + 4)
    cat_rng = random.Random(args.seed + 5)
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
                                 cat_balance=args.cat_balance, cat_rng=cat_rng)
        dense = (DenseSampler(args.corpus / "cat_lines_train.jsonl", tokenizer, args.context, validation_days, dense_rng)
                 if args.dense_fraction else None)
    else:
        regular = cycle(lambda: session_stream(sessions_path, index, tokenizer, "train", args.context,
                                               tag_rng, args.tag_dropout, use_context=not args.no_conversation_context,
                                               stats=traversal))
        dense = cycle(lambda: dense_stream(args.corpus / "cat_lines_train.jsonl", tokenizer, args.context, validation_days))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    args.output.mkdir(parents=True, exist_ok=True)
    # Settings that must match for a resumed run to be the same run.
    run_settings = {"config": asdict(cfg), "untied": args.untie_output_embeddings, "seed": args.seed,
                    "batch_size": args.batch_size, "learning_rate": lr_settings, "tag_dropout": args.tag_dropout,
                    "dense_fraction": args.dense_fraction, "reply_weight": args.reply_weight,
                    "context": not args.no_conversation_context,
                    "order": args.order, "cat_tags": args.order == "sampled" and not args.no_cat_tags,
                    "input_sha256": input_hashes}
    # Added only when used, so checkpoints from before these options still resume.
    for name, value in (("shuffle_speakers", args.shuffle_speakers), ("cat_balance", args.cat_balance),
                        ("mask_non_chat", args.mask_non_chat), ("bf16", args.bf16)):
        if value:
            run_settings[name] = value
    step = dense_windows = regular_targets = dense_targets = reply_targets = 0
    elapsed_before = 0.0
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
        step, elapsed_before = saved["step"], saved["elapsed"]
        dense_windows, regular_targets, dense_targets = saved["counters"]
        reply_targets = saved.get("reply_targets", 0)
        traversal.update(saved["traversal"])

    def checkpoint_now():
        save_checkpoint(args.output / "checkpoint.pt", {
            "run_settings": run_settings, "step": step, "elapsed": elapsed_before + time.monotonic() - start,
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "python_rng": [r.getstate() for r in (mixture_rng, tag_rng, sample_rng, dense_rng, speaker_rng, cat_rng)],
            "counters": [dense_windows, regular_targets, dense_targets], "reply_targets": reply_targets,
            "traversal": dict(traversal)})

    print(json.dumps({"stage": "ready", "parameters": parameters, "validation_windows": len(val_rows),
                      "order": args.order, "resumed_at_step": step if args.resume else None}), flush=True)
    start = time.monotonic()
    current_lr = learning_rate_for_step(args.learning_rate, max(step, 1), args.warmup_steps,
                                        args.lr_schedule, decay_steps, args.min_lr_ratio)
    while (not args.steps or step < args.steps) and (
            not args.seconds or elapsed_before + time.monotonic() - start < args.seconds):
        rows = []
        for _ in range(args.batch_size):
            use_dense = mixture_rng.random() < args.dense_fraction
            row = next(dense if use_dense else regular)
            if args.shuffle_speakers:
                row = shuffle_speakers(row, slot_ids, speaker_rng)
            rows.append(row)
            dense_windows += int(use_dense)
            if use_dense:
                dense_targets += len(row) - 1
            else:
                regular_targets += len(row) - 1
        ignore = ([non_chat_positions(row, tokenizer, slot_ids) for row in rows]
                  if args.mask_non_chat else None)
        x, y = make_batch(rows, pad, device, ignore)
        if ignore is not None and not y.ne(-100).any():
            continue
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
            logits = model(x)
        if args.reply_weight == 1:
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=-100)
        else:
            reply_mask = torch.zeros_like(y, dtype=torch.bool)
            for batch_index, row in enumerate(rows):
                for position in reply_target_positions(row, tokenizer.id):
                    if 0 < position < len(row):
                        reply_mask[batch_index, position - 1] = True
            reply_targets += (reply_mask & y.ne(-100)).sum().item()
            loss = combined_loss(logits.float(), y, reply_mask, args.reply_weight)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        current_lr = learning_rate_for_step(args.learning_rate, step + 1, args.warmup_steps,
                                            args.lr_schedule, decay_steps, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        optimizer.step()
        step += 1
        if step % 100 == 0:
            print(json.dumps({"step": step, "train_loss": loss.item(), "learning_rate": current_lr,
                              "seconds": elapsed_before + time.monotonic()-start}), flush=True)
        if args.order == "sampled" and args.checkpoint_every and step % args.checkpoint_every == 0:
            checkpoint_now()
    elapsed = elapsed_before + time.monotonic()-start
    if not step:
        raise RuntimeError("Training limit expired before the first update")
    if args.order == "sampled":
        checkpoint_now()
    torch.save({"config": asdict(cfg), "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "step": step, "input_sha256": input_hashes,
                "learning_rate_schedule": lr_settings,
                "output_embeddings": "untied" if args.untie_output_embeddings else "tied",
                "pad_id": pad}, args.output / "model.pt")
    validation = evaluate(model, val_rows, pad, device, args.batch_size)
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
              "tag_dropout": args.tag_dropout, "dense_fraction": args.dense_fraction,
              "reply_weight": args.reply_weight, "reply_target_tokens": reply_targets,
              "shuffle_speakers": args.shuffle_speakers, "cat_balance": args.cat_balance,
              "mask_non_chat": args.mask_non_chat, "bf16": args.bf16,
              "dense_windows": dense_windows, "regular_target_tokens": regular_targets,
              "dense_target_tokens": dense_targets, "training_session_traversal": traversal,
              "conversation_context": not args.no_conversation_context,
              "validation_sampling": args.validation_sampling,
              "validation_sessions": len(selected_index["val"]),
              "validation": validation, "byte_validation": byte_validation, "quiz": quiz,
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
