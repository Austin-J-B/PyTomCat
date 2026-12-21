"""Stage-2 loss terms for Nerman (2026-11-25; docs/research/nerman_plan.md, "Training changes").

Both terms are built from the training rows themselves (no labels, no extra data), and both only push probability
DOWN on text that should not be written; the real text is still learned by plain next-token loss.

1. Self-repeat unlikelihood (roadmap item 4, "soda flavored soda"). At each target position inside a message, every
   content word the message has already used (other than the real next token) is a negative: the loss is
   -log(1 - p(word)), Welleck et al. 2019. Laughter and stretched words ("lololol", "LMAOOOOO", "hahaha"), stopwords,
   cat sounds, cat names, emoticons and emoji never count (emoticons and emoji are atomic tokens, not words). Costs
   no extra forward pass.

2. Flip margin (pins 12 and 1). For a few rows per batch, the row's last complete message (the reply) is copied with
   one token swapped:
     polarity    yes/no, like/hate, good/bad ... (single word tokens only, so the copy stays grammatical)
     emoticon    :) / :(   (: / ):   :D / D:   <3 / </3 ... and emoji 😊 / 😢, 👍 / 👎 (not 😭 or 💀: slang laughing)
     cat         a cat named earlier in the conversation -> a cat that is not in it
     addressee   the reply's <re> <sB> -> another speaker in the conversation
   and the loss is softplus(gap - (log P(real reply) - log P(flipped reply))), both given the same context. That
   needs one extra forward pass over the flipped rows only (about flip_rows / batch_size more compute).
"""
from __future__ import annotations

import random
import re

import numpy as np
import torch
import torch.nn.functional as F

SP = "▁"

STOPWORDS = set("""
a about above after again against all am an and any are aren as at be because been before being below between both but
by can cannot could did didn do does doesn doing don down during each few for from further had hadn has hasn have haven
having he her here hers herself him himself his how i if in into is isn it its itself just let me more most my myself
no nor not of off on once only or other ought our ours ourselves out over own same she should shouldn so some such than
that the their theirs them themselves then there these they this those through to too under until up very was wasn we
were weren what when where which while who whom why will with won would wouldn you your yours yourself yourselves
yes yeah yea yep nah nope ok okay okk kk sure pls plz please thanks thank thx ty tysm np oh ohh ooh ah aw aww uh um umm
hmm hm mhm idk ik imo tbh ngl fr rn bro bruh dude man like really actually literally gonna wanna gotta also even still
much many well now one two get got go going went come came make made know think thought want see say said lol lmao lmfao
rofl omg wtf wow damn dang
""".split())
# Laughter and stretched forms: one regex so "lolol", "lmaooo", "hahaha", "hehe", "xdd", "ahhh" all match.
LAUGH = re.compile(r"^(?:l+o+l[ol]*|l+m+f*a+o+|(?:h+a+)+h*|(?:h+e+)+h*|(?:a+h+)+|(?:x+d+)|k+e+(?:k{2,}e+)*k+|"
                   r"(?:j+a+)+|w+|o+m+g+|a+|o+|e+|m+|h+m+)$")
# Cat sounds are exempt from the repeat penalty (members write "meow meow" on purpose).
CAT_SOUND = re.compile(r"^(?:m+e+o+w+|m+e+w+|m+r+o*w*|m+r{2,}p*|p+u+r+|n+y+a+n*|h+i+s{2,}|m+o+w+|m+i+a+u+)$")

POLARITY = [("yes", "no"), ("yeah", "nah"), ("yep", "nope"), ("like", "hate"), ("love", "hate"), ("good", "bad"),
            ("great", "terrible"), ("best", "worst"), ("better", "worse"), ("always", "never"),
            ("agree", "disagree"), ("happy", "sad"), ("right", "wrong"), ("true", "false"), ("easy", "hard"),
            ("fun", "boring"), ("cute", "ugly"), ("win", "lose"), ("won", "lost"), ("more", "less"),
            ("hot", "cold"), ("full", "empty"), ("open", "closed"), ("safe", "dangerous"), ("glad", "sorry")]
EMOTICON = [(":)", ":("), ("(:", "):"), (":D", "D:"), (":-)", ":-("), ("<3", "</3"), ("=)", "=("), (":]", ":["),
            ("c:", ":c"), ("😊", "😢"), ("🙂", "🙁"), ("😀", "😞"), ("😃", "😞"), ("😄", "😢"), ("❤️", "💔"),
            ("👍", "👎"), ("🥰", "😢"), ("😍", "😒")]


def _pairs_to_table(tok, pairs, forms):
    table: dict[int, list[int]] = {}
    for a, b in pairs:
        for form in forms:
            ia, ib = tok.id.get(form(a)), tok.id.get(form(b))
            if ia is None or ib is None:
                continue
            table.setdefault(ia, []).append(ib)
            table.setdefault(ib, []).append(ia)
    return {k: sorted(set(v)) for k, v in table.items()}


class Stage2Vocab:
    """Token-id tables for both terms, built once from the tokenizer."""

    def __init__(self, tok):
        self.slots = {tok.id[f"<s{i}>"] for i in range(1, 9) if f"<s{i}>" in tok.id}
        self.re, self.eom = tok.id["<re>"], tok.id["<eom>"]
        self.bos = tok.id["<bos>"]
        cats = set(tok.protected)
        # Canonical word per token ("▁soda" and "soda" are the same word): -1 = never counts as a repeat.
        self.canon = [-1] * len(tok.vocab)
        self.forms: dict[int, list[int]] = {}
        words: dict[str, int] = {}
        for i, t in enumerate(tok.vocab):
            if t in tok.atomic:
                continue
            w = t[1:] if t.startswith(SP) else t
            if len(w) < 3 or not w.isalpha() or w in STOPWORDS or w in cats or LAUGH.match(w) or CAT_SOUND.match(w):
                continue
            c = words.setdefault(w, len(words))
            self.canon[i] = c
            self.forms.setdefault(c, []).append(i)
        self.polarity = _pairs_to_table(tok, POLARITY, (lambda w: SP + w, lambda w: w))
        self.emoticon = _pairs_to_table(tok, EMOTICON, (lambda w: w,))
        cat_ids = {}
        for name in tok.protected:
            for form, key in ((name, "bare"), (SP + name, "space")):
                if form in tok.id:
                    cat_ids[tok.id[form]] = (name, key)
        self.cat_ids = cat_ids  # token id -> (cat name, form)
        self.cats_by_form = {key: [i for i, (_, k) in cat_ids.items() if k == key] for key in ("bare", "space")}
        # Array forms for the vectorized repeat search.
        self.slot_array = np.array(sorted(self.slots), dtype=np.int64)
        self.canon_array = np.array(self.canon + [-1], dtype=np.int64)  # index -1 (padding) -> -1
        width = max((len(v) for v in self.forms.values()), default=1)
        self.form_table = np.full((len(self.forms) + 1, width), -1, dtype=np.int64)  # row -1 -> no forms
        for c, ids in self.forms.items():
            self.form_table[c, :len(ids)] = ids


# ---- 1. self-repeat unlikelihood -------------------------------------------------------------------------------

def message_open(vocab, row):
    """For each position j: True if row[j] is inside a message (after its speaker header, up to and including
    <eom>); a speaker slot not right after <re> opens a message, <eom> and <bos> close it."""
    out, inside, prev = [], False, None
    for t in row:
        if t in vocab.slots and prev != vocab.re:
            inside = True
        elif t == vocab.bos:
            inside = False
        out.append(inside)
        if t == vocab.eom:
            inside = False
        prev = t
    return out


def repeat_candidates(vocab, rows, length, k=32):
    """Negatives [rows, length, k] (-1 = none) for predicting row[t + 1] from input position t: token ids of content
    words already used in the current message, both spellings ("soda", "▁soda"), most recent first, minus the real
    next word. Looks back at most k // 2 positions (Discord messages are short). Vectorized (numpy): the per-token
    Python loop cost ~60 ms an update at batch 16 x 256."""
    window = max(1, k // 2)
    n, size = len(rows), length + 1
    tok = np.full((n, size), -1, dtype=np.int64)
    for r, row in enumerate(rows):
        m = min(len(row), size)
        tok[r, :m] = row[:m]
    pos = np.arange(size)
    prev = np.concatenate([np.full((n, 1), -1, dtype=np.int64), tok[:, :-1]], axis=1)
    # message_open: a speaker slot not right after <re> opens a message; <bos>, or the token after <eom>, closes it.
    opening = np.isin(tok, vocab.slot_array) & (prev != vocab.re)
    closing = (tok == vocab.bos) | (prev == vocab.eom)
    last_open = np.maximum.accumulate(np.where(opening, pos, -1), axis=1)
    last_close = np.maximum.accumulate(np.where(closing, pos, -1), axis=1)
    inside = (tok >= 0) & (last_open >= 0) & (last_open >= last_close)
    canon = vocab.canon_array[tok]  # padding (-1) reads the trailing -1
    # nxt[p]: the next position holding the same word in the row (size if none): p is the most recent use of its
    # word as of t exactly when nxt[p] > t, so each word is listed once.
    flat = canon.ravel()
    rows_of = np.repeat(np.arange(n), size)
    order = np.lexsort((np.tile(pos, n), flat, rows_of))
    same = (flat[order[1:]] == flat[order[:-1]]) & (rows_of[order[1:]] == rows_of[order[:-1]])
    nxt = np.full(n * size, size, dtype=np.int64)
    nxt[order[:-1][same]] = (order[1:][same] % size)
    nxt = nxt.reshape(n, size)
    t = pos[:length]
    base = inside[:, :length] & inside[:, 1:] & (tok[:, :length] != vocab.eom)
    target = canon[:, 1:]
    out = np.full((n, length, window, vocab.form_table.shape[1]), -1, dtype=np.int64)
    for d in range(window):
        p = t - d
        ok = p >= 0
        pc = np.clip(p, 0, None)
        c = canon[:, pc]
        valid = (base & ok & (pc >= last_open[:, :length]) & (c >= 0) & (c != target)
                 & (np.take_along_axis(nxt, np.broadcast_to(pc, (n, length)), axis=1) > t))
        out[:, :, d] = np.where(valid[..., None], vocab.form_table[np.where(valid, c, -1)], -1)
    out = out.reshape(n, length, -1)
    if out.shape[2] < k:
        out = np.concatenate([out, np.full((n, length, k - out.shape[2]), -1, dtype=np.int64)], axis=2)
    else:
        out = out[:, :, :k]
    return torch.from_numpy(np.ascontiguousarray(out))


def to_device(values, device):
    """A CPU LongTensor (or list) on `device`, copied without stalling the host (pinned, non-blocking)."""
    t = values if torch.is_tensor(values) else torch.tensor(values, dtype=torch.long)
    if device.type != "cuda":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


def unlikelihood(logits, lse, candidates, targets):
    """Mean over positions that have negatives (and a real target) of sum_c -log(1 - p(c)). lse=None: `logits` are
    already log-probabilities (the trainer shares one log_softmax with the cross-entropy)."""
    cand = candidates if candidates.device == logits.device else to_device(candidates, logits.device)
    valid = (cand >= 0) & (targets != -100)[..., None]
    picked = logits.gather(-1, cand.clamp(min=0)).float()
    logp = picked if lse is None else picked - lse[..., None]
    p = logp.exp().clamp(max=1 - 1e-6)
    loss = -torch.log1p(-p) * valid
    positions = valid.any(-1).sum().clamp(min=1)
    return loss.sum() / positions  # no negatives anywhere: 0 (no host sync to check)


# ---- 2. flip margin --------------------------------------------------------------------------------------------

def last_reply(vocab, row, piece_start=0):
    """(start, end) row indices of the last complete message: start = its speaker slot, end = its <eom>; None if
    there is none or nothing earlier in its piece to be context."""
    end = max((j for j, t in enumerate(row) if t == vocab.eom and j >= piece_start), default=None)
    if end is None:
        return None
    start = None
    for j in range(end - 1, piece_start - 1, -1):
        if row[j] in vocab.slots and (j == 0 or row[j - 1] != vocab.re):
            start = j
            break
        if row[j] == vocab.eom:
            break
    if start is None or start <= piece_start + 1 or vocab.eom not in row[piece_start:start]:
        return None
    return start, end


def flip_options(vocab, row, start, end, piece_start=0):
    """Every (position, new token, kind) single-token flip of the reply row[start..end]."""
    options = []
    context = row[piece_start:start]
    body = range(start + 1, end)
    for j in body:
        t = row[j]
        for new in vocab.polarity.get(t, ()):
            options.append((j, new, "polarity"))
        for new in vocab.emoticon.get(t, ()):
            options.append((j, new, "emoticon"))
        if t in vocab.cat_ids and t in context:  # the cat was named earlier in the conversation
            name, form = vocab.cat_ids[t]
            named = {vocab.cat_ids[c][0] for c in row if c in vocab.cat_ids}
            others = [c for c in vocab.cats_by_form[form] if vocab.cat_ids[c][0] not in named]
            for new in others[:1] if others else ():
                options.append((j, ("cat", form), "cat"))
    if start + 2 < end and row[start + 1] == vocab.re and row[start + 2] in vocab.slots:
        speakers = {t for j, t in enumerate(context) if t in vocab.slots and (j == 0 or context[j - 1] != vocab.re)}
        others = sorted(speakers - {row[start], row[start + 2]})
        for new in others:
            options.append((start + 2, new, "addressee"))
    return options


def make_flip(vocab, row, rng, piece_start=0):
    """(flipped row, (j, end), kind) for one random flip of the row's last reply, or None. j is the flipped
    position and end the reply's <eom>: the span the margin scores. Before j the two copies are the same text, so
    scoring it would only add noise (and, with dropout, gradient that pulls the same tokens both ways)."""
    span = last_reply(vocab, row, piece_start)
    if span is None:
        return None
    options = flip_options(vocab, row, *span, piece_start)
    if not options:
        return None
    kinds = sorted({k for _, _, k in options})
    kind = rng.choice(kinds)
    j, new, _ = rng.choice([o for o in options if o[2] == kind])
    if kind == "cat":
        named = {vocab.cat_ids[c][0] for c in row if c in vocab.cat_ids}
        new = rng.choice([c for c in vocab.cats_by_form[new[1]] if vocab.cat_ids[c][0] not in named])
    flipped = list(row)
    flipped[j] = new
    return flipped, (j, span[1]), kind


def span_logprob(logits, lse, rows, spans, index=None):
    """log P of row[start..end] (for a flip: the flipped token through the reply's <eom>) given everything before
    it, per row. logits [m, length, vocab] are for inputs row[:-1]; target of position t is row[t + 1]. index[r]
    picks the logits row for rows[r] (default r). lse=None computes the normalizer at the span's positions only.
    One gather for every span, with the index lists copied to the device once."""
    at, pos, target, span_of = [], [], [], []
    for r, (row, (start, end)) in enumerate(zip(rows, spans)):
        for t in range(start - 1, min(end, logits.shape[1])):
            at.append(r if index is None else index[r])
            pos.append(t)
            target.append(row[t + 1])
            span_of.append(r)
    device = logits.device
    at, pos, target, span_of = (to_device(v, device) for v in (at, pos, target, span_of))
    picked = logits[at, pos].float()
    norm = torch.logsumexp(picked, -1) if lse is None else lse[at, pos]
    lp = picked.gather(-1, target[:, None])[:, 0] - norm
    return torch.zeros(len(rows), device=device, dtype=lp.dtype).index_add(0, span_of, lp)


def flip_margin(lp_real, lp_flip, gap=1.0, weights=None):
    """softplus(gap - (log P real - log P flipped)), averaged (weights: 0 for filler rows)."""
    loss = F.softplus(gap - (lp_real - lp_flip))
    if weights is None:
        return loss.mean()
    return (loss * weights).sum() / weights.sum().clamp(min=1)


def choose_flips(vocab, rows, packed, count, rng, keep=None):
    """Up to `count` (row index, flipped row, span, kind), filled to exactly `count` by repeating (weight 0) so the
    extra forward pass keeps one shape. Empty if no row has a flip. keep(i, span) can refuse a reply (for example
    one whose tokens are masked from the loss)."""
    order = list(range(len(rows)))
    rng.shuffle(order)
    found = []
    for i in order:
        pieces = packed.get(i, [len(rows[i])])
        piece_start = sum(pieces[:-1])  # the reply is taken from the row's last piece
        got = make_flip(vocab, rows[i], rng, piece_start)
        if got and (keep is None or keep(i, got[1])):
            found.append((i, *got))
            if len(found) == count:
                break
    if not found:
        return [], []
    weights = [1.0] * len(found) + [0.0] * (count - len(found))
    found += [found[n % len(found)] for n in range(count - len(found))]
    return found, weights
