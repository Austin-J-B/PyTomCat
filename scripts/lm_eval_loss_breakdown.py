"""Where is the loss? Held-out (val) text is scored with full context and the
loss is split by the kind of each target token.

Aggregate numbers only: member text and token strings are never printed or written.

Categorisation (first matching rule wins; see CATEGORY_RULES in the output):
  speaker          <s1>..<s8> that opens a message (not directly after <re>)
  reply_marker     <re>, and the speaker slot directly after it
  end_of_message   <eom>, <eos>
  attachment       <photo>, <img>, and every token between <photo> and <eom>
  cat_name         a protected cat name token (with or without the space mark)
  emoji            <xemoji>, <emoji_rare>, a custom emoji ":name:", a standard emoji
  url_or_mention   <url>, @user, #channel
  byte             byte-fallback tokens <0xNN>
  punctuation      any token whose text has no letter or digit (incl. the space mark,
                   a line break, a bare apostrophe). An apostrophe keeps the word open
  word_start       a word piece that begins a word: it carries the space mark, or
                   it follows a non-word token (start of message, punctuation, emoji)
  word_continuation a word piece that continues the word before it with no space mark
Case markers (<cap>, <caps>, <low>, <title>, <mixed>, <upperN>) have no text of their
own; each takes the category and position of the token it introduces.
Anything else (should be zero) is counted as unclassified.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_eval_loss_breakdown.py \
        --output cache/tomcat_lm/analysis/loss_breakdown_32k.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch.nn import functional as F

import lm_exact_replies as exact
import lm_sample
import lm_train as lm
from lm_tokenizer import EMOJI, SP

CONTEXT = 512
BYTE = re.compile(r"<0x[0-9a-f]{2}>")
EMOJI_RE = re.compile(EMOJI)
CASE_MARKERS = {"<cap>", "<caps>", "<low>", "<title>", "<mixed>"}
UPPER_MARKER = re.compile(r"<upper\d+>")
APOSTROPHES = {"'", "’"}
TEXT_START = 3  # first N text tokens of a message count as its start
CATEGORIES = ("speaker", "reply_marker", "end_of_message", "attachment", "cat_name", "emoji",
              "url_or_mention", "byte", "punctuation", "word_start", "word_continuation")
SPLIT_CATEGORIES = ("word_start", "word_continuation", "punctuation")
CATEGORY_RULES = {
    "speaker": "<s1>..<s8> opening a message", "reply_marker": "<re> and the speaker after it",
    "end_of_message": "<eom>, <eos>", "attachment": "<photo>, <img>, tokens from <photo> to <eom>",
    "cat_name": "protected cat name token", "emoji": "<xemoji>, <emoji_rare>, custom or standard emoji",
    "url_or_mention": "<url>, @user, #channel", "byte": "<0xNN>",
    "punctuation": "no letter or digit in the token text; apostrophes keep a word open",
    "word_start": "word piece with the space mark, or after a non-word token",
    "word_continuation": "word piece continuing the previous piece with no space mark",
}


class Lexicon:
    """What the classifier needs to know about the vocabulary."""

    def __init__(self, protected, custom, atomic):
        self.protected = set(protected)
        self.custom = set(custom)
        self.atomic = set(atomic)

    @classmethod
    def from_tokenizer(cls, tokenizer):
        return cls(tokenizer.protected, tokenizer.custom.keys(), tokenizer.atomic)


def is_speaker(token):
    return len(token) == 4 and token.startswith("<s") and token.endswith(">") and token[2].isdigit()


def is_case_marker(token):
    return token in CASE_MARKERS or UPPER_MARKER.fullmatch(token) is not None


def has_text(token):
    """False for tokens whose text is only whitespace or punctuation."""
    if token == "<nl>" or token in APOSTROPHES:
        return False
    if token.startswith("<"):
        return token == "<unk>"
    bare = token[1:] if token.startswith(SP) else token
    return any(c.isalnum() for c in bare)


def classify(tokens, lex):
    """Category and text position for every token of one message sequence.

    `tokens` are token strings after the session header, oldest first. Returns a
    list of (category, text_position). text_position counts content tokens within
    the current message (1-based); it is 0 for speaker, reply, end, attachment
    tokens. Case markers take the category and position of the next token.
    """
    cats = [None] * len(tokens)
    pos = [0] * len(tokens)
    in_word = in_photo = False
    text_index = 0
    prev = None
    for i, t in enumerate(tokens):
        if is_case_marker(t):
            prev = t
            continue
        if is_speaker(t) and prev != "<re>":
            cats[i], in_word, in_photo, text_index = "speaker", False, False, 0
        elif t == "<re>" or (is_speaker(t) and prev == "<re>"):
            cats[i], in_word = "reply_marker", False
        elif t in ("<eom>", "<eos>"):
            cats[i], in_word, in_photo, text_index = "end_of_message", False, False, 0
        elif t in ("<photo>", "<img>"):
            cats[i], in_word, in_photo = "attachment", False, t == "<photo>"
        elif in_photo:
            cats[i] = "attachment"
        else:
            text_index += 1
            pos[i] = text_index
            bare = t[1:] if t.startswith(SP) else t
            if t in ("<url>", "@user", "#channel"):
                cats[i], in_word = "url_or_mention", False
            elif (t in ("<xemoji>", "<emoji_rare>") or EMOJI_RE.fullmatch(t)
                  or (t.startswith(":") and t.endswith(":") and t[1:-1] in lex.custom)):
                cats[i], in_word = "emoji", False
            elif BYTE.fullmatch(t):
                cats[i], in_word = "byte", False
            elif bare in lex.protected:
                cats[i], in_word = "cat_name", True
            elif not has_text(t):
                cats[i] = "punctuation"
                in_word = in_word and t in APOSTROPHES
            elif t in lex.atomic and t != "<unk>":
                cats[i], in_word = "unclassified", False
            else:
                if t.startswith(SP) or not in_word:
                    cats[i] = "word_start"
                else:
                    cats[i] = "word_continuation"
                in_word = True
        prev = t
    for i in range(len(tokens)):
        if cats[i] is None:
            nxt = next((j for j in range(i + 1, len(tokens)) if cats[j] is not None), None)
            cats[i] = cats[nxt] if nxt is not None else "unclassified"
            pos[i] = pos[nxt] if nxt is not None else 0
    return list(zip(cats, pos))


def windows_for_session(dataset, n, context=CONTEXT):
    """Header + whole messages, cut at message boundaries, each <= context tokens.

    A message that cannot fit with the header is skipped and counted.
    Returns (windows, skipped_messages).
    """
    header = dataset.header(n)
    budget = context - len(header)
    out, current, used, skipped = [], [], 0, 0
    for i in range(dataset.cache.message_count(n)):
        body = dataset.body(n, i)
        if len(body) > budget:
            skipped += 1
            continue
        if used + len(body) > budget and current:
            out.append(header + [t for b in current for t in b])
            current, used = [], 0
        current.append(body)
        used += len(body)
    if current:
        out.append(header + [t for b in current for t in b])
    return out, skipped


@torch.inference_mode()
def token_nll(model, windows, pad, device, batch=16):
    """Per-token NLL for each window's tokens after its first token (teacher forced)."""
    order = sorted(range(len(windows)), key=lambda k: len(windows[k]))
    out = [None] * len(windows)
    for start in range(0, len(order), batch):
        group = order[start:start + batch]
        longest = max(len(windows[k]) for k in group) - 1
        x = torch.full((len(group), longest), pad, dtype=torch.long)
        for r, k in enumerate(group):
            x[r, :len(windows[k]) - 1] = torch.tensor(windows[k][:-1], dtype=torch.long)
        logp = F.log_softmax(model(x.to(device)).float(), dim=-1)
        for r, k in enumerate(group):
            w = windows[k]
            y = torch.tensor(w[1:], device=device)
            nll = -logp[r, :len(w) - 1].gather(1, y[:, None])[:, 0]
            out[k] = nll.cpu().numpy()
    return out


def add(table, key, count, nats):
    table[key][0] += count
    table[key][1] += nats


def summarise(stats, positions, total_tokens, total_nats):
    rows = {}
    for name in CATEGORIES + ("unclassified",):
        count, nats = stats.get(name, (0, 0.0))
        rows[name] = {"tokens": int(count), "share_of_tokens": count / total_tokens if total_tokens else 0.0,
                      "nats_per_token": nats / count if count else None,
                      "total_nats": float(nats), "share_of_loss": nats / total_nats if total_nats else 0.0}
    split = {}
    for name in SPLIT_CATEGORIES:
        split[name] = {}
        for label in ("message_start", "message_rest"):
            count, nats = positions.get((name, label), (0, 0.0))
            split[name][label] = {"tokens": int(count),
                                  "nats_per_token": nats / count if count else None,
                                  "share_of_loss": nats / total_nats if total_nats else 0.0}
    return rows, split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=lm.PRIVATE / "trials/exact_fullwindow_learning_curve/model.pt")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--sessions", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1771)
    ap.add_argument("--source", type=Path, default=lm.PRIVATE / "corpus_with_reply_ids/sessions.jsonl")
    ap.add_argument("--pairs", type=Path, default=lm.PRIVATE / "reply_pairs_v1")
    ap.add_argument("--base-tokenizer", type=Path, default=lm.PRIVATE / "corpus/tokenizer_4000.json")
    ap.add_argument("--artifacts", type=Path, default=lm.PRIVATE / "exact_replies_v1")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = ap.parse_args()
    if not args.output.resolve().is_relative_to(lm.PRIVATE.resolve()) or args.output.exists():
        ap.error("output must be a new file under cache/tomcat_lm")

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = saved.get("config") or saved["run_settings"]["config"]
    data = exact.prepare_data(args.source, args.pairs, args.base_tokenizer, args.artifacts,
                              config["max_length"], saved["reply_format"]["response_reserve"], 64)
    tokenizer, dataset = data["tokenizer"], data["datasets"]["val"]
    device = torch.device(args.device)
    model, step = lm_sample.load_model(args.checkpoint, tokenizer, device)
    lex = Lexicon.from_tokenizer(tokenizer)
    pad = tokenizer.id["<pad>"]

    sessions = len(data["index"]["val"])
    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(range(sessions), min(args.sessions, sessions)))

    windows, skipped, header_lengths = [], 0, []
    for n in chosen:
        w, s = windows_for_session(dataset, n)
        windows.extend(w)
        skipped += s
        header_lengths.extend([len(dataset.header(n))] * len(w))
    nll_rows = token_nll(model, windows, pad, device)

    stats = collections.defaultdict(lambda: [0, 0.0])
    positions = collections.defaultdict(lambda: [0, 0.0])
    total_tokens, total_nats, message_starts = 0, 0.0, 0
    for w, h, nll in zip(windows, header_lengths, nll_rows):
        # nll[k] is the loss of predicting w[k + 1]; the body starts at w[h].
        labelled = classify([tokenizer.vocab[t] for t in w[h:]], lex)
        for (cat, p), value in zip(labelled, nll[h - 1:]):
            value = float(value)
            add(stats, cat, 1, value)
            total_tokens += 1
            total_nats += value
            if cat in SPLIT_CATEGORIES:
                label = "message_start" if p <= TEXT_START else "message_rest"
                add(positions, (cat, label), 1, value)
            if cat == "speaker":
                message_starts += 1

    rows, split = summarise(stats, positions, total_tokens, total_nats)
    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_step": step, "context": CONTEXT,
        "sessions_scored": len(chosen), "windows": len(windows),
        "messages_skipped_too_long": skipped, "messages_scored": message_starts,
        "target_tokens": total_tokens, "nats_per_token": total_nats / total_tokens if total_tokens else None,
        "total_nats": total_nats, "categories": rows,
        "message_start_split": {"text_position_rule": f"first {TEXT_START} content tokens of a message = message_start",
                                "categories": split},
        "category_rules": CATEGORY_RULES,
        "seed": args.seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
