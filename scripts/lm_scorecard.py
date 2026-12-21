"""CCC Scorecard v1: a locked, automatic benchmark suite for TomCat LM checkpoints.

Every item comes from the "quiz" split, which every corpus build holds out (corpus_v2 and
the deep10 corpus alike), so all model families are scored on text none of them trained on.
The corpus "test" split (sessions from 2026-10-26 on) is never opened: its lines are
skipped before they are parsed.

  build    freeze the item sets into cache/tomcat_lm/scorecard_v1/items/ with a manifest
           (source hashes, counts, seeds, gold-exclusion rule):
             fit.jsonl      every quiz session, each message tagged cat / non-cat and with
                            the trainer's exact-round-trip flag
             reply.jsonl    8-way reply choice: the real reply + 7 same-channel, same-length
                            replies from other quiz conversations
             gen.jsonl      300 fixed reply prompts (about 40% questions) with answer types
             fact.jsonl     the 603-item no-card cat fact quiz (lm_eval_cards.py's item set)
  leakcheck  re-scan the frozen items against every scored family's training data (build
           already drops/flags leaked text; every count should be 0); adds the result to
           the manifest
  score    --checkpoint NAME=PATH ...: per checkpoint, per-item results in scores/NAME.json
  report   paired day-bootstrap comparisons, the c03 < c04 < c05 ladder and seed-gap gate,
           report.json and report.md

    PY=".venv/Scripts/python.exe"; export PYTHONIOENCODING=utf-8
    $PY scripts/lm_scorecard.py build
    $PY scripts/lm_scorecard.py leakcheck
    $PY scripts/lm_scorecard.py score --checkpoint c05=cache/tomcat_lm/sweeps/stage_c/c05_w320_l6/model_best.pt
    $PY scripts/lm_scorecard.py report

Local research only: items, samples and scores stay under cache/tomcat_lm.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import lm_eval_full_val as ev  # noqa: E402
import lm_judge as lj  # noqa: E402

ROOT = HERE.parent
PRIVATE = ROOT / "cache" / "tomcat_lm"
CORPUS = PRIVATE / "corpus_v2"
SESSIONS = CORPUS / "sessions.jsonl"
TOKENIZER = CORPUS / "tokenizer_6000.json"
PAIRS = PRIVATE / "reply_pairs_v1" / "quiz.jsonl"
FACT_QUIZ = PRIVATE / "cat_facts_quiz" / "cat_facts_quiz.jsonl"
CARDS = PRIVATE / "catabase" / "catabase_lines.jsonl"
OUT = PRIVATE / "scorecard_v1"
ITEMS = OUT / "items"
SCORES = OUT / "scores"
SPLIT = "quiz"
VERSION = "ccc-scorecard-v1"

CONTEXT_LENGTH = 256          # every scored checkpoint's max_length; checked when scoring
SEED = 1771
REPLY_ITEMS_MAX = 2000
DISTRACTORS = 7
MAX_INTERVENING = 5           # reply choice: parent at most 6 messages back (lm_judge's CONTEXT window)
GEN_MAX_INTERVENING = 12      # generation: parent further back is fine while the context fits
GEN_SESSION_CAP = 3
GEN_PROMPTS = 300
GEN_QUESTION_SHARE = 0.4
GEN_CHANNEL_CAP = 0.30
# The LAN dashboard chat's decoding (lm_watch.chat_reply): temperature 0.8, top-p 0.95, 80 tokens.
GEN = {"samples": 4, "temperature": 0.8, "top_p": 0.95, "max_tokens": 80, "seed": 1771}
FACT_CARD_TOKENS = 56         # lm_eval_cards.py default; only filters which cats have a card
BOOTSTRAP_RESAMPLES = 2000
LADDER = ("c03", "c04", "c05")
SEED_PAIRS = (("c04", "d5_s43"), ("c05", "d1_s43"))
SEED_GAP_FRACTION = 1 / 3
PARTS = ("fit", "reply", "fact", "gen")

WORD = re.compile(r"[\w']+")
# Replies that fit almost any conversation; never used as distractors.
GENERIC = re.compile(
    r"^(?:l+o+l+|l+m+a+o+|l+m+f+a+o+|r+o+f+l+|o+m+g+|h+a+(?:h+a+)+h*|h+e+(?:h+e+)+|a+h+a+(?:h+a+)*|"
    r"y+e+s+|y+e+a+h*|y+e+p+|y+u+p+|y+a+|n+o+|n+a+h+|n+o+p+e+|o+k+|o+k+a+y+|k+|same|true|real|fr|"
    r"ty|thanks|thank you|thx|nice|wow|oh|ah|damn|rip|bruh|lmk|idk|mood|valid|based|w|l|gg|ikr|"
    r"oh no|oh nooo*|no way|yes please|me too|aww+|awww*|omg yes|so cute|cute|love|i love|haha yes)$")
YES_NO = {"yes", "yeah", "yep", "yup", "no", "nah", "nope"}   # lm_understanding_checks.reply_lengths
YES_NO_START = re.compile(r"^(?:is|are|am|was|were|do|does|did|can|could|will|would|should|shall|has|"
                          r"have|had|may|might|must|any|anyone|anybody|did|isn't|aren't|don't|doesn't|"
                          r"didn't|can't|won't|wouldn't|shouldn't|hasn't|haven't)\b")
TYPED = ("time", "number", "place", "name")
BUCKETS = (("short", lambda w: w <= 2), ("mid", lambda w: 3 <= w <= 5), ("long", lambda w: w >= 6))  # lm_bestof.MIX


# ---------------------------------------------------------------- text helpers

def words(text: str) -> list[str]:
    return WORD.findall(text.casefold())


def normalize(text: str) -> str:
    return " ".join(words(text))


def bucket(text: str) -> str:
    n = len(words(text))
    return next(name for name, test in BUCKETS if test(n))


def is_generic(text: str) -> bool:
    """Emoji/punctuation-only, or a stock one-liner (lol, ok, same, yes, ...)."""
    norm = normalize(text)
    return not re.search(r"[a-z0-9]", norm) or bool(GENERIC.match(norm))


def cat_pattern(names) -> re.Pattern:
    """Whole-word, case-insensitive match of any cat name (longest first)."""
    alts = sorted({n.casefold() for n in names if n.strip()}, key=len, reverse=True)
    return re.compile(r"(?<![\w'])(?:" + "|".join(re.escape(a) for a in alts) + r")(?![\w'])", re.I)


def mentions_cat(text: str, pattern: re.Pattern) -> bool:
    return bool(pattern.search(text))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable_key(*parts) -> str:
    return sha256_text("|".join(str(p) for p in parts))


# ---------------------------------------------------------------- gold exclusion

def gold_hash(value: str) -> bool:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest(), 16) % 10 == 0


def pair_ids(row: dict) -> list[str]:
    """Every id a reply_pairs_v1 row could be known by (the gold builders' row id is
    "<session id>:<reply index>", lm_judge's item id; the reply's message id is also checked)."""
    return [f"{row['session_id']}:{row['reply_index']}", str(row["reply_source_id"])]


def is_gold(row: dict) -> bool:
    """Gold if ANY of its ids hashes to 0 mod 10: conservative, so the scorecard can never
    share an item with a gold set built under either id convention."""
    return any(gold_hash(i) for i in pair_ids(row))


# ---------------------------------------------------------------- answer types

def question_clause(question: str) -> str:
    """The clause that ends at the last question mark (casefolded, straight apostrophes)."""
    text = question.casefold().strip().replace("’", "'")
    return re.split(r"[.!?\n]+", text.rsplit("?", 1)[0])[-1].strip()


DURATION_Q = re.compile(r"\bhow (?:long|often)\b")
KNOW_WH = re.compile(r"^(?:do|does|did) (?:you|u|anyone|anybody|y'all|yall) (?:guys )?know\b")


def answer_type(question: str) -> str | None:
    """Deterministic answer type of a question (None when the parent is not a question).

    Only the clause ending at the last "?" is typed, so a side clause earlier in the message
    ("i saw him when i got home. is he ok?") does not decide it. Yes/no openings win over
    wh-words inside them ("is there a map where ...?"), except "do you know when/where...".
    Otherwise lm_typed_questions.answer_type's rules, renamed (quantity -> number,
    location -> place, person -> name), with "how long / how often" as time/duration,
    "which cat" as name, and everything else "open".
    """
    from lm_typed_questions import answer_type as typed

    if "?" not in question:
        return None
    clause = question_clause(question)
    if DURATION_Q.search(clause):
        return "time"
    if re.search(r"\bwhich (?:cat|kitty|kitten|one)\b|\bwhat(?:'s| is) (?:his|her|their|its|the cat's) name\b", clause):
        return "name"
    if (YES_NO_START.match(clause) and not KNOW_WH.match(clause)) \
            or re.match(r"^(?:any of you|has anyone)\b", clause):
        return "yes_no"
    kind = typed(clause + "?")
    mapped = {"quantity": "number", "time": "time", "location": "place", "person": "name",
              "reason": "open", "choice": "open"}.get(kind)
    if mapped:
        return mapped
    if YES_NO_START.match(clause):
        return "yes_no"
    return "open"


# lm_typed_questions.TIME without the bare day abbreviations (sat, sun, mon, wed ...), which
# are ordinary words far more often than days in replies.
TIME_STRICT = re.compile(
    r"\b(?:monday|tuesday|tues|wednesday|weds|thursday|thurs|friday|saturday|sunday|tonight|tomorrow|today|"
    r"yesterday|noon|midnight|morning|afternoon|evening|next week|last week|later today|in an hour|at \d{1,2}|"
    r"\d{1,2}:\d{2}|\d{1,2}\s*[ap]\.?m|\d+(?:st|nd|rd|th)|january|february|march|april|june|july|august|"
    r"september|october|november|december)\b")
# Capitalised words that are not names (sentence openers, chat interjections).
NOT_NAMES = {"i", "im", "i'm", "ill", "i'll", "lol", "lmao", "lmfao", "omg", "idk", "ok", "okay", "yes", "yeah",
             "yea", "no", "nah", "nope", "oh", "haha", "hahaha", "lmk", "tbh", "wait", "the", "and", "but", "not",
             "maybe", "probably", "same", "true", "sure", "thanks", "thank", "yup", "yep", "also", "just", "what",
             "who", "when", "where", "why", "how", "it", "its", "it's", "that", "this", "there", "they", "she", "he",
             "we", "you", "my", "me", "so", "well", "hmm", "ah", "aw", "aww", "omw", "rip", "bruh", "dude"}
SELF_ANSWER = re.compile(r"^(?:me\b|i (?:can|will|did|fed|took|could)\b|i'll\b|i can't\b)")


def type_match(kind: str, question: str, reply: str, cats: re.Pattern) -> bool:
    """Does the reply contain the kind of thing asked for? Form only, never truth.

    time: a date/time expression (no bare day abbreviations); a bare quantity counts only for
    "how long / how often". name: a cat name, a self-answer ("me", "i can"), or a capitalised
    word that is not a common opener/interjection.
    """
    from lm_typed_questions import matches_answer_type

    text = reply.casefold().strip().replace("’", "'")
    if not text or text.endswith("?"):
        return False
    if kind == "time":
        if TIME_STRICT.search(text):
            return True
        return bool(DURATION_Q.search(question_clause(question))) and matches_answer_type("quantity", question, reply)
    if kind == "number":
        return matches_answer_type("quantity", question, reply)
    if kind == "place":
        return matches_answer_type("location", question, reply)
    if kind == "name":
        if mentions_cat(reply, cats) or SELF_ANSWER.match(text):
            return True
        return any(w.casefold().replace("’", "'") not in NOT_NAMES
                   for w in re.findall(r"\b[A-Z][a-z’']{2,}\b", reply))
    if kind == "yes_no":
        first = words(reply)[:1]
        return bool(first) and first[0] in YES_NO | {"yea", "ya", "yes", "maybe", "probably", "nope"}
    return False


# ---------------------------------------------------------------- loading

def read_jsonl(path: Path) -> list[dict]:
    return lj.read_jsonl(path)


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def split_sessions(path: Path, split: str = SPLIT) -> list[dict]:
    """Rows of one split. Other splits' lines (the locked test split among them) are
    skipped on a cheap string check before they are parsed."""
    marker = f'"split": "{split}"'
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if marker not in line[:400]:
                continue
            row = json.loads(line)
            if row["split"] == split:
                out.append(row)
    return out


def context_message(m: dict) -> dict:
    return {k: v for k, v in m.items() if k in ("s", "text", "re", "img", "photo")}


# ---------------------------------------------------------------- build

def fit_items(sessions, tokenizer, comparisons, cats: re.Pattern, gold_msgs=frozenset(),
              leaked=frozenset()) -> list[dict]:
    """Every quiz session; per message: cat tag, trainer exact-round-trip flag, and an
    "excluded" reason ("gold": a gold row's parent or reply; "leaked": its text is in some
    scored family's training data; "" otherwise). Excluded messages are still scored (the
    trainer windows need whole sessions) but left out of the bits/byte totals."""
    rows = []
    for s in sessions:
        cat_flags, exact, excluded = [], [], []
        names = cat_pattern(s["cats"]) if s.get("cats") else None
        for i, m in enumerate(s["msgs"]):
            cat_flags.append(bool(m.get("photo")) or mentions_cat(m["text"], cats)
                             or (names is not None and mentions_cat(m["text"], names)))
            exact.append(ev.exact_round_trip(m["text"], tokenizer, comparisons))
            excluded.append("gold" if (s["id"], i) in gold_msgs else
                            "leaked" if leak_key(m["text"]) in leaked else "")
        rows.append({"session_id": s["id"], "day": s["day"], "channel": s["channel"], "messages": len(s["msgs"]),
                     "cat": cat_flags, "exact": exact, "excluded": excluded,
                     "text_sha256": sha256_text("\n".join(m["text"] for m in s["msgs"]))})
    return rows


def reply_tokens(tokenizer, item: dict, text: str) -> list[str]:
    import lm_reply_judge as rj
    return rj.reply_tokens(tokenizer, item, text)


def fit_context(tokenizer, session: dict, reply_index: int, target_index: int, speaker: int, re_: int,
                budget: int, blocked=frozenset()) -> list[dict] | None:
    """The most recent whole messages (always including the parent) whose prompt
    (header + messages + reply opener) takes at most `budget` tokens, never reaching back
    to a `blocked` message index (gold messages); None if even the parent alone does not
    fit, or a blocked message sits between the parent and the reply."""
    msgs = session["msgs"]
    if any(target_index <= b < reply_index for b in blocked):
        return None
    floor = max((b for b in blocked if b < target_index), default=-1)
    best = None
    for start in range(target_index, floor, -1):
        ctx = [context_message(m) for m in msgs[start:reply_index]]
        head = tokenizer.session_tokens({"year": session["year"], "channel": session["channel"], "msgs": ctx},
                                        tags=True)[:-1]
        if len(head) + 3 > budget:
            break
        best = ctx
    return best


def eligible_pairs(pairs, sessions_by_id, gold_parents, max_intervening: int = MAX_INTERVENING,
                   gold_msgs=frozenset(), leaked=frozenset()):
    """Reply events usable as items: text-only, suitable, parent close by, not gold (nor a
    gold row's parent/reply message), and neither parent nor reply in any training data."""
    out, seen, reasons = [], set(), collections.Counter()
    for row in pairs:
        if row.get("split") != SPLIT:
            reasons["not_quiz"] += 1
            continue
        if is_gold(row):
            reasons["gold"] += 1
            continue
        s = sessions_by_id.get(row["session_id"])
        if s is None:
            reasons["missing_session"] += 1
            continue
        msgs = s["msgs"]
        r, p = msgs[row["reply_index"]], msgs[row["target_index"]]
        if str(r["source_id"]) != str(row["reply_source_id"]) or str(p["source_id"]) != str(row["target_source_id"]):
            reasons["id_mismatch"] += 1
            continue
        if normalize(p["text"]) in gold_parents:
            reasons["gold_parent_text"] += 1
            continue
        if (s["id"], row["reply_index"]) in gold_msgs or (s["id"], row["target_index"]) in gold_msgs:
            reasons["gold_message"] += 1
            continue
        if leak_key(r["text"]) in leaked or leak_key(p["text"]) in leaked:
            reasons["in_training_data"] += 1
            continue
        if "bot" in s["channel"]:
            reasons["bot_channel"] += 1
            continue
        if not r.get("re") or r["re"] == r["s"] or p["s"] != r["re"]:
            reasons["no_reply_slot"] += 1
            continue
        if any(m.get("img") or m.get("photo") for m in (r, p)):
            reasons["attachment"] += 1
            continue
        if lj.unsuitable(r["text"]) or lj.unsuitable(p["text"]) or "<" in r["text"]:
            reasons["unsuitable"] += 1
            continue
        if not words(r["text"]):
            reasons["no_words"] += 1
            continue
        if row["intervening_messages"] > max_intervening:
            reasons["parent_too_far"] += 1
            continue
        key = (normalize(p["text"]), normalize(r["text"]))
        if key in seen:
            reasons["duplicate"] += 1
            continue
        seen.add(key)
        out.append({"pair": row, "session": s, "reply": r, "parent": p})
    return out, reasons


def choose_distractors(item: dict, pool: list[dict], k: int = DISTRACTORS, seed: int = SEED) -> list[dict]:
    """k replies from other conversations: same channel and length bucket, nearest token
    length, ties broken by a seeded hash; no duplicates of the true reply or of each other,
    no generic one-liners, nothing from the same session."""
    true_norm = normalize(item["text"])
    cands = [c for c in pool if c["channel"] == item["channel"] and c["bucket"] == item["bucket"]
             and c["session_id"] != item["session_id"] and not c["generic"] and c["norm"] != true_norm]
    cands.sort(key=lambda c: (abs(c["tokens"] - item["tokens"]), stable_key(seed, item["id"], c["id"])))
    chosen, seen = [], set()
    for c in cands:
        if c["norm"] in seen:
            continue
        seen.add(c["norm"])
        chosen.append(c)
        if len(chosen) == k:
            break
    return chosen


def reply_items(events, tokenizer, seed: int = SEED, limit: int = REPLY_ITEMS_MAX, gold_msgs=frozenset()):
    """8-way items. An event whose true reply is a generic one-liner is not an item (a
    generic reply among non-generic distractors is a context-free shortcut), and generic
    replies are never distractors. Items where any candidate repeats a context message
    are dropped (copying would decide them)."""
    blocked = collections.defaultdict(set)
    for sid, i in gold_msgs:
        blocked[sid].add(i)
    pool = []
    for e in events:
        s, r = e["session"], e["reply"]
        base = {"year": s["year"], "channel": s["channel"], "speaker": r["s"], "re": r["re"]}
        pool.append({"id": f"{s['id']}:{e['pair']['reply_index']}", "session_id": s["id"], "channel": s["channel"],
                     "text": r["text"], "norm": normalize(r["text"]), "bucket": bucket(r["text"]),
                     "generic": is_generic(r["text"]), "tokens": len(reply_tokens(tokenizer, base, r["text"])),
                     "event": e})
    items, dropped = [], collections.Counter()
    for entry in pool:
        e = entry["event"]
        s, r, row = e["session"], e["reply"], e["pair"]
        if entry["generic"]:
            dropped["generic_true_reply"] += 1
            continue
        chosen = choose_distractors(entry, pool, seed=seed)
        if len(chosen) < DISTRACTORS:
            dropped["too_few_distractors"] += 1
            continue
        base = {"year": s["year"], "channel": s["channel"], "speaker": r["s"], "re": r["re"]}
        longest = max(len(reply_tokens(tokenizer, base, t)) for t in [r["text"]] + [c["text"] for c in chosen])
        context = fit_context(tokenizer, s, row["reply_index"], row["target_index"], r["s"], r["re"],
                              CONTEXT_LENGTH - min(longest, CONTEXT_LENGTH // 2), blocked[s["id"]])
        if context is None:
            dropped["context_too_long_or_gold_in_window"] += 1
            continue
        seen_ctx = {normalize(m["text"]) for m in context} - {""}
        if any(normalize(t) in seen_ctx for t in [r["text"]] + [c["text"] for c in chosen]):
            dropped["candidate_in_context"] += 1
            continue
        items.append({"id": entry["id"], "session_id": s["id"], "day": s["day"], "channel": s["channel"],
                      "year": s["year"], "speaker": r["s"], "re": r["re"], "context": context,
                      "parent": len(context) - 1 - (row["reply_index"] - 1 - row["target_index"]),
                      "bucket": entry["bucket"],
                      "candidates": [r["text"]] + [c["text"] for c in chosen],
                      "candidate_ids": [entry["id"]] + [c["id"] for c in chosen],
                      "true_tokens": entry["tokens"], "distractor_tokens": [c["tokens"] for c in chosen]})
    if len(items) > limit:
        keep = set(sorted((stable_key(seed, "reply-sample", it["id"]), it["id"]) for it in items)[:limit])
        keep_ids = {i for _, i in keep}
        dropped["over_limit"] = len(items) - limit
        items = [it for it in items if it["id"] in keep_ids]
    return items, dropped


def gen_row(s: dict, r: dict, row: dict, context: list[dict], question: bool, cats: re.Pattern) -> dict:
    parent = len(context) - 1 - (row["reply_index"] - 1 - row["target_index"])
    kind = answer_type(context[parent]["text"]) if question else None
    return {"id": f"{s['id']}:{row['reply_index']}", "session_id": s["id"], "day": s["day"],
            "channel": s["channel"], "year": s["year"], "speaker": r["s"], "re": r["re"],
            "context": context, "parent": parent, "question": question, "answer_type": kind or "statement",
            "context_has_cat": any(bool(m.get("photo")) or mentions_cat(m["text"], cats) for m in context),
            "real": r["text"]}


def gen_items(events, tokenizer, cats: re.Pattern, seed: int = SEED, count: int = GEN_PROMPTS,
              gold_msgs=frozenset()):
    """Fixed reply prompts: 40% questions (all there are, if fewer), at most 3 per session,
    no channel above 30%. Questions are chosen first, then statements fill up to `count`.
    Contexts never reach back to a gold message."""
    blocked = collections.defaultdict(set)
    for sid, i in gold_msgs:
        blocked[sid].add(i)
    budget = CONTEXT_LENGTH - GEN["max_tokens"]
    order = sorted(events, key=lambda e: stable_key(seed, "gen", e["session"]["id"], e["pair"]["reply_index"]))
    cap = int(count * GEN_CHANNEL_CAP)
    per_channel, per_session = collections.Counter(), collections.Counter()
    chosen = []
    for question, want in ((True, round(count * GEN_QUESTION_SHARE)), (False, count)):
        for e in order:
            if len(chosen) >= want if not question else sum(c["question"] for c in chosen) >= want:
                break
            s, r, p, row = e["session"], e["reply"], e["parent"], e["pair"]
            if ("?" in p["text"]) != question or per_session[s["id"]] >= GEN_SESSION_CAP \
                    or per_channel[s["channel"]] >= cap:
                continue
            context = fit_context(tokenizer, s, row["reply_index"], row["target_index"], r["s"], r["re"], budget,
                                  blocked[s["id"]])
            if context is None:
                continue
            per_session[s["id"]] += 1
            per_channel[s["channel"]] += 1
            chosen.append(gen_row(s, r, row, context, question, cats))
    chosen.sort(key=lambda it: it["id"])
    return chosen


def fact_items(tokenizer, quiz_path: Path = FACT_QUIZ, cards_path: Path = CARDS, leaked=frozenset()) -> list[dict]:
    """lm_eval_cards.py's item set: quiz rows whose cat has a Catabase card. "leaked" marks
    items whose true statement or a foil appears in some family's training data; the
    headline fact_acc uses the others."""
    from lm_train import load_cards

    cards = load_cards(cards_path, tokenizer, FACT_CARD_TOKENS)
    items = []
    for n, it in enumerate(read_jsonl(quiz_path)):
        if it["cat"].lower() not in cards:
            continue
        hit = [t for t in [it["true"], *it["foils"]] if leak_key(t) in leaked]
        items.append({"id": stable_key("fact", it["cat"], it["field"], it["true"])[:16], "line": n,
                      "cat": it["cat"], "field": it["field"], "day": it["day"], "true": it["true"],
                      "foils": it["foils"], "leaked": bool(hit)})
    if len({it["id"] for it in items}) != len(items):
        raise ValueError("duplicate fact quiz items")
    return items


# ---------------------------------------------------------------- leakage index

LEAK_MIN_CHARS = 20           # texts longer than this (whitespace-collapsed) are checked
METADATA_KEYS = {"id", "channel", "day", "split", "session_id", "source_id", "reply_id", "corpus_split",
                 "answer_type", "bucket", "source", "kind", "cat", "field", "template", "pick", "model"}
NOT_TRAINING = ("heldout", "val", "eval", "smoke_panel")  # evaluation-only files, by stem
LOCKED_SPLITS = {"test"}      # rows labelled with these are skipped unread in every scanned file


def leak_key(text: str) -> str | None:
    """The key a text is leak-checked under: its normalised words, for texts over 20
    characters (shorter ones are stock lines that every corpus contains); else None."""
    if len(" ".join(text.split())) <= LEAK_MIN_CHARS:
        return None
    return normalize(text) or None


def strings_in(value):
    """Every string value of a JSON row except identifier/metadata fields (channel names etc.)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            if k not in METADATA_KEYS:
                yield from strings_in(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings_in(v)


class LeakIndex:
    """Finds item keys inside training strings: equal normalised text, or the key as a
    word-aligned substring of a longer string (prompts that join several messages)."""

    def __init__(self, keys):
        self.keys = {k for k in keys if k}
        self.heads = collections.defaultdict(set)
        for k in self.keys:
            toks = k.split()
            if len(toks) >= 4:
                self.heads[tuple(toks[:4])].add(k)

    def hits(self, value: str) -> set[str]:
        if len(value) <= LEAK_MIN_CHARS // 2:
            return set()
        norm = normalize(value)
        out = {norm} if norm in self.keys else set()
        toks = norm.split()
        if len(toks) > 4:
            padded = f" {norm} "
            for i in range(len(toks) - 3):
                for k in self.heads.get(tuple(toks[i:i + 4]), ()):
                    if k != norm and f" {k} " in padded:
                        out.add(k)
        return out


def training_sources() -> list[tuple[str, Path, str | None]]:
    """(family, file, split filter) for every file any scored family trained on, plus pools
    that might have fed training (candidate pools are included to be safe).

    Session files are read for their train split only. Held-out / validation / eval files
    and A/B review rounds are left out, because they are meant to hold non-training text.
    """
    out = [("corpus_v2 train", SESSIONS, "train"),
           ("corpus_v2 cat lines", CORPUS / "cat_lines_train.jsonl", None),
           ("deep10 corpus train", PRIVATE / "sweeps/stage_g/refine_deep10_20261118/corpus/sessions.jsonl", "train"),
           ("deep10 cat lines", PRIVATE / "sweeps/stage_g/refine_deep10_20261118/corpus/cat_lines_train.jsonl", None),
           ("catabase cards", CARDS, None)]
    for p in sorted((PRIVATE / "cat_facts_quiz" / "synthetic").glob("**/*.jsonl")):
        out.append(("synthetic cat-fact sessions (stage g)", p, None))
    for p in sorted((PRIVATE / "selftrain").glob("*/*.jsonl")):
        if p.parent.name.startswith("ab_"):
            continue
        if p.name.startswith(("train", "rejected", "prompts")):
            out.append(("selftrain/DPO rounds", p, None))
    for pattern in ("experiments/**/*.jsonl", "sweeps/stage_g/**/pairs*.jsonl", "sweeps/stage_g/**/smoke_pairs*.jsonl",
                    "sweeps/stage_g/**/preferences*.jsonl", "sweeps/stage_g/**/train*.jsonl",
                    "sweeps/stage_g/**/data/*.jsonl", "sweeps/stage_g/**/member_replies.jsonl",
                    "sweeps/stage_g/**/warm.jsonl", "sweeps/stage_g/**/candidates*.jsonl",
                    "sweeps/stage_g/**/supervision*.jsonl", "sweeps/stage_g/**/first_answers*.jsonl",
                    "sweeps/stage_g/**/cat_lines_train.jsonl"):
        for p in sorted(PRIVATE.glob(pattern)):
            if "corpus/sessions" in p.as_posix():
                continue
            out.append(("experiment/refine training files", p, None))
    seen, unique = set(), []
    for fam, p, split in out:
        if any(word in p.stem for word in NOT_TRAINING):
            continue
        if p.exists() and p.stat().st_size and (p, split) not in seen:
            seen.add((p, split))
            unique.append((fam, p, split))
    return unique


def _row_split(line: str) -> str | None:
    for key in ('"split": "', '"corpus_split": "'):
        pos = line.find(key)
        if pos >= 0:
            start = pos + len(key)
            return line[start:line.find('"', start)]
    return None


def leak_scan(keys: dict[str, set[str]], sources, log=print) -> dict:
    """Which item keys (by role) occur in which training files. Returns the per-file counts
    and the set of every leaked key. Rows labelled with a locked split are skipped unread."""
    index = LeakIndex(set().union(*keys.values()))
    leaked, results = set(), []
    for family, path, split in sources:
        found, rows = set(), 0
        started = time.perf_counter()
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                label = _row_split(line)
                if label in LOCKED_SPLITS or (split and label != split):
                    continue
                row = json.loads(line)
                if split and row.get("split") != split:
                    continue
                rows += 1
                values = (m.get("text", "") for m in row["msgs"]) if split and "msgs" in row else strings_in(row)
                for value in values:
                    found |= index.hits(value)
        leaked |= found
        entry = {"family": family, "file": path.relative_to(ROOT).as_posix(), "split": split, "rows": rows,
                 "matches": {k: len(found & v) for k, v in keys.items()}}
        results.append(entry)
        log(json.dumps({"stage": "leakscan", "file": entry["file"], "rows": rows, "matches": entry["matches"],
                        "seconds": round(time.perf_counter() - started, 1)}))
    return {"rule": f"normalised words of every item text over {LEAK_MIN_CHARS} characters, equal to a training "
                    "string or a word-aligned substring of one; session files compare message texts of their train "
                    "split, other files every non-metadata string value; rows labelled 'test' are skipped unread",
            "keys": {k: len(v) for k, v in keys.items()}, "files": results, "leaked": leaked}


def candidate_keys(sessions, fact_quiz_rows) -> dict[str, set[str]]:
    """Leak keys of everything the builder might use: every quiz message and fact statement."""
    msgs = {leak_key(m["text"]) for s in sessions for m in s["msgs"]} - {None}
    facts = {leak_key(t) for it in fact_quiz_rows for t in [it["true"], *it["foils"]]} - {None}
    return {"quiz messages": msgs, "fact statements": facts}


# ---------------------------------------------------------------- build

def gold_messages(gold_rows, by_id) -> set[tuple[str, int]]:
    """(session id, message index) of every gold row's parent and reply."""
    out = set()
    for r in gold_rows:
        if r["session_id"] in by_id:
            out.add((r["session_id"], r["reply_index"]))
            out.add((r["session_id"], r["target_index"]))
    return out


def build(args) -> dict:
    from lm_tokenizer import Tokenizer

    out = ITEMS
    if out.exists() and any(out.iterdir()) and not args.force:
        raise SystemExit(f"{out} already holds frozen items; pass --force to rebuild (scores become stale)")
    tokenizer = Tokenizer.load(TOKENIZER)
    comparisons = [Tokenizer.load(p) for p in ev.comparison_tokenizer_paths(TOKENIZER)]
    cats = cat_pattern(tokenizer.protected)
    sessions = split_sessions(SESSIONS)
    by_id = {s["id"]: s for s in sessions}
    started = time.perf_counter()

    pairs = read_jsonl(PAIRS)
    gold_rows = [r for r in pairs if is_gold(r)]
    gold_parents = set()
    for r in gold_rows:
        s = by_id.get(r["session_id"])
        if s is not None:
            gold_parents.add(normalize(s["msgs"][r["target_index"]]["text"]))
    gold_msgs = gold_messages(gold_rows, by_id)

    sources = training_sources()
    scan = leak_scan(candidate_keys(sessions, read_jsonl(FACT_QUIZ)), sources)
    leaked = scan.pop("leaked")
    print(json.dumps({"stage": "leakscan_done", "leaked_keys": len(leaked),
                      "seconds": round(time.perf_counter() - started, 1)}), flush=True)

    fit = fit_items(sessions, tokenizer, comparisons, cats, gold_msgs, leaked)
    events, reasons = eligible_pairs(pairs, by_id, gold_parents, MAX_INTERVENING, gold_msgs, leaked)
    reply, dropped = reply_items(events, tokenizer, gold_msgs=gold_msgs)
    gen_events, _ = eligible_pairs(pairs, by_id, gold_parents, GEN_MAX_INTERVENING, gold_msgs, leaked)
    gen = gen_items(gen_events, tokenizer, cats, gold_msgs=gold_msgs)
    fact = fact_items(tokenizer, leaked=leaked)
    for name, rows in (("fit", fit), ("reply", reply), ("gen", gen), ("fact", fact)):
        write_jsonl(out / f"{name}.jsonl", rows)
    excluded = collections.Counter(x for r in fit for x in r["excluded"] if x)
    manifest = {
        "version": VERSION, "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": SPLIT, "context_length": CONTEXT_LENGTH, "seed": SEED,
        "sources": {name: {"path": p.relative_to(ROOT).as_posix(), "sha256": sha256_file(p)} for name, p in (
            ("sessions", SESSIONS), ("tokenizer", TOKENIZER), ("reply_pairs", PAIRS),
            ("fact_quiz", FACT_QUIZ), ("catabase_cards", CARDS))},
        "comparison_tokenizers": [p.name for p in ev.comparison_tokenizer_paths(TOKENIZER)],
        "gold_exclusion": {
            "rule": "a reply_pairs_v1/quiz.jsonl row is gold if int(sha256(id).hexdigest(), 16) % 10 == 0 for "
                    "id = '<session_id>:<reply_index>' OR id = reply_source_id (either convention). Gold rows are "
                    "never items or distractors; no reply or generation item has a parent whose normalised text "
                    "equals a gold row's parent text; no item's parent or reply is a gold row's parent or reply "
                    "message; item contexts never reach back to a gold message (they start after the last one, "
                    "and an item with one between parent and reply is dropped); in the LM-fit set gold parent and "
                    "reply messages are scored (the trainer windows need whole sessions) but excluded from the "
                    "bits/byte and text nats/token totals. npt_windows keeps whole windows.",
            "pair_rows": len(pairs), "gold_rows": len(gold_rows), "gold_parent_texts": len(gold_parents),
            "gold_messages": len(gold_msgs)},
        "leakage": {**scan, "leaked_keys": len(leaked),
                    "applied": "items whose parent or true reply is leaked are dropped, leaked replies are never "
                               "distractors, leaked fit messages are excluded from fit totals, and fact items whose "
                               "true statement or a foil is leaked are flagged and left out of fact_acc (kept in "
                               "fact_acc_all). Texts of 20 characters or fewer are stock lines and are not checked.",
                    "sources_checked": len(sources)},
        "fit": {"sessions": len(fit), "days": len({r["day"] for r in fit}),
                "messages": sum(r["messages"] for r in fit),
                "exact_messages": sum(sum(r["exact"]) for r in fit),
                "cat_messages": sum(sum(r["cat"]) for r in fit),
                "excluded_messages": dict(excluded),
                "cat_rule": "message has a photo label, or its text names (whole word, case-insensitive) a cat "
                            "in the tokenizer's protected cat names or the session's cats field"},
        "reply": {"items": len(reply), "candidates": DISTRACTORS + 1, "chance": 1 / (DISTRACTORS + 1),
                  "days": len({r["day"] for r in reply}), "channels": dict(collections.Counter(r["channel"] for r in reply)),
                  "buckets": dict(collections.Counter(r["bucket"] for r in reply)),
                  "eligible_events": len(events), "excluded": dict(reasons), "dropped": dict(dropped),
                  "rule": "real reply vs 7 replies from other quiz sessions in the same channel and word-count "
                          "bucket (<=2, 3-5, >=6 words), nearest token length (seeded tie-break); no duplicates, "
                          "no generic one-liners as distractors or as true replies, no candidate equal to a context "
                          "message; context = most recent whole messages that fit 256 tokens with the longest "
                          "candidate, always including the parent. Chance is 12.5% only for PMI; the empirical "
                          "context-free floor is reported as reply_acc_nocontext"},
        "gen": {"prompts": len(gen), "questions": sum(g["question"] for g in gen),
                "answer_types": dict(collections.Counter(g["answer_type"] for g in gen)),
                "no_cat_context": sum(not g["context_has_cat"] for g in gen),
                "days": len({g["day"] for g in gen}), "decoding": GEN,
                "rule": "same filters as reply choice but parent up to 13 messages back; at most 3 prompts per "
                        "session, channel cap 30%, target 40% parents with '?' (all eligible questions are "
                        "used when fewer exist); context fits "
                        f"{CONTEXT_LENGTH - GEN['max_tokens']} tokens (256 minus max_tokens) and ends with the "
                        "reply opener <s_reply> <re> <s_parent>; answer type from the clause ending at the last '?'"},
        "fact": {"items": len(fact), "clean_items": sum(not f["leaked"] for f in fact),
                 "cats": len({f["cat"] for f in fact}), "chance": 0.25,
                 "rule": "lm_eval_cards.py no-card condition: <bos> <year> <#other> <cats> name <s1>, true vs 3 foils, "
                         "correct when the true statement's summed log likelihood (plus <eom>) is strictly highest",
                 "note": "g0 and g3 trained on synthetic sessions generated from these same Catabase facts "
                         "(g3: synthetic_plus_cards.jsonl, g0: synthetic_sessions.jsonl), and g4 is DPO on g3; for "
                         "them fact accuracy measures recall of trained facts, not knowledge picked up from chat. "
                         "Score files record this as synthetic_fact_training."},
        "item_files": {name: sha256_file(out / f"{name}.jsonl") for name in ("fit", "reply", "gen", "fact")},
    }
    write_json(out / "manifest.json", manifest)
    print(json.dumps({"stage": "built", "fit_sessions": len(fit), "reply_items": len(reply), "gen_prompts": len(gen),
                      "fact_items": len(fact), "fact_clean": manifest["fact"]["clean_items"],
                      "fit_excluded": dict(excluded), "seconds": round(time.perf_counter() - started, 1)}), flush=True)
    return manifest


def item_keys(items: dict) -> dict[str, set[str]]:
    """Leak keys of the texts the frozen items actually use (for the post-build re-check)."""
    k = {"reply true": set(), "reply distractors": set(), "gen parents and real replies": set(),
         "fact statements (clean items)": set()}
    for it in items["reply"]:
        k["reply true"].add(leak_key(it["candidates"][0]))
        k["reply distractors"].update(leak_key(t) for t in it["candidates"][1:])
    for it in items["gen"]:
        k["gen parents and real replies"].update({leak_key(it["context"][it["parent"]]["text"]), leak_key(it["real"])})
    for it in items["fact"]:
        if not it.get("leaked"):
            k["fact statements (clean items)"].update(leak_key(t) for t in [it["true"], *it["foils"]])
    return {name: v - {None} for name, v in k.items()}


def leakcheck(args) -> dict:
    """Re-scan the frozen items against every training source; every count should be 0."""
    manifest = json.loads((ITEMS / "manifest.json").read_text(encoding="utf-8"))
    result = leak_scan(item_keys(load_items()), training_sources())
    result.pop("leaked")
    totals = collections.Counter()
    for f in result["files"]:
        totals.update(f["matches"])
    result["total_matches"] = dict(totals)
    result["checked_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest["post_build_leakcheck"] = result
    write_json(ITEMS / "manifest.json", manifest)
    print(json.dumps({"stage": "leakcheck_done", "total_matches": dict(totals)}), flush=True)
    return result


# ---------------------------------------------------------------- scoring

def load_items(path: Path = ITEMS) -> dict:
    return {name: read_jsonl(path / f"{name}.jsonl") for name in ("fit", "reply", "gen", "fact")}


def _torch():
    import torch
    from torch.nn import functional as F
    return torch, F


def reply_logps(model, tokenizer, examples, device, size: int = 16) -> list[tuple[float, int]]:
    """(summed log p, token count) of each example's reply tokens (through <eom>).

    `examples` are (ids, start, end) from lm_reply_judge.encode: the reply occupies
    positions start..end. The sums are exact float32 log-softmax over the vocabulary.
    """
    torch, F = _torch()
    pad = tokenizer.id["<pad>"]
    out = [None] * len(examples)
    order = sorted(range(len(examples)), key=lambda k: len(examples[k][0]))
    with torch.inference_mode():
        for b in range(0, len(order), size):
            group = order[b:b + size]
            width = max(len(examples[k][0]) for k in group)
            x = torch.full((len(group), width), pad, dtype=torch.long)
            for i, k in enumerate(group):
                x[i, :len(examples[k][0])] = torch.tensor(examples[k][0], dtype=torch.long)
            x = x.to(device)
            logits = model(x[:, :-1]).float()
            for i, k in enumerate(group):
                ids, s, e = examples[k]
                lp = F.log_softmax(logits[i, s - 1:e], dim=-1)
                target = x[i, s:e + 1]
                out[k] = (lp.gather(1, target[:, None]).sum().item(), e - s + 1)
    return out


def score_reply(model, tokenizer, items, device, limit: int, batch: int = 16) -> list[dict]:
    import lm_reply_judge as rj

    ctx, bare, owners = [], [], []
    for n, it in enumerate(items):
        blank = {**it, "context": [{"s": it["re"], "text": ""}]}
        for c, text in enumerate(it["candidates"]):
            reply = rj.reply_tokens(tokenizer, it, text)
            ctx.append(rj.encode(tokenizer, it, reply, limit))
            bare.append(rj.encode(tokenizer, blank, reply, limit))
            owners.append((n, c))
    with_ctx = reply_logps(model, tokenizer, ctx, device, batch)
    without = reply_logps(model, tokenizer, bare, device, batch)
    rows = [{"id": it["id"], "day": it["day"], "lp": [None] * len(it["candidates"]),
             "lp0": [None] * len(it["candidates"]), "n": [None] * len(it["candidates"])} for it in items]
    for (n, c), (lp, k), (lp0, _) in zip(owners, with_ctx, without):
        rows[n]["lp"][c], rows[n]["lp0"][c], rows[n]["n"][c] = lp, lp0, k
    for row in rows:
        raw = [lp / k for lp, k in zip(row["lp"], row["n"])]
        pmi = [(lp - lp0) / k for lp, lp0, k in zip(row["lp"], row["lp0"], row["n"])]
        mix = [0.5 * a + 0.5 * b for a, b in zip(raw, pmi)]
        row.update({"credit_raw": tie_credit(raw), "credit_pmi": tie_credit(pmi), "credit_mix": tie_credit(mix)})
    return rows


def tie_credit(scores, tol: float = 1e-8) -> float:
    """1 if candidate 0 is strictly best, 1/k if it ties k ways for best, else 0."""
    best = max(scores)
    winners = [i for i, v in enumerate(scores) if abs(v - best) < tol]
    return 1 / len(winners) if 0 in winners else 0.0


def score_fact(model, tokenizer, items, device) -> list[dict]:
    import lm_eval_cards as cards
    from lm_tokenizer import SP

    rows = []
    for it in items:
        cat = it["cat"].lower()
        head = [tokenizer.id["<bos>"], tokenizer.id.get(f"<y{it['day'][:4]}>", tokenizer.id["<unk>"]),
                tokenizer.id["<#other>"], tokenizer.id["<cats>"]] + [tokenizer.id[t] for t in tokenizer._bpe(SP + cat)]
        statements = [tokenizer.encode(s) + [tokenizer.id["<eom>"]] for s in [it["true"], *it["foils"]]]
        v = cards.scores(model, head + [tokenizer.id["<s1>"]], statements, device)
        rows.append({"id": it["id"], "cat": it["cat"], "field": it["field"], "scores": v,
                     "correct": float(v[0] > max(v[1:]))})
    return rows


def gen_prefix(tokenizer, item: dict) -> list[str]:
    session = {"year": item["year"], "channel": item["channel"], "msgs": item["context"]}
    return tokenizer.session_tokens(session, tags=True)[:-1] + [f"<s{item['speaker']}>", "<re>", f"<s{item['re']}>"]


def sample_replies(model, tokenizer, prefixes, settings: dict, seeds, device, rows_per_batch: int = 16):
    """One reply message per (prefix, seed), with lm_sample.generate_replies's in-message rules
    (no speaker slot, <re>, <eos> or banned token; nucleus sampling) but without dropping
    unfinished or unsendable replies, so they can be counted. Sampling runs on the CPU with
    one generator per row, so a row's result does not depend on batching or device.
    Returns [{"tokens": [...], "eom": bool}] in input order.
    """
    import lm_sample

    torch, _ = _torch()
    vocab = tokenizer.vocab
    blocked = torch.zeros(len(vocab), dtype=torch.bool)
    blocked[[i for i, t in enumerate(vocab) if lm_sample.is_speaker(t)]] = True
    blocked[[tokenizer.id["<eos>"], tokenizer.id["<re>"]] + list(lm_sample.banned_ids(tokenizer))] = True
    eom, pad = tokenizer.id["<eom>"], tokenizer.id["<pad>"]
    limit = model.cfg.max_length
    results = [None] * len(prefixes)
    for b in range(0, len(prefixes), rows_per_batch):
        idx = list(range(b, min(b + rows_per_batch, len(prefixes))))
        rows = [[tokenizer.id[t] for t in prefixes[i]] for i in idx]
        if any(len(r) + settings["max_tokens"] > limit for r in rows):
            raise ValueError("prompt plus max_tokens exceeds the model's context")
        gens = [torch.Generator().manual_seed(int(seeds[i])) for i in idx]
        new = [[] for _ in idx]
        done = [False] * len(idx)
        with torch.inference_mode():
            for _ in range(settings["max_tokens"]):
                live = [k for k in range(len(idx)) if not done[k]]
                if not live:
                    break
                width = max(len(rows[k]) for k in live)
                x = torch.full((len(live), width), pad, dtype=torch.long)
                for j, k in enumerate(live):
                    x[j, :len(rows[k])] = torch.tensor(rows[k], dtype=torch.long)
                logits = model(x.to(device)).float()
                last = torch.stack([logits[j, len(rows[k]) - 1] for j, k in enumerate(live)]).cpu()
                last = last.masked_fill(blocked, -torch.inf)
                probs = torch.softmax(last / settings["temperature"], dim=-1)
                ordered, order = probs.sort(dim=-1, descending=True)
                ordered = ordered * ((ordered.cumsum(-1) - ordered) < settings["top_p"])
                for j, k in enumerate(live):
                    pick = torch.multinomial(ordered[j], 1, generator=gens[k]).item()
                    token = int(order[j, pick])
                    rows[k].append(token)
                    new[k].append(token)
                    if token == eom:
                        done[k] = True
        for j, i in enumerate(idx):
            results[i] = {"tokens": [vocab[t] for t in new[j]], "eom": done[j]}
    return results


def reply_text(tokenizer, tokens: list[str]) -> tuple[str, bool]:
    """Text of a generated reply (before any <photo>/<img>), and whether it attached one."""
    body = tokens[:-1] if tokens and tokens[-1] == "<eom>" else tokens
    cut = next((i for i, t in enumerate(body) if t in ("<photo>", "<img>")), len(body))
    return tokenizer.decode(body[:cut]).strip(), cut < len(body)


def score_gen(model, tokenizer, items, device, settings: dict = GEN, batch: int = 16) -> list[dict]:
    import lm_sample

    prefixes, seeds, owners = [], [], []
    for n, it in enumerate(items):
        p = gen_prefix(tokenizer, it)
        for k in range(settings["samples"]):
            prefixes.append(p)
            seeds.append(int(stable_key(settings["seed"], it["id"], k)[:12], 16))
            owners.append(n)
    samples = sample_replies(model, tokenizer, prefixes, settings, seeds, device, batch)
    rows = [{"id": it["id"], "day": it["day"], "samples": []} for it in items]
    for n, s in zip(owners, samples):
        text, attached = reply_text(tokenizer, s["tokens"])
        rows[n]["samples"].append({"text": text, "tokens": len(s["tokens"]), "eom": s["eom"],
                                   "attachment": attached, "unsendable": lm_sample.is_unsendable(text)})
    return rows


def score_fit(model, tokenizer, fit, sessions_by_id, device, length: int, masks: dict, batch: int,
              log=print) -> dict:
    """Per-message text losses (trainer byte definition) and per-day trainer-window token losses."""
    lm = ev._deps().lm
    flags = {r["session_id"]: r["exact"] for r in fit}
    sessions = [sessions_by_id[r["session_id"]] for r in fit]
    started = time.perf_counter()
    messages = ev.text_bytes_per_message(model, sessions, tokenizer, device, length, flags, batch_size=32)
    log(json.dumps({"stage": "fit_bytes", "messages": len(messages), "seconds": round(time.perf_counter() - started, 1)}))
    cat_of = {(r["session_id"], i): c for r in fit for i, c in enumerate(r["cat"])}
    for m in messages:
        m["cat"] = bool(cat_of[(m["session_id"], m["message"])])
    by_day = collections.defaultdict(list)
    for s in sessions:
        by_day[s["day"]].append(s)
    windows = []
    for day in sorted(by_day):
        rows = []
        for s in by_day[day]:
            rows.extend(lm.windows(lm.ids_for_session(tokenizer, s, True), length))
        nll, tokens = ev.nll_over_windows(model, rows, tokenizer, device, batch, masks)
        windows.append({"day": day, "windows": len(rows), "tokens": tokens, "nll_nats": nll})
    log(json.dumps({"stage": "fit_windows", "days": len(windows), "seconds": round(time.perf_counter() - started, 1)}))
    return {"messages": [[m["session_id"], m["message"], m["day"], int(m["cat"]), m["utf8_bytes"], m["tokens"],
                          m["nll_nats"]] for m in messages],
            "message_columns": ["session_id", "message", "day", "cat", "utf8_bytes", "tokens", "nll_nats"],
            "windows": windows}


def resolve_checkpoint(path: Path) -> Path:
    if path.is_dir():
        for name in ("model_best.pt", "model.pt"):
            if (path / name).exists():
                return path / name
    if not path.exists() and path.name == "model_best.pt" and (path.parent / "model.pt").exists():
        return path.parent / "model.pt"
    return path


SYNTHETIC_FACT_DESCENDANTS = {"g4_dpo_g3_balanced": "DPO fine-tune of g3_cards_heavy"}


def run_settings(path: Path) -> dict:
    """Training facts the scorecard reports: masking (only npt_windows depends on it) and
    whether the run trained on synthetic cat-fact sessions."""
    masks = ev.mask_settings(path)
    report_path = path.parent / "report.json"
    report_data = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    if masks["source"].startswith("default") and (path.parent / "checkpoint.pt").exists():
        torch, _ = _torch()
        saved = torch.load(path.parent / "checkpoint.pt", map_location="cpu", weights_only=False)
        rs = saved.get("run_settings") or {}
        if all(k in rs for k in ("mask_non_chat", "mask_placeholders")):
            masks = {"mask_non_chat": bool(rs["mask_non_chat"]), "mask_placeholders": bool(rs["mask_placeholders"]),
                     "source": "checkpoint.pt run_settings"}
        report_data = {**rs, **report_data}
        del saved
    if masks["source"].startswith("default") and (path.parent / "dpo_log.json").exists():
        masks["source"] = "default on (DPO fine-tune without report.json; its base pretraining masked)"
    synthetic = None
    if int(report_data.get("synthetic_windows") or 0) > 0 or report_data.get("synthetic_sessions"):
        synthetic = "trained on synthetic cat-fact sessions (report.json)"
    elif path.parent.name in SYNTHETIC_FACT_DESCENDANTS:
        synthetic = SYNTHETIC_FACT_DESCENDANTS[path.parent.name]
    return {"masks": masks, "synthetic_fact_training": synthetic}


def fresh_parts(previous: dict, current: dict) -> tuple[dict, dict]:
    """An earlier score file minus every part not scored on the current version of its item
    file (a file without per-part hashes keeps none). Returns (kept card, kept part hashes)."""
    kept = {p: h for p, h in previous.get("item_hashes", {}).items() if current.get(p) == h and p in previous}
    card = {k: v for k, v in previous.items() if k not in PARTS or k in kept}
    if "gen" not in kept:
        card.pop("gen_settings", None)
    return card, kept


def score(args) -> None:
    torch, _ = _torch()
    from lm_tokenizer import Tokenizer

    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.45, 0)
    torch.set_num_threads(4)
    manifest = json.loads((ITEMS / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["item_files"].items():
        if sha256_file(ITEMS / f"{name}.jsonl") != digest:
            raise SystemExit(f"items/{name}.jsonl changed since build")
    tokenizer = Tokenizer.load(TOKENIZER)
    items = load_items()
    sessions = {s["id"]: s for s in split_sessions(SESSIONS)}
    for r in items["fit"]:
        if sha256_text("\n".join(m["text"] for m in sessions[r["session_id"]]["msgs"])) != r["text_sha256"]:
            raise SystemExit("quiz session text changed since build")
    parts = args.parts.split(",")
    current = manifest["item_files"]
    for name, raw in ev.parse_checkpoint_args(args.checkpoint).items():
        path = resolve_checkpoint(raw)
        out_path = SCORES / f"{name}.json"
        previous = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        if previous and previous.get("checkpoint_sha256") != sha256_file(path):
            previous = {}
        previous, kept = fresh_parts(previous, current)
        device = torch.device(args.device)
        model, step = ev._deps().sample.load_model(path, tokenizer, device)
        if model.cfg.max_length != CONTEXT_LENGTH:
            raise SystemExit(f"{name}: context {model.cfg.max_length}, scorecard expects {CONTEXT_LENGTH}")
        settings = run_settings(path)
        result = {**previous, "name": name, "path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT)
                  else path.as_posix(), "checkpoint_sha256": sha256_file(path), "step": step,
                  "parameters": sum(p.numel() for p in model.parameters()), **settings,
                  "item_hashes": kept, "device": args.device}
        result.pop("items_manifest", None)
        masks = settings["masks"]
        timings = {p: t for p, t in previous.get("seconds", {}).items() if p in kept}
        for part in parts:
            started = time.perf_counter()
            if part == "fit":
                result["fit"] = score_fit(model, tokenizer, items["fit"], sessions, device, CONTEXT_LENGTH, masks,
                                          args.batch_size)
            elif part == "reply":
                result["reply"] = score_reply(model, tokenizer, items["reply"], device, CONTEXT_LENGTH, args.batch_size)
            elif part == "fact":
                result["fact"] = score_fact(model, tokenizer, items["fact"], device)
            elif part == "gen":
                result["gen"] = score_gen(model, tokenizer, items["gen"], device, GEN, args.batch_size)
                result["gen_settings"] = GEN
            else:
                raise SystemExit(f"unknown part {part}")
            result["item_hashes"][part] = current[part]
            timings[part] = round(time.perf_counter() - started, 1)
            print(json.dumps({"stage": "scored", "checkpoint": name, "part": part, "seconds": timings[part]}), flush=True)
            result["seconds"] = timings
            result["scored_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            write_json(out_path, result)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- metrics

def ratio_groups(groups, num, den, order):
    """Per-group sums of num and den, aligned on `order`."""
    index = {g: i for i, g in enumerate(order)}
    n, d = np.zeros(len(order)), np.zeros(len(order))
    for g, a, b in zip(groups, num, den):
        n[index[g]] += a
        d[index[g]] += b
    return n, d


class Metric:
    """A metric's point value and bootstrap samples (one per resample of the groups)."""

    def __init__(self, point: float, samples: np.ndarray):
        self.point, self.samples = float(point), np.asarray(samples, dtype=float)


def ratio_metric(groups, num, den, order, draws, scale: float = 1.0) -> Metric:
    n, d = ratio_groups(groups, num, den, order)
    with np.errstate(divide="ignore", invalid="ignore"):
        samples = n[draws].sum(axis=1) / (scale * d[draws].sum(axis=1))
    return Metric(n.sum() / (scale * d.sum()), samples)


def counted_metric(groups, texts, order, draws, kind: str) -> Metric:
    """Non-decomposable statistics of a bag of replies, recomputed on each day resample.

    kind "distinct2": distinct word bigrams / all bigrams (a resampled day's bigrams count
    once per copy in the total, once in the distinct set). kind "top10": share of replies
    whose normalised text is one of the 10 most common.
    """
    per = {g: collections.Counter() for g in order}
    for g, text in zip(groups, texts):
        if kind == "distinct2":
            w = words(text)
            per[g].update(zip(w, w[1:]))
        else:
            per[g][normalize(text)] += 1
    counters = [per[g] for g in order]
    totals = np.array([sum(c.values()) for c in counters], dtype=float)

    def value(mult):
        total = float((totals * mult).sum())
        if not total:
            return float("nan")
        if kind == "distinct2":
            unique = set()
            for c, m in zip(counters, mult):
                if m:
                    unique.update(c)
            return len(unique) / total
        merged = collections.Counter()
        for c, m in zip(counters, mult):
            if m:
                for key, n in c.items():
                    merged[key] += n * int(m)
        return sum(n for _, n in merged.most_common(10)) / total

    point = value(np.ones(len(order)))
    samples = np.array([value(np.bincount(row, minlength=len(order))) for row in draws])
    # A resample repeats whole days, and repeated replies lower distinct-2 and raise the top-10
    # share, so raw resamples sit off the point estimate. Shift them to centre on it (basic
    # bias correction); paired differences keep each resample's own variation.
    finite = np.isfinite(samples)
    if finite.any():
        samples = samples - (samples[finite].mean() - point)
    return Metric(point, samples)


def distinct2(texts) -> float:
    """distinct-2 of a plain list of replies (counted_metric's point value, for tests)."""
    total, unique = 0, set()
    for text in texts:
        w = words(text)
        grams = list(zip(w, w[1:]))
        total += len(grams)
        unique.update(grams)
    return len(unique) / total if total else float("nan")


def top10_share(texts) -> float:
    counts = collections.Counter(normalize(t) for t in texts)
    total = sum(counts.values())
    return sum(c for _, c in counts.most_common(10)) / total if total else float("nan")


def repeats(text: str) -> bool:
    """A word 3-gram that occurs twice, or the same word three times in a row."""
    w = words(text)
    grams = list(zip(w, w[1:], w[2:]))
    if len(grams) != len(set(grams)):
        return True
    return any(w[i] == w[i + 1] == w[i + 2] for i in range(len(w) - 2))


def short(text: str) -> bool:
    return len(words(text)) <= 2


def yes_no_only(text: str) -> bool:
    w = words(text)
    return len(w) == 1 and w[0] in YES_NO


# metric name -> (family, direction, plain description). direction: "lower", "higher", "human"
# ("human": closer to the real members' replies to the same prompts is better).
METRICS = {
    "bpb_all": ("fit", "lower", "bits per byte, all quiz messages"),
    "bpb_noncat": ("fit", "lower", "bits per byte, messages naming no cat (voice)"),
    "bpb_cat": ("fit", "lower", "bits per byte, messages naming a cat"),
    "text_npt_all": ("fit", "lower", "nats per text token, all quiz messages"),
    "text_npt_noncat": ("fit", "lower", "nats per text token, non-cat messages"),
    "text_npt_cat": ("fit", "lower", "nats per text token, cat messages"),
    "npt_windows": ("fit", "lower", "nats per token, trainer windows and masking (whole sessions)"),
    "reply_acc_raw": ("reply", "higher", "8-way reply choice by mean log p"),
    "reply_acc_pmi": ("reply", "higher", "8-way reply choice by PMI vs blanked context (chance 12.5%)"),
    "reply_acc_mix": ("reply", "higher", "8-way reply choice by 50/50 mix"),
    "reply_acc_nocontext": ("reply", "info", "reply choice with the context blanked: the context-free floor for raw/mix"),
    "fact_acc": ("fact", "higher", "cat fact quiz, no card, items with no text in training data (chance 25%)"),
    "fact_acc_all": ("fact", "higher", "cat fact quiz, no card, all 603 items"),
    "gen_empty": ("gen", "lower", "samples with no words (emoji/attachment only); members' replies have words"),
    "gen_attachment": ("gen", "lower", "samples that attach a photo/image (members' prompts exclude them)"),
    "gen_short": ("gen", "human", "replies of <= 2 words (non-empty samples)"),
    "gen_yes_no": ("gen", "human", "replies that are only yes/no (non-empty samples)"),
    "gen_top10": ("gen", "human", "share of replies among the 10 most common (300-reply bags, non-empty)"),
    "gen_distinct2": ("gen", "human", "distinct word bigrams / all bigrams (300-reply bags, non-empty)"),
    "gen_repeat": ("gen", "human", "replies repeating a 3-gram or a word 3x (non-empty samples)"),
    "gen_truncated": ("gen", "lower", "replies cut off at 80 tokens"),
    "gen_cat_mention": ("gen", "human", "replies naming a cat when the context names none"),
    "gen_type_match": ("gen", "higher", "replies giving a time/number/place/name when asked"),
}


def gen_values(gen_items_list, rows, cats: re.Pattern, use_real: bool = False):
    """Per-sample (group day, flags) for the generation metrics. With use_real, the members'
    real replies (one per prompt) stand in for samples: the human reference. Samples with
    no words count only toward gen_empty / gen_truncated / gen_attachment; the shape and bag
    metrics use the "ok" mask (members' replies always have words)."""
    meta = {it["id"]: it for it in gen_items_list}
    out = collections.defaultdict(list)
    for row in rows:
        it = meta[row["id"]]
        samples = [{"text": it["real"], "eom": True}] if use_real else row["samples"]
        question = it["context"][it["parent"]]["text"]
        for k, s in enumerate(samples):
            text = s["text"]
            ok = bool(words(text))
            out["day"].append(it["day"])
            out["k"].append(k)
            out["text"].append(text)
            out["ok"].append(float(ok))
            out["empty"].append(float(not ok))
            out["attachment"].append(float(bool(s.get("attachment"))))
            out["short"].append(float(ok and short(text)))
            out["yes_no"].append(float(ok and yes_no_only(text)))
            out["repeat"].append(float(ok and repeats(text)))
            out["truncated"].append(float(not s["eom"]))
            nocat = not it["context_has_cat"]
            out["nocat_den"].append(float(nocat))
            out["nocat_num"].append(float(nocat and mentions_cat(text, cats)))
            typed = it["answer_type"] in TYPED
            out["type_den"].append(float(typed))
            out["type_num"].append(float(typed and type_match(it["answer_type"], question, text, cats)))
    return out


def checkpoint_metrics(card: dict, items: dict, cats: re.Pattern, draws_for) -> dict:
    """Every metric's Metric for one checkpoint's score file. draws_for(family, groups) -> draws."""
    out = {}
    if "fit" in card:
        cols = card["fit"]["message_columns"]
        excluded = {(r["session_id"], i) for r in items["fit"] for i, x in enumerate(r.get("excluded", ())) if x}
        msgs = [m for m in (dict(zip(cols, m)) for m in card["fit"]["messages"])
                if (m["session_id"], m["message"]) not in excluded]
        order, draws = draws_for("fit", sorted({r["day"] for r in items["fit"]}))
        for tag, keep in (("all", lambda m: True), ("noncat", lambda m: not m["cat"]), ("cat", lambda m: m["cat"])):
            sel = [m for m in msgs if keep(m)]
            groups = [m["day"] for m in sel]
            out[f"bpb_{tag}"] = ratio_metric(groups, [m["nll_nats"] for m in sel], [m["utf8_bytes"] for m in sel],
                                             order, draws, ev.LN2)
            out[f"text_npt_{tag}"] = ratio_metric(groups, [m["nll_nats"] for m in sel], [m["tokens"] for m in sel],
                                                  order, draws)
        w = card["fit"]["windows"]
        out["npt_windows"] = ratio_metric([x["day"] for x in w], [x["nll_nats"] for x in w],
                                          [x["tokens"] for x in w], order, draws)
    if "reply" in card:
        order, draws = draws_for("reply", sorted({r["day"] for r in items["reply"]}))
        groups = [r["day"] for r in card["reply"]]
        for key in ("raw", "pmi", "mix"):
            out[f"reply_acc_{key}"] = ratio_metric(groups, [r[f"credit_{key}"] for r in card["reply"]],
                                                   [1.0] * len(groups), order, draws)
        floor = [tie_credit([lp0 / k for lp0, k in zip(r["lp0"], r["n"])]) for r in card["reply"]]
        out["reply_acc_nocontext"] = ratio_metric(groups, floor, [1.0] * len(groups), order, draws)
    if "fact" in card:
        order, draws = draws_for("fact", sorted({r["cat"] for r in items["fact"]}))
        leaked = {it["id"] for it in items["fact"] if it.get("leaked")}
        rows = card["fact"]
        out["fact_acc_all"] = ratio_metric([r["cat"] for r in rows], [r["correct"] for r in rows],
                                           [1.0] * len(rows), order, draws)
        out["fact_acc"] = ratio_metric([r["cat"] for r in rows], [r["correct"] * (r["id"] not in leaked) for r in rows],
                                       [float(r["id"] not in leaked) for r in rows], order, draws)
    if "gen" in card:
        out.update(gen_metrics(items["gen"], card["gen"], cats, draws_for, use_real=False))
    return out


def gen_metrics(gen_list, rows, cats, draws_for, use_real: bool) -> dict:
    order, draws = draws_for("gen", sorted({g["day"] for g in gen_list}))
    v = gen_values(gen_list, rows, cats, use_real)
    ones = [1.0] * len(v["day"])
    out = {f"gen_{k}": ratio_metric(v["day"], v[k], ones, order, draws) for k in ("empty", "attachment", "truncated")}
    out.update({f"gen_{k}": ratio_metric(v["day"], v[k], v["ok"], order, draws) for k in ("short", "yes_no", "repeat")})
    out["gen_cat_mention"] = ratio_metric(v["day"], v["nocat_num"], v["nocat_den"], order, draws)
    out["gen_type_match"] = ratio_metric(v["day"], v["type_num"], v["type_den"], order, draws)
    # Bag statistics depend on how many replies are pooled, so they are computed per sample
    # index (one reply per prompt, as many as the members' real replies) and averaged.
    for name, kind in (("gen_distinct2", "distinct2"), ("gen_top10", "top10")):
        bags = []
        for k in sorted(set(v["k"])):
            sel = [i for i, kk in enumerate(v["k"]) if kk == k and v["ok"][i]]
            bags.append(counted_metric([v["day"][i] for i in sel], [v["text"][i] for i in sel], order, draws, kind))
        out[name] = Metric(np.mean([b.point for b in bags]), np.mean([b.samples for b in bags], axis=0))
    return out


def badness(name: str, metric: Metric, human: dict | None) -> Metric:
    """Oriented so lower is better for every metric (used by verdicts and the gate)."""
    direction = METRICS[name][1]
    if direction == "lower":
        return metric
    if direction == "higher":
        return Metric(-metric.point, -metric.samples)
    ref = human[name]
    return Metric(abs(metric.point - ref.point), np.abs(metric.samples - ref.samples))


def interval(samples) -> list[float]:
    ok = np.asarray(samples)[np.isfinite(samples)]
    if ok.size == 0:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(ok, [2.5, 97.5])
    return [float(lo), float(hi)]


def verdict(diff_samples) -> str:
    """A minus B in badness: below zero means A is better."""
    lo, hi = interval(diff_samples)
    if hi < 0:
        return "better"
    if lo > 0:
        return "worse"
    return "can't tell"


def gate(name: str, bad: dict) -> dict:
    """Ladder c03 > c04 > c05 in badness, and seed-pair gaps under 1/3 of the c04 -> c05 gap."""
    need = set(LADDER) | {b for _, b in SEED_PAIRS}
    if not need.issubset(bad):
        return {"status": "not checked", "missing": sorted(need - set(bad))}
    b = {k: bad[k].point for k in need}
    ladder_ok = b["c03"] > b["c04"] > b["c05"]
    step = abs(b["c04"] - b["c05"])
    gaps = {f"{a}_vs_{s}": abs(b[a] - b[s]) for a, s in SEED_PAIRS}
    seeds_ok = all(g < SEED_GAP_FRACTION * step for g in gaps.values())
    return {"status": "trusted" if ladder_ok and seeds_ok else "not trusted", "ladder_ok": ladder_ok,
            "seed_gaps_ok": seeds_ok, "c04_to_c05_gap": step, "seed_gaps": gaps,
            "seed_gap_limit": SEED_GAP_FRACTION * step,
            "badness": {k: b[k] for k in (*LADDER, *(s for _, s in SEED_PAIRS))}}


def build_report(cards: dict, items: dict, cats: re.Pattern, baseline: str | None,
                 resamples: int = BOOTSTRAP_RESAMPLES) -> dict:
    draw_cache = {}

    def draws_for(family, order):
        key = (family, tuple(order))
        if key not in draw_cache:
            draw_cache[key] = (order, ev.day_bootstrap_draws(len(order), resamples, SEED))
        return draw_cache[key]

    metrics = {name: checkpoint_metrics(card, items, cats, draws_for) for name, card in cards.items()}
    any_gen = next((c["gen"] for c in cards.values() if "gen" in c), None)
    human = gen_metrics(items["gen"], any_gen or [{"id": g["id"]} for g in items["gen"]], cats, draws_for,
                        use_real=True)
    names = list(cards)
    table, gates, pairs = {}, {}, []
    for metric in METRICS:
        have = [n for n in names if metric in metrics[n]]
        if not have:
            continue
        bad = {} if METRICS[metric][1] == "info" else {n: badness(metric, metrics[n][metric], human) for n in have}
        table[metric] = {n: {"value": metrics[n][metric].point, "ci95": interval(metrics[n][metric].samples)}
                         for n in have}
        if metric in human:
            table[metric]["_human"] = {"value": human[metric].point, "ci95": interval(human[metric].samples)}
        if METRICS[metric][1] == "info":
            continue
        gates[metric] = gate(metric, bad)
        for i, a in enumerate(have):
            for b_ in have[i + 1:]:
                diff = bad[a].samples - bad[b_].samples
                pairs.append({"metric": metric, "a": a, "b": b_,
                              "a_minus_b": metrics[a][metric].point - metrics[b_][metric].point,
                              "badness_a_minus_b": bad[a].point - bad[b_].point,
                              "badness_ci95": interval(diff), "verdict_a": verdict(diff)})
    return {"version": VERSION, "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "checkpoints": {n: {k: cards[n].get(k) for k in ("path", "step", "parameters", "checkpoint_sha256",
                                                             "synthetic_fact_training", "masks")}
                            for n in names},
            "metrics": {m: {"family": METRICS[m][0], "direction": METRICS[m][1], "description": METRICS[m][2]}
                        for m in table},
            "bootstrap": {"unit": "calendar day (fact quiz: cat)", "resamples": resamples, "seed": SEED,
                          "interval": "2.5th-97.5th percentile", "pairing": "same resampled groups for every checkpoint",
                          "human_reference": "gen 'human' metrics compare |model - real member replies| on the same "
                                             "resampled days (real: 1 reply per prompt, model: 4)"},
            "baseline": baseline, "table": table, "gate": gates, "pairs": pairs}


def fmt(metric: str, value: float) -> str:
    if metric.startswith(("bpb", "text_npt", "npt")):
        return f"{value:.4f}"
    return f"{100 * value:.1f}%"


def report_markdown(rep: dict) -> str:
    names = list(rep["checkpoints"])
    lines = ["# CCC Scorecard v1", "",
             f"Generated {rep['generated_utc']}. Every item is from the quiz split, which no scored model trained on. "
             "Intervals are 95% from resampling whole calendar days (the fact quiz resamples cats). "
             "\"Trusted\" metrics put the c03 < c04 < c05 size ladder in the right order and their seed-to-seed "
             "noise (c04 vs d5_s43, c05 vs d1_s43) is under a third of the c04 -> c05 step.", ""]
    lines.append("## Which metrics can be trusted")
    lines.append("")
    lines.append("| metric | what it measures | better | gate | c04->c05 step | seed gaps |")
    lines.append("|---|---|---|---|---|---|")
    for m, g in rep["gate"].items():
        meta = rep["metrics"][m]
        better = {"lower": "lower", "higher": "higher", "human": "closer to members"}[meta["direction"]]
        if g["status"] == "not checked":
            lines.append(f"| {m} | {meta['description']} | {better} | not checked | | |")
            continue
        why = "" if g["status"] == "trusted" else (" (ladder out of order)" if not g["ladder_ok"] else " (seed noise too big)")
        gaps = ", ".join(f"{v:.4g}" for v in g["seed_gaps"].values())
        lines.append(f"| {m} | {meta['description']} | {better} | **{g['status']}**{why} | {g['c04_to_c05_gap']:.4g} | {gaps} |")
    lines += ["", "## Scores (rows: metrics; columns: checkpoints)", ""]
    metrics = list(rep["table"])
    has_human = any("_human" in rep["table"][m] for m in metrics)
    cols = names + (["members"] if has_human else [])
    lines += ["| metric | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for m in metrics:
        cells = []
        for n in names + (["_human"] if has_human else []):
            v = rep["table"][m].get(n)
            cells.append(fmt(m, v["value"]) if v else "")
        mark = "" if rep["gate"].get(m, {}).get("status") != "trusted" else " (trusted)"
        if rep["metrics"][m]["direction"] == "info":
            mark = " (info)"
        lines.append(f"| {m}{mark} | " + " | ".join(cells) + " |")
    synthetic = {n: c.get("synthetic_fact_training") for n, c in rep["checkpoints"].items()
                 if c.get("synthetic_fact_training")}
    lines += ["", "Notes:", "",
              "- reply_acc_nocontext is the same 8-way choice with the conversation blanked: what raw/mix "
              "accuracy a model gets from the replies alone. PMI removes most of that prior by construction.",
              "- Fit metrics leave out gold-set messages and messages whose text is in some model's training data; "
              "npt_windows keeps whole trainer windows. fact_acc leaves out fact items whose statements appear in "
              "training data (fact_acc_all keeps them).",
              "- gen shape metrics (short, yes/no, repeat, top-10, distinct-2) count only samples with words; "
              "empty and attachment samples are counted separately."]
    if synthetic:
        lines.append("- Trained on synthetic sessions built from the same Catabase facts, so their fact scores are "
                     "recall of trained facts: " + ", ".join(f"{n} ({v})" for n, v in synthetic.items()) + ".")
    base = rep.get("baseline")
    if base in names:
        others = [n for n in names if n != base]
        lines += ["", f"## Compared with {base}", "",
                  f"better / worse = the 95% interval of the paired difference vs {base} excludes zero "
                  "(direction as in the gate table); can't tell otherwise.", ""]
        lines += ["| metric | " + " | ".join(others) + " |", "|" + "---|" * (len(others) + 1)]
        for m in metrics:
            cells = []
            for n in others:
                p = next((p for p in rep["pairs"] if p["metric"] == m and {p["a"], p["b"]} == {n, base}), None)
                if p is None:
                    cells.append("")
                    continue
                v = p["verdict_a"] if p["a"] == n else {"better": "worse", "worse": "better"}.get(p["verdict_a"], p["verdict_a"])
                cells.append(v)
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def report(args) -> dict:
    from lm_tokenizer import Tokenizer

    tokenizer = Tokenizer.load(TOKENIZER)
    cats = cat_pattern(tokenizer.protected)
    items = load_items()
    manifest = json.loads((ITEMS / "manifest.json").read_text(encoding="utf-8"))
    names = args.names.split(",") if args.names else sorted(p.stem for p in SCORES.glob("*.json"))
    cards = {}
    for n in names:
        card = json.loads((SCORES / f"{n}.json").read_text(encoding="utf-8"))
        hashes = card.get("item_hashes", {})
        stale = [p for p in PARTS if p in card and hashes.get(p) != manifest["item_files"][p]]
        if stale:
            raise SystemExit(f"{n}: parts {','.join(stale)} were scored on different items; "
                             f"rescore with --parts {','.join(stale)}")
        cards[n] = card
    order = [n for n in (*LADDER, *(s for _, s in SEED_PAIRS)) if n in cards] + [n for n in names if n not in
                                                                              (*LADDER, *(s for _, s in SEED_PAIRS))]
    cards = {n: cards[n] for n in order}
    rep = build_report(cards, items, cats, args.baseline, args.resamples)
    write_json(OUT / "report.json", rep)
    (OUT / "report.md").write_text(report_markdown(rep), encoding="utf-8")
    print(json.dumps({"stage": "report", "checkpoints": len(cards),
                      "trusted": [m for m, g in rep["gate"].items() if g["status"] == "trusted"]}), flush=True)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--force", action="store_true", help="rebuild frozen items (invalidates scores)")
    sub.add_parser("leakcheck")
    s = sub.add_parser("score")
    s.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH")
    s.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--parts", default="fit,reply,fact,gen")
    r = sub.add_parser("report")
    r.add_argument("--names", default="", help="comma-separated score names (default: all in scores/)")
    r.add_argument("--baseline", default="c05")
    r.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    args = ap.parse_args(argv)
    {"build": build, "leakcheck": leakcheck, "score": score, "report": report}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
