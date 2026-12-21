#!/usr/bin/env python3
"""Drop partisan / government politics from LM training sessions.

Rule-based, transparent, no ML and no network. Streams a sessions.jsonl file
line by line (inputs can be 17 GB), writes every kept line back byte-for-byte,
and writes an optional JSON report.

Only the "train" split is filtered. Every other split is copied through
unchanged and only counted, so validation stays comparable.

Scoring
  STRONG terms count 1 per hit. WEAK terms count WEAK_WEIGHT per hit, and only
  when the session also has at least one strong hit (everyday words such as
  "party" or "vote" never drop a session on their own).

  Chat sessions (anything whose id does not start with "stage0_") are dropped
  when score >= CHAT_SCORE_DROP, or when one message has >= CHAT_SINGLE_MSG_STRONG
  strong hits.

  Stage-0 documents (id starts with "stage0_") are dropped when strong hits per
  1000 words >= DOC_STRONG_PER_1K_DROP (only for documents of at least
  DOC_MIN_WORDS_FOR_DENSITY words, so a short note is not judged by density),
  or when there are >= DOC_DISTINCT_DROP distinct strong terms.

Usage
  python scripts/lm_politics_filter.py IN.jsonl OUT.jsonl [--limit N] [--skip N]
      [--seek-fraction F] [--dry-run] [--report REPORT.json] [--examples K]

--examples prints snippets of public text, so it is refused for any input path
that looks like private member chat ("style", "corpus_v2", "discord_export").
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# Thresholds (module defaults; every one is also a command-line flag)
# ---------------------------------------------------------------------------
WEAK_WEIGHT = 0.25
CHAT_SCORE_DROP = 2.0
CHAT_SINGLE_MSG_STRONG = 2
DOC_STRONG_PER_1K_DROP = 3.0
DOC_DISTINCT_DROP = 4
DOC_MIN_WORDS_FOR_DENSITY = 500

TRAIN_SPLIT = "train"
STAGE0_PREFIX = "stage0_"
TOP_TERMS = 30
SNIPPET_CHARS = 160
PRIVATE_PATH_MARKERS = ("style", "corpus_v2", "discord_export")


@dataclass(frozen=True)
class Thresholds:
    weak_weight: float = WEAK_WEIGHT
    chat_score: float = CHAT_SCORE_DROP
    chat_msg_strong: int = CHAT_SINGLE_MSG_STRONG
    doc_per_1k: float = DOC_STRONG_PER_1K_DROP
    doc_distinct: int = DOC_DISTINCT_DROP
    doc_min_words: int = DOC_MIN_WORDS_FOR_DENSITY


DEFAULT_THRESHOLDS = Thresholds()

# ---------------------------------------------------------------------------
# Term lists. Regexes are case-insensitive and word-bounded.
# ---------------------------------------------------------------------------
STRONG_TERMS: list[tuple[str, str]] = [
    # Politicians: US presidents, VPs and major candidates, then world leaders.
    # Surnames that are common words are only used with a first name.
    ("biden", r"\bbiden\b"),
    ("obama", r"\bobama\b"),
    ("trump", r"\btrump\b(?!\s+card)"),  # "trump card" is everyday talk
    ("clinton", r"\b(?:hillary|bill) clinton\b"),
    ("george bush", r"\bgeorge (?:w\.? )?bush\b"),
    ("kamala harris", r"\bkamala harris\b"),
    ("mike pence", r"\bmike pence\b"),
    ("jd vance", r"\bj\.?\s?d\.? vance\b"),
    ("reagan", r"\breagan\b"),
    ("nixon", r"\bnixon\b"),
    ("pelosi", r"\bpelosi\b"),
    ("schumer", r"\bschumer\b"),
    ("mcconnell", r"\bmcconnell\b"),
    ("desantis", r"\bdesantis\b"),
    ("newsom", r"\bnewsom\b"),
    ("bernie sanders", r"\bbernie sanders\b"),
    ("ocasio-cortez", r"\bocasio-cortez\b"),
    ("nikki haley", r"\bnikki haley\b"),
    ("kevin mccarthy", r"\bkevin mccarthy\b"),
    ("theresa may", r"\btheresa may\b"),
    ("thatcher", r"\bthatcher\b"),
    ("boris johnson", r"\bboris johnson\b"),
    ("starmer", r"\bstarmer\b"),
    ("sunak", r"\bsunak\b"),
    ("liz truss", r"\bliz truss\b"),
    ("corbyn", r"\bcorbyn\b"),
    ("farage", r"\bfarage\b"),
    ("macron", r"\bmacron\b"),
    ("merkel", r"\bmerkel\b"),
    ("scholz", r"\bscholz\b"),
    ("trudeau", r"\btrudeau\b"),
    ("meloni", r"\bmeloni\b"),
    ("le pen", r"\ble pen\b"),
    ("putin", r"\bputin\b"),
    ("zelensky", r"\bzelensk(?:y|yy|yi|iy)\b"),
    ("xi jinping", r"\bxi jinping\b"),
    ("kim jong un", r"\bkim jong[- ]un\b"),
    ("erdogan", r"\berdo[gğ]an\b"),
    ("modi", r"\bmodi\b"),
    ("bolsonaro", r"\bbolsonaro\b"),
    ("lula", r"\blula\b"),
    ("maduro", r"\bmaduro\b"),
    ("netanyahu", r"\bnetanyahu\b"),
    ("khamenei", r"\bkhamenei\b"),
    ("orban", r"\borb[aá]n\b"),
    ("milei", r"\bmilei\b"),
    ("lukashenko", r"\blukashenko\b"),
    # Parties and movements.
    ("democrat", r"\bdemocrats?\b|\bdems\b"),
    ("republican", r"\brepublicans?\b|\brepubs\b"),
    ("gop", r"\bgop\b"),
    ("maga", r"\bmaga\b"),
    ("tory", r"\btor(?:y|ies)\b"),
    ("labour party", r"\blabou?r party\b"),
    ("liberal party", r"\bliberal party\b"),
    ("conservative party", r"\bconservative party\b"),
    ("democratic party", r"\bdemocratic party\b"),
    ("green party", r"\bgreen party\b"),
    # Ideology used as politics. "woke" alone is "woke up", so only the
    # culture-war phrasings count.
    ("leftist", r"\bleftists?\b"),
    ("rightist", r"\brightists?\b"),
    ("right-wing", r"\bright-wing\b"),
    ("left-wing", r"\bleft-wing\b"),
    ("far-right", r"\bfar[- ]right\b"),
    ("far-left", r"\bfar[- ]left\b"),
    ("liberals", r"\bliberals\b"),
    ("conservatives", r"\bconservatives\b"),
    ("socialism", r"\bsocialis(?:m|t|ts)\b"),
    ("communism", r"\bcommunis(?:m|t|ts)\b"),
    ("fascism", r"\bfascis(?:m|t|ts)\b"),
    ("nazi", r"\bnazis?\b"),
    ("woke", r"\bwoke (?:culture|mob|agenda|politics|left)\b|\bwokeness\b|\bwokeism\b"),
    ("antifa", r"\bantifa\b"),
    # Legislatures, offices and election machinery.
    ("congress", r"\bcongress(?:ional|woman|women|man|men)?\b"),
    ("senate", r"\bsenate\b"),
    ("senator", r"\bsenators?\b"),
    ("parliament", r"\bparliament(?:ary)?\b"),
    ("prime minister", r"\bprime ministers?\b"),
    ("supreme court", r"\bsupreme court\b"),
    ("white house", r"\bwhite house\b"),
    ("electoral", r"\belectoral\b"),
    ("election", r"\belections?\b"),
    ("ballot", r"\bballots?\b"),
    ("impeach", r"\bimpeach\w*"),
    ("filibuster", r"\bfilibuster\w*"),
    ("gerrymander", r"\bgerrymander\w*"),
    ("caucus", r"\bcaucus(?:es)?\b"),
    ("primaries", r"\bprimaries\b|\bprimary elections?\b"),
    # Policy fights.
    ("abortion", r"\babortions?\b"),
    ("pro-life", r"\bpro-life\b"),
    ("pro-choice", r"\bpro-choice\b"),
    ("gun control", r"\bgun control\b"),
    ("second amendment", r"\bsecond amendment\b"),
    ("immigration policy", r"\bimmigration policy\b"),
    ("border wall", r"\bborder wall\b"),
    ("tariff", r"\btariffs?\b"),
    # Current wars and geopolitics.
    ("ukraine war", r"\bukraine war\b|\binvasion of ukraine\b"),
    ("gaza", r"\bgaza\b"),
    ("hamas", r"\bhamas\b"),
    ("idf", r"\bidf\b"),
    ("palestine", r"\bpalestin(?:e|ian|ians)\b"),
    ("hezbollah", r"\bhezbollah\b"),
    ("taliban", r"\btaliban\b"),
    # Added 2026-11-25 (AJ: "I dont want it to even know dems vs republicans, politician names, red vs blue, libs").
    # Kept off: bare "libs" (code libraries), "red vs blue" (Halo, team colours), "mtg" (Magic: the Gathering).
    ("politics word", r"\bpolitic(?:s|al|ally|ian|ians)\b"),
    ("kamala", r"\bkamala\b"),
    ("hillary", r"\bhillary\b"),
    ("aoc", r"\baoc\b(?! monitor)"),
    ("rfk", r"\brfk\b"),
    ("romney", r"\bromney\b"),
    ("ted cruz", r"\bted cruz\b"),
    ("marjorie taylor greene", r"\bmarjorie taylor greene\b"),
    ("lindsey graham", r"\blindsey graham\b"),
    ("rand paul", r"\b(?:rand|ron) paul\b"),
    ("walz", r"\bwalz\b"),
    ("ramaswamy", r"\bramaswamy\b"),
    ("buttigieg", r"\bbuttigieg\b"),
    ("vance", r"\bvance\b"),
    ("kavanaugh", r"\bkavanaugh\b"),
    ("ginsburg", r"\bginsburg\b|\brbg\b"),
    ("tucker carlson", r"\btucker carlson\b"),
    ("ben shapiro", r"\bben shapiro\b"),
    ("alex jones", r"\balex jones\b|\binfowars\b"),
    ("limbaugh", r"\blimbaugh\b"),
    ("news networks", r"\bfox news\b|\bmsnbc\b|\bbreitbart\b"),
    ("melania", r"\bmelania\b|\bivanka\b"),
    ("jan 6", r"\bjan(?:uary)?\.? 6(?:th)?\b|\bcapitol riot\b"),
    ("qanon", r"\bq-?anon\b|\bdeep state\b|\bstolen election\b"),
    ("blm", r"\bblm\b|\bblack lives matter\b|\ball lives matter\b|\bblue lives matter\b"),
    ("proud boys", r"\bproud boys\b"),
    ("brexit", r"\bbrexit\w*\b"),
    ("libs", r"\blibtards?\b|\bthe libs (?:are|will|want|cry|crying|seethe|seething|mad|hate|love|won|lost)\b"
             r"|\bown(?:ing|ed|s)? the libs\b|\blibbies\b|\bconservatards?\b"),
    ("libertarian", r"\blibertarians?\b"),
    ("liberal", r"\bliberal(?:ism)?\b(?! amount| arts?)"),
    ("conservative", r"\bconservatism\b|\bconservative (?:views?|values|voters?|media)\b"),
    ("commie", r"\bcommies?\b|\bmarxis(?:m|t|ts)\b"),
    ("lefties", r"\blefties\b|\brighties\b|\bwingnuts?\b|\btrumpers?\b|\bmagats?\b"),
    ("brandon", r"\blet'?s go brandon\b|\bfjb\b"),
    ("partisan", r"\bpartisan\b|\bbipartisan\b|\bdnc\b|\brnc\b|\bpotus\b|\bflotus\b"),
    ("red blue states", r"\b(?:red|blue|swing) states?\b"),
    ("obamacare", r"\bobamacare\b|\bbidenomics\b|\broe v\.? wade\b"),
    ("build the wall", r"\bbuild the wall\b|\bdrain the swamp\b"),
    ("sjw", r"\bsjws?\b"),
]

WEAK_TERMS: list[str] = [
    r"\bpresidents?\b",
    r"\bgovernments?\b",
    r"\bvot(?:e|es|ed|ing)\b",
    r"\bpolic(?:y|ies)\b",
    r"\bpolitical\b",
    r"\bpolitics\b",
    r"\bpoliticians?\b",
    r"\bcampaigns?\b",
    r"\bparty\b|\bparties\b",
    r"\bgovernors?\b",
    r"\bministers?\b",
    r"\blaws?\b",
    r"\bbills?\b",
]

_STRONG_RX = [(label, re.compile(pat, re.IGNORECASE)) for label, pat in STRONG_TERMS]
_STRONG_ANY = re.compile("|".join("(?:%s)" % pat for _, pat in STRONG_TERMS), re.IGNORECASE)
_WEAK_ANY = re.compile("|".join("(?:%s)" % pat for pat in WEAK_TERMS), re.IGNORECASE)


def analyze_text(text: str) -> tuple[Counter, int]:
    """Return (strong hits per term label, weak hit count) for one string."""
    strong: Counter = Counter()
    if _STRONG_ANY.search(text):
        for label, rx in _STRONG_RX:
            n = sum(1 for _ in rx.finditer(text))
            if n:
                strong[label] += n
    weak = sum(1 for _ in _WEAK_ANY.finditer(text)) if _WEAK_ANY.search(text) else 0
    return strong, weak


@dataclass
class Verdict:
    drop: bool
    is_stage0: bool
    score: float
    strong_hits: int
    distinct_terms: list
    words: int
    closeness: float  # 0 = no signal; ~1 = at the threshold
    snippet: Optional[str]


def score_session(row: dict, th: Thresholds = DEFAULT_THRESHOLDS) -> Verdict:
    msgs = row.get("msgs") or []
    is_stage0 = str(row.get("id", "")).startswith(STAGE0_PREFIX)
    total: Counter = Counter()
    weak_total = 0
    words = 0
    max_msg_strong = 0
    snippet = None
    for m in msgs:
        text = m.get("text") if isinstance(m, dict) else None
        if not isinstance(text, str):
            continue
        words += len(text.split())
        strong, weak = analyze_text(text)
        n = sum(strong.values())
        if n and snippet is None:
            snippet = text.replace("\n", " ")[:SNIPPET_CHARS]
        max_msg_strong = max(max_msg_strong, n)
        total.update(strong)
        weak_total += weak

    strong_hits = sum(total.values())
    distinct = sorted(total)
    if is_stage0:
        density = strong_hits * 1000.0 / words if words >= th.doc_min_words else 0.0
        drop = density >= th.doc_per_1k or len(distinct) >= th.doc_distinct
        closeness = max(len(distinct) / th.doc_distinct, density / th.doc_per_1k)
        score = density
    else:
        score = strong_hits + (th.weak_weight * weak_total if strong_hits else 0.0)
        drop = score >= th.chat_score or max_msg_strong >= th.chat_msg_strong
        closeness = score / th.chat_score
    return Verdict(
        drop=drop,
        is_stage0=is_stage0,
        score=round(score, 3),
        strong_hits=strong_hits,
        distinct_terms=distinct,
        words=words,
        closeness=closeness if strong_hits else 0.0,
        snippet=snippet,
    )


def is_private_path(path: str) -> bool:
    low = path.replace("\\", "/").lower()
    return any(marker in low for marker in PRIVATE_PATH_MARKERS)


def _print_safe(line: str) -> None:
    sys.stdout.write(line + "\n")


def run_filter(in_path: str, out_path: Optional[str], args: argparse.Namespace,
               th: Thresholds) -> dict:
    per_split: dict[str, Counter] = {}
    term_counter: Counter = Counter()
    rows_read = rows_written = unparsed = 0
    dropped_examples: list[str] = []
    near_misses: list[tuple[float, str]] = []
    keep_near = max(args.examples * 50, 50)

    fout = None if args.dry_run or not out_path else open(out_path, "wb")
    try:
        with open(in_path, "rb") as fin:
            if args.seek_fraction > 0:
                size = os.fstat(fin.fileno()).st_size
                fin.seek(int(size * args.seek_fraction))
                fin.readline()  # resync to the next full line
            for _ in range(args.skip):
                if not fin.readline():
                    break
            for raw in fin:
                if args.limit is not None and rows_read >= args.limit:
                    break
                rows_read += 1
                if rows_read % 200000 == 0:
                    sys.stderr.write("... %d rows\n" % rows_read)
                try:
                    row = json.loads(raw)
                    if not isinstance(row, dict):
                        raise ValueError("not an object")
                except ValueError:
                    unparsed += 1
                    if fout:
                        fout.write(raw)
                        rows_written += 1
                    continue

                split = str(row.get("split", "unknown"))
                sp = per_split.setdefault(split, Counter())
                sp["read"] += 1
                verdict = score_session(row, th)
                flagged = verdict.drop
                if flagged:
                    for term in verdict.distinct_terms:
                        term_counter[term] += 1

                if flagged and split == TRAIN_SPLIT:
                    sp["dropped"] += 1
                    if args.examples and len(dropped_examples) < args.examples:
                        dropped_examples.append(_describe(split, row, verdict))
                    continue
                if flagged:
                    sp["would_drop_untouched"] += 1
                else:
                    sp["kept"] += 1
                    if args.examples and verdict.closeness > 0:
                        near_misses.append((verdict.closeness, _describe(split, row, verdict)))
                        if len(near_misses) > 4 * keep_near:
                            near_misses.sort(key=lambda t: -t[0])
                            del near_misses[keep_near:]
                if fout:
                    fout.write(raw)
                    rows_written += 1
    finally:
        if fout:
            fout.close()

    if args.examples:
        near_misses.sort(key=lambda t: -t[0])
        for line in dropped_examples:
            _print_safe("[DROP] " + line)
        for _, line in near_misses[: args.examples]:
            _print_safe("[NEAR] " + line)

    train = per_split.get(TRAIN_SPLIT, Counter())
    train_read = train.get("read", 0)
    report = {
        "input": in_path,
        "output": None if args.dry_run else out_path,
        "dry_run": bool(args.dry_run),
        "limit": args.limit,
        "skip": args.skip,
        "seek_fraction": args.seek_fraction,
        "rows_read": rows_read,
        "rows_written": rows_written,
        "unparsed_rows_kept": unparsed,
        "train_rows_read": train_read,
        "train_rows_dropped": train.get("dropped", 0),
        "train_dropped_share": round(train.get("dropped", 0) / train_read, 4) if train_read else None,
        "per_split": {k: dict(v) for k, v in sorted(per_split.items())},
        "top_strong_terms": [
            {"term": t, "flagged_sessions": n} for t, n in term_counter.most_common(TOP_TERMS)
        ],
        "top_terms_note": "sessions flagged by the rule in any split (train and untouched splits)",
        "strong_term_count": len(STRONG_TERMS),
        "thresholds": asdict(th),
    }
    return report


def _describe(split: str, row: dict, v: Verdict) -> str:
    kind = "doc" if v.is_stage0 else "chat"
    terms = ",".join(v.distinct_terms[:6])
    snip = (v.snippet or "").replace("\t", " ")
    return "split=%s id=%s kind=%s score=%s terms=%s | %s" % (
        split, row.get("id"), kind, v.score, terms, snip)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("input")
    p.add_argument("output", nargs="?", help="output sessions.jsonl (omit with --dry-run)")
    p.add_argument("--limit", type=int, default=None, help="stop after N rows read")
    p.add_argument("--skip", type=int, default=0, help="skip the first N lines")
    p.add_argument("--seek-fraction", type=float, default=0.0,
                   help="start at this fraction of the file (0 <= F < 1), resynced to a newline")
    p.add_argument("--dry-run", action="store_true", help="count only; write no output file")
    p.add_argument("--report", default=None, help="write a JSON report here")
    p.add_argument("--examples", type=int, default=0,
                   help="print up to K dropped and K near-miss snippets (public corpora only)")
    p.add_argument("--weak-weight", type=float, default=WEAK_WEIGHT)
    p.add_argument("--chat-score", type=float, default=CHAT_SCORE_DROP)
    p.add_argument("--chat-msg-strong", type=int, default=CHAT_SINGLE_MSG_STRONG)
    p.add_argument("--doc-per-1k", type=float, default=DOC_STRONG_PER_1K_DROP)
    p.add_argument("--doc-distinct", type=int, default=DOC_DISTINCT_DROP)
    p.add_argument("--doc-min-words", type=int, default=DOC_MIN_WORDS_FOR_DENSITY)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.examples and is_private_path(args.input):
        parser.error("--examples refused: input path looks like private member chat")
    if not args.dry_run and not args.output:
        parser.error("OUT_SESSIONS.jsonl is required unless --dry-run is given")
    if args.output and os.path.abspath(args.output) == os.path.abspath(args.input):
        parser.error("output must differ from input")
    if not 0.0 <= args.seek_fraction < 1.0:
        parser.error("--seek-fraction must satisfy 0 <= F < 1")
    if args.skip < 0 or (args.limit is not None and args.limit < 0):
        parser.error("--skip and --limit must be >= 0")

    th = Thresholds(
        weak_weight=args.weak_weight,
        chat_score=args.chat_score,
        chat_msg_strong=args.chat_msg_strong,
        doc_per_1k=args.doc_per_1k,
        doc_distinct=args.doc_distinct,
        doc_min_words=args.doc_min_words,
    )
    report = run_filter(args.input, args.output, args, th)

    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

    _print_safe("rows read: %d  written: %d  unparsed kept: %d" % (
        report["rows_read"], report["rows_written"], report["unparsed_rows_kept"]))
    for split, counts in report["per_split"].items():
        _print_safe("  split=%s read=%d dropped=%d would_drop_untouched=%d kept=%d" % (
            split, counts.get("read", 0), counts.get("dropped", 0),
            counts.get("would_drop_untouched", 0), counts.get("kept", 0)))
    share = report["train_dropped_share"]
    _print_safe("train dropped share: %s" % ("n/a" if share is None else "%.2f%%" % (share * 100)))
    _print_safe("top strong terms: " + ", ".join(
        "%s=%d" % (t["term"], t["flagged_sessions"]) for t in report["top_strong_terms"][:15]))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
