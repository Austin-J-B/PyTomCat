"""Public Discord-Dialogues -> a sessions.jsonl corpus for stage-1 pretraining (general English).

AJ allowed public chat pretraining on 2026-11-19; the CCC stage and the style stage come after it.
Source: cache/tomcat_lm/public/discord_dialogues/train.parquet (ChatML rows, two people per row).

Per row (one two-person chat):
  - split the <|im_start|>user / assistant turns; a row that doesn't parse cleanly is dropped;
  - the publisher's broken apostrophes (U+FFFD between letters, "didn�t") become "'";
    a row with any other U+FFFD is dropped;
  - the same cleaning as the server corpus (lm_build_corpus.clean): mentions, links, emails,
    phone numbers, street addresses, key-mashing; code blocks and messages over 700 characters
    drop the row;
  - the private blocklist (lm_heavyfacts_retrain.Scrubber): a slur anywhere drops the row,
    member full names become "@user";
  - sexual chats are dropped (SEXUAL below): AJ wants swearing kept but no sex talk or come-ons
    ("the bot should be able to say fuck, just not talk about wanting to fuck"); Stray 1/3 trained on
    the unfiltered set opened with "Are you a femboy?". A word list, so it catches most, not all;
  - non-English chats are dropped: at least 6 words and under 10% of them common English words
    (about 1.5% of rows; mostly romanised Hindi/Urdu, Turkish, French, Spanish, Portuguese, German);
  - exact duplicate chats are kept once.

Packing: chats are shuffled (fixed seed) and packed --per-session to a session, so training windows
are full instead of mostly padding. Each chat takes the next pair of speaker slots (s1/s2, s3/s4,
s5/s6, s7/s8, then around again); every message after the first replies to the other person.
Sessions: channel "public" (tokenized as <#other>), year 2025, a made-up day; val = 1 in 200.
The corpus dir also gets an empty cat_lines_train.jsonl and a copy of cat_quiz.jsonl, which
lm_train.py expects.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_public_corpus.py
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import multiprocessing as mp
import random
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SRC = Path("cache/tomcat_lm/public/discord_dialogues/train.parquet")
OUT = Path("cache/tomcat_lm/public/corpus")
SERVER = Path("cache/tomcat_lm/corpus_v2")
TURN = re.compile(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", re.S)
APOSTROPHE = re.compile(r"(?<=\w)�(?=\w)")
MAX_CHARS = 700
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
ENGLISH = set("""the a an and or but is are was were be been i you he she it we they me my your his her its our their
this that these those to of in on at for with from by as not no yes do does did dont don't im i'm it's what why how who
when where can could would should will just like so if then than there here have has had get got go going know think lol
lmao yeah ok okay oh u ur all some any one about up out thats that's too very really more much""".split())
# Sex talk, not swearing: plain "fuck"/"shit" stay; "wanna fuck" goes. Only the public corpus is filtered.
SEXUAL = re.compile(r"\b(?:femboys?|horny|nudes?|porn\w*|sex|sexy|sexual\w*|sext\w*|dicks?|cocks?|pussy|boobs?|tits"
                    r"|titties|cum|cumming|nsfw|onlyfans|kinky|kinks?|fetish\w*|goon\w*|edging|bdsm|hentai|naked|breed\w*"
                    r"|thighs|daddy|mommy|virgins?|step-?(?:sis|bro|mom)|rizz\w*|gyatt|blowjobs?|handjobs?|bj|hookups?"
                    r"|hook up|smash or pass|make out|making out|kiss me|(?:wanna|want to|let me|lets|let's|gonna) fuck"
                    r"|suck (?:my|your|ur)|e-?girls?|feet pics|pp)\b", re.I)


def english(msgs):
    words = [w.lower() for w in WORD.findall(" ".join(msgs))]
    return len(words) < 6 or sum(w in ENGLISH for w in words) >= 0.10 * len(words)


def parse(raw):
    raw = raw.replace("<|end_of_text|>", "")
    turns = TURN.findall(raw)
    if not turns or TURN.sub("", raw).strip():
        return None
    roles = [r for r, _ in turns]
    if any(a == b for a, b in zip(roles, roles[1:])):
        return None
    return [t for _, t in turns]


def convert_group(group):
    import pyarrow.parquet as pq
    from lm_build_corpus import clean
    from lm_heavyfacts_retrain import Scrubber

    scrub, counts, out = Scrubber(), collections.Counter(), []
    texts = pq.ParquetFile(SRC).read_row_group(group, columns=["text"]).column("text").to_pylist()
    for raw in texts:
        counts["rows"] += 1
        turns = parse(raw)
        if turns is None:
            counts["bad_format"] += 1
            continue
        msgs, reason = [], None
        for t in turns:
            t = APOSTROPHE.sub("'", t)
            if "�" in t:
                reason = "broken_characters"
                break
            if "```" in t or len(t) > MAX_CHARS:
                reason = "code_or_long"
                break
            if scrub.slurs.search(t):
                reason = "slur"
                break
            t = clean(scrub.text(t), set(), counts)
            if not t:
                reason = "empty_message"
                break
            msgs.append(t)
        if not reason and any(SEXUAL.search(t) for t in msgs):
            reason = "sexual"
        if not reason and not english(msgs):
            reason = "not_english"
        if reason:
            counts[reason] += 1
            continue
        out.append(msgs)
    counts["names_replaced"] += scrub.counts["names_replaced"]
    return out, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-session", type=int, default=12, help="chats packed into one session")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT, help="corpus dir (don't overwrite one a run is training on)")
    args = ap.parse_args()
    import pyarrow.parquet as pq

    groups = pq.ParquetFile(SRC).metadata.num_row_groups
    counts, chats, seen = collections.Counter(), [], set()
    with mp.Pool(args.workers) as pool:
        for i, (part, c) in enumerate(pool.imap(convert_group, range(groups))):
            counts.update(c)
            for msgs in part:
                key = hashlib.sha1("\x00".join(msgs).encode("utf-8")).digest()
                if key in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(key)
                chats.append(msgs)
            print(f"row group {i + 1}/{groups}: {len(chats):,} chats kept", flush=True)
    random.Random(args.seed).shuffle(chats)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    start, stats = dt.date(2025, 1, 1), collections.Counter()
    with (out / "sessions.jsonl").open("w", encoding="utf-8") as fh:
        for n, at in enumerate(range(0, len(chats), args.per_session)):
            msgs = []
            for k, chat in enumerate(chats[at:at + args.per_session]):
                a, b = 2 * (k % 4) + 1, 2 * (k % 4) + 2
                for i, text in enumerate(chat):
                    me, other = (a, b) if i % 2 == 0 else (b, a)
                    msgs.append({"s": me, "text": text, **({"re": other} if i else {})})
            sid = f"public_{n}"
            split = "val" if int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16) % 200 == 0 else "train"
            day = (start + dt.timedelta(days=n % 365)).isoformat()
            fh.write(json.dumps({"id": sid, "split": split, "channel": "public", "year": 2025, "day": day,
                                 "cats": [], "msgs": msgs}, ensure_ascii=False) + "\n")
            stats[f"{split}_sessions"] += 1
            stats[f"{split}_messages"] += len(msgs)
    (out / "cat_lines_train.jsonl").write_text("", encoding="utf-8")
    shutil.copyfile(SERVER / "cat_quiz.jsonl", out / "cat_quiz.jsonl")
    summary = {"chats_kept": len(chats), **stats, "dropped": dict(counts)}
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
