"""Synthetic English (SmolTalk + Cosmopedia v2) -> a sessions.jsonl corpus for a stage before public chat.

AJ OK'd this on 2026-11-20: learn sentence structure and staying on topic from clean AI-written text first, then
public chat, then the server stage (real member text only, unchanged). Nothing here is CCC text.
Sources (downloaded by cache/tomcat_lm/public/synthetic/download.py, git-ignored):
  - smol-smoltalk (HuggingFaceTB): two-person user/assistant chats written for small models;
  - Cosmopedia v2 (HuggingFaceTB/smollm-corpus), 2 of 104 shards: textbook / story / how-to prose.

Cleaning (a chat or document is dropped whole when any part fails):
  - SmolTalk sources that are code, long-document summaries or long-context are skipped; system turns are dropped;
  - code, math markup, tables, HTML, or more than 2% non-ASCII characters;
  - "I'm an AI" talk (AI_TALK): the bot must not learn to call itself an AI model;
  - the private blocklist (slurs drop; member names become "@user") and lm_build_corpus.clean (links, emails,
    phone numbers, addresses);
  - sex talk (SEXUAL): lm_public_corpus's list minus words that are ordinary in textbooks (breed, thighs, virgin,
    naked, daddy, mommy, hook up), so dog-breed and olive-oil text survives;
  - assistant filler (FLUFF: "Great question", "Certainly!", "hope this helps", "let me know if", "delve",
    "embark on a journey"...): that sentence is removed; "In conclusion,"-style leads are cut;
  - other AI-isms (second pass): framing sentences ("a testament to", "In this section", "Have you ever wondered",
    "Let's take a closer look") removed; "It's important to note that" and essay connectors (Furthermore, Moreover,
    Additionally, In essence) cut; favourite words swapped for plain ones (SWAPS: crucial->important, utilize->use,
    enhance->improve, showcase->show, intricate->complex, vibrant->lively, ...);
  - third pass, from Wikipedia "Signs of AI writing" (WikiProject AI Cleanup) and Kobak et al. 2025 (excess
    vocabulary in PubMed abstracts): legacy puffery ("indelible mark", "evolving landscape") and "it's not just X,
    it's Y" sentences removed; trailing ", highlighting the importance of ..." clauses cut; copula avoidance
    ("serves as"/"stands as" -> "is", "boasts" -> "has") and more swaps (garner, bolster, meticulous, interplay,
    align with, multifaceted); Cosmopedia textbook headings ("Chapter 3: ...", "1.2 Overview ...", title-case lines)
    dropped (is_heading);
  - exact duplicates are kept once.
Text: curly quotes/ellipses become ASCII; em/en dashes, spaced hyphens and "--" become commas (number ranges keep "-"); markdown (#, **, bullets, backticks) is removed. Each line becomes
a message; a line over 400 characters is split at sentence ends (a sentence over 700 drops the item).

Packing: SmolTalk chats 12 to a session with rotating speaker-slot pairs (like lm_public_corpus; a turn's first
message replies to the other person, later lines of the same turn don't). Cosmopedia: 3 documents to a session,
each one speaker (rotating slots). SmolTalk is included twice (two shuffles) so chat is ~40% of the text instead
of ~25%. Sessions are shuffled together; channel "public", year 2025; val = 1 in 200.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_synthetic_corpus.py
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

RAW = Path("cache/tomcat_lm/public/synthetic/raw")
OUT = Path("cache/tomcat_lm/public/synthetic/corpus")
SERVER = Path("cache/tomcat_lm/corpus_v2")
# Code, long-document summaries/long context, and "rewrite/edit this / write it under N words" tasks (pure assistant work).
SKIP_SOURCES = {"self-oss-instruct", "longalign", "smol-summarize-20k", "smol-summarize-5k", "smollm-rewrite-30k",
                "explore-instruct-rewrite", "smol-contraints"}
LINE_CHARS, MAX_SENTENCE = 400, 700
ASCII = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": " - ",
                       "…": "...", " ": " ", "•": "-"})
# Em dashes are an AI-prose habit (AJ: get rid of them). Number ranges keep a plain hyphen; any other em/en dash,
# spaced hyphen or "--" becomes a comma. Bullets ("- item" at a line start) are left for MARKDOWN_LEAD.
DIGIT_DASH = re.compile(r"(?<=\d)[ \t]*(?:[–—]|-{1,2})[ \t]*(?=\d)")
DASH = re.compile(r"[ \t]*[–—][ \t]*|(?<=\S)[ \t]+-{1,2}[ \t]+|(?<=\w)--(?=\w)")
# A comma before a quote mark is kept ('"Hi," she said', 'He said, "hi"'); until 2026-11-21 it was removed, which
# broke dialogue punctuation in the synthetic corpus built 2026-11-20. A dash cut off before a closing quote
# ('going to-" she') leaves 'to, "', which becomes 'to," she'.
COMMA_FIX = ((re.compile(r",[ \t]*,"), ","), (re.compile(r",[ \t]*([.!?;:)])"), r"\1"),
             (re.compile(r",[ \t]+\"(?=[ \t]|$)", re.M), ",\""),
             (re.compile(r"\([ \t]*,[ \t]*"), "("), (re.compile(r"(?m)^[ \t]*,[ \t]*"), ""))


def undash(text):
    text = DASH.sub(", ", DIGIT_DASH.sub("-", text))
    for rx, rep in COMMA_FIX:
        text = rx.sub(rep, text)
    return text


BAD = re.compile(r"```|`[^`\n]{25,}`|\\\(|\\\[|\$\$|\\frac|\\begin|\\sum|\\int|\|\s*:?-{3,}|</?[a-z]+[ >]|#include"
                 r"|^\s*(?:def|import|class|public static) |=>|\{\s*$", re.I | re.M)
AI_TALK = re.compile(r"\b(?:as an ai|an ai(?: language)? model|ai assistant|language model|i'?m an ai|i am an ai"
                     r"|i'?m just an ai|i don'?t have personal (?:experiences|opinions|feelings|preferences)"
                     r"|i (?:can ?not|can't) browse|my training data|my knowledge cutoff|openai|chatgpt)\b", re.I)
SEXUAL = re.compile(r"\b(?:femboys?|horny|nudes?|porn\w*|sex|sexy|sexual\w*|sext\w*|dicks?|cocks?|pussy|boobs?|tits"
                    r"|titties|cum|cumming|nsfw|onlyfans|kinky|kinks?|fetish\w*|goon\w*|edging|bdsm|hentai"
                    r"|step-?(?:sis|bro|mom)|rizz\w*|gyatt|blowjobs?|handjobs?|bj|hookups?|smash or pass"
                    r"|make out|making out|kiss me|(?:wanna|want to|let me|lets|let's|gonna) fuck"
                    r"|suck (?:my|your|ur)|e-?girls?|feet pics|pp|erotic\w*|orgasm\w*|intercourse|seduc\w*)\b", re.I)
SENTENCE = re.compile(r"(?<=[.!?])\s+")
MARKDOWN_LEAD = re.compile(r"^\s*(?:#{1,6}\s*|[-*+]\s+|>\s*)")
# Assistant filler: a sentence containing one of these is removed (AJ: not "ChatGPT levels of assistant").
FLUFF = re.compile(r"\b(?:great|good|excellent|interesting|fantastic) question\b|^(?:certainly|absolutely|of course|sure thing"
                   r"|sure|great|excellent|wonderful|fantastic)\s*[!,.]|\b(?:happy|glad) to help\b|\bi'?d be (?:happy|glad|delighted) to\b"
                   r"|\bhope (?:this|that) helps\b|\blet me know if\b|\bfeel free to\b|\bdon'?t hesitate to\b"
                   r"|\bhere'?s (?:a|an|the) (?:revised|rewritten|edited|improved|suggested)\b|\bembark\w*|\bdelv\w*|\btapestry\b"
                   r"|\bjourney (?:through|into)\b|\blet'?s (?:explore|dive)\b|\bdiv(?:e|ing) (?:deep(?:er)? )?into|\bin today'?s (?:\w+ )?(?:age|era)\b\b|\bfascinating world\b"
                   r"|\bin today'?s (?:fast-paced|ever-\w+|digital|modern) world\b|\bwhether you'?re a\b|\bstay tuned\b"
                   r"|\bi hope you (?:enjoyed|found)\b|\bhappy (?:learning|reading|exploring)\b"
                   # second pass (AJ: "any other ai-isms"): content-free teacher/assistant framing
                   r"|\btestament to\b|\bhave you ever (?:wondered|stopped to think)\b|\bpicture this\b|\bimagine a world\b"
                   r"|\bin this (?:section|unit|chapter|course unit|lesson|article|blog post|post|guide)\b|\bby the end of this\b"
                   r"|\blet'?s take a (?:closer |deeper )?look\b|\bwithout further ado\b|\bbuckle up\b|\bget ready to\b"
                   r"|\bthe (?:fascinating|exciting|captivating|intriguing) (?:world|realm|field|topic)\b|\bbeacon of\b"
                   r"|\bin the ever-\w+\b|\bnavigat\w+ the (?:complexities|intricacies|challenges)\b"
                   # third pass, from Wikipedia "Signs of AI writing" (WikiProject AI Cleanup) and Kobak et al. 2025
                   # ("excess vocabulary"): legacy/significance puffery and "it's not just X, it's Y"
                   r"|\bindelible mark\b|\b(?:evolving|ever-changing) landscape\b|\bleft an? (?:lasting|enduring) (?:mark|legacy|impact)\b"
                   r"|\bsetting the stage for\b|\bkey turning point\b|\bstands? the test of time\b"
                   r"|\b(?:it'?s|it is|this is|that'?s|isn'?t|is not|aren'?t|are not) (?:not )?(?:just|merely|simply) (?:about )?[^.!?]{1,80},"
                   r"\s*(?:it'?s|it is|but|they'?re|this is)\b", re.I)
# Leads cut from the start of a sentence (the rest is kept): summary words and essay connectors.
SUMMARY_LEAD = re.compile(r"^(?:in conclusion|in summary|to sum up|overall|ultimately|to summarize|in essence|furthermore"
                          r"|moreover|additionally|consequently|remember|notably|importantly|indeed|essentially"
                          r"|at its core|despite these challenges|in today'?s world|in many ways|that being said|with that said),\s*", re.I)
# Trailing "-ing" analysis clauses (", highlighting the importance of ...") are cut to the sentence end.
TRAILING_ING = re.compile(r",\s*(?:highlighting|underscoring|emphasizing|showcasing|symbolizing|reflecting|cementing|solidifying"
                          r"|demonstrating|illustrating) (?:the|its|their|his|her|a|an|how|that|our|this|both)\b[^.!?]*", re.I)
HEADING_PREFIX = re.compile(r"^(?:chapter|section|unit|lesson|part|module|activity|exercise)\s+[\dIVX]+\b|^\d+(?:\.\d+)+\.?\s"
                            r"|^[A-H]\.\s+[A-Z]")
SMALL_WORDS = {"a", "an", "the", "and", "or", "of", "in", "on", "to", "for", "with", "at", "by", "from", "vs", "as", "into"}


def is_heading(line):
    """Textbook-style headings ("Chapter 3: ...", "1.2 Overview of ...", "Understanding Induction Cooking:")."""
    if line[-1:] in '.!?"\'':
        return False
    if HEADING_PREFIX.match(line):
        return True
    words = [w for w in re.findall(r"[A-Za-z][\w'-]*", line) if w.lower() not in SMALL_WORDS]
    return 1 <= len(words) <= 14 and sum(w[0].isupper() for w in words) >= 0.75 * len(words) and (
        len(words) >= 2 or line.endswith(":"))
IMPORTANT_THAT = re.compile(r"\bit(?:'s| is) (?:also )?(?:important|essential|crucial|vital|worth) (?:noting|mentioning"
                            r"|to (?:note|remember|mention|understand|recognize|keep in mind|consider|point out))(?: that)?,?\s*", re.I)
# Word swaps: AI-favourite words -> plain ones (same meaning). Case of the first letter is kept.
SWAPS = [(re.compile(rx, re.I), rep) for rx, rep in (
    (r"\ba (?:vital|crucial|pivotal|key|significant) role\b", "a big role"),
    (r"\ba (?:crucial|pivotal|paramount)\b", "an important"), (r"\b(?:crucial|pivotal|paramount)\b", "important"),
    (r"\butiliz(?:e|ing)\b", "use"), (r"\butilizes\b", "uses"), (r"\butilized\b", "used"), (r"\butilization\b", "use"),
    (r"\bleverag(?:e|ing)\b(?= (?:the|their|your|our|its|this|these|his|her|AI|data|technology))", "use"),
    (r"\benhance\b", "improve"), (r"\benhances\b", "improves"), (r"\benhanced\b", "improved"),
    (r"\benhancing\b", "improving"), (r"\benhancement\b", "improvement"),
    (r"\bshowcase\b", "show"), (r"\bshowcases\b", "shows"), (r"\bshowcased\b", "showed"), (r"\bshowcasing\b", "showing"),
    # foster as a verb -> encourage; kept for foster care / a foster home / foster kittens etc.
    (r"(?<!\ba )(?<!\bthe )(?<!\bin )\bfoster(?!s?\b (?:care|parents?|homes?|famil(?:y|ies)|child(?:ren)?|kids?|mom|dad"
     r"|mothers?|fathers?|dogs?|cats?|kittens?|pupp(?:y|ies)|pets?|animals?|system|programs?|carers?))\b", "encourage"),
    (r"(?<!\ba )(?<!\bthe )\bfosters\b(?! (?:care|homes?|kids?|kittens?|dogs?|cats?))", "encourages"),
    (r"\bfostered\b", "encouraged"),
    (r"\bfostering\b(?! (?:kittens?|pupp(?:y|ies)|dogs?|cats?|animals?|pets?|kids?|child(?:ren)?))", "encouraging"),
    (r"\bharness(?:es|ed|ing)? the power of\b", "use"), (r"\ba (?:myriad|plethora) of\b", "lots of"), (r"\bmyriad\b", "many"),
    (r"\bintricate\b", "complex"), (r"\bintricacies\b", "details"), (r"\bnuanced\b", "subtle"), (r"\brobust\b", "strong"),
    (r"\bseamless\b", "smooth"), (r"\bseamlessly\b", "smoothly"), (r"\btransformative\b", "life-changing"),
    (r"\bcomprehensive\b", "full"), (r"\bresonates with\b", "connects with"), (r"\bresonate with\b", "connect with"),
    (r"\bvibrant\b", "lively"), (r"\bbustling\b", "busy"), (r"\brealm\b", "area"), (r"\brealms\b", "areas"),
    (r"\bunderscores\b", "shows"), (r"\bunderscore\b", "show"), (r"\bunderscored\b", "showed"),
    (r"\bcaptivating\b", "interesting"), (r"\bfascinating\b", "interesting"), (r"\bunwavering\b", "steady"),
    (r"\bgame[- ]changer\b", "big deal"), (r"\bcutting-edge\b", "new"), (r"\bdeeper understanding\b", "better understanding"),
    (r"\bvaluable insights?\b", "useful info"), (r"\bthus,", "so,"), (r"\bhence,", "so,"),
    # third pass (Wikipedia "Signs of AI writing" vocabulary and copula avoidance; Kobak et al. excess words)
    (r"\bserves as\b", "is"), (r"\bserve as\b", "are"), (r"\bstands as\b", "is"), (r"\bstand as\b", "are"),
    (r"\bboasts\b(?! about)", "has"), (r"\bboast\b(?= (?:a|an|the|over|more|some|many)\b)", "have"),
    (r"\bbolster\b", "boost"), (r"\bbolsters\b", "boosts"), (r"\bbolstered\b", "boosted"), (r"\bbolstering\b", "boosting"),
    (r"\bgarner\b", "get"), (r"\bgarners\b", "gets"), (r"\bgarnered\b", "got"), (r"\bgarnering\b", "getting"),
    (r"\benduring\b", "lasting"), (r"\binterplay\b", "mix"), (r"\bmeticulous\b", "careful"),
    (r"\bmeticulously\b", "carefully"), (r"\baligns with\b", "fits with"), (r"\balign with\b", "fit with"),
    (r"\bmultifaceted\b", "complex"), (r"\bplays an? (?:important|big|key|major) part\b", "matters"),
    (r"\bembark(?:s|ed|ing)? on\b", "start"), (r"\bendeavou?rs?\b", "efforts"))]


def match_case(rep, found):
    return rep[:1].upper() + rep[1:] if found[:1].isupper() else rep


def defluff(line, counts):
    kept = []
    for sentence in SENTENCE.split(line):
        if FLUFF.search(sentence):
            counts["fluff_sentences_removed"] += 1
            continue
        lead = SUMMARY_LEAD.match(sentence)
        if lead:
            rest = sentence[lead.end():]
            sentence = rest[:1].upper() + rest[1:]
            counts["summary_leads_removed"] += 1
        sentence, n = IMPORTANT_THAT.subn("", sentence)
        if n:
            counts["important_to_note_removed"] += n
            sentence = sentence[:1].upper() + sentence[1:]
        sentence, n = TRAILING_ING.subn("", sentence)
        counts["trailing_ing_cut"] += n
        for rx, rep in SWAPS:
            sentence, n = rx.subn(lambda m, rep=rep: match_case(rep, m.group(0)), sentence)
            counts["words_swapped"] += n
        if sentence.strip():
            kept.append(sentence)
    return " ".join(kept)


class Cleaner:
    def __init__(self):
        from lm_build_corpus import clean
        from lm_heavyfacts_retrain import Scrubber
        self.clean, self.scrub, self.counts = clean, Scrubber(), collections.Counter()

    def lines(self, text, headings=False):
        """The item's text as message lines, or a drop reason (str)."""
        text = undash(text).translate(ASCII).strip()
        if not text:
            return "empty"
        if BAD.search(text):
            return "code_math_table"
        if sum(ord(c) > 127 for c in text) > 0.02 * len(text):
            return "non_ascii"
        if AI_TALK.search(text):
            return "ai_talk"
        if self.scrub.slurs.search(text):
            return "slur"
        if SEXUAL.search(text):
            return "sexual"
        out = []
        for raw in text.split("\n"):
            line = MARKDOWN_LEAD.sub("", raw).replace("**", "").replace("__", "").replace("`", "").strip()
            if headings and line and is_heading(line):
                self.counts["headings_dropped"] += 1
                continue
            line = self.clean(self.scrub.text(defluff(line, self.counts)), set(), self.counts)
            if not line:
                continue
            if len(line) <= LINE_CHARS:
                out.append(line)
                continue
            chunk = ""
            for sentence in SENTENCE.split(line):
                if len(sentence) > MAX_SENTENCE:
                    return "long_sentence"
                if chunk and len(chunk) + 1 + len(sentence) > LINE_CHARS:
                    out.append(chunk)
                    chunk = sentence
                else:
                    chunk = f"{chunk} {sentence}" if chunk else sentence
            if chunk:
                out.append(chunk)
        return out or "empty"


def convert(job):
    """One parquet row group -> (kind, items, counts). A chat item is a list of turns (each a list of lines)."""
    import pyarrow.parquet as pq
    kind, path, group = job
    cleaner, counts, items = Cleaner(), collections.Counter(), []
    pf = pq.ParquetFile(path)
    if kind == "chat":
        for row in pf.read_row_group(group, columns=["messages", "source"]).to_pylist():
            counts["chat_rows"] += 1
            if row["source"] in SKIP_SOURCES:
                counts["chat_skipped_source"] += 1
                continue
            turns = [m for m in row["messages"] if m["role"] in ("user", "assistant")]
            roles = [m["role"] for m in turns]
            if len(turns) < 2 or any(a == b for a, b in zip(roles, roles[1:])):
                counts["chat_bad_format"] += 1
                continue
            chat = []
            for m in turns:
                lines = cleaner.lines(m["content"])
                if isinstance(lines, str):
                    counts[f"chat_{lines}"] += 1
                    chat = None
                    break
                chat.append(lines)
            if chat:
                items.append(chat)
    else:
        for text in pf.read_row_group(group, columns=["text"]).column("text").to_pylist():
            counts["doc_rows"] += 1
            lines = cleaner.lines(text, headings=True)
            if isinstance(lines, str):
                counts[f"doc_{lines}"] += 1
                continue
            items.append(lines)
    counts["names_replaced"] += cleaner.scrub.counts["names_replaced"]
    counts.update(cleaner.counts)
    return kind, items, counts


def chat_messages(chats, k):
    a, b = 2 * (k % 4) + 1, 2 * (k % 4) + 2
    msgs = []
    for i, turn in enumerate(chats):
        me, other = (a, b) if i % 2 == 0 else (b, a)
        for j, text in enumerate(turn):
            msgs.append({"s": me, "text": text, **({"re": other} if i and not j else {})})
    return msgs


def session_messages(kind, group, kept, n):
    """Messages for one session: a group of item indices (built at write time to keep memory down)."""
    if kind == "chat":
        return [m for k, i in enumerate(group) for m in chat_messages(kept["chat"][i], k)]
    return [{"s": (n + k) % 8 + 1, "text": t} for k, i in enumerate(group) for t in kept["doc"][i]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chats-per-session", type=int, default=12)
    ap.add_argument("--docs-per-session", type=int, default=3)
    ap.add_argument("--chat-copies", type=int, default=2, help="times SmolTalk is included (separate shuffles)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    import pyarrow.parquet as pq

    jobs = []
    for kind, pattern in (("chat", "smol-smoltalk/data/train-*.parquet"), ("doc", "smollm-corpus/cosmopedia-v2/*.parquet")):
        for path in sorted(RAW.glob(pattern)):
            jobs += [(kind, str(path), g) for g in range(pq.ParquetFile(path).metadata.num_row_groups)]
    counts, kept, seen = collections.Counter(), {"chat": [], "doc": []}, set()
    with mp.Pool(args.workers) as pool:
        for i, (kind, items, c) in enumerate(pool.imap(convert, jobs, chunksize=4)):
            counts.update(c)
            for item in items:
                key = hashlib.sha1(json.dumps(item, ensure_ascii=False).encode("utf-8")).digest()
                if key in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(key)
                kept[kind].append(item)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"row group {i + 1}/{len(jobs)}: {len(kept['chat']):,} chats, {len(kept['doc']):,} docs kept",
                      flush=True)
    rng = random.Random(args.seed)
    groups = []
    for kind, copies, size in (("chat", args.chat_copies, args.chats_per_session), ("doc", 1, args.docs_per_session)):
        for _ in range(copies):
            order = list(range(len(kept[kind])))
            rng.shuffle(order)
            groups += [(kind, order[at:at + size]) for at in range(0, len(order), size)]
    rng.shuffle(groups)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    start, stats = dt.date(2025, 1, 1), collections.Counter()
    with (out / "sessions.jsonl").open("w", encoding="utf-8") as fh:
        for n, (kind, group) in enumerate(groups):
            msgs = session_messages(kind, group, kept, n)
            sid = f"synthetic_{n}"
            split = "val" if int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16) % 200 == 0 else "train"
            day = (start + dt.timedelta(days=n % 365)).isoformat()
            fh.write(json.dumps({"id": sid, "split": split, "channel": "public", "year": 2025, "day": day,
                                 "cats": [], "msgs": msgs}, ensure_ascii=False) + "\n")
            stats[f"{split}_sessions"] += 1
            stats[f"{split}_messages"] += len(msgs)
            stats[f"{kind}_characters"] += sum(len(m["text"]) for m in msgs)
    (out / "cat_lines_train.jsonl").write_text("", encoding="utf-8")
    shutil.copyfile(SERVER / "cat_quiz.jsonl", out / "cat_quiz.jsonl")
    summary = {"chats_kept": len(kept["chat"]), "docs_kept": len(kept["doc"]), **stats, "dropped": dict(counts)}
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
