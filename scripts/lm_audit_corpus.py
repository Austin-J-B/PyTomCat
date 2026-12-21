"""Audit the TRAIN split of the TomCat LM corpus (read-only, stdlib only).

Measures what scripts/lm_build_corpus.py leaves in cache/tomcat_lm/corpus after
its clean() / session / cat-tagging steps. Writes
cache/tomcat_lm/analysis/corpus_audit.json and prints summary tables.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_audit_corpus.py

Passes over the data:
  1. corpus/sessions.jsonl (train): size, lengths, repeats, commands, noise, cat tags
  2. corpus/sessions.jsonl (train): capitalisation of the 40 most common cat names
  3. corpus_with_reply_ids/sessions.jsonl (train) + raw export: bot-author join and
     speaker-slot collision check
"""
from __future__ import annotations

import collections
import json
import random
import re
import time
import unicodedata
from pathlib import Path

CORPUS = Path("cache/tomcat_lm/corpus/sessions.jsonl")
PROVENANCE = Path("cache/tomcat_lm/corpus_with_reply_ids/sessions.jsonl")
EXPORT = Path("cache/tomcat_lm/discord_export/channels")
OUT_DIR = Path("cache/tomcat_lm/analysis")
OUT = OUT_DIR / "corpus_audit.json"
SPLIT = "train"
SAMPLE = 20000
SLOTS = 8          # lm_build_corpus.py: len(slots) % SLOTS + 1
TOP_CATS = 40

# Same contact-detail patterns as lm_build_corpus.clean().
PHONE = re.compile(r"(?<![\w$.])(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?![\w.])")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
ADDRESS = re.compile(r"\b\d{3,5}\s+(?:[NSEW]\.?\s+)?[A-Za-z]+(?:\s+[A-Za-z]+)?\s+"
                     r"(?:street|st|avenue|ave|blvd|boulevard|drive|dr|road|rd|lane|ln|court|ct|pkwy|parkway|circle|cir|trail|trl)\b\.?",
                     re.I)

CMD = re.compile(r"^[@!/\s]*(?:@user\s*)?tom\s?cat\b")   # tomcat / tom cat, after @ ! / space or a mention
PREFIX = re.compile(r"^([!/.?])([a-z][a-z0-9_'-]*)")       # other bot-style prefix + first word
URL_PH = "<url>"
MENTION_PH = re.compile(r"@user|#channel")
EMOJI_PH = re.compile(r":\w+:|<xemoji>")                   # custom emoji placeholders from clean()
NONASCII = re.compile(r"[^\x00-\x7f]")
LETTER = re.compile(r"[^\W\d_]")
RUN6 = re.compile(r"(\S)\1{5,}")
DIGITS7 = re.compile(r"(?<!\d)\d{7,}(?!\d)")

WORD_BUCKETS = ["0 (attachment only)", "1", "2-3", "4-8", "9-20", "21-50", "51+"]
SESS_BUCKETS = ["1", "2-3", "4-10", "11-30", "31-100", "100+"]


def word_bucket(n: int) -> str:
    if n == 0:
        return WORD_BUCKETS[0]
    for limit, label in ((1, "1"), (3, "2-3"), (8, "4-8"), (20, "9-20"), (50, "21-50")):
        if n <= limit:
            return label
    return "51+"


def sess_bucket(n: int) -> str:
    for limit, label in ((1, "1"), (3, "2-3"), (10, "4-10"), (30, "11-30"), (100, "31-100")):
        if n <= limit:
            return label
    return "100+"


def is_emoji_char(c: str) -> bool:
    o = ord(c)
    if 0x1F000 <= o <= 0x1FAFF or 0x2600 <= o <= 0x27BF or 0x2B00 <= o <= 0x2BFF:
        return True
    if 0x1F1E6 <= o <= 0x1F1FF or o in (0x200D, 0x20E3, 0xFE0F) or 0xE0020 <= o <= 0xE007F:
        return True
    return o > 127 and unicodedata.category(c) in ("So", "Sk")


def emoji_only(t: str) -> bool:
    has = bool(EMOJI_PH.search(t)) or any(is_emoji_char(c) for c in t)
    if not has:
        return False
    rest = EMOJI_PH.sub("", t)
    return all(c.isspace() or is_emoji_char(c) for c in rest)


def pct(a: float, b: float) -> float | None:
    return round(100.0 * a / b, 3) if b else None


def show(title: str, headers: list[str], rows: list[list]) -> None:
    print(f"\n== {title}")
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h))
              for i, h in enumerate(headers)]
    print("  " + "  ".join(str(h).ljust(w) for h, w in zip(headers, widths)))
    for r in rows:
        print("  " + "  ".join(str(v).ljust(w) for v, w in zip(r, widths)))


def pass1() -> dict:
    sessions = msgs = words = chars = empty = 0
    year_msgs: collections.Counter = collections.Counter()
    year_words: collections.Counter = collections.Counter()
    year_chans: dict[int, set] = collections.defaultdict(set)
    chan_words: collections.Counter = collections.Counter()
    chan_msgs: collections.Counter = collections.Counter()
    wb: collections.Counter = collections.Counter()
    sb: collections.Counter = collections.Counter()
    sb_words: collections.Counter = collections.Counter()
    norm_count: collections.Counter = collections.Counter()
    orig: dict[str, str] = {}
    near = 0
    cat_sessions: collections.Counter = collections.Counter()
    supported: collections.Counter = collections.Counter()
    sessions_with_cat = 0
    tom = 0
    prefix_cnt: collections.Counter = collections.Counter()
    prefix_words: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    url_only = mention_only = emoji_msgs = 0
    nonascii = upper = run6 = digits7 = phone = email = address = 0
    total_chars_nonascii = 0

    with CORPUS.open(encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            if s["split"] != SPLIT:
                continue
            sessions += 1
            n_msgs = len(s["msgs"])
            sb_key = sess_bucket(n_msgs)
            sb[sb_key] += 1
            msgs += n_msgs
            s_words = 0
            last: dict[int, str] = {}
            for m in s["msgs"]:
                t = m["text"]
                w = len(t.split())
                wb[word_bucket(w)] += 1
                s_words += w
                chars += len(t)
                if not t.strip():
                    empty += 1
                    continue
                norm = " ".join(t.casefold().split())
                norm_count[norm] += 1
                orig.setdefault(norm, t)
                if last.get(m["s"]) == norm:
                    near += 1
                last[m["s"]] = norm
                low = t.casefold()
                if CMD.match(low):
                    tom += 1
                else:
                    pm = PREFIX.match(low)
                    if pm:
                        prefix_cnt[pm.group(1)] += 1
                        prefix_words[pm.group(1)][pm.group(2)] += 1
                if URL_PH in t and not t.replace(URL_PH, "").strip():
                    url_only += 1
                if MENTION_PH.search(t) and not MENTION_PH.sub("", t).strip():
                    mention_only += 1
                if emoji_only(t):
                    emoji_msgs += 1
                if NONASCII.search(t) and any(unicodedata.category(c).startswith("L")
                                              for c in NONASCII.findall(t)):
                    nonascii += 1
                letters = LETTER.findall(t)
                if len(letters) >= 4 and sum(c.isupper() for c in letters) >= 0.8 * len(letters):
                    upper += 1
                if RUN6.search(t):
                    run6 += 1
                if DIGITS7.search(t):
                    digits7 += 1
                if PHONE.search(t):
                    phone += 1
                if EMAIL.search(t):
                    email += 1
                if ADDRESS.search(t):
                    address += 1
            words += s_words
            sb_words[sb_key] += s_words
            year = s["year"]
            year_msgs[year] += n_msgs
            year_words[year] += s_words
            year_chans[year].add(s["channel"])
            chan_words[s["channel"]] += s_words
            chan_msgs[s["channel"]] += n_msgs

            cats = s.get("cats") or []
            if cats:
                sessions_with_cat += 1
            photo_names = {c for m in s["msgs"] for c in m.get("photo", [])}
            for c in cats:
                cat_sessions[c] += 1
                if c in photo_names or len(cats) >= 2:
                    supported[c] += 1

    return {
        "sessions": sessions, "messages": msgs, "words": words, "characters": chars,
        "empty": empty, "year_msgs": year_msgs, "year_words": year_words, "year_chans": year_chans,
        "chan_words": chan_words, "chan_msgs": chan_msgs, "wb": wb, "sb": sb, "sb_words": sb_words,
        "norm_count": norm_count, "orig": orig, "near": near,
        "cat_sessions": cat_sessions, "supported": supported, "sessions_with_cat": sessions_with_cat,
        "tom": tom, "prefix_cnt": prefix_cnt, "prefix_words": prefix_words,
        "url_only": url_only, "mention_only": mention_only, "emoji_msgs": emoji_msgs,
        "nonascii": nonascii, "upper": upper, "run6": run6, "digits7": digits7,
        "phone": phone, "email": email, "address": address,
    }


def pass2(top: list[str]) -> tuple[collections.Counter, collections.Counter, collections.Counter]:
    name_re = re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(top, key=len, reverse=True))
                         + r")\b", re.I)
    occ: collections.Counter = collections.Counter()
    cap_mid: collections.Counter = collections.Counter()
    cap_start: collections.Counter = collections.Counter()
    with CORPUS.open(encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            if s["split"] != SPLIT:
                continue
            for m in s["msgs"]:
                t = m["text"]
                if not t:
                    continue
                for mt in name_re.finditer(t):
                    key = mt.group(1).casefold()
                    occ[key] += 1
                    prefix = t[:mt.start()].rstrip()
                    at_start = (not prefix) or prefix[-1] in ".!?\n"
                    if mt.group(1)[0].isupper():
                        if at_start:
                            cap_start[key] += 1
                        else:
                            cap_mid[key] += 1
    return occ, cap_mid, cap_start


def pass3() -> dict:
    sessions: list[list[tuple[str, int]]] = []
    ids: list[str] = []
    msgs = 0
    with PROVENANCE.open(encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            if s["split"] != SPLIT:
                continue
            rows = [(m["source_id"], m["s"]) for m in s["msgs"]]
            sessions.append(rows)
            ids.extend(r[0] for r in rows)
            msgs += len(rows)
    need = set(ids)
    info: dict[str, tuple[str, bool]] = {}
    raw_total = 0
    for path in sorted(EXPORT.glob("*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                raw_total += 1
                m = json.loads(line)
                if m["id"] in need:
                    info[m["id"]] = (m["author_id"], bool(m["author_bot"]))
    found = len(info)
    bot_full = sum(1 for i in ids if i in info and info[i][1])
    rng = random.Random(0)
    sample = rng.sample(ids, min(SAMPLE, len(ids)))
    bot_sample = sum(1 for i in sample if i in info and info[i][1])
    missing_sample = sum(1 for i in sample if i not in info)

    gt8 = 0
    collided = 0
    max_authors = 0
    authors_hist: collections.Counter = collections.Counter()
    for rows in sessions:
        slot_auth: dict[int, set] = collections.defaultdict(set)
        all_auth = set()
        for sid, slot in rows:
            a = info.get(sid, (None, False))[0]
            slot_auth[slot].add(a)
            all_auth.add(a)
        n = len(all_auth)
        max_authors = max(max_authors, n)
        authors_hist[min(n, 12)] += 1
        if n > SLOTS:
            gt8 += 1
        for sid, slot in rows:
            if len(slot_auth[slot]) > 1:
                collided += 1
    return {
        "provenance_sessions": len(sessions), "provenance_messages": msgs,
        "raw_messages_scanned": raw_total, "ids_found_in_raw": found,
        "bot_authored_full_join": bot_full, "bot_authored_sample": bot_sample,
        "sample_size": len(sample), "sample_missing_from_raw": missing_sample,
        "sessions_over_8_speakers": gt8, "max_speakers_in_session": max_authors,
        "messages_sharing_slot_with_other_person": collided,
        "speakers_per_session_hist": {str(k): v for k, v in sorted(authors_hist.items())},
    }


def main() -> None:
    t0 = time.time()
    p1 = pass1()
    print(f"pass 1 done {time.time() - t0:.0f}s")
    top = [c for c, _ in p1["cat_sessions"].most_common(TOP_CATS)]
    occ, cap_mid, cap_start = pass2(top)
    print(f"pass 2 done {time.time() - t0:.0f}s")
    p3 = pass3()
    print(f"pass 3 done {time.time() - t0:.0f}s")

    S, M = p1["sessions"], p1["messages"]
    W = p1["words"]
    nm = p1["norm_count"]
    orig = p1["orig"]

    # Section 1
    years = sorted(p1["year_msgs"])
    per_year = {str(y): {"messages": p1["year_msgs"][y], "words": p1["year_words"][y],
                         "distinct_channels": len(p1["year_chans"][y])} for y in years}
    top_ch = p1["chan_words"].most_common(15)
    size = {
        "sessions": S, "messages": M, "words": W, "characters": p1["characters"],
        "empty_text_messages": p1["empty"], "empty_text_share_pct": pct(p1["empty"], M),
        "per_year": per_year,
        "top15_channels_by_words": [{"channel": c, "words": w, "messages": p1["chan_msgs"][c],
                                     "word_share_pct": pct(w, W)} for c, w in top_ch],
    }

    # Section 2
    wb = {k: {"messages": p1["wb"][k], "share_pct": pct(p1["wb"][k], M)} for k in WORD_BUCKETS}
    sb = {k: {"sessions": p1["sb"][k], "share_pct": pct(p1["sb"][k], S),
              "words_share_pct": pct(p1["sb_words"][k], W)} for k in SESS_BUCKETS}
    length = {"words_per_message": wb, "messages_per_session": sb}

    # Section 3
    ge ={k: sum(c for c in nm.values() if c >= k) for k in (2, 10, 100)}
    word_rep10 = sum(c * len(t.split()) for t, c in nm.items() if c >= 10)
    long_rep = [(c, t) for t, c in nm.items() if c >= 3 and len(t.split()) >= 6]
    top_long = sorted(((c, t) for t, c in nm.items() if len(t.split()) >= 6),
                      key=lambda x: -x[0])[:25]
    top_all = sorted(((c, t) for t, c in nm.items()), key=lambda x: -x[0])[:25]
    repeats = {
        "denominator_messages": M,
        "share_msgs_text_occurs_ge2_pct": pct(ge[2], M),
        "share_msgs_text_occurs_ge10_pct": pct(ge[10], M),
        "share_msgs_text_occurs_ge100_pct": pct(ge[100], M),
        "share_words_in_texts_occurring_ge10_pct": pct(word_rep10, W),
        "texts_ge6_words_repeating_ge3": {"distinct_texts": len(long_rep),
                                          "messages_covered": sum(c for c, _ in long_rep)},
        "top25_texts_ge6_words": [{"count": c, "first60": orig[t][:60]} for c, t in top_long],
        "top25_texts_overall": [{"count": c, "text30": orig[t][:30]} for c, t in top_all],
    }

    # Section 4
    near = {"messages_identical_to_same_speaker_previous_msg_in_session": p1["near"],
            "share_pct": pct(p1["near"], M)}

    # Section 5
    prefix_out = {}
    for ch in ("!", "/", ".", "?"):
        prefix_out[ch] = {"messages": p1["prefix_cnt"][ch], "share_pct": pct(p1["prefix_cnt"][ch], M),
                          "top15_first_words": p1["prefix_words"][ch].most_common(15)}
    bot = {
        "author_bot_join": p3,
        "tomcat_commands": {"messages": p1["tom"], "share_pct": pct(p1["tom"], M)},
        "other_prefixes": prefix_out,
        "placeholder_only": {
            "url_only": {"messages": p1["url_only"], "share_pct": pct(p1["url_only"], M)},
            "mention_only": {"messages": p1["mention_only"], "share_pct": pct(p1["mention_only"], M)},
            "emoji_only": {"messages": p1["emoji_msgs"], "share_pct": pct(p1["emoji_msgs"], M)},
        },
    }

    # Section 6
    cat_rows = []
    for c in top:
        n = p1["cat_sessions"][c]
        sup = p1["supported"][c]
        o = occ.get(c, 0)
        cat_rows.append({
            "name": c, "sessions": n, "supported_sessions": sup,
            "supported_share_pct": pct(sup, n),
            "text_occurrences": o,
            "capitalised_mid_sentence_share_pct": pct(cap_mid.get(c, 0), o),
            "capitalised_sentence_start_share_pct": pct(cap_start.get(c, 0), o),
        })
    cats = {"sessions_with_at_least_one_cat": p1["sessions_with_cat"],
            "share_of_sessions_pct": pct(p1["sessions_with_cat"], S),
            "top40": cat_rows}

    # Section 7
    noise = {
        "nonascii_letter_messages": {"messages": p1["nonascii"], "share_pct": pct(p1["nonascii"], M)},
        "mostly_upper_4plus_letters": {"messages": p1["upper"], "share_pct": pct(p1["upper"], M)},
        "run_of_6plus_same_char": {"messages": p1["run6"], "share_pct": pct(p1["run6"], M)},
        "digit_run_7plus": {"messages": p1["digits7"], "share_pct": pct(p1["digits7"], M)},
        "leftover_phone_pattern": {"messages": p1["phone"], "share_pct": pct(p1["phone"], M)},
        "leftover_email_pattern": {"messages": p1["email"], "share_pct": pct(p1["email"], M)},
        "leftover_address_pattern": {"messages": p1["address"], "share_pct": pct(p1["address"], M)},
    }

    # Section 8
    drift = {str(y): {"messages": p1["year_msgs"][y], "words": p1["year_words"][y],
                      "distinct_channels": len(p1["year_chans"][y])} for y in range(2019, 2027)}

    result = {"split": SPLIT, "size": size, "length": length, "repeats": repeats,
              "near_repeats": near, "bot_and_commands": bot, "cat_tags": cats,
              "char_noise": noise, "per_year_drift": drift}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    # Printed summary (member text is limited to the two short repeat lists).
    show("1 size", ["sessions", "messages", "words", "chars", "empty msgs %"],
         [[S, M, W, p1["characters"], size["empty_text_share_pct"]]])
    show("1 per year", ["year", "messages", "words", "channels"],
         [[y, v["messages"], v["words"], v["distinct_channels"]] for y, v in per_year.items()])
    show("1 top 15 channels by words", ["channel", "words", "msgs", "word share %"],
         [[r["channel"], r["words"], r["messages"], r["word_share_pct"]]
          for r in size["top15_channels_by_words"]])
    show("2 words per message", ["bucket", "messages", "share %"],
         [[k, v["messages"], v["share_pct"]] for k, v in wb.items()])
    show("2 messages per session", ["bucket", "sessions", "share %", "word share %"],
         [[k, v["sessions"], v["share_pct"], v["words_share_pct"]] for k, v in sb.items()])
    show("3 repeats", ["metric", "value"], [
        ["msgs text occurs >=2 %", repeats["share_msgs_text_occurs_ge2_pct"]],
        ["msgs text occurs >=10 %", repeats["share_msgs_text_occurs_ge10_pct"]],
        ["msgs text occurs >=100 %", repeats["share_msgs_text_occurs_ge100_pct"]],
        ["words in texts occurring >=10 %", repeats["share_words_in_texts_occurring_ge10_pct"]],
        ["texts >=6 words repeating >=3 (distinct)", len(long_rep)],
        ["  messages covered", repeats["texts_ge6_words_repeating_ge3"]["messages_covered"]],
    ])
    show("3 top 25 texts >=6 words", ["count", "first 60 chars"],
         [[r["count"], r["first60"]] for r in repeats["top25_texts_ge6_words"]])
    show("3 top 25 texts overall", ["count", "text (30 chars)"],
         [[r["count"], r["text30"]] for r in repeats["top25_texts_overall"]])
    show("4 near repeats", ["metric", "value"],
         [["same speaker previous msg identical", near["messages_identical_to_same_speaker_previous_msg_in_session"]],
          ["share %", near["share_pct"]]])
    show("5 bot join", ["metric", "value"], [[k, v] for k, v in p3.items() if k != "speakers_per_session_hist"])
    show("5 tomcat commands", ["metric", "value"],
         [["tomcat/tom cat prefix msgs", bot["tomcat_commands"]["messages"]],
          ["share %", bot["tomcat_commands"]["share_pct"]]])
    for ch, v in prefix_out.items():
        show(f"5 prefix '{ch}' ({v['messages']} msgs, {v['share_pct']}%) top15 first words",
             ["word", "count"], [[w, c] for w, c in v["top15_first_words"]])
    show("5 placeholder-only", ["kind", "messages", "share %"],
         [[k, v["messages"], v["share_pct"]] for k, v in bot["placeholder_only"].items()])
    show("6 cat tags", ["sessions with >=1 cat", "share %"],
         [[cats["sessions_with_at_least_one_cat"], cats["share_of_sessions_pct"]]])
    show("6 top 40 cat names", ["name", "sessions", "supported %", "occ", "cap mid %", "cap start %"],
         [[r["name"], r["sessions"], r["supported_share_pct"], r["text_occurrences"],
           r["capitalised_mid_sentence_share_pct"], r["capitalised_sentence_start_share_pct"]]
          for r in cat_rows])
    show("7 char noise", ["metric", "messages", "share %"],
         [[k, v["messages"], v["share_pct"]] for k, v in noise.items()])
    show("8 drift", ["year", "messages", "words", "channels"],
         [[y, v["messages"], v["words"], v["distinct_channels"]] for y, v in drift.items()])
    print(f"\nwrote {OUT}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
