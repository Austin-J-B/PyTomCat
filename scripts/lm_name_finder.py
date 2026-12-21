"""Person-name lexicon for name masking and the name-leak audit (local research, 2026-11-24).

AJ: the bot greeted "hi" with a welcome line naming a real member; train names out of the text (pin 11 in
docs/research/tomcat_lm_pins.md). AJ: "the catabase has all our current cat names, and the megasheet has our discord
usernames and legal names ... this gives us a good standin". Sources:
- people: the membership megasheet CSV ("Full Name": first and last words; "Discord Username": the whole handle and
  its letter chunks of 3+ letters);
- cats: the tokenizer's protected cat names (from the Catabase); any person name that is also a cat name is
  dropped (cats keep their names);
- ambiguity: a name that is mostly written lowercase mid-sentence in the stage-0 English text (e.g. a first name
  that is also an everyday word), or that is common in public Discord chat (>= 30 per million words, e.g. "bruh"),
  is "ambiguous" and only counts when capitalized or right after a greeting/thanks word or @; never-seen or
  mostly-capitalized rare ones always count. Username pieces that are common words, or shorter than 4 letters,
  are dropped (they are words, not names).

Writes cache/tomcat_lm/names/name_lexicon.json (private: real names; cache/ is gitignored) and prints aggregate
counts only. Never prints a name.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_name_finder.py [MEGASHEET.csv]
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
MEGASHEET = Path.home() / "Downloads" / "CCC megasheet - Membership Application List.csv"
OUT = PRIVATE / "names" / "name_lexicon.json"
ENGLISH = PRIVATE / "public" / "stage0" / "corpus" / "sessions.jsonl"
ENGLISH_BYTES = 400_000_000
PUBLIC = PRIVATE / "public" / "corpus_clean" / "sessions.jsonl"
PUBLIC_BYTES = 300_000_000
COMMON_PER_MILLION = 30
GREETING = r"(?:hi|hey|hello|heyy+|hii+|yo|welcome|thanks|thank you|thx|ty|bye|congrats|congratulations|love you|ily|sorry|happy birthday|hbd|morning|night|gn|gm|@)"
WORD = re.compile(r"[A-Za-z][A-Za-z']*")


def chunks(handle: str) -> list[str]:
    parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", handle)
    return [p.lower() for p in parts if len(p) >= 3]


def read_people(path: Path) -> dict[str, set[str]]:
    rows = list(csv.reader(path.open(encoding="utf-8-sig", newline="")))
    head = next(i for i, r in enumerate(rows) if "Full Name" in r and "Discord Username" in r)
    col = {h: k for k, h in enumerate(rows[head])}
    kinds: dict[str, set[str]] = {}
    for r in rows[head + 1:]:
        full = r[col["Full Name"]].strip() if len(r) > col["Full Name"] else ""
        user = r[col["Discord Username"]].strip() if len(r) > col["Discord Username"] else ""
        words = [w.lower() for w in WORD.findall(full)]
        if words:
            kinds.setdefault(words[0], set()).add("first")
            if len(words) > 1:
                kinds.setdefault(words[-1], set()).add("last")
        handle = re.sub(r"#\d+$", "", user.lstrip("@")).strip()
        if handle:
            if len(handle) >= 3:
                kinds.setdefault(handle.lower(), set()).add("user")
            for c in chunks(handle):
                kinds.setdefault(c, set()).add("user_part")
    return {k: v for k, v in kinds.items() if len(k) >= 3}


def english_case_share(names: set[str]) -> dict[str, tuple[int, int]]:
    """(lowercase, capitalized) counts of each single-word name mid-sentence in the stage-0 English text."""
    single = {n for n in names if WORD.fullmatch(n)}
    low, cap = Counter(), Counter()
    read = 0
    with ENGLISH.open(encoding="utf-8") as f:
        for line in f:
            read += len(line)
            if read > ENGLISH_BYTES:
                break
            for m in json.loads(line)["msgs"]:
                for sentence in re.split(r"[.!?\n]+", m["text"]):
                    for k, w in enumerate(WORD.findall(sentence)):
                        if k == 0:
                            continue  # sentence start is capitalized anyway
                        lw = w.lower()
                        if lw in single:
                            (cap if w[0].isupper() else low)[lw] += 1
    return {n: (low[n], cap[n]) for n in single}


def public_per_million(names: set[str]) -> dict[str, float]:
    """Lowercase frequency of each name per million words of public Discord chat (cached in names/)."""
    cache = OUT.parent / "public_freq.json"
    data = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {"counts": {}}
    if not names <= set(data["counts"]):
        counts, total, read = Counter(), 0, 0
        with PUBLIC.open(encoding="utf-8") as f:
            for line in f:
                read += len(line)
                if read > PUBLIC_BYTES:
                    break
                for m in json.loads(line)["msgs"]:
                    ws = re.findall(r"[a-z][a-z']*", m["text"].lower())
                    total += len(ws)
                    counts.update(w for w in ws if w in names)
        data = {"total_words": total, "counts": {n: counts[n] for n in names}}
        OUT.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data), encoding="utf-8")
    return {n: data["counts"].get(n, 0) / data["total_words"] * 1e6 for n in names}


def main() -> None:
    sheet = Path(sys.argv[1]) if len(sys.argv) > 1 else MEGASHEET
    people = read_people(sheet)
    tok = json.loads((PRIVATE / "corpus_v2" / "tokenizer_6000.json").read_text(encoding="utf-8"))
    cats = {c.lower() for c in tok["protected"]}
    dropped_cats = {n for n in people if n in cats}
    people = {n: k for n, k in people.items() if n not in cats}
    case = english_case_share(set(people))
    public = public_per_million(set(people))
    lexicon, dropped_parts = {}, 0
    for n, kinds in people.items():
        lo, ca = case.get(n, (0, 0))
        common = (lo + ca >= 20 and lo / (lo + ca) > 0.5) or public.get(n, 0) >= COMMON_PER_MILLION
        if kinds == {"user_part"} and (common or len(n) < 4):
            dropped_parts += 1
            continue
        lexicon[n] = {"kinds": sorted(kinds), "ambiguous": common, "english_lower": lo, "english_cap": ca,
                      "public_per_million": round(public.get(n, 0), 2)}

    # how often names appear in the server-chat training text
    plain = {n for n, v in lexicon.items() if not v["ambiguous"]}
    amb = {n for n, v in lexicon.items() if v["ambiguous"]}
    plain_re = re.compile(r"(?<![\w@])(" + "|".join(sorted(map(re.escape, plain), key=len, reverse=True)) + r")(?![\w'’])", re.I)
    amb_cap_re = re.compile(r"(?<=[a-z0-9,;] )("  # capitalized mid-sentence only (not "Will you ...")
                            r"" + "|".join(sorted((re.escape(a.capitalize()) for a in amb), key=len, reverse=True)) + r")(?![\w'’])")
    amb_greet_re = re.compile(GREETING + r"[\s,]+(" + "|".join(sorted(map(re.escape, amb), key=len, reverse=True)) + r")(?![\w'’])", re.I)
    hits, msgs, with_name, by_kind = Counter(), 0, 0, Counter()
    with (PRIVATE / "corpus_v2" / "sessions.jsonl").open(encoding="utf-8") as f:
        for line in f:
            for m in json.loads(line)["msgs"]:
                msgs += 1
                found = {x.lower() for x in plain_re.findall(m["text"])}
                found |= {x.lower() for x in amb_cap_re.findall(m["text"])}
                found |= {x.lower() for x in amb_greet_re.findall(m["text"])}
                if found:
                    with_name += 1
                    hits.update(found)
                    for n in found:
                        by_kind.update(lexicon[n]["kinds"])
    for n in lexicon:
        lexicon[n]["corpus_messages"] = hits[n]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"source": str(sheet), "cats_excluded": len(dropped_cats), "names": lexicon},
                              indent=0, ensure_ascii=False), encoding="utf-8")
    counts = sorted(hits.values(), reverse=True)
    print(json.dumps({
        "names": len(lexicon), "ambiguous": len(amb), "also_cat_names_dropped": len(dropped_cats), "common_username_pieces_dropped": dropped_parts,
        "kinds": dict(Counter(k for v in lexicon.values() for k in v["kinds"])),
        "server_messages": msgs, "messages_with_a_name": with_name,
        "share": round(with_name / msgs, 4), "distinct_names_seen": len(hits),
        "name_hits_by_kind": dict(by_kind), "top10_counts_only": counts[:10],
        "out": str(OUT)}))


if __name__ == "__main__":
    main()
