"""Name pointers for the chat stages (Nerman, 2026-11-25; docs/research/nerman_plan.md, pin 11).

A person's name in a server chat message becomes <name_k> when that person holds speaker slot k in the session at
that moment (they have spoken in it, or are speaking now), and <name_other> otherwise. The trainer keeps
<name_other> out of the loss, so the model never learns to bring up people who are not in the chat. Stage-0 prose is
never rewritten.

  - Discord @mentions resolve exactly: the export keeps the mentioned user's ID, which the corpus build turned into
    "@user". The n-th "@user" of a message is the n-th mention in its raw text; role mentions stay "@user".
  - Typed names resolve through each author's known names: display names the bot logged next to the author's ID
    (logs/machine), the membership sheet's first and last name for a logged handle, and the person-name lexicon
    (lm_name_finder.py). A name that is also an everyday word counts only when Capitalized mid-sentence or right after
    a greeting/thanks word or "@". Cat names never count (cats keep their names).
  - No pings: "@name" typed in text loses its "@" too. At inference the same rewrite runs on the context, and each
    <name_k> the model writes is filled with that speaker's plain name (fill()).

    python scripts/lm_name_pointers.py authors
    python scripts/lm_name_pointers.py rewrite cache/tomcat_lm/corpus_v2q cache/tomcat_lm/corpus_v2q_names

`authors` writes cache/tomcat_lm/names/author_names.json (private: real names; cache/ is gitignored). Both print
counts only, never a name or message text.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import re
import shutil
import sys
from pathlib import Path

import lm_name_finder as finder

ROOT = finder.ROOT
PRIVATE = finder.PRIVATE
LOGS = ROOT / "logs" / "machine"
EXPORT = PRIVATE / "discord_export" / "channels"
LEXICON = finder.OUT
AUTHORS = PRIVATE / "names" / "author_names.json"
OTHER = "<name_other>"
SLOTS = 8
JOIN_SECONDS = 10  # a logged message matches an export message with the same channel and text this close in time

MENTION = re.compile(r"<@([!&]?)(\d+)>")
# Text the rewrite never touches: atomic markers (<url>, <name_2>), :custom_emoji:, #channel, a kept "@user".
PROTECTED = re.compile(r"(<[^<>\s]+>|:[A-Za-z0-9_~\-]+:|#channel|@user)")
NAME_WORD = re.compile(r"(?<![A-Za-z0-9_])(@?)([A-Za-z]+)(?![A-Za-z0-9_])")
GREETING_BEFORE = re.compile(r"(?:^|[\s,(])" + finder.GREETING + r"[\s,]*$", re.I)
SENTENCE_START = re.compile(r"(?:^|[.!?\n]\s*)$")
REPEATED = re.compile(r"(<name_(?:[1-8]|other)>)(?:\s+\1)+")  # "<name_2> <name_2>": a first and last name


def _ts(text: str | None) -> float | None:
    if not isinstance(text, str):
        return None
    try:
        return dt.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def name_words(display: str) -> set[str]:
    """Name words of one display name or handle: its letter words and handle chunks (3+ letters), and the whole
    handle's letters when it is one run ("bennyboy")."""
    handle = re.sub(r"#\d+$", "", display.lstrip("@")).strip()
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", handle) if len(w) >= 3}
    words |= set(finder.chunks(handle))
    letters = re.sub(r"[^A-Za-z]", "", handle).lower()
    if len(letters) >= 4 and re.fullmatch(r"[A-Za-z]+\d*", handle.replace(" ", "")):
        words.add(letters)
    return words


def logged_names(logs: Path = LOGS, export: Path = EXPORT) -> dict[str, collections.Counter]:
    """author ID -> display names, from bot log events that carry the ID, and from logged messages matched to the
    export by channel, text and time."""
    names: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    by_text: dict[tuple, list] = collections.defaultdict(list)
    for f in sorted(logs.glob("*/*.ndjson")):
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                a = d.get("author")
                if isinstance(a, str) and a and d.get("author_id"):
                    names[str(d["author_id"])][a] += 1
                if isinstance(d.get("user"), str) and d["user"] and d.get("user_id"):
                    names[str(d["user_id"])][d["user"]] += 1
                text = d.get("content")
                if isinstance(a, str) and a and isinstance(text, str) and text.strip():
                    when = _ts(d.get("ts"))
                    if when is not None:
                        by_text[(str(d.get("channel")), text.strip())].append((when, a))
    for f in sorted(export.glob("*.jsonl")):
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                m = json.loads(line)
                hits = by_text.get((m["channel"], m["content"].strip())) if not m["author_bot"] else None
                if not hits:
                    continue
                when = _ts(m["ts"])
                near = {a for t, a in hits if when is not None and abs(t - when) <= JOIN_SECONDS}
                if len(near) == 1:
                    names[m["author_id"]][near.pop()] += 1
    return names


def sheet_names(sheet: Path) -> dict[str, set[str]]:
    """Discord handle (lowercase) -> first and last name words, from the membership sheet."""
    import csv
    if not sheet.exists():
        return {}
    rows = list(csv.reader(sheet.open(encoding="utf-8-sig", newline="")))
    head = next(i for i, r in enumerate(rows) if "Full Name" in r and "Discord Username" in r)
    col = {h: k for k, h in enumerate(rows[head])}
    out: dict[str, set[str]] = {}
    for r in rows[head + 1:]:
        full = r[col["Full Name"]].strip() if len(r) > col["Full Name"] else ""
        user = r[col["Discord Username"]].strip() if len(r) > col["Discord Username"] else ""
        handle = re.sub(r"#\d+$", "", user.lstrip("@")).strip().lower()
        words = [w.lower() for w in finder.WORD.findall(full)]
        if handle and words:
            out.setdefault(handle, set()).update({words[0], words[-1]} if len(words) > 1 else {words[0]})
    return out


def build_authors(sheet: Path = finder.MEGASHEET) -> dict:
    logged = logged_names()
    handles = sheet_names(sheet)
    lexicon = json.loads(LEXICON.read_text(encoding="utf-8"))["names"]
    tok = json.loads((PRIVATE / "corpus_v2" / "tokenizer_6000.json").read_text(encoding="utf-8"))
    cats = {c.lower() for c in tok["protected"]}
    raw: dict[str, dict[str, set[str]]] = {}
    for author, shown in logged.items():
        words: dict[str, set[str]] = collections.defaultdict(set)
        for display in shown:
            for w in name_words(display):
                words[w].add("display")
            for w in handles.get(display.lstrip("@").strip().lower(), ()):
                words[w].add("sheet")
        raw[author] = {w: k for w, k in words.items() if len(w) >= 3 and w not in cats}
    # Everyday-word check for words the lexicon has not judged (display-name pieces): same rule as the lexicon.
    new = {w for kinds in raw.values() for w in kinds if w not in lexicon}
    case = finder.english_case_share(new)
    public = finder.public_per_million(new | set(lexicon))
    ambiguous = {w: v["ambiguous"] for w, v in lexicon.items()}
    for w in new:
        # Display-name pieces get a stricter test than sheet names: any lowercase English use, or 5+ per million
        # words of public chat, makes one an everyday word ("whisker" from a cat-themed handle).
        lo, ca = case.get(w, (0, 0))
        ambiguous[w] = (lo >= 3 and lo >= ca) or public.get(w, 0) >= 5
    authors, dropped = {}, 0
    for author, kinds in raw.items():
        keep = {}
        for w, k in kinds.items():
            if ambiguous[w] and k == {"display"} and w not in lexicon:
                dropped += 1  # a display-name piece that is an everyday word ("cat", "lover")
                continue
            keep[w] = bool(ambiguous[w])
        if keep:
            authors[author] = {"words": keep, "display": logged[author].most_common(1)[0][0]}
    data = {"authors": authors,
            "other": {w: bool(v["ambiguous"]) for w, v in lexicon.items() if w not in cats}}
    AUTHORS.parent.mkdir(parents=True, exist_ok=True)
    AUTHORS.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"authors_with_names": len(authors), "logged_authors": len(logged),
                      "sheet_handles": len(handles), "everyday_display_pieces_dropped": dropped,
                      "name_words": len({w for a in authors.values() for w in a["words"]}),
                      "lexicon_names": len(data["other"]), "out": str(AUTHORS)}))
    return data


class Pointers:
    """The rewrite, given author_names.json data: rewrite(text, holders, mentions)."""

    def __init__(self, data: dict):
        self.owner: dict[str, set[str]] = collections.defaultdict(set)  # word -> authors
        self.ambiguous: dict[str, bool] = {}
        for author, entry in data["authors"].items():
            for w, amb in entry["words"].items():
                self.owner[w].add(author)
                self.ambiguous[w] = self.ambiguous.get(w, False) or amb
        for w, amb in data.get("other", {}).items():
            self.ambiguous[w] = self.ambiguous.get(w, False) or amb

    def _counts(self, before: str, word: str, at: bool) -> bool:
        """Whether this use of a known name word counts as a name (not the everyday word)."""
        if at or not self.ambiguous.get(word.lower(), False):
            return True
        if GREETING_BEFORE.search(before):
            return True
        return word[0].isupper() and not word.isupper() and not SENTENCE_START.search(before)

    def rewrite(self, text: str, holders: dict[str, int], mentions: list[str | None] | None = None,
                stats: collections.Counter | None = None) -> str:
        """holders: author ID -> slot (1-8) they hold now. mentions: the raw mentions of this message in order (user
        ID, or None for a role), matched to its "@user" placeholders."""
        stats = stats if stats is not None else collections.Counter()
        if mentions is not None and text.count("@user") == len(mentions) and mentions:
            parts = text.split("@user")
            out = [parts[0]]
            for who, rest in zip(mentions, parts[1:]):
                if who is None:
                    out.append("@user")
                    stats["role_mentions_kept"] += 1
                elif who in holders:
                    out.append(f"<name_{holders[who]}>")
                    stats["mentions_to_slot"] += 1
                else:
                    out.append(OTHER)
                    stats["mentions_to_other"] += 1
                out.append(rest)
            text = "".join(out)
        elif mentions:
            stats["mention_count_mismatch"] += 1
        pieces = PROTECTED.split(text)
        for i in range(0, len(pieces), 2):  # even pieces are free text
            piece = pieces[i]

            def swap(m: re.Match) -> str:
                at, word = m.group(1), m.group(2)
                low = word.lower()
                if low not in self.ambiguous:
                    return m.group(0)
                context = "".join(pieces[:i]) + piece[:m.start()]
                if not self._counts(context, word, bool(at)):
                    return m.group(0)
                slots = {holders[a] for a in self.owner.get(low, ()) if a in holders}
                if len(slots) == 1:
                    stats["typed_to_slot"] += 1
                    return f"<name_{slots.pop()}>"
                stats["typed_to_other"] += 1
                return OTHER

            pieces[i] = NAME_WORD.sub(swap, piece)
        return REPEATED.sub(r"\1", "".join(pieces))


def reply_pointers(slot_names: dict[int, str], data: dict | None = None, cats: set[str] | frozenset = frozenset(),
                   slot_ids: dict[int, str] | None = None) -> tuple[Pointers, dict[str, int]]:
    """Reply time: the rewrite for incoming messages, given each speaker slot's display name or handle (and, when the
    bot knows it, the author ID). Use as pointers.rewrite(text, holders); fill() turns the reply back into text.

    A speaker's name words come from their display name, plus their known words in author_names.json when slot_ids
    gives an ID found there. A word not judged before counts as an everyday word (needs a cue), the safe side. Known
    people who are not speaking (author_names.json, the lexicon) still become <name_other>."""
    if data is None:
        data = json.loads(AUTHORS.read_text(encoding="utf-8")) if AUTHORS.exists() else {"authors": {}, "other": {}}
    known: dict[str, bool] = dict(data.get("other", {}))
    for entry in data["authors"].values():
        for w, amb in entry["words"].items():
            known[w] = known.get(w, False) or amb
    authors = dict(data["authors"])
    holders: dict[str, int] = {}
    for slot, display in slot_names.items():
        author = (slot_ids or {}).get(slot)
        key = author if author in authors else f"slot:{slot}"
        words = dict(authors[key]["words"]) if key in authors else {}
        for w in name_words(display):
            if len(w) >= 3 and w not in cats:
                words.setdefault(w, known.get(w, True))
        authors[key] = {"words": words}
        holders[key] = slot
    return Pointers({"authors": authors, "other": data.get("other", {})}), holders


def fill(text: str, slot_names: dict[int, str], other: str = "someone") -> str:
    """Model output back to text: <name_k> -> that speaker's plain name (no "@", so no ping)."""
    text = re.sub(r"<name_([1-8])>", lambda m: slot_names.get(int(m.group(1)), other), text)
    return text.replace(OTHER, other)


def export_index(export: Path = EXPORT) -> dict[str, tuple[str, list[str | None]]]:
    """message ID -> (author ID, raw mentions in order: user ID, or None for a role)."""
    out = {}
    for f in sorted(export.glob("*.jsonl")):
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                m = json.loads(line)
                out[m["id"]] = (m["author_id"], [None if kind == "&" else uid for kind, uid in MENTION.findall(m["content"])])
    return out


def rewrite_corpus(src: Path, dst: Path, data: dict | None = None, export: Path = EXPORT) -> collections.Counter:
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} is not empty")
    data = data if data is not None else json.loads(AUTHORS.read_text(encoding="utf-8"))
    pointers = Pointers(data)
    index = export_index(export)
    stats: collections.Counter = collections.Counter()
    dst.mkdir(parents=True, exist_ok=True)
    with (src / "sessions.jsonl").open(encoding="utf-8") as fin, \
            (dst / "sessions.jsonl").open("w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            s = json.loads(line)
            holders: dict[str, int] = {}
            for m in s["msgs"]:
                stats["messages"] += 1
                author, mentions = index.get(m.get("source_id"), (None, None))
                if author is None:
                    stats["no_export_row"] += 1
                else:
                    for a, slot in list(holders.items()):
                        if slot == m["s"] and a != author:
                            del holders[a]  # the slot changed hands (lru slots)
                    holders[author] = m["s"]
                before = m["text"]
                m["text"] = pointers.rewrite(m["text"], holders, mentions, stats)
                if "quote" in m:
                    m["quote"] = pointers.rewrite(m["quote"], holders, None, stats)
                stats["messages_changed"] += m["text"] != before
            fout.write(json.dumps(s, ensure_ascii=False) + "\n")
    # Mined cat lines (no session around them): every name is someone outside the chat.
    for name in ("cat_lines_train.jsonl", "cat_lines_quiz.jsonl"):
        if (src / name).exists():
            with (src / name).open(encoding="utf-8") as fin, (dst / name).open("w", encoding="utf-8", newline="\n") as fout:
                for line in fin:
                    row = json.loads(line)
                    row["text"] = pointers.rewrite(row["text"], {}, None, stats)
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    for f in src.iterdir():
        if f.is_file() and f.name.endswith(".jsonl") and f.name.startswith("cat_quiz"):
            shutil.copy2(f, dst / f.name)
    manifest = {"name_pointers": {"source": str(src), "counts": dict(stats),
                                  "note": "lm_name_pointers.py rewrite; tokenizers and token caches must be rebuilt"}}
    if (src / "build_manifest.json").exists():
        manifest = {**json.loads((src / "build_manifest.json").read_text(encoding="utf-8")), **manifest}
    (dst / "build_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(dict(stats)))
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("authors")
    a.add_argument("--sheet", type=Path, default=finder.MEGASHEET)
    r = sub.add_parser("rewrite")
    r.add_argument("src", type=Path)
    r.add_argument("dst", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "authors":
        build_authors(args.sheet)
    else:
        rewrite_corpus(args.src, args.dst)


if __name__ == "__main__":
    sys.exit(main())
