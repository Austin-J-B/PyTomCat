"""Server vocabulary for the from-scratch TomCat language model. Plain Python,
no third-party packages, so the bot can use it without torch.

What is one token:
  - conversation markers: speaker slots, reply, end of message, year, channel,
    photo, image, url, @user, #channel, line break
  - each of this server's custom emoji (":wheeze:"), sent to Discord as
    <:name:id> or <a:name:id> by lookup, never spelled out
  - each standard emoji sequence seen 3+ times in training (skin tones, joined
    emoji, flags and keycaps stay whole); rarer ones share one token
  - emoji from other servers share one token the bot must never send
  - emoticons (":)", "xD", "<3"): one token each, spelled as typed, when standing alone
  - tone indicators ("/j", "/lh"): same rule as emoticons
  - name pointers ("<name_2>", "<name_other>"): one token each, anywhere in text
  - every cat name, including multiword names
  - word pieces learned from the training split only (BPE)
Text is lowercased with markers for Capitalized and ALL CAPS words, so the
model does not need two copies of every word. A space is carried on the front
of the next word piece ("▁").

    python scripts/lm_tokenizer.py train --pieces 2000 4000 6000
    python scripts/lm_tokenizer.py train --pieces 6000 --min-word-count 2 \\
        --source corpus/sessions.jsonl 3 20000000 --source other/sessions.jsonl 1 5000000
    python scripts/lm_tokenizer.py test --pieces 4000
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import zlib
from pathlib import Path

CORPUS = Path("cache/tomcat_lm/corpus")
EMOJIS = Path("cache/tomcat_lm/discord_export/emojis.json")
PROFILES = Path("cache/tomcat_lm/catabase_profiles.json")
SP = "▁"

_BASE = ("©®‼⁉™ℹ↔-↪⌚-⏿Ⓜ▪-◾☀-➿"
         "⤴⤵⬅-⭕〰〽㊗㊙\U0001F000-\U0001F1E5\U0001F200-\U0001FAFF")
_UNIT = f"[{_BASE}][\ufe0e\ufe0f]?[\U0001F3FB-\U0001F3FF]?"
EMOJI = f"(?:[0-9#*][\ufe0e\ufe0f]?⃣|[\U0001F1E6-\U0001F1FF]{{2}}|{_UNIT}(?:‍{_UNIT})*(?:[\U000e0020-\U000e007e]+\U000e007f)?)"
ATOM = re.compile(
    r"(?P<special><url>|<xemoji>|@user|#channel)"
    r"|(?P<custom>:\w+:)"
    f"|(?P<emoji>{EMOJI})"
    r"|(?P<word>[^\W_]+(?:['’][^\W_]+)*)"
    r"|(?P<nl>\n)"
    r"|(?P<space> +)"
    r"|(?P<other>.)", re.S)
CASE_SEG = re.compile(r"[A-Z]+(?![a-z])|[A-Z][^A-Z]*|[^A-Z]+")
BYTE = re.compile(r"<0x([0-9a-f]{2})>")

FIXED = ["<pad>", "<bos>", "<eos>", "<unk>", "<eom>", "<nl>", SP, "<cap>", "<caps>", "<low>", "<title>", "<mixed>", "<re>", "<photo>",
         "<img>", "<url>", "<xemoji>", "@user", "#channel", "<emoji_rare>", "<cats>", "<#other>"]
FIXED += [f"<0x{i:02x}>" for i in range(256)]
FIXED += [f"<upper{i}>" for i in range(128)]
SLOTS = [f"<s{i}>" for i in range(1, 9)]
YEARS = [f"<y{y}>" for y in range(2019, 2029)]
# Optional markers for the text a reply quotes (msg["quote"]). Not in FIXED: a
# tokenizer without them must keep loading and tokenizing exactly as before.
# Built tokenizers append them to the end of the vocabulary, so existing ids do not move.
QUOTE_TOKENS = ("<quote>", "<quote_end>")
# Emoticons: each is one atomic token spelled exactly as typed (case kept: "xD" is not "XD").
# Each entry is independent: it is used only when its token is in the vocabulary AND atomic
# (Tokenizer.emoticons), so every legacy tokenizer, which has none, tokenizes as before.
# Builds add all of them, appended after the other atomic tokens. An emoticon is matched
# only when it stands alone (start or whitespace before, end or whitespace after), so
# "(see this):", "3:00" and "a:)b" are unchanged. Longest first.
EMOTICONS = (
    ":-)", ";-)", ":-(", "</3", ":')", ":'(", ">:(", "^_^", "^-^", "-_-", ">_<", "T_T", ";_;", "._.", ":^)",
    ":)", "(:", "):", ":(", ":D", "D:", ":P", ":p", ":3", "c:", ":c", ";)", ":/", ":|", ":O", ":o",
    "xD", "XD", "xd", "<3", "^^", "o7", ":]", ":[", "=)", "=(",
)
# Tone indicators: same rules as EMOTICONS (one atomic token, standalone, exact case). Their
# leading "/" never appears in a word, so no learned piece can spell one.
TONE_INDICATORS = (
    "/lhj", "/nsrs", "/genq", "/gen", "/srs", "/sar", "/ref", "/pos", "/neg", "/aff", "/lyr", "/hyp", "/nbh",
    "/lh", "/hj", "/jk", "/nm", "/af", "/rh", "/li", "/ex", "/th", "/j", "/s", "/p", "/t", "/c", "/l", "/m", "/f",
)
# Name pointers: one token each, matched anywhere in text (like <url>), but only when the
# tokenizer has all of them (Tokenizer.names). Legacy text such as "<name_9>" is not special.
NAME_TOKENS = tuple(f"<name_{i}>" for i in range(1, 9)) + ("<name_other>",)
NAME_SPLIT = re.compile(r"(<name_(?:[1-8]|other)>)")


def segments(word: str) -> list[tuple[str, str]]:
    """Split a word into (case marker, lowercase text) parts."""
    def kind(s: str) -> str:
        if s == s.lower():
            return ""
        if s == s.upper() and sum(c.isalpha() for c in s) > 1:
            return "<caps>"
        return "<cap>" if s[0].isupper() and s[1:] == s[1:].lower() else "?"
    k = kind(word)
    if k != "?":
        return [(k, word.lower())]
    out = []
    for i, seg in enumerate(CASE_SEG.findall(word)):
        k = kind(seg)
        k = "<cap>" if k == "?" else k
        out.append((k or ("<low>" if i else ""), seg.lower()))
    return out


class Tokenizer:
    def __init__(self, data: dict):
        self.data = data
        self.vocab: list[str] = data["vocab"]
        self.id = {t: i for i, t in enumerate(self.vocab)}
        if any(t not in self.id for t in FIXED):
            raise ValueError("Tokenizer has an obsolete marker vocabulary; retrain it before use")
        self.atomic = set(data["atomic"])        # tokens that are not word pieces
        present = [t for t in QUOTE_TOKENS if t in self.id]
        if present and len(present) != len(QUOTE_TOKENS):
            raise ValueError("Tokenizer has only one of the quote markers")
        if present and not all(t in self.atomic for t in QUOTE_TOKENS):
            raise ValueError("Quote markers must be atomic tokens")
        self.quotes = bool(present)              # quote text is emitted only with these markers
        present = [t for t in NAME_TOKENS if t in self.id]
        if present and len(present) != len(NAME_TOKENS):
            raise ValueError("Tokenizer has only some of the name markers")
        if present and not all(t in self.atomic for t in NAME_TOKENS):
            raise ValueError("Name markers must be atomic tokens")
        self.names = bool(present)
        self.name_re = NAME_SPLIT if self.names else None
        self.emoticons = tuple(e for e in EMOTICONS if e in self.id and e in self.atomic)
        self.tone_indicators = tuple(t for t in TONE_INDICATORS if t in self.id and t in self.atomic)
        # One pattern for every standalone atom; longest first so the longer spelling wins.
        specials = sorted(set(self.emoticons) | set(self.tone_indicators), key=len, reverse=True)
        self.standalone = (re.compile(r"(?<!\S)(?:" + "|".join(re.escape(e) for e in specials)
                                      + r")(?!\S)") if specials else None)
        self.rank = {tuple(p): i for i, p in enumerate(data["merges"])}
        self.protected = set(data["protected"])  # whole-word tokens (cat names)
        self.custom = {e["name"]: e for e in data["custom_emoji"]}
        self.chars = set(data["chars"])
        self._cache: dict[str, list[str]] = {}
        self._curly_cache: dict[tuple[str, bool], list[str]] = {}
        self.cat_pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(n) for n in sorted(self.protected, key=len, reverse=True))
            + r")(?!\w)", re.I) if self.protected else None

    # ---- text -> tokens -------------------------------------------------
    def _bpe(self, word: str) -> list[str]:
        """word may start with the space mark; returns its pieces."""
        got = self._cache.get(word)
        if got is not None:
            return got
        if word in self.protected or (word[:1] == SP and word[1:] in self.protected):
            parts = [word]
        else:
            if any(c not in self.chars and c != SP for c in word):
                return ([SP] if word.startswith(SP) else []) + self._bytes(word.lstrip(SP))
            parts = list(word)
            if word[:1] == SP and len(parts) > 1:
                parts[:2] = [parts[0] + parts[1]] if parts[1] != "<unk>" else parts[:2]
            while len(parts) > 1:
                best = min(range(len(parts) - 1), key=lambda i: self.rank.get((parts[i], parts[i + 1]), 1 << 30))
                pair = (parts[best], parts[best + 1])
                if pair not in self.rank:
                    break
                merged, i = [], 0
                while i < len(parts):
                    if i < len(parts) - 1 and (parts[i], parts[i + 1]) == pair:
                        merged.append(parts[i] + parts[i + 1])
                        i += 2
                    else:
                        merged.append(parts[i])
                        i += 1
                parts = merged
            parts = [p if p in self.id else "<unk>" for p in parts]
        if len(self._cache) < 500000:
            self._cache[word] = parts
        return parts

    def _curly(self, word: str, spaced: bool) -> list[str] | None:
        """Pieces for a word with curly apostrophes, or None if that would not decode exactly."""
        got = self._curly_cache.get((word, spaced))
        if got is not None:
            return got or None
        parts = word.split("’")
        low = word.lower()
        mark = ("" if word == low else
                "<caps>" if word == word.upper() and sum(c.isalpha() for c in word) > 1 else
                "<cap>" if word == word[:1].upper() + low[1:] else None)
        out = None
        if mark is not None and all(p.isascii() and all(c in self.chars for c in p.lower()) for p in parts):
            out = [mark] if mark else []
            for i, part in enumerate(parts):
                if i:
                    out.append("’")
                out += self._bpe((SP if spaced and i == 0 else "") + part.lower())
            if "<unk>" in out or self.decode(out) != (" " if spaced else "") + word:
                out = None
        if len(self._curly_cache) < 200000:
            self._curly_cache[(word, spaced)] = out or []
        return out

    @staticmethod
    def _bytes(text: str) -> list[str]:
        return [f"<0x{b:02x}>" for b in text.encode("utf-8")]

    def tokens(self, text: str) -> list[str]:
        out: list[str] = []
        space = 0
        pos = 0
        while pos < len(text):
            # Whole-text atoms checked before ATOM: standalone emoticons and tone indicators,
            # and name pointers (which may sit inside text). Each is one token, spaced like an emoji.
            emo = self.standalone.match(text, pos) if self.standalone else None
            if emo is None and self.name_re:
                emo = self.name_re.match(text, pos)
            if emo:
                out.extend([SP] * space)
                out.append(emo.group())
                space = 0
                pos = emo.end()
                continue
            m = ATOM.match(text, pos)
            assert m is not None
            kind, s = m.lastgroup, m.group(0)
            cat = self.cat_pattern.match(text, pos) if self.cat_pattern and kind == "word" else None
            if cat and cat.group().isascii() and len(cat.group()) <= 128:
                s = cat.group()
                pos = cat.end()
                mark = ("" if s == s.lower() else "<caps>" if s == s.upper() else
                        "<title>" if s == s.title() and s != s.capitalize() else
                        "<cap>" if s == s.capitalize() else "<mixed>")
                out.extend([SP] * max(0, space - 1))
                if mark:
                    out.append(mark)
                if mark == "<mixed>":
                    out.extend(f"<upper{i}>" for i, c in enumerate(s) if c.isupper())
                out += self._bpe((SP if space else "") + s.lower())
                space = 0
                continue
            pos = m.end()
            if kind == "space":
                space += len(s)
                continue
            out.extend([SP] * max(0, space - (1 if kind == "word" else 0)))
            if kind == "word":
                if "’" in s and "’" in self.id:
                    # Phone keyboards type a curly apostrophe (don’t, i’m). Keep it
                    # as typed, but as word pieces around one apostrophe token
                    # rather than spelling the whole word out in bytes.
                    curly = self._curly(s, bool(space))
                    if curly is not None:
                        out += curly
                        space = 0
                        continue
                if not s.isascii() or any(c not in self.chars for c in s.lower()):
                    if space:
                        out.append(SP)
                    out += self._bytes(s)
                    space = 0
                    continue
                for i, (mark, low) in enumerate(segments(s)):
                    if mark:
                        out.append(mark)
                    out += self._bpe((SP if space and i == 0 else "") + low)
            else:
                if kind == "nl":
                    out.append("<nl>")
                elif kind == "custom":
                    out.append(s if s in self.id else "<xemoji>")
                elif kind == "emoji":
                    out.append(s if s in self.id else "<emoji_rare>")
                else:
                    out.extend([s] if s in self.id else self._bytes(s))
            space = 0
        out.extend([SP] * space)
        return out

    def encode(self, text: str) -> list[int]:
        return [self.id[t] for t in self.tokens(text)]

    def session_tokens(self, session: dict, tags: bool = True, known_cats: list[str] | None = None) -> list[str]:
        """A whole conversation, optionally steered by cats known before it.

        The corpus's session-wide cats include later messages and photos; using
        them as a prefix leaks the future. Only an explicit caller-supplied
        ``known_cats`` list can provide cat steering. tags=False suppresses both
        channel and cat tags for steering dropout.
        """
        out = ["<bos>", f"<y{session['year']}>"]
        if tags:
            ch = f"<#{session['channel']}>"
            out.append(ch if ch in self.id else "<#other>")
            if known_cats:
                out.append("<cats>")
                for c in known_cats:
                    out += self._bpe(SP + c.lower())
        for m in session["msgs"]:
            out.append(f"<s{m['s']}>")
            if m.get("re"):
                out += ["<re>", f"<s{m['re']}>"]
            # The replied-to text (first words of the parent), context only: the
            # trainer never scores tokens between <quote> and <quote_end>.
            if self.quotes and m.get("quote"):
                quoted = self.tokens(m["quote"])
                if quoted:
                    out += ["<quote>", *quoted, "<quote_end>"]
            # An attachment belongs to the same message as the text. Put it
            # after the text so a causal model can choose whether to attach a
            # cat photo based on the response it has just generated. Later
            # messages can still attend to both the text and its photo label.
            out += self.tokens(m["text"])
            if m.get("photo"):
                out.append("<photo>")
                for c in m["photo"]:
                    out += self._bpe(SP + c)
            elif m.get("img"):
                out.append("<img>")
            out.append("<eom>")
        return out + ["<eos>"]

    # ---- tokens -> text -------------------------------------------------
    def decode(self, toks: list[str] | list[int], discord: bool = False) -> str:
        """discord=True writes custom emoji in the form Discord needs from a bot."""
        toks = [self.vocab[t] if isinstance(t, int) else t for t in toks]
        out: list[str] = []
        raw = bytearray()
        def flush_bytes() -> None:
            if raw:
                out.append(raw.decode("utf-8", errors="replace"))
                raw.clear()
        pending = current = ""
        upper: set[int] = set()
        in_word = False
        for t in toks:
            byte = BYTE.fullmatch(t)
            if byte:
                raw.append(int(byte.group(1), 16))
                continue
            flush_bytes()
            if t in ("<cap>", "<caps>", "<low>", "<title>", "<mixed>"):
                pending, in_word = t, False
                upper.clear()
                continue
            if pending == "<mixed>" and t.startswith("<upper") and t.endswith(">"):
                index = t[6:-1]
                if index.isdigit():
                    upper.add(int(index))
                continue
            if t in self.atomic:
                if t in ("'", "’") and in_word:
                    out.append(t)
                    continue
                in_word = False
                pending = ""
                if t == SP:
                    out.append(" ")
                elif t == "<nl>":
                    out.append("\n")
                elif discord and t[1:-1] in self.custom and t.startswith(":"):
                    e = self.custom[t[1:-1]]
                    out.append(f"<{'a' if e['animated'] else ''}:{e['name']}:{e['id']}>")
                else:
                    out.append(t)
                continue
            lead, body = (" ", t[1:]) if t.startswith(SP) else ("", t)
            if lead or not in_word:
                current, pending = pending, ""
                if current == "<cap>":
                    body = body[:1].upper() + body[1:]
            if current == "<caps>":
                body = body.upper()
            elif current == "<title>":
                body = body.title()
            elif current == "<mixed>":
                body = "".join(c.upper() if i in upper else c for i, c in enumerate(body))
            out.append(lead + body)
            in_word = True
        flush_bytes()
        return "".join(out)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Tokenizer":
        return cls(json.loads(path.read_text(encoding="utf-8")))


def _count_text(text: str, words, emoji, other) -> None:
    """Count one message the way tokens() will emit it. Used by every training path."""
    space = False
    # A name pointer is one token and counts no words; no space is carried past it.
    for k, part in enumerate(NAME_SPLIT.split(text)):
        if k % 2:
            space = False
            continue
        for a in ATOM.finditer(part):
            kind, t = a.lastgroup, a.group(0)
            if kind == "word" and "’" in t:
                # Counted the way tokens() writes it: pieces around the apostrophe.
                for i, piece in enumerate(t.lower().split("’")):
                    words[(SP if space and i == 0 else "") + piece] += 1
            elif kind == "word":
                for i, (_, low) in enumerate(segments(t)):
                    words[(SP if space and i == 0 else "") + low] += 1
            elif kind == "emoji":
                emoji[t] += 1
            elif kind == "other":
                other[t] += 1
            space = kind == "space"


def _count_cat_lines(path: Path, words) -> None:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            for i, w in enumerate(json.loads(line)["text"].split()):
                for a in ATOM.finditer(w):
                    if a.lastgroup == "word":
                        for j, (_, low) in enumerate(segments(a.group(0))):
                            words[(SP if i and j == 0 else "") + low] += 1


def _text_per_byte(path: Path, probe_bytes: int = 4 << 20) -> float:
    """Message text characters of train rows per file byte, from the file's first few MB."""
    read = text = 0
    with path.open("rb") as fh:
        for raw in fh:
            read += len(raw)
            s = json.loads(raw)
            if s["split"] == "train":
                text += sum(len(m["text"]) for m in s["msgs"])
            if read >= probe_bytes:
                break
    return text / read if read else 0.0


def _read_source(sessions: Path, cat_lines: Path | None, max_chars: int | None) -> dict:
    """Count one corpus's train rows, stopping after max_chars of text (None: every row)."""
    words: collections.Counter = collections.Counter()
    emoji: collections.Counter = collections.Counter()
    other: collections.Counter = collections.Counter()
    channels: collections.Counter = collections.Counter()
    # Keep a line only if its bytes hash to 0 mod stride: a spread-out sample of a big file.
    # Raw lines are hashed first, so json.loads runs only on kept rows. The stride comes from the
    # file's expected train text (its size times the text-per-byte of its first few MB), with 25%
    # to spare, so the max_chars stop lands near the end of the file rather than partway through.
    stride = 1
    if max_chars is not None:
        expected = sessions.stat().st_size * _text_per_byte(sessions)
        stride = max(1, int(expected / (max_chars * 1.25)))
    stats = {"rows_read": 0, "rows_kept": 0, "chars": 0}
    with sessions.open("rb") as fh:
        for raw in fh:
            stats["rows_read"] += 1
            if zlib.crc32(raw) % stride:
                continue
            s = json.loads(raw)
            if s["split"] != "train":
                continue
            channels[s["channel"]] += len(s["msgs"])
            for m in s["msgs"]:
                _count_text(m["text"], words, emoji, other)
            stats["rows_kept"] += 1
            stats["chars"] += sum(len(m["text"]) for m in s["msgs"])
            if max_chars is not None and stats["chars"] >= max_chars:
                break
    if cat_lines is not None:
        _count_cat_lines(cat_lines, words)
    return {"words": words, "emoji": emoji, "other": other, "channels": channels, **stats}


def _drop_rare(words: collections.Counter, min_word_count: int) -> collections.Counter:
    """Words seen fewer than min_word_count times are dropped; order is kept (BPE depends on it)."""
    return collections.Counter({w: n for w, n in words.items() if n >= min_word_count})


def _scaled(counts: collections.Counter, scale: float) -> dict:
    """Counts times scale, rounded to whole numbers; zeros are dropped."""
    return {k: n for k, n in ((k, round(v * scale)) for k, v in counts.items()) if n > 0}


def _combine(sources: list[tuple[Path, float, int]] | None):
    """Word, emoji, other and channel counts for one build, plus stats per source.

    sources=None reads the default corpus unscaled. Otherwise each source's counts are
    scaled so its word total is share / sum(shares) of the combined raw word total.
    """
    if sources is None:
        part = _read_source(CORPUS / "sessions.jsonl", CORPUS / "cat_lines_train.jsonl", None)
        return part["words"], part["emoji"], part["other"], part["channels"], []
    parts = []
    for path, _, max_chars in sources:
        cat = path.parent / "cat_lines_train.jsonl"
        parts.append(_read_source(path, cat if cat.exists() and cat.stat().st_size else None, max_chars))
    raw_totals = [sum(p["words"].values()) for p in parts]
    total, share_sum = sum(raw_totals), sum(share for _, share, _ in sources)
    words: collections.Counter = collections.Counter()
    emoji: collections.Counter = collections.Counter()
    other: collections.Counter = collections.Counter()
    channels: collections.Counter = collections.Counter()
    stats = []
    for (path, share, _), p, raw in zip(sources, parts, raw_totals):
        scale = share / share_sum * total / raw if raw else 0.0
        words.update(_scaled(p["words"], scale))
        emoji.update(_scaled(p["emoji"], scale))
        other.update(_scaled(p["other"], scale))
        channels.update(p["channels"])
        stats.append({"source": str(path), "rows_read": p["rows_read"], "rows_kept": p["rows_kept"],
                      "chars": p["chars"], "word_total": raw, "scale": round(scale, 6)})
    return words, emoji, other, channels, stats


def train(pieces: list[int], out: Path | None = None, sources: list[tuple[Path, float, int]] | None = None,
          min_word_count: int = 1, out_dir: Path | None = None) -> None:
    if not pieces or min(pieces) <= 0 or (out is not None and len(pieces) != 1):
        raise ValueError("piece counts must be positive; --out requires a single count")
    if min_word_count < 1:
        raise ValueError("min_word_count must be at least 1")
    if sources is not None and (not sources or any(share <= 0 or max_chars <= 0
                                                    for _, share, max_chars in sources)):
        raise ValueError("each source needs a positive share and max_chars")
    targets = sorted(set(pieces))
    custom = json.loads(EMOJIS.read_text(encoding="utf-8"))
    names = {re.sub(r"^\d+\.\s*", "", p["actual_name"]).strip().lower()
             for p in json.loads(PROFILES.read_text(encoding="utf-8"))["profiles"].values()}
    protected = sorted(n for n in names if n)

    words, emoji, other, channels, stats = _combine(sources)
    for st in stats:
        print(json.dumps(st), flush=True)
    # Dropped before the character inventory and BPE, so both see the same counts.
    words = _drop_rare(words, min_word_count)

    char_n: collections.Counter = collections.Counter()
    for w, n in words.items():
        for c in w.replace(SP, ""):
            char_n[c] += n
    chars = sorted(c for c, n in char_n.items() if n >= 20)
    charset = set(chars)
    prot = set(protected)

    # BPE over word counts. The space mark is glued to the first letter from the start.
    seqs, counts = [], []
    for w, n in words.items():
        bare = w[1:] if w[:1] == SP else w
        if bare in prot or any(c not in charset for c in bare):
            continue
        parts = list(bare)
        if w[:1] == SP:
            parts[0] = SP + parts[0]
        seqs.append(parts)
        counts.append(n)
    pair_n: collections.Counter = collections.Counter()
    where: dict[tuple[str, str], set[int]] = collections.defaultdict(set)
    for i, parts in enumerate(seqs):
        for a, b in zip(parts, parts[1:]):
            pair_n[(a, b)] += counts[i]
            where[(a, b)].add(i)
    base = set(chars) | {SP + c for c in chars}
    merges: list[tuple[str, str]] = []
    made: set[str] = set()
    emoji_tokens = sorted(e for e, n in emoji.items() if n >= 3)
    custom_tokens = [f":{e['name']}:" for e in custom]
    other_tokens = sorted(c for c, n in other.items() if n >= 20)
    channel_tokens = [f"<#{c}>" for c in sorted(channels)]
    atomic = list(dict.fromkeys(FIXED + SLOTS + YEARS + channel_tokens + custom_tokens + emoji_tokens + other_tokens
                                + list(EMOTICONS) + list(TONE_INDICATORS) + list(NAME_TOKENS)))
    special_strings = set(EMOTICONS) | set(TONE_INDICATORS)

    def save(target: int) -> None:
        word_tokens = sorted(base) + [p for n in protected for p in (n, SP + n)] + sorted(made)
        atomic_set = set(atomic)
        vocab = atomic + [t for t in dict.fromkeys(word_tokens) if t not in atomic_set]
        tok = Tokenizer({"vocab": vocab, "merges": list(merges), "atomic": atomic, "protected": protected,
                         "chars": chars, "custom_emoji": custom})
        path = out or (out_dir or CORPUS) / f"tokenizer_{target}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(path)
        print(f"saved {path}: {len(vocab)} vocabulary units, {len(made)} learned pieces", flush=True)

    print(f"learning up to {max(targets)} BPE pieces from {len(words)} distinct training words", flush=True)
    remaining = list(targets)
    while len(made) < max(targets) and pair_n:
        pair, n = max(pair_n.items(), key=lambda kv: (kv[1], kv[0]))
        if n < 5:
            break
        new = pair[0] + pair[1]
        if new in special_strings:
            # Keep emoticons whole: a learned word piece spelled like one ("xd", "o7") would
            # be an atomic token inside words, which breaks case and space handling on decode.
            # (Tone indicators cannot collide, since "/" is never in a word; checked for safety.)
            del pair_n[pair]
            continue
        merges.append(pair)
        made.add(new)
        for i in list(where.pop(pair, ())):
            parts, c = seqs[i], counts[i]
            for a, b in zip(parts, parts[1:]):
                pair_n[(a, b)] -= c
                where[(a, b)].discard(i)
            merged, k = [], 0
            while k < len(parts):
                if k < len(parts) - 1 and parts[k] == pair[0] and parts[k + 1] == pair[1]:
                    merged.append(new)
                    k += 2
                else:
                    merged.append(parts[k])
                    k += 1
            seqs[i] = merged
            for a, b in zip(merged, merged[1:]):
                pair_n[(a, b)] += c
                where[(a, b)].add(i)
        pair_n = +pair_n
        while remaining and len(made) >= remaining[0]:
            save(remaining.pop(0))
        if len(merges) % 500 == 0:
            print(f"  learned {len(made)} pieces", flush=True)
    for target in remaining:
        print(f"only {len(made)} pieces met the frequency cutoff for target {target}", flush=True)
        save(target)
    print(f"markers and channels {len(FIXED + SLOTS + YEARS + channel_tokens)}, "
          f"custom emoji {len(custom_tokens)}, standard emoji {len(emoji_tokens)}, symbols {len(other_tokens)}, "
          f"cat names {len(protected)}, letters {len(base)}")
    print(f"distinct words seen: {len(words)}  rare emoji folded into one token: {sum(1 for n in emoji.values() if n < 3)}")


def test(path: Path) -> None:
    tok = Tokenizer.load(path)
    total = exact = n_tok = n_words = unk = 0
    bad = []
    for line in (CORPUS / "sessions.jsonl").open(encoding="utf-8"):
        s = json.loads(line)
        if s["split"] != "val":
            continue
        for m in s["msgs"]:
            text = m["text"]
            if not text:
                continue
            toks = tok.tokens(text)
            back = tok.decode(toks)
            total += 1
            n_tok += len(toks)
            n_words += len(text.split())
            unk += sum(t in ("<unk>", "<emoji_rare>", "<xemoji>") for t in toks)
            if back == text:
                exact += 1
            elif len(bad) < 400 and not {"<unk>", "<emoji_rare>", "<xemoji>"}.intersection(toks):
                bad.append((text, back))
    print(f"held-out messages: {total}  come back exactly: {exact} ({exact / total:.1%})")
    print(f"tokens per word: {n_tok / n_words:.2f}  unknown or folded tokens: {unk} of {n_tok}")
    print("mismatches not explained by a rare character or emoji:", len(bad))
    for a, b in bad[:6]:
        print("   in :", a[:100].replace("\n", " / "))
        print("   out:", b[:100].replace("\n", " / "))

    # Emoji must be one token each and come out in the form Discord accepts.
    fails = 0
    for e in tok.data["custom_emoji"]:
        toks = tok.tokens(f"lol :{e['name']}: ok")
        want = f"lol <{'a' if e['animated'] else ''}:{e['name']}:{e['id']}> ok"
        if toks.count(f":{e['name']}:") != 1 or tok.decode(toks, discord=True) != want:
            fails += 1
    print(f"custom emoji: {len(tok.data['custom_emoji'])} checked, {fails} failed")
    samples = ["\U0001F62D", "‼️", "❤️", "\U0001F44D\U0001F3FD",
               "\U0001F468‍\U0001F469‍\U0001F467", "\U0001F1FA\U0001F1F8", "\U0001F408‍⬛"]
    for e in samples:
        inner = tok.tokens(e + e)
        one_each = len(inner) == 2
        print(f"   {e!r}: {'one token each' if one_each else 'SPLIT ' + str(inner)}"
              f"{'' if e in tok.id else ' (rare: folded)'}")
    line = "LMAO Eraser is so fat bro :wheeze: \U0001F62D\U0001F62D iPhone"
    print("   example:", tok.tokens(line))
    print("   back   :", tok.decode(tok.tokens(line), discord=True))
    if bad or fails:
        raise SystemExit("tokenizer round-trip or custom emoji checks failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "test"])
    ap.add_argument("--pieces", type=int, nargs="+", default=[4000])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--source", nargs=3, action="append", metavar=("PATH", "SHARE", "MAX_CHARS"),
                    help="a sessions.jsonl to train from, its share of the mix, and how many text characters to sample")
    ap.add_argument("--min-word-count", type=int, default=1, help="drop words seen fewer times than this")
    ap.add_argument("--out-dir", type=Path, help="write tokenizer_<pieces>.json here instead of the default corpus")
    args = ap.parse_args()
    if args.stage == "train":
        sources = (None if args.source is None else
                   [(Path(p), float(share), int(max_chars)) for p, share, max_chars in args.source])
        train(args.pieces, args.out, sources, args.min_word_count, out_dir=args.out_dir)
    elif len(args.pieces) == 1:
        test(args.out or CORPUS / f"tokenizer_{args.pieces[0]}.json")
    else:
        ap.error("test takes one piece count")


if __name__ == "__main__":
    main()
