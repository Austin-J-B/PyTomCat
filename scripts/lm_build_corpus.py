"""Build the training corpus for the from-scratch TomCat language model.

Turns the Discord export into conversations ("sessions"): messages in order,
anonymous speaker slots, reply links, photo markers, a year and a channel on
each session. Member wording is left alone; only things that should never be
learned are removed:

  - phone numbers, emails, street addresses        -> dropped from the text
  - code blocks and very long pastes               -> message dropped
  - the same message repeated back to back, and
    long copypasta posted many times               -> kept once
  - bots, the mod log channel                      -> skipped

Names of people stay. Splits are fixed here so every later run is judged on
the same held-out text:
  test  = everything from TEST_FROM onward (most recent weeks)
  quiz  = channel-days holding the cat lines used by the cat-knowledge quiz
  val   = 1 in 100 of the remaining sessions (--val-mode session, default)
          or every session on a held-out calendar day (--val-mode day):
          a day is held out when sha256(day) % --val-day-modulus == 0, using
          the same fixed-offset day as above. Quiz and test days are never
          held out, so quiz and test precedence is unchanged.
  train = the rest

    python scripts/lm_build_corpus.py
    python scripts/lm_build_corpus.py --val-mode day --val-day-modulus 50 \\
        --provenance-output cache/tomcat_lm/corpus_v2

Two opt-in cleanups (defaults keep the old output byte for byte):
  --slot-mode lru          at most 8 authors hold a speaker slot at once; a 9th
                           author takes the slot of whoever spoke least recently
                           (default wrap: the 9th author wraps onto slot 1)
  --strict-ambiguous-cats  a text match of an everyday-word cat name counts only
                           with photo support, another non-ambiguous cat in the
                           session, or a capitalised mid-sentence use
  --reply-quote N          a reply whose parent is earlier in the same session
                           (not the message just before it) stores the parent's
                           first N words, exactly as stored, as msg["quote"];
                           0 (default) leaves the output unchanged. Tokenising
                           the quote is not done here (see the manifest note)
"""
from __future__ import annotations

import bisect
import collections
import argparse
import datetime as dt
import hashlib
import json
import re
from pathlib import Path

if __package__:
    from .lm_build_scenes import tidy
else:
    from lm_build_scenes import tidy

EXPORT = Path("cache/tomcat_lm/discord_export/channels")
EMOJIS = Path("cache/tomcat_lm/discord_export/emojis.json")
PHOTOS = Path("cache/tomcat_lm/photo_labels.json")
LINES = Path("cache/tomcat_lm/lines_all")
SCENES = Path("cache/tomcat_lm/export_scenes_all.jsonl")
PROFILES = Path("cache/tomcat_lm/catabase_profiles.json")
OUT = Path("cache/tomcat_lm/corpus")

EXCLUDED_CHANNELS = {"logging"}
CENTRAL = dt.timezone(dt.timedelta(hours=-6))  # same fixed offset the scene ids use
TEST_FROM = "2026-10-26"
SESSION_GAP_S = 30 * 60
MAX_CHARS = 700
QUIZ_KINDS = {"looks", "behavior", "place", "social", "bit"}
SLOTS = 8
# Copied from scripts/lm_train.py (AMBIGUOUS_CAT_WORDS); not imported because that
# module is heavy and edited elsewhere. Keep the two lists in sync. Every name the
# strict rule must cover (stop, chance, butter, pumpkin, rubber, dumpster, stove,
# princess, angel, redacted) is present here.
AMBIGUOUS_CAT_WORDS = {"stop", "chance", "rubber", "butter", "dumpster", "redacted", "stove",
                       "princess", "angel", "pumpkin"}

PHONE = re.compile(r"(?<![\w$.])(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?![\w.])")
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
ADDRESS = re.compile(r"\b\d{3,5}\s+(?:[NSEW]\.?\s+)?[A-Za-z]+(?:\s+[A-Za-z]+)?\s+"
                     r"(?:street|st|avenue|ave|blvd|boulevard|drive|dr|road|rd|lane|ln|court|ct|pkwy|parkway|circle|cir|trail|trl)\b\.?",
                     re.I)
CUSTOM = re.compile(r"<(a?):(\w+):(\d+)>")


def h(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)


def day_hash(day: str) -> int:
    return int(hashlib.sha256(day.encode("utf-8")).hexdigest(), 16)


def is_held_day(day: str, modulus: int, quiz_day: bool) -> bool:
    """Day mode: a calendar day is held out for validation from the date alone.

    Test days and quiz days (any channel) are never held out, so test and quiz
    precedence are unchanged. Callers pass quiz_day for days holding quiz lines.
    """
    return not quiz_day and day < TEST_FROM and day_hash(day) % modulus == 0


class SpeakerSlots:
    """Anonymous speaker slots 1-SLOTS for the messages of one session, in order.

    wrap (default): each new author gets len(authors) % SLOTS + 1 and keeps it
    for the whole session, so the 9th author shares slot 1 with the first.
    lru: at most SLOTS authors hold a slot. A new author takes the next unused
    number while one is free, otherwise the slot of the holder who spoke least
    recently (that holder loses it; a returning author gets a slot the same way).
    Sessions with at most SLOTS authors get identical numbers in both modes.
    """

    def __init__(self, mode: str):
        self.mode = mode
        self.slot_of: dict[str, int] = {}     # current holders (wrap: every author seen)
        self.last_spoke: dict[str, int] = {}  # lru: message index of each holder's latest message
        self.index = 0

    def speak(self, author: str) -> int:
        """Register the next message's author and return the slot they speak in."""
        if author not in self.slot_of:
            if self.mode == "wrap" or len(self.slot_of) < SLOTS:
                self.slot_of[author] = len(self.slot_of) % SLOTS + 1
            else:
                evicted = min(self.slot_of, key=lambda a: self.last_spoke[a])
                self.slot_of[author] = self.slot_of.pop(evicted)
        self.last_spoke[author] = self.index
        self.index += 1
        return self.slot_of[author]

    def current(self, author: str) -> int | None:
        """The slot the author holds right now, or None if they have lost it."""
        return self.slot_of.get(author)


def session_slots(rows: list[tuple[str, str, str | None]], mode: str) -> list[tuple[int, int | None]]:
    """Place each message of one session. rows are (message id, author, reply-to id or None).

    Returns (slot, re) per message. re is the slot the replied-to author holds at
    the moment of the reply (after this message's own speaker was placed), only
    for replies to a message earlier in this session; None when that author has
    lost their slot.
    """
    slots = SpeakerSlots(mode)
    author_of: dict[str, str] = {}
    placed = []
    for msg_id, author, reply in rows:
        s = slots.speak(author)
        author_of[msg_id] = author
        target = None
        if reply and reply in author_of:
            target = slots.current(author_of[reply])
        placed.append((s, target))
    return placed


def session_cats_strict(texts: list[str], photo_cats: list[str], roster_re: re.Pattern) -> set[str]:
    """Cat names for one session under --strict-ambiguous-cats.

    Non-ambiguous names match as before. An ambiguous name (AMBIGUOUS_CAT_WORDS)
    found in text counts only if at least one holds:
      (a) the session has a photo label for that cat;
      (b) the session mentions a non-ambiguous cat by text or photo;
      (c) some text match is capitalised and not the first word of its message
          or sentence (the previous non-space character is not .!? and it is
          not at the start of the message text).
    Photo labels always count. texts is one entry per message, in order.
    """
    starts, pos = [], 0
    for t in texts:
        starts.append(pos)
        pos += len(t) + 1
    joined = " ".join(texts)
    text_plain: set[str] = set()
    ambiguous: dict[str, bool] = {}  # name -> some match passes rule (c)
    for m in roster_re.finditer(joined):
        name = m.group(1).lower()
        if name not in AMBIGUOUS_CAT_WORDS:
            text_plain.add(name)
            continue
        k = bisect.bisect_right(starts, m.start()) - 1
        before = texts[k][:m.start() - starts[k]].rstrip()
        passes = m.group(1)[:1].isupper() and bool(before) and before[-1] not in ".!?"
        ambiguous[name] = ambiguous.get(name, False) or passes
    photo_names = {c.lower() for c in photo_cats}
    session_has_plain = bool(text_plain) or any(c not in AMBIGUOUS_CAT_WORDS for c in photo_names)
    cats = set(text_plain) | set(photo_cats)
    for name, passes in ambiguous.items():
        if passes or session_has_plain or name in photo_names:  # (c), (b), (a)
            cats.add(name)
    return cats


def reply_quote(text: str, words: int) -> str:
    """The stored text up to the end of its first `words` words. Nothing is rewritten."""
    if words <= 0:
        return ""
    ends = [m.end() for m in re.finditer(r"\S+", text)][:words]
    return text[:ends[-1]] if ends else ""


def plan_reply_quotes(ids: list[str], parents: list[str | None], texts: list[str],
                      slotted: list[bool], words: int, counts: collections.Counter) -> dict[int, str]:
    """Quote text for each reply in one session that should carry a parent quote.

    ids, parents and texts are per message, in session order; parents holds the
    replied-to message id (None when not a reply); slotted is True when the
    reply has a "<re> <slot>" marker. A quote is added only when the parent is
    earlier in this session and is not the message just before the reply.
    Returns {message index: quote}; counts gets the tallies for the manifest.
    """
    position = {mid: k for k, mid in enumerate(ids)}
    quotes: dict[int, str] = {}
    for i, parent_id in enumerate(parents):
        if parent_id is None:
            continue
        counts["replies"] += 1
        parent = position.get(parent_id)
        if parent is None or parent >= i:
            counts["parent_outside_session"] += 1
            continue
        if parent == i - 1:
            counts["parent_immediately_before"] += 1
            continue
        if not slotted[i]:
            counts["no_slot_marker"] += 1
            continue
        quote = reply_quote(texts[parent], words)
        if not quote:
            counts["parent_without_words"] += 1
            continue
        quotes[i] = quote
        counts["quoted"] += 1
        counts["quoted_words"] += len(re.findall(r"\S+", quote))
    return quotes


def split_for(day: str, sid: str, quiz_session: bool, quiz_day: bool,
              val_mode: str, modulus: int) -> str:
    if day >= TEST_FROM:
        return "test"
    if quiz_session:
        return "quiz"
    if val_mode == "day":
        return "val" if is_held_day(day, modulus, quiz_day) else "train"
    return "val" if h(sid) % 100 == 0 else "train"


def clean(text: str, server_emoji: set[str], removed: collections.Counter) -> str:
    # Custom emoji: this server's become :name:, anyone else's become one stand-in the bot can't send.
    text = CUSTOM.sub(lambda m: f":{m.group(2)}:" if m.group(3) in server_emoji else " <xemoji> ", text)
    text = re.sub(r"<@[!&]?\d+>", "@user", text)
    text = re.sub(r"<#\d+>", "#channel", text)
    text = re.sub(r"<t:\d+(?::\w)?>", "", text)
    text = re.sub(r"https?://\S+", "<url>", text)
    for name, rx in (("email", EMAIL), ("phone", PHONE), ("address", ADDRESS)):
        text, n = rx.subn(" ", text)
        removed[name] += n
    text = re.sub(r"(.)\1{11,}", lambda m: m.group(1) * 12, text)  # cap endless key-mashing
    return re.sub(r"[ \t]+", " ", text).strip()


def member_excerpt(raw: str, excerpt: str, emoji_spans: list[tuple[int, int]]) -> str | None:
    """Find a literal occurrence that does not cut into a custom emoji."""
    if not excerpt:
        return None
    for occurrence in re.finditer(re.escape(excerpt), raw):
        start, end = occurrence.span()
        if not any(start < stop and end > begin for begin, stop in emoji_spans):
            return raw[start:end]
    return None


def verified_member_excerpt(message: dict, scene: dict, src: list[int], excerpt: str) -> str | None:
    """Verify the cited scene text against an eligible raw member message."""
    channel = message["channel"]
    family = message.get("thread_of") or channel
    raw = message.get("content") or ""
    if (message["author_bot"] or channel in EXCLUDED_CHANNELS or family in EXCLUDED_CHANNELS
            or message.get("type") not in (0, 19) or "```" in raw or len(raw) > MAX_CHARS):
        return None
    day = dt.datetime.fromisoformat(message["ts"]).astimezone(CENTRAL).date().isoformat()
    if (channel, day) != (scene["channel"], scene["day"]):
        return None
    tidied = tidy(raw).strip()
    if not any(m["n"] in src and m["text"] == tidied and excerpt in m["text"]
               for m in scene["messages"]):
        return None
    return member_excerpt(raw, excerpt, [m.span() for m in CUSTOM.finditer(raw)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provenance-output", type=Path,
                    help="new private directory for an experimental corpus retaining message/reply IDs")
    ap.add_argument("--output", type=Path,
                    help="new private directory for a plain corpus (default: cache/tomcat_lm/corpus)")
    ap.add_argument("--val-mode", choices=("session", "day"), default="session",
                    help="session: 1 in 100 sessions held out (default). day: every session on held-out days")
    ap.add_argument("--val-day-modulus", type=int, default=50,
                    help="day mode only: a day is held out when sha256(day) %% modulus == 0 (default 50)")
    ap.add_argument("--slot-mode", choices=("wrap", "lru"), default="wrap",
                    help="wrap: 9th author reuses slot 1 (default). lru: at most 8 holders; "
                         "a new author takes the least recently active holder's slot")
    ap.add_argument("--strict-ambiguous-cats", action="store_true",
                    help="count everyday-word cat names (AMBIGUOUS_CAT_WORDS) in text only with "
                         "photo support, another non-ambiguous cat, or a capitalised mid-sentence use")
    ap.add_argument("--reply-quote", type=int, default=0, metavar="N",
                    help="store the first N words of an earlier, non-adjacent parent message in each "
                         "reply to it, as msg['quote'] (default 0: off)")
    args = ap.parse_args()
    if args.val_day_modulus < 1:
        ap.error("--val-day-modulus must be at least 1")
    if args.reply_quote < 0:
        ap.error("--reply-quote must be 0 or more")
    if args.provenance_output is not None and args.output is not None:
        ap.error("use either --output or --provenance-output")
    out = OUT
    chosen = args.provenance_output if args.provenance_output is not None else args.output
    if chosen is not None:
        out = chosen.resolve()
        private = Path("cache/tomcat_lm").resolve()
        if not out.is_relative_to(private) or out == private or out.exists():
            ap.error("output must be a new directory inside cache/tomcat_lm")
    day_mode = args.val_mode == "day"
    server_emoji = {e["id"] for e in json.loads(EMOJIS.read_text(encoding="utf-8"))}
    photos = json.loads(PHOTOS.read_text(encoding="utf-8"))
    photo_cats = {k: v["cats"] for k, v in photos.get("guessed_by_message", {}).items()}
    photo_cats.update({k: v["cats"] for k, v in photos["by_message"].items()})
    roster = sorted({re.sub(r"^\d+\.\s*", "", p["actual_name"]).strip().lower()
                     for p in json.loads(PROFILES.read_text(encoding="utf-8"))["profiles"].values()} - {""},
                    key=len, reverse=True)
    roster_re = re.compile(r"\b(" + "|".join(map(re.escape, [n for n in roster if len(n) >= 4])) + r")\b", re.I)

    # Mined output can reword text even when labeled "verbatim". Only use an
    # actual contiguous excerpt of a cited member message, preserving its case.
    # Name-swapped lines are edited text, including those separately checked.
    mined = [json.loads(l) for l in (LINES / "verbatim.jsonl").open(encoding="utf-8")]
    wanted = {r["scene_id"] for r in mined}
    scenes = {}
    with SCENES.open(encoding="utf-8") as fh:
        for line in fh:
            scene = json.loads(line)
            if scene["scene_id"] in wanted:
                scenes[scene["scene_id"]] = scene
    # Scenes have no message IDs. Match the entire tidied scene message to an
    # eligible export message in the same channel/day, then require the excerpt
    # to occur literally in that raw message as well.
    candidates = collections.defaultdict(list)
    for i, row in enumerate(mined):
        text = row.get("text") or ""
        scene = scenes.get(row["scene_id"])
        if not scene or not text or (row["channel"], row["day"]) != (scene["channel"], scene["day"]):
            continue
        source = {m["n"]: m["text"] for m in scene["messages"]}
        for n in row.get("src") or []:
            message = source.get(n, "")
            if text in message:
                candidates[(scene["channel"], scene["day"], message)].append(i)
    candidate_days = {(channel, day) for channel, day, _ in candidates}
    verified: dict[int, str] = {}

    removed = collections.Counter()
    by_channel: dict[str, list[dict]] = collections.defaultdict(list)
    channel_families: dict[str, set[str]] = collections.defaultdict(set)
    for path in sorted(EXPORT.glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            m = json.loads(line)
            family = m.get("thread_of") or m["channel"]
            channel_families[m["channel"]].add(family)
            if m["author_bot"] or family in EXCLUDED_CHANNELS or m["channel"] in EXCLUDED_CHANNELS:
                continue
            if m.get("type") not in (0, 19):
                continue
            raw = m.get("content") or ""
            if "```" in raw or len(raw) > MAX_CHARS:
                removed["code block or long paste"] += 1
                continue
            ts = dt.datetime.fromisoformat(m["ts"])
            day = ts.astimezone(CENTRAL).date().isoformat()
            if (m["channel"], day) in candidate_days:
                key = (m["channel"], day, tidy(raw).strip())
                matches = candidates.get(key, ())
                for i in matches:
                    # :name: is a substring of <:name:id>, but the
                    # placeholder loses the ID and might be foreign.
                    row = mined[i]
                    match = verified_member_excerpt(m, scenes[row["scene_id"]], row["src"], row["text"])
                    if match is not None:
                        verified[i] = match
            text = clean(raw, server_emoji, removed)
            if not text and not m["attachments"]:
                continue
            by_channel[m["channel_id"]].append({
                "id": int(m["id"]), "channel": m["channel"], "family": family, "author": m["author_id"],
                "ts": ts, "reply": m.get("reply_to_id"),
                "text": text, "img": bool(m["attachments"]), "photo": photo_cats.get(m["id"])})

    cat_lines = [{**row, "text": verified[i]} for i, row in enumerate(mined) if i in verified]
    print(f"dense provenance: {len(cat_lines)} matched eligible raw member messages; "
          f"{len(mined) - len(cat_lines)} rejected; name-swapped lines excluded")

    # Pick quiz scenes first so their whole channel-day stays out of training.
    quiz_scenes = {r["scene_id"] for r in cat_lines if r["day"] < TEST_FROM
                   and r["kind"] in QUIZ_KINDS and h(r["scene_id"]) % 25 == 0}
    quiz_days = {(r["channel"], r["day"]) for r in cat_lines if r["scene_id"] in quiz_scenes}

    # Threads are stored under their parent family in sessions. Protect the
    # entire family/day if a quiz line came from any of its channels.
    quiz_families = {(family, day) for channel, day in quiz_days
                     for family in channel_families.get(channel, {channel})}

    # Day mode: a whole calendar day is held out from the date alone. Quiz days
    # are never held out, so the quiz is the same in both modes and quiz
    # precedence holds. Test days (TEST_FROM onward) are excluded here too.
    quiz_day_set = {day for _, day in quiz_days}

    def is_held(day: str) -> bool:
        return day_mode and is_held_day(day, args.val_day_modulus, day in quiz_day_set)

    # Long copypasta posted three or more times anywhere: keep the first.
    seen_long = collections.Counter(r["text"] for rows in by_channel.values() for r in rows if len(r["text"]) >= 80)
    pasted = {t for t, n in seen_long.items() if n >= 3}
    kept_paste: set[str] = set()

    out.mkdir(parents=True, exist_ok=True)
    stats = collections.defaultdict(collections.Counter)
    quote_stats: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    val_days: set[tuple[str, str]] = set()
    val_texts: set[str] = set()
    seen_days: set[str] = set()
    with (out / "sessions.jsonl").open("w", encoding="utf-8") as fh:
        for cid, rows in by_channel.items():
            rows.sort(key=lambda r: r["id"])
            session: list[dict] = []

            def flush() -> None:
                if not session:
                    return
                first = session[0]
                day = first["ts"].astimezone(CENTRAL).date().isoformat()
                sid = f"{cid}_{first['id']}"
                seen_days.add(day)
                split = split_for(day, sid,
                                  (first["channel"], day) in quiz_days or (first["family"], day) in quiz_families,
                                  day in quiz_day_set, args.val_mode, args.val_day_modulus)
                if split == "val":
                    val_days.add((first["channel"], day))
                    val_days.add((first["family"], day))
                placed = session_slots([(str(r["id"]), r["author"], str(r["reply"]) if r["reply"] else None)
                                        for r in session], args.slot_mode)
                quotes: dict[int, str] = {}
                if args.reply_quote:
                    quotes = plan_reply_quotes([str(r["id"]) for r in session],
                                               [str(r["reply"]) if r["reply"] else None for r in session],
                                               [r["text"] for r in session],
                                               [target is not None for _, target in placed],
                                               args.reply_quote, quote_stats[split])
                msgs = []
                for k, (r, (s, target)) in enumerate(zip(session, placed)):
                    msg = {"s": s, "text": r["text"]}
                    if args.provenance_output is not None:
                        msg["source_id"] = str(r["id"])
                        if r["reply"]:
                            msg["reply_to_id"] = str(r["reply"])
                    if target is not None:
                        msg["re"] = target
                    if k in quotes:
                        msg["quote"] = quotes[k]
                    if r["photo"]:
                        msg["photo"] = r["photo"]
                    elif r["img"]:
                        msg["img"] = True
                    msgs.append(msg)
                if split == "val":
                    val_texts.update(" ".join(m["text"].casefold().split()) for m in msgs if m["text"])
                text = " ".join(m["text"] for m in msgs)
                if args.strict_ambiguous_cats:
                    cats = sorted(session_cats_strict([m["text"] for m in msgs],
                                                      [c for m in msgs for c in m.get("photo", [])],
                                                      roster_re))
                else:
                    cats = sorted({m.group(1).lower() for m in roster_re.finditer(text)}
                                  | {c for m in msgs for c in m.get("photo", [])})
                fh.write(json.dumps({"id": sid, "split": split, "channel": first["family"], "year": int(day[:4]),
                                     "day": day, "cats": cats, "msgs": msgs}, ensure_ascii=False) + "\n")
                stats[split]["sessions"] += 1
                stats[split]["messages"] += len(msgs)
                stats[split]["words"] += len(text.split())
                session.clear()

            prev = None
            for r in rows:
                if prev and prev["author"] == r["author"] and prev["text"] == r["text"] and r["text"]:
                    removed["repeated back to back"] += 1
                    continue
                if r["text"] in pasted:
                    if r["text"] in kept_paste:
                        removed["copypasta repeat"] += 1
                        continue
                    kept_paste.add(r["text"])
                if prev and ((r["ts"] - prev["ts"]).total_seconds() > SESSION_GAP_S
                             or r["ts"].astimezone(CENTRAL).date() != prev["ts"].astimezone(CENTRAL).date()):
                    flush()
                session.append(r)
                prev = r
            flush()

    # Dense cat lines for training, and the held-out ones the quiz is built from.
    n_train = n_quiz = 0
    held_families = quiz_families | val_days
    with (out / "cat_lines_train.jsonl").open("w", encoding="utf-8") as tr, \
            (out / "cat_lines_quiz.jsonl").open("w", encoding="utf-8") as qz:
        for r in cat_lines:
            r = dict(r)
            # Apply the same privacy filter to mined lines as to sessions.
            r["text"] = clean(re.sub(r"\s+", " ", r["text"].replace("::", " ")).strip(),
                              server_emoji, removed)  # emoji names lost in mining
            if not r["text"]:
                continue
            if r["scene_id"] in quiz_scenes:
                qz.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_quiz += 1
            elif (r["day"] < TEST_FROM and (r["channel"], r["day"]) not in quiz_days
                  and all((family, r["day"]) not in held_families
                          for family in channel_families.get(r["channel"], {r["channel"]}))
                  and (r["channel"], r["day"]) not in val_days
                  and not is_held(r["day"])
                  and " ".join(r["text"].casefold().split()) not in val_texts):
                tr.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_train += 1

    for split in ("train", "val", "quiz", "test"):
        print(split, dict(stats[split]))
    print("cat lines for training:", n_train, "| held out for the quiz:", n_quiz)
    print("removed:", dict(removed))

    # Record how the split was made. Day mode lists the held-out days that
    # actually have sessions, and the hash-selected days kept out by quiz rules.
    held_days = sorted(d for d in seen_days if is_held(d))
    manifest = {
        "val_mode": args.val_mode,
        "val_day_modulus": args.val_day_modulus if day_mode else None,
        "day_rule": "sha256(day) % modulus == 0; day = local date at fixed offset UTC-6",
        "test_from": TEST_FROM,
        "held_out_days": held_days,
        "held_out_day_count": len(held_days),
        "hash_selected_days_kept_for_quiz": sorted(
            d for d in seen_days if day_mode and d < TEST_FROM and d in quiz_day_set
            and day_hash(d) % args.val_day_modulus == 0),
        "sessions": {split: dict(stats[split]) for split in ("train", "val", "quiz", "test")},
        "cat_lines_for_training": n_train,
        "cat_lines_held_out_for_quiz": n_quiz,
        "slot_mode": args.slot_mode,
        "strict_ambiguous_cats": args.strict_ambiguous_cats,
    }
    if args.reply_quote:
        manifest["reply_quote"] = {
            "words": args.reply_quote,
            "note": "msg['quote'] holds the parent's stored text; no token is emitted for it by this build",
            "per_split": {split: dict(quote_stats[split]) for split in ("train", "val", "quiz", "test")},
        }
        print("reply quote:", {split: dict(quote_stats[split]) for split in ("train", "val", "quiz", "test")})
    (out / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
