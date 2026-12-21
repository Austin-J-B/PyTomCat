"""Discord Unveiled slice for Nerman's stage 1 (docs/research/nerman_plan.md, stage 1).

Source: the Hugging Face copy SaisExperiments/Discord-Unveiled-Compressed (the Zenodo original was withdrawn for
personal data). One 118 GB zstd tar of ~2 TB: one newline-delimited JSON file per server, `./<guild_id>.json`.

  pick     choose servers from servers_metadata.txt (English locale; no adult, dating, crypto/trading, giveaway,
           politics or roleplay servers) -> selected.json
  extract  stream the archive once and keep only the picked servers, as compact gzip JSONL per server. Nothing is
           unpacked to disk: tar members are read from the stream, unpicked servers are skipped, bot messages and
           everything but the fields below are dropped, and every size is capped (a line, a server, the total
           output), so a hostile or broken archive can't fill the disk. Member names are never used as paths.

Compact row: {"id", "t" timestamp, "c" channel id, "a" author id (already hashed by the dataset), "n" username (kept
only so the corpus step can turn typed speaker names into name pointers; never written to training text), "x"
text, "m" mentioned user ids, "r" replied-to message id}.

    python scripts/lm_discord_unveiled.py pick cache/tomcat_lm/public/discord_unveiled/download/servers_metadata.txt
    python scripts/lm_discord_unveiled.py extract cache/tomcat_lm/public/discord_unveiled/download/dataset.zst

Prints counts only, never message text or names. Everything lives under the git-ignored cache/.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "cache" / "tomcat_lm" / "public" / "discord_unveiled"
SELECTED = BASE / "selected.json"
GUILDS = BASE / "guilds"

LOCALES = {"en-US", "en-GB"}
EXCLUDE = re.compile(
    r"nsfw|18\s*\+|\badult|\bporn|hentai|onlyfans|\blewd|\bnude|\bsex|dating|e-?girl|e-?boy|"
    r"crypto|\bnft|bitcoin|\bforex|trading|\binvest|\bstocks?\b|\bcasino|gambl|"
    r"giveaway|free nitro|robux|\bboost|\bleaks?\b|\bselling|\bshop\b|marketplace|"
    r"politic|debate|\belection|"
    r"role-?play|\brp\b|fivem",
    re.I)
GUILD_FILE = re.compile(r"(?:^|/)(\d{15,21})\.json$")
MAX_LINE = 1 << 20           # bytes; Discord messages are at most 4,000 characters
MAX_TEXT = 4000              # characters kept per message
MAX_GUILD_READ = 1 << 30     # bytes of raw JSON read per server (keeps the slice varied); the rest is skipped
MAX_OUTPUT = 200 << 30       # compressed bytes written in total


def pick(metadata: Path, out: Path = SELECTED) -> dict:
    servers = json.loads(metadata.read_text(encoding="utf-8"))
    why = collections.Counter()
    keep = []
    for s in servers:
        if s.get("preferred_locale") not in LOCALES:
            why["not_english_locale"] += 1
            continue
        words = s.get("keywords") if isinstance(s.get("keywords"), list) else []
        text = " ".join([s.get("name") or "", s.get("description") or "", " ".join(words)])
        if EXCLUDE.search(text):
            why["excluded_topic"] += 1
            continue
        keep.append(str(s["id"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"guilds": sorted(keep), "rule": EXCLUDE.pattern, "locales": sorted(LOCALES)}),
                   encoding="utf-8")
    report = {"servers": len(servers), "picked": len(keep), **why, "out": str(out)}
    print(json.dumps(report))
    return report


def compact(o: dict) -> dict | None:
    """One message as a compact row, or None for bots, system messages and empty text."""
    author = o.get("author") or {}
    if o.get("is_bot") or author.get("bot") or o.get("type") not in (0, 19):  # 0 = default, 19 = reply
        return None
    text = o.get("content")
    if not isinstance(text, str) or not text.strip():
        return None
    ref = o.get("message_reference") or {}
    return {"id": str(o.get("id", "")), "t": o.get("timestamp"), "c": str(o.get("channel_id", "")),
            "a": str(author.get("id", "")), "n": author.get("username") or "", "x": text[:MAX_TEXT],
            "m": [str(m.get("id")) for m in (o.get("mentions") or []) if isinstance(m, dict)][:20],
            "r": str(ref["message_id"]) if ref.get("message_id") else None}


def _rows(fh, limit: int, stats: collections.Counter):
    read = 0
    for line in fh:
        read += len(line)
        if read > limit:
            stats["guilds_capped"] += 1
            return
        if len(line) > MAX_LINE:
            stats["lines_too_long"] += 1
            continue
        try:
            o = json.loads(line)
        except ValueError:
            stats["bad_lines"] += 1
            continue
        if not isinstance(o, dict):
            stats["bad_lines"] += 1
            continue
        row = compact(o)
        if row is None:
            stats["dropped_bot_or_system_or_empty"] += 1
            continue
        stats["messages_kept"] += 1
        yield row


def _compact_guild(raw: str, out: str, limit: int) -> tuple[dict, int]:
    """Worker: one spilled server's raw JSON lines -> compact gzip rows. Deletes the spill file."""
    raw_p, out_p = Path(raw), Path(out)
    stats = collections.Counter()
    tmp = out_p.with_name(out_p.name + ".part")
    try:
        with raw_p.open("rb") as fh, gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as gz:
            for row in _rows(fh, limit, stats):
                gz.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp.replace(out_p)
    finally:
        raw_p.unlink(missing_ok=True)
    return dict(stats), out_p.stat().st_size


def extract(archive: Path, out_dir: Path = GUILDS, selected: Path = SELECTED, max_output: int = MAX_OUTPUT,
            max_guild_read: int = MAX_GUILD_READ, workers: int = 3) -> collections.Counter:
    """The main process only decompresses and copies each picked server (up to the per-server cap) to a spill
    file; `workers` processes parse and compress the spills. At most 2 x workers spills exist at once."""
    import concurrent.futures as cf
    import zstandard

    wanted = set(json.loads(selected.read_text(encoding="utf-8"))["guilds"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in list(out_dir.glob("*.raw")) + list(out_dir.glob("*.part")):
        p.unlink()  # leftovers of an interrupted run
    done = {p.name.split(".")[0] for p in out_dir.glob("*.jsonl.gz")}
    stats = collections.Counter()
    written = sum(p.stat().st_size for p in out_dir.glob("*.jsonl.gz"))
    start, last = time.time(), 0
    pending: set = set()

    def collect(wait_for):
        nonlocal written
        finished, rest = cf.wait(pending, return_when=wait_for)
        for fut in finished:
            s, size = fut.result()
            stats.update(s)
            written += size
            stats["guilds_written"] += 1
        pending.intersection_update(rest)

    with cf.ProcessPoolExecutor(max_workers=workers) as pool, archive.open("rb") as f:
        reader = zstandard.ZstdDecompressor(max_window_size=1 << 31).stream_reader(f, read_size=1 << 22)
        with tarfile.open(fileobj=reader, mode="r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                stats["members"] += 1
                m = GUILD_FILE.search(member.name)
                guild = m.group(1) if m else None
                if guild is None or guild not in wanted:
                    stats["skipped_unpicked"] += 1
                elif guild in done:
                    stats["skipped_already_done"] += 1
                else:
                    raw = out_dir / f"{guild}.raw"
                    src, left = tf.extractfile(member), max_guild_read + MAX_LINE
                    with raw.open("wb") as dst:
                        while left > 0 and (chunk := src.read(min(1 << 22, left))):
                            dst.write(chunk)
                            left -= len(chunk)
                    pending.add(pool.submit(_compact_guild, str(raw), str(out_dir / f"{guild}.jsonl.gz"),
                                            max_guild_read))
                    if len(pending) >= 2 * workers:
                        collect(cf.FIRST_COMPLETED)
                    if written > max_output:
                        stats["stopped_at_output_cap"] = 1
                        break
                if f.tell() - last > (5 << 30):
                    last = f.tell()
                    print(json.dumps({"archive_gb_read": round(last / 1e9, 1), "output_gb": round(written / 1e9, 2),
                                      "minutes": round((time.time() - start) / 60, 1), **stats}), flush=True)
        if pending:
            collect(cf.ALL_COMPLETED)
    stats["output_bytes"] = written
    print(json.dumps({"stage": "done", **stats}), flush=True)
    return stats


# ---- sessions: compact rows -> sessions.jsonl in our corpus format -------------------------------------------------

CORPUS = BASE.parent / "unveiled_corpus"
CCC = BASE.parent.parent / "corpus_v2q" / "sessions.jsonl"
MAX_CHARS = 700          # longer messages (pastes, code) are dropped, as in lm_public_corpus
MAX_SESSION = 400        # messages; longer runs are split
MIN_SESSION = 2
VAL_EVERY = 50           # 1 in 50 servers is held out whole as validation
OVERLAP_MIN_CHARS = 40
OVERLAP_DROP = 3         # distinct rare long CCC messages found in a server -> the whole server is dropped
# A CCC message found in more Unveiled servers than this is a common phrase, not a sign the server is a CCC copy
# (2026-11-26 audit: 161 servers dropped on common phrases, none with 3+ rare matches). It still drops the message.
OVERLAP_RARE_SERVERS = 2
SEXUAL_SESSION_DROP = 3  # sexual messages in one session -> the session is dropped
# The dataset hashes IDs to 12 hex characters, in fields and in text alike (lm_build_corpus.clean only knows numbers).
RAW_MENTION = re.compile(r"<@!?([0-9A-Za-z]+)>")
ROLE_MENTION = re.compile(r"<@&[0-9A-Za-z]+>")
CHANNEL_MENTION = re.compile(r"<#[0-9A-Za-z]+>")
# Extra privacy scrub for public servers, on top of lm_build_corpus.clean (AJ 2026-11-25: "a full privacy scrub").
PRIVACY = [
    ("invite", re.compile(r"\b(?:discord(?:app)?\.(?:gg|com/invite)|dsc\.gg)/\S+", re.I), "<url>"),
    ("bare_link", re.compile(r"\b(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|net|org|gg|io|me|tv|co|xyz|ly|be|us|"
                             r"uk|ca|de|link|app|dev|info|biz|site|online|store|shop)\b(?:/\S*)?", re.I), "<url>"),
    ("ip", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), " "),
    ("wallet", re.compile(r"\b(?:0x[0-9a-fA-F]{40}|bc1[0-9a-z]{25,60}|[13][1-9A-HJ-NP-Za-km-z]{25,34})\b"), " "),
    ("long_number", re.compile(r"(?<![\w.])\d[\d -]{6,}\d(?![\w.])"), " "),
    ("handle", re.compile(r"(?<![\w<])@(?!(?:user|everyone|here)\b)[A-Za-z0-9_.]{2,32}\b(?!>)"), "<name_other>"),
]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def ccc_long_messages(path: Path = CCC) -> set[str]:
    """Normalized long messages of our own server text, for the overlap check."""
    out = set()
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            for m in json.loads(line)["msgs"]:
                t = _norm(m["text"])
                if len(t) >= OVERLAP_MIN_CHARS:
                    out.add(t)
    return out


class Converter:
    """One server's compact rows -> sessions. Built once per worker process."""

    def __init__(self, ccc: set[str], lexicon: dict[str, bool], rare: set[str] | None = None):
        """ccc: every long CCC message (any match drops that message). rare: the CCC messages found in at most
        OVERLAP_RARE_SERVERS Unveiled servers; OVERLAP_DROP of those drop the whole server. None: use ccc."""
        from lm_build_corpus import SESSION_GAP_S, SpeakerSlots, clean
        from lm_heavyfacts_retrain import Scrubber
        from lm_public_corpus import SEXUAL, english

        self.ccc, self.lexicon, self.rare = ccc, lexicon, rare
        self.gap, self.Slots, self.clean = SESSION_GAP_S, SpeakerSlots, clean
        self.scrub, self.sexual, self.english = Scrubber(), SEXUAL, english

    def pointers(self, rows: list[dict]):
        """Name rewrite for this server: each author's username words, plus the lexicon for everyone else."""
        import lm_name_pointers as names

        authors: dict[str, dict] = {}
        for r in rows:
            if r["a"] not in authors:
                words = {w: self.lexicon.get(w, True) for w in names.name_words(r["n"] or "") if len(w) >= 3}
                authors[r["a"]] = {"words": words}
        return names.Pointers({"authors": authors, "other": self.lexicon})

    def convert(self, guild: str, rows: list[dict], stats: collections.Counter) -> list[dict]:
        rare = self.ccc if self.rare is None else self.rare
        if rare and len({t for r in rows if len(t := _norm(r["x"])) >= OVERLAP_MIN_CHARS} & rare) >= OVERLAP_DROP:
            stats["servers_dropped_ccc_overlap"] += 1
            return []
        pointers = self.pointers(rows)
        split = "val" if int(guild) % VAL_EVERY == 0 else "train"
        by_channel: dict[str, list[dict]] = collections.defaultdict(list)
        for r in rows:
            if r["t"]:
                by_channel[r["c"]].append(r)
        sessions = []
        for channel, msgs in by_channel.items():
            msgs.sort(key=lambda r: r["t"])
            run: list[dict] = []
            last = None
            for r in msgs:
                ts = _ts(r["t"])
                if run and (ts is None or last is None or ts - last > self.gap or len(run) >= MAX_SESSION):
                    sessions.extend(self.session(guild, channel, run, split, pointers, stats))
                    run = []
                run.append(r)
                last = ts
            sessions.extend(self.session(guild, channel, run, split, pointers, stats))
        return sessions

    def session(self, guild, channel, run, split, pointers, stats) -> list[dict]:
        if len(run) < MIN_SESSION:
            stats["sessions_too_short"] += 1
            return []
        slots = self.Slots("lru")
        author_of: dict[str, str] = {}
        out, sexual = [], 0
        for r in run:
            text = r["x"]
            if "```" in text or len(text) > MAX_CHARS:
                stats["messages_code_or_long"] += 1
                continue
            if self.scrub.slurs.search(text):
                stats["messages_slur"] += 1
                continue
            if self.ccc and len(t := _norm(text)) >= OVERLAP_MIN_CHARS and t in self.ccc:
                stats["messages_ccc_match"] += 1
                continue
            s = slots.speak(r["a"])
            author_of[r["id"]] = r["a"]
            holders = dict(slots.slot_of)
            ids = {m: holders.get(m) for m in r["m"]}

            def mention(m: re.Match) -> str:
                slot = holders.get(m.group(1)) if m.group(1) in ids else None
                stats["mentions_to_slot" if slot else "mentions_to_other"] += 1
                return f"<name_{slot}>" if slot else "<name_other>"

            text = CHANNEL_MENTION.sub("#channel", ROLE_MENTION.sub("@user", text))
            text = RAW_MENTION.sub(mention, text)
            text = self.clean(self.scrub.text(text), set(), stats)
            text = pointers.rewrite(text, holders, None, stats)
            for name, rx, repl in PRIVACY:
                text, n = rx.subn(repl, text)
                stats[f"scrub_{name}"] += n
            text = re.sub(r"[ \t]+", " ", text).strip()
            if not text:
                stats["messages_empty_after_clean"] += 1
                continue
            if self.sexual.search(text):
                sexual += 1
                stats["messages_sexual"] += 1
                continue
            msg = {"s": s, "text": text}
            target = author_of.get(r["r"]) if r["r"] else None
            if target is not None and slots.current(target):
                msg["re"] = slots.current(target)
            out.append(msg)
        if sexual >= SEXUAL_SESSION_DROP:
            stats["sessions_sexual"] += 1
            return []
        if len(out) < MIN_SESSION:
            stats["sessions_too_short"] += 1
            return []
        if not self.english([m["text"] for m in out]):
            stats["sessions_not_english"] += 1
            return []
        day = run[0]["t"][:10]
        stats["sessions"] += 1
        stats["messages"] += len(out)
        return [{"id": f"unveiled_{guild}_{channel}_{run[0]['id']}", "split": split, "channel": "public",
                 "year": int(day[:4]), "day": day, "cats": [], "msgs": out}]


def _ts(text):
    import datetime as dt
    try:
        return dt.datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except (AttributeError, TypeError, ValueError):
        return None


_WORKER: Converter | None = None


def _init_worker(ccc, lexicon, rare=None):
    global _WORKER, _CCC
    _CCC = ccc
    _WORKER = Converter(ccc, lexicon, rare)


def _ccc_hits(path: str) -> set[str]:
    hits = set()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            t = _norm(json.loads(line)["x"])
            if len(t) >= OVERLAP_MIN_CHARS and t in _CCC:
                hits.add(t)
    return hits


def rare_ccc(files: list[str], ccc: set[str], workers: int) -> set[str]:
    """The CCC messages found in at most OVERLAP_RARE_SERVERS of these servers."""
    import multiprocessing as mp

    seen = collections.Counter()
    with mp.Pool(workers, initializer=_init_worker, initargs=(ccc, {})) as pool:
        for hits in pool.imap_unordered(_ccc_hits, files):
            seen.update(hits)
    return {t for t, n in seen.items() if n <= OVERLAP_RARE_SERVERS}


def _convert_file(path: str):
    stats = collections.Counter()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    guild = Path(path).name.split(".")[0]
    return _WORKER.convert(guild, rows, stats), stats


def load_lexicon() -> dict[str, bool]:
    import lm_name_finder as finder

    names = json.loads(finder.OUT.read_text(encoding="utf-8"))["names"]
    return {w: bool(v["ambiguous"]) for w, v in names.items()}


def build_sessions(guild_dir: Path = GUILDS, out_dir: Path = CORPUS, workers: int = 6,
                   only: set[str] | None = None) -> collections.Counter:
    """only: convert just these server ids (the rare-match count still uses every server in guild_dir)."""
    import multiprocessing as mp
    import shutil

    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)
    every = sorted(str(p) for p in guild_dir.glob("*.jsonl.gz"))
    files = [f for f in every if only is None or Path(f).name.split(".")[0] in only]
    ccc, lexicon = ccc_long_messages(), load_lexicon()
    rare = rare_ccc(every, ccc, workers) if ccc else set()
    total = collections.Counter(ccc_rare_texts=len(rare))
    with (out_dir / "sessions.jsonl").open("w", encoding="utf-8") as out, \
            mp.Pool(workers, initializer=_init_worker, initargs=(ccc, lexicon, rare)) as pool:
        for n, (sessions, stats) in enumerate(pool.imap_unordered(_convert_file, files), 1):
            for s in sessions:
                out.write(json.dumps(s, ensure_ascii=False) + "\n")
            total.update(stats)
            total["servers"] += 1
            if n % 50 == 0:
                print(json.dumps({"servers_done": n, "of": len(files), "sessions": total["sessions"]}), flush=True)
    (out_dir / "cat_lines_train.jsonl").write_text("", encoding="utf-8")
    server = BASE.parent.parent / "corpus_v2"
    if (server / "cat_quiz.jsonl").exists():
        shutil.copy(server / "cat_quiz.jsonl", out_dir / "cat_quiz.jsonl")
    (out_dir / "build_manifest.json").write_text(json.dumps({"source": "Discord Unveiled (HF copy)", **total},
                                                            indent=1), encoding="utf-8")
    print(json.dumps({"stage": "done", **total}), flush=True)
    return total


# ---- handles: typed nicknames -------------------------------------------------------------------------------------
# The dataset's usernames are its own generated pseudonyms, so members' real nicknames typed without an @ ("ask
# xXSlayerXx", "dark_knight said") are never matched by the username pointers. Words shaped like a handle that occur
# in at most HANDLE_MAX_SERVERS servers become <name_other>; handle-shaped words shared across servers ("ps5",
# "YouTube", our own <name_K> placeholders) stay.
HANDLE = re.compile(
    r"(?<![<\w])(?:[A-Za-z]{2,}\d{2,}[A-Za-z0-9]*|[A-Za-z0-9]+_[A-Za-z0-9_]+|[a-z]+[A-Z][a-z]+[A-Za-z0-9]*|"
    r"[A-Z][a-z]+[A-Z][a-z]+[A-Za-z0-9]*|[xX]{1,3}[A-Za-z0-9]+[xX]{1,3})(?![\w>])")
HANDLE_MAX_SERVERS = 3


def _server(session_id: str) -> str:
    return session_id.split("_")[1]  # unveiled_<guild>_<channel>_<hash>


def _handle_counts(span):
    path, a, b = span
    seen: dict[str, set] = {}
    with open(path, "rb") as fh:
        fh.seek(a)
        if a:
            fh.readline()
        while fh.tell() <= b:
            line = fh.readline()
            if not line:
                break
            o = json.loads(line)
            g = _server(o["id"])
            for m in o["msgs"]:
                for w in HANDLE.findall(m["text"]):
                    s = seen.setdefault(w.lower(), set())
                    if len(s) <= HANDLE_MAX_SERVERS:
                        s.add(g)
    return seen


def scrub_handles(src: Path, dst: Path, workers: int = 8) -> collections.Counter:
    """Two streaming passes over a sessions.jsonl: count handle-shaped words per server, then rewrite."""
    import multiprocessing as mp
    import os

    size = os.path.getsize(src)
    spans = [(str(src), size * i // workers, size * (i + 1) // workers) for i in range(workers)]
    servers: dict[str, set] = {}
    with mp.Pool(workers) as pool:
        for part in pool.imap_unordered(_handle_counts, spans):
            for w, s in part.items():
                t = servers.setdefault(w, set())
                if len(t) <= HANDLE_MAX_SERVERS:
                    t |= s
    local = {w for w, s in servers.items() if len(s) <= HANDLE_MAX_SERVERS}
    del servers
    stats = collections.Counter(handle_words_local=len(local))

    def sub(m):
        if m.group(0).lower() in local:
            stats["handles_replaced"] += 1
            return "<name_other>"
        return m.group(0)

    tmp = dst.with_name(dst.name + ".part")
    with src.open(encoding="utf-8") as fi, tmp.open("w", encoding="utf-8") as fo:
        for line in fi:
            o = json.loads(line)
            for m in o["msgs"]:
                m["text"] = HANDLE.sub(sub, m["text"])
            fo.write(json.dumps(o, ensure_ascii=False) + "\n")
            stats["sessions"] += 1
    tmp.replace(dst)
    print(json.dumps({"stage": "handles", **stats}), flush=True)
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("metadata", type=Path)
    e = sub.add_parser("extract")
    e.add_argument("archive", type=Path)
    e.add_argument("--out-dir", type=Path, default=GUILDS)
    e.add_argument("--workers", type=int, default=3)
    s = sub.add_parser("sessions")
    s.add_argument("--guild-dir", type=Path, default=GUILDS)
    s.add_argument("--out-dir", type=Path, default=CORPUS)
    s.add_argument("--workers", type=int, default=6)
    h = sub.add_parser("handles")
    h.add_argument("src", type=Path)
    h.add_argument("dst", type=Path)
    h.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    if args.cmd == "pick":
        pick(args.metadata)
    elif args.cmd == "extract":
        extract(args.archive, args.out_dir, workers=args.workers)
    elif args.cmd == "handles":
        scrub_handles(args.src, args.dst, args.workers)
    else:
        build_sessions(args.guild_dir, args.out_dir, args.workers)


if __name__ == "__main__":
    sys.exit(main())
