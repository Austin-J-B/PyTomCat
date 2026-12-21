"""MuonKahuna stage 0 additions (AJ OK'd 2026-11-21: "download and start sanitizing our new data") ->
sessions.jsonl, then optionally merged with the existing synthetic corpus into one stage 0 corpus.

Sources (downloaded by cache/tomcat_lm/public/stage0/download.py, git-ignored):
  - BabyLM 100M (nilq/babylm-100M copy): child-directed speech, subtitles, spoken transcripts, children's books,
    Gutenberg, Simple Wikipedia, Wikipedia; one line per row, sources unlabeled but contiguous;
  - TinyStories V2 (GPT-4 stories only): simple short stories;
  - FineWeb-Edu sample-10BT file 000 (~1B tokens with tokenizer_6000): real web text filtered for education.

Cleaning: every item goes through lm_synthetic_corpus.Cleaner (code/math/tables, >2% non-ASCII, AI talk, slurs,
sex talk drop the whole item; member names -> @user; links/emails/phones/addresses; filler sentences, AI-isms and
em dashes as for the synthetic set). BabyLM lines are fixed first:
  - tokenized spacing undone ("do you want it ?" -> "do you want it?", "do n't" -> "don't"), lone "i" -> "I";
  - subtitle dashes ("- No, I know!"), [sound] / [Speaker] tags and (CAPTION) tags removed; music lines (* or ♪) and
    lines of only punctuation dropped; ALL-CAPS caption lines become sentence case;
  - hard-wrapped book lines (55-80 characters, no sentence end, next line continues) joined back together.
A BabyLM chunk drops when over 0.7% of its words are OCR mistakes: rare words that are an everyday word with
"l" for "i" ("dylng") or two everyday words glued ("Thy fatherwill have to know ofthy lying"). ~1.5% of chunks.
Packing: BabyLM in ~2,000-character chunks of consecutive lines (a chunk drops whole if it fails); short-line
chunks (subtitles, speech) alternate two speakers, prose chunks are one speaker. TinyStories 6 stories to a
session, one speaker each; FineWeb-Edu one document per session. channel "public", year 2025, val = 1 in 200.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_stage0_corpus.py [--merge]
--merge also writes corpus_all/: the synthetic corpus and these sessions interleaved at random (streamed).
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
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lm_synthetic_corpus import Cleaner  # noqa: E402

ROOT = Path("cache/tomcat_lm/public/stage0")
RAW = ROOT / "raw"
SYNTHETIC = Path("cache/tomcat_lm/public/synthetic/corpus_fixed")  # rebuilt 2026-11-21 with the comma fix
SERVER = Path("cache/tomcat_lm/corpus_v2")
CHUNK_CHARS = 2000
BROKEN_SHARE = 0.007  # a BabyLM chunk with more broken words than this drops (OCR'd subtitles)
WORD = re.compile(r"[a-z]+")
COMMON, FREQUENT = set(), set()  # BabyLM words seen 3+ / 300+ times; set in each worker by init_worker


def init_worker(common, frequent):
    global COMMON, FREQUENT
    COMMON, FREQUENT = common, frequent


def broken(word):
    """An OCR mistake: rare, and either "l" read for "i" ("dylng") or two everyday words glued ("fatherwill")."""
    if word in COMMON:
        return False
    if "l" in word and word.replace("l", "i") in FREQUENT:
        return True
    return len(word) >= 6 and any(word[:k] in FREQUENT and word[k:] in FREQUENT for k in range(2, len(word) - 1))


def babylm_common_words():
    import pyarrow.parquet as pq
    words = collections.Counter()
    for path in sorted(RAW.glob("babylm-100M/data/train-*.parquet")):
        for text in pq.read_table(path, columns=["text"]).column("text").to_pylist():
            words.update(WORD.findall(text.lower()))
    return {w for w, c in words.items() if c >= 3}, {w for w, c in words.items() if c >= 300}, len(words)

TOKENIZED = re.compile(r" [.,!?;:](?: |$)")
SPACE_PUNCT = re.compile(r" ([.,!?;:])(?= |$)")
CLITIC = re.compile(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", re.I)
LONE_I = re.compile(r"(?<![\w'])i(?![\w'])")
TAGS = re.compile(r"\[[^\]]{0,40}\]|\((?:[A-Z][A-Z .'-]{1,38})\)")
SUB_DASH = re.compile(r"^\s*-+\s*")
ONLY_PUNCT = re.compile(r"^[\W_]*$")
SENTENCE_END = re.compile(r"[.!?\"')\]:;]$")


def fix_line(line, counts):
    """One BabyLM line, repaired; '' to drop it."""
    line = line.replace("\t", " ").strip()
    if not line or line.startswith(("*", "♪")) or line.endswith(("*", "♪")):
        return ""
    line = SUB_DASH.sub("", TAGS.sub("", line)).strip()
    if ONLY_PUNCT.match(line):
        return ""
    if TOKENIZED.search(line + " "):
        line = CLITIC.sub(r"\1", SPACE_PUNCT.sub(r"\1", line))
        line = LONE_I.sub("I", line)
        counts["babylm_detokenized"] += 1
    letters = [c for c in line if c.isalpha()]
    if len(letters) > 3 and all(c.isupper() for c in letters):
        line = line.lower()
        line = LONE_I.sub("I", line[0].upper() + line[1:])
        counts["babylm_uncapsed"] += 1
    return re.sub(r"\s{2,}", " ", line)


def unwrap(lines, counts):
    """Join hard-wrapped book lines; a blank line ends a paragraph."""
    out, buf, buf_last = [], "", ""
    for raw in lines + [""]:
        raw = raw.rstrip()
        if not raw.strip():
            if buf:
                out.append(buf)
                buf = ""
            out.append("")
            continue
        if buf and 55 <= len(buf_last) <= 80 and not SENTENCE_END.search(buf_last) and not raw.lstrip().startswith("-"):
            buf = f"{buf} {raw.strip()}"
            counts["babylm_lines_joined"] += 1
        else:
            if buf:
                out.append(buf)
            buf = raw.strip()
        buf_last = raw.rstrip()
    return out


def babylm_job(job):
    import pyarrow.parquet as pq
    path, group = job
    cleaner, counts, items = Cleaner(), collections.Counter(), []
    raw = pq.ParquetFile(path).read_row_group(group, columns=["text"]).column("text").to_pylist()
    counts["babylm_rows"] += len(raw)
    lines, size = [], 0

    def flush():
        nonlocal lines, size
        if lines:
            dialogue = statistics.median(len(x) for x in lines) < 70
            words = WORD.findall("\n".join(lines).lower())
            if COMMON and words and sum(map(broken, words)) > BROKEN_SHARE * len(words):
                got = "glued_words"
            else:
                got = cleaner.lines("\n".join(lines))
            if isinstance(got, str):
                counts[f"babylm_{got}"] += 1
            else:
                items.append(("babylm", got, dialogue))
        lines, size = [], 0

    for line in unwrap(raw, counts):
        line = fix_line(line, counts) if line else ""
        if not line:
            continue
        lines.append(line)
        size += len(line)
        if size >= CHUNK_CHARS:
            flush()
    flush()
    counts["names_replaced"] += cleaner.scrub.counts["names_replaced"]
    counts.update(cleaner.counts)
    return items, counts


def tinystories_job(job):
    path, start, end = job
    cleaner, counts, items = Cleaner(), collections.Counter(), []
    with open(path, "rb") as fh:
        fh.seek(start)
        text = fh.read(end - start).decode("utf-8", errors="replace")
    for story in text.split("<|endoftext|>"):
        story = story.strip()
        if not story:
            continue
        counts["tinystories_rows"] += 1
        if "�" in story:
            counts["tinystories_broken_characters"] += 1
            continue
        got = cleaner.lines(story)
        if isinstance(got, str):
            counts[f"tinystories_{got}"] += 1
        else:
            items.append(("tinystories", got, False))
    counts["names_replaced"] += cleaner.scrub.counts["names_replaced"]
    counts.update(cleaner.counts)
    return items, counts


def fineweb_job(job):
    import pyarrow.parquet as pq
    path, group = job
    cleaner, counts, items = Cleaner(), collections.Counter(), []
    for text in pq.ParquetFile(path).read_row_group(group, columns=["text"]).column("text").to_pylist():
        counts["fineweb_rows"] += 1
        got = cleaner.lines(text, headings=True)
        if isinstance(got, str):
            counts[f"fineweb_{got}"] += 1
        else:
            items.append(("fineweb", got, False))
    counts["names_replaced"] += cleaner.scrub.counts["names_replaced"]
    counts.update(cleaner.counts)
    return items, counts


def run(job):
    kind = job[0]
    return {"babylm": babylm_job, "tinystories": tinystories_job, "fineweb": fineweb_job}[kind](job[1:])


def tinystories_jobs(path, pieces=400):
    size, cuts = path.stat().st_size, [0]
    with open(path, "rb") as fh:
        for k in range(1, pieces):
            fh.seek(size * k // pieces)
            block = fh.read(1 << 16)
            at = block.find(b"<|endoftext|>")
            if at >= 0:
                cuts.append(size * k // pieces + at)
    cuts.append(size)
    return [("tinystories", str(path), a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def merge(new_path, out, copies=1):
    """Interleave the synthetic sessions and `copies` copies of the new ones at random, streaming (no full shuffle
    in memory). Extra copies keep train sessions only, with "_c<k>" before the id's final number (AJ 2026-11-22: synthetic 2 passes,
    real stage 0 text 4, so --stage0-copies 2 and 2 epochs)."""
    out.mkdir(parents=True, exist_ok=True)
    count = lambda p, train_only: sum(1 for line in p.open("rb") if not (train_only and b'"split": "val"' in line))
    sources = [(SYNTHETIC / "sessions.jsonl", 1)] + [(new_path, k) for k in range(1, copies + 1)]
    left = [count(p, k > 1) for p, k in sources]
    handles, rng, written = [p.open("r", encoding="utf-8") for p, _ in sources], random.Random(7), collections.Counter()
    with (out / "sessions.jsonl").open("w", encoding="utf-8") as fh:
        while sum(left):
            at, k = rng.random() * sum(left), 0
            while at >= left[k]:
                at -= left[k]
                k += 1
            line = handles[k].readline()
            copy = sources[k][1]
            if copy > 1:
                while '"split": "val"' in line:
                    line = handles[k].readline()
                row = json.loads(line)
                head, number = row["id"].rsplit("_", 1)  # lm_train.index_sessions reads the last part as a number
                row["id"] = f"{head}_c{copy}_{number}"
                line = json.dumps(row, ensure_ascii=False) + "\n"
            fh.write(line)
            left[k] -= 1
            written["synthetic_sessions" if k == 0 else f"stage0_sessions_copy{copy}"] += 1
    (out / "cat_lines_train.jsonl").write_text("", encoding="utf-8")
    shutil.copyfile(SERVER / "cat_quiz.jsonl", out / "cat_quiz.jsonl")
    return dict(written)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stories-per-session", type=int, default=6)
    ap.add_argument("--fineweb-files", type=int, default=1, help="FineWeb-Edu sample files to use (~1B tokens each)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--merge", action="store_true", help="also write corpus_all/ (synthetic + these)")
    ap.add_argument("--merge-only", action="store_true", help="skip the build; merge the existing corpus/")
    ap.add_argument("--stage0-copies", type=int, default=1, help="copies of the new sessions in corpus_all")
    args = ap.parse_args()
    if args.merge_only:
        summary = {"merged": merge(ROOT / "corpus" / "sessions.jsonl", ROOT / "corpus_all", args.stage0_copies)}
        (ROOT / "corpus_all" / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary))
        return
    import pyarrow.parquet as pq

    jobs = []
    for path in sorted(RAW.glob("babylm-100M/data/train-*.parquet")):
        jobs += [("babylm", str(path), g) for g in range(pq.ParquetFile(path).metadata.num_row_groups)]
    jobs += tinystories_jobs(RAW / "TinyStories" / "TinyStoriesV2-GPT4-train.txt")
    for path in sorted(RAW.glob("fineweb-edu/sample/10BT/*.parquet"))[:args.fineweb_files]:
        jobs += [("fineweb", str(path), g) for g in range(pq.ParquetFile(path).metadata.num_row_groups)]

    common, frequent, vocab = babylm_common_words()
    print(f"BabyLM vocabulary: {vocab:,} words, {len(common):,} seen 3+ times, {len(frequent):,} 300+", flush=True)
    counts, kept, seen = collections.Counter(), collections.defaultdict(list), set()
    with mp.Pool(args.workers, initializer=init_worker, initargs=(common, frequent)) as pool:
        for i, (items, c) in enumerate(pool.imap_unordered(run, jobs, chunksize=2)):
            counts.update(c)
            for kind, lines, dialogue in items:
                key = hashlib.sha1("\n".join(lines).encode("utf-8")).digest()
                if key in seen:
                    counts[f"{kind}_duplicate"] += 1
                    continue
                seen.add(key)
                kept[kind].append((lines, dialogue))
            if (i + 1) % 200 == 0 or i + 1 == len(jobs):
                print(f"job {i + 1}/{len(jobs)}: " + ", ".join(f"{k} {len(v):,}" for k, v in kept.items()), flush=True)

    rng = random.Random(args.seed)
    groups = []
    for kind, size in (("babylm", 1), ("tinystories", args.stories_per_session), ("fineweb", 1)):
        order = list(range(len(kept[kind])))
        rng.shuffle(order)
        groups += [(kind, order[at:at + size]) for at in range(0, len(order), size)]
    rng.shuffle(groups)

    out = ROOT / "corpus"
    out.mkdir(parents=True, exist_ok=True)
    start, stats = dt.date(2025, 1, 1), collections.Counter()
    with (out / "sessions.jsonl").open("w", encoding="utf-8") as fh:
        for n, (kind, group) in enumerate(groups):
            msgs = []
            for k, i in enumerate(group):
                lines, dialogue = kept[kind][i]
                a = (n + k) % 8 + 1
                b = a % 8 + 1
                msgs += [{"s": (a if j % 2 == 0 else b) if dialogue else a, "text": t} for j, t in enumerate(lines)]
            sid = f"stage0_{kind}_{n}"
            split = "val" if int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16) % 200 == 0 else "train"
            day = (start + dt.timedelta(days=n % 365)).isoformat()
            fh.write(json.dumps({"id": sid, "split": split, "channel": "public", "year": 2025, "day": day,
                                 "cats": [], "msgs": msgs}, ensure_ascii=False) + "\n")
            stats[f"{split}_sessions"] += 1
            stats[f"{split}_messages"] += len(msgs)
            stats[f"{kind}_characters"] += sum(len(m["text"]) for m in msgs)
    (out / "cat_lines_train.jsonl").write_text("", encoding="utf-8")
    shutil.copyfile(SERVER / "cat_quiz.jsonl", out / "cat_quiz.jsonl")
    summary = {f"{k}_kept": len(v) for k, v in kept.items()} | dict(stats) | {"dropped": dict(counts)}
    if args.merge:
        summary["merged"] = merge(out / "sessions.jsonl", ROOT / "corpus_all")
        (ROOT / "corpus_all" / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
