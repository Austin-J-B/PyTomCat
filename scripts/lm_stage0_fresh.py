"""Nerman stage-0 additions (AJ OK'd 2026-11-26 ~3:20 PM) -> cache/tomcat_lm/public/stage0/fresh/sessions.jsonl.

  - FineWeb-Edu sample-10BT files 002-003: a fresh slice that replaces the second pass of the real stage-0 text
    (the first build used files 000-001). One document per session, ids `stage0_fineweb2_<n>`.
  - Simple English Wikipedia (wikimedia/wikipedia 20231101.simple, CC BY-SA): animal articles only, for the
    "animal understanding" slice in nerman_plan.md. An article is kept when its title or opening says it is an
    animal (species, breed, mammal, bird ... cat, dog, kitten, coat colours); ids `stage0_animal_<n>`.

Both go through the same cleaning as stage 0 (lm_synthetic_corpus.Cleaner via lm_stage0_corpus.fineweb_job's rules)
and are deduplicated against each other by text hash. Run the strict politics filter on the output afterwards.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_stage0_fresh.py
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import multiprocessing as mp
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lm_synthetic_corpus import Cleaner  # noqa: E402

ROOT = Path("cache/tomcat_lm/public/stage0")
RAW = ROOT / "raw"
OUT = ROOT / "fresh"
SERVER = Path("cache/tomcat_lm/corpus_v2")
FINEWEB = ["002_00000.parquet", "003_00000.parquet"]
WIKI = RAW / "wikipedia" / "20231101.simple" / "train-00000-of-00001.parquet"
# The first sentence must name an animal kind ("The X is a species of bird", "X is a breed of cat"); a title that
# is a cat or dog topic also counts. Study-of / list / disambiguation pages are skipped.
ANIMAL = re.compile(
    r"\b(?:species|genus|subspecies|breed|mammals?|birds?|reptiles?|amphibians?|insects?|arachnids?|spiders?|"
    r"fish(?:es)?|rodents?|primates?|marsupials?|carnivorans?|felines?|felids?|canines?|canids?|cats?|kittens?|"
    r"dogs?|animals?|snakes?|lizards?|frogs?|butterfl(?:y|ies)|moths?|beetles?|ants?|bees?|whales?|sharks?)\b",
    re.I)
TITLE = re.compile(r"\b(?:cats?|kittens?|dogs?|tabby|calico|tortoiseshell|feral|felidae|veterinar\w*)\b", re.I)
SKIP = re.compile(r"\b(?:study of|list of|may refer to|disambiguation|is a (?:city|town|village|film|song|band|album|"
                  r"television|video game|company|team|footballer|politician|singer|actor|actress)|"
                  r"(?:genus|species|family) of (?:\w+ ){0,3}(?:plants?|palms?|trees?|shrubs?|fung\w*|grass\w*|"
                  r"flowers?|mosses|ferns?|algae|bacteri\w*))\b", re.I)


def first_sentence(text):
    head = text.lstrip()[:600]
    at = head.find(". ")
    return head if at < 0 else head[:at]


def is_animal(title, text):
    lead = first_sentence(text)
    if SKIP.search(lead):
        return False
    return bool(TITLE.search(title) or ANIMAL.search(lead))


def clean_job(job):
    import pyarrow.parquet as pq
    kind, path, group = job
    cleaner, counts, items = Cleaner(), collections.Counter(), []
    table = pq.ParquetFile(path).read_row_group(group, columns=["title", "text"] if kind == "animal" else ["text"])
    titles = table.column("title").to_pylist() if kind == "animal" else None
    for i, text in enumerate(table.column("text").to_pylist()):
        counts[f"{kind}_rows"] += 1
        if kind == "animal" and not is_animal(titles[i], text):
            counts["wiki_not_animal"] += 1
            continue
        got = cleaner.lines(text, headings=True)
        if isinstance(got, str):
            counts[f"{kind}_{got}"] += 1
        else:
            items.append((kind, got))
    counts["names_replaced"] += cleaner.scrub.counts["names_replaced"]
    counts.update(cleaner.counts)
    return items, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    import pyarrow.parquet as pq

    jobs = []
    for name in FINEWEB:
        path = RAW / "fineweb-edu" / "sample" / "10BT" / name
        jobs += [("fineweb2", str(path), g) for g in range(pq.ParquetFile(path).metadata.num_row_groups)]
    jobs += [("animal", str(WIKI), g) for g in range(pq.ParquetFile(WIKI).metadata.num_row_groups)]

    counts, seen, n, stats = collections.Counter(), set(), collections.Counter(), collections.Counter()
    OUT.mkdir(parents=True, exist_ok=True)
    start = dt.date(2025, 1, 1)
    with mp.Pool(args.workers) as pool, (OUT / "sessions.jsonl").open("w", encoding="utf-8") as fh:
        for i, (items, c) in enumerate(pool.imap_unordered(clean_job, jobs, chunksize=1)):
            counts.update(c)
            for kind, lines in items:
                key = hashlib.sha1("\n".join(lines).encode("utf-8")).digest()
                if key in seen:
                    counts[f"{kind}_duplicate"] += 1
                    continue
                seen.add(key)
                sid = f"stage0_{kind}_{n[kind]}"
                n[kind] += 1
                split = "val" if int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16) % 200 == 0 else "train"
                day = (start + dt.timedelta(days=n[kind] % 365)).isoformat()
                fh.write(json.dumps({"id": sid, "split": split, "channel": "public", "year": 2025, "day": day,
                                     "cats": [], "msgs": [{"s": 1, "text": t} for t in lines]},
                                    ensure_ascii=False) + "\n")
                stats[f"{kind}_{split}_sessions"] += 1
                stats[f"{kind}_characters"] += sum(len(t) for t in lines)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"job {i + 1}/{len(jobs)}: " + ", ".join(f"{k} {v:,}" for k, v in n.items()), flush=True)
    (OUT / "cat_lines_train.jsonl").write_text("", encoding="utf-8")
    shutil.copyfile(SERVER / "cat_quiz.jsonl", OUT / "cat_quiz.jsonl")
    summary = dict(stats) | {"dropped": dict(counts)}
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
