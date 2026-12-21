"""A larger cat-knowledge quiz from held-out data only (quiz and validation splits).

Why the old quiz is small: lm_build_cat_quiz.py read cat_lines_quiz.jsonl, which
holds only the mined lines of quiz scenes with h(scene_id) % 25 == 0 (407 lines).
Mined lines on the other held-out days were dropped at build time, and 169 of the
407 passed the item rules.

This builder goes back to the same mined lines (lines_all/verbatim.jsonl) and
keeps every line that lm_build_corpus verifies against a raw member message on:
  quiz  = days whose sessions are quiz sessions in corpus_v2/sessions.jsonl
  val   = days listed in build_manifest.json held_out_days
Train and test days are never read for items. Verification, cleaning and the
split rules are lm_build_corpus's own functions; the item rules are those of
lm_build_cat_quiz.py. A line whose normalized text occurs in a training session
or a training cat line is excluded, as before. Identical held-out lines are kept
once.

Each item keeps the old format and adds "split". Writes only
cache/tomcat_lm/corpus_v2/cat_quiz_large.jsonl (cat_quiz.jsonl is not touched).
Aggregate counts are printed; member text is not.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_build_cat_quiz_large.py
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_build_corpus as corpus  # verification, cleaning and split constants, unchanged
from lm_build_cat_quiz import KINDS, MIN_TRAIN_LINES, normalized  # item rules, unchanged

V2 = Path("cache/tomcat_lm/corpus_v2")
OUT = V2 / "cat_quiz_large.jsonl"
SEED = 0  # same foil-sampling seed as lm_build_cat_quiz.py


def read_jsonl(path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def occurs(cat: str, text: str) -> bool:
    return bool(re.search(r"\b" + re.escape(cat) + r"\b", text, re.I))


def match_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original.istitle():
        return replacement.title()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def make_item(row, known, freq, rng):
    """One quiz item from a held-out cat line, or (None, reason). Same rules as lm_build_cat_quiz.py."""
    text = row["text"]
    if row["kind"] not in KINDS or len(text.split()) < 4:
        return None, "kind not quizzed or under 4 words"
    named = [c for c in known if occurs(c, text)]
    if len(named) != 1:  # exactly one known cat named, so the swap is clean
        return None, "known cat names other than one"
    cat = named[0]
    # Mining label must identify this cat (everyday-word names stay strict).
    if cat not in row["cats"]:
        return None, "mining label does not identify the cat"
    if len(re.findall(r"\b" + re.escape(cat) + r"\b", text, flags=re.I)) > 2:
        return None, "cat named more than twice"
    near = sorted((c for c in known if c != cat and not occurs(c, text)),
                  key=lambda c: (abs(math.log(freq[c]) - math.log(freq[cat])), c))[:8]
    if len(near) < 3:
        return None, "too few foil cats"
    foils = rng.sample(near, 3)

    def swap(new: str) -> str:
        return re.sub(r"\b" + re.escape(cat) + r"\b",
                      lambda m: match_case(m.group(), new), text, flags=re.I)

    return {"cat": cat, "kind": row["kind"], "day": row["day"], "scene_id": row["scene_id"],
            "true": text, "foils": [swap(f) for f in foils], "foil_cats": foils,
            "split": row["split"]}, None


def held_out_lines(manifest_days, quiz_keys):
    """Verified, cleaned mined lines on quiz or validation days, with their split."""
    quiz_days = {d for _, d in quiz_keys}
    mined = [json.loads(l) for l in (corpus.LINES / "verbatim.jsonl").open(encoding="utf-8")]
    candidate_rows = [(i, r) for i, r in enumerate(mined)
                      if r["day"] < corpus.TEST_FROM and (r["day"] in manifest_days or r["day"] in quiz_days)
                      and (r.get("text") or "")]
    wanted = {r["scene_id"] for _, r in candidate_rows}
    scenes = {}
    with corpus.SCENES.open(encoding="utf-8") as fh:
        for line in fh:
            scene = json.loads(line)
            if scene["scene_id"] in wanted:
                scenes[scene["scene_id"]] = scene
    # Same matching as lm_build_corpus.main: a mined line must be a literal excerpt of a
    # cited scene message, on the same channel and day.
    candidates = collections.defaultdict(list)
    for i, row in candidate_rows:
        scene = scenes.get(row["scene_id"])
        if not scene or (row["channel"], row["day"]) != (scene["channel"], scene["day"]):
            continue
        source = {m["n"]: m["text"] for m in scene["messages"]}
        for n in row.get("src") or []:
            message = source.get(n, "")
            if row["text"] in message:
                candidates[(scene["channel"], scene["day"], message)].append(i)
    candidate_days = {(channel, day) for channel, day, _ in candidates}

    verified = {}
    channel_families = collections.defaultdict(set)
    for path in sorted(corpus.EXPORT.glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            m = json.loads(line)
            family = m.get("thread_of") or m["channel"]
            channel_families[m["channel"]].add(family)
            if m["author_bot"] or family in corpus.EXCLUDED_CHANNELS or m["channel"] in corpus.EXCLUDED_CHANNELS:
                continue
            if m.get("type") not in (0, 19):
                continue
            raw = m.get("content") or ""
            if "```" in raw or len(raw) > corpus.MAX_CHARS:
                continue
            day = dt.datetime.fromisoformat(m["ts"]).astimezone(corpus.CENTRAL).date().isoformat()
            if (m["channel"], day) in candidate_days:
                for i in candidates.get((m["channel"], day, corpus.tidy(raw).strip()), ()):
                    row = mined[i]
                    match = corpus.verified_member_excerpt(m, scenes[row["scene_id"]], row["src"], row["text"])
                    if match is not None:
                        verified[i] = match

    emoji = {e["id"] for e in json.loads(corpus.EMOJIS.read_text(encoding="utf-8"))}
    removed = collections.Counter()
    lines, split_counts = [], collections.Counter()
    for i in sorted(verified):
        row = {**mined[i], "text": verified[i]}
        row["text"] = corpus.clean(re.sub(r"\s+", " ", row["text"].replace("::", " ")).strip(), emoji, removed)
        if not row["text"]:
            continue
        fams = channel_families.get(row["channel"], {row["channel"]})
        if any((f, row["day"]) in quiz_keys for f in fams):
            row["split"] = "quiz"
        elif row["day"] in manifest_days:
            row["split"] = "val"
        else:
            split_counts["not quiz or validation"] += 1
            continue
        lines.append(row)
    return lines, split_counts, len(verified)


def main() -> None:
    manifest = json.loads((V2 / "build_manifest.json").read_text(encoding="utf-8"))
    held_days = set(manifest["held_out_days"])
    train_lines = list(read_jsonl(V2 / "cat_lines_train.jsonl"))
    freq = collections.Counter(c for r in train_lines for c in r["cats"])
    known = sorted(c for c, n in freq.items() if n >= MIN_TRAIN_LINES)
    train_texts = {normalized(r["text"]) for r in train_lines}
    quiz_keys = set()  # (channel family, day) of quiz sessions
    for s in read_jsonl(V2 / "sessions.jsonl"):
        if s["split"] == "train":
            train_texts.update(normalized(m["text"]) for m in s["msgs"])
        elif s["split"] == "quiz":
            quiz_keys.add((s["channel"], s["day"]))

    lines, split_counts, verified_total = held_out_lines(held_days, quiz_keys)
    rng = random.Random(SEED)
    items, reasons, seen = [], collections.Counter(), set()
    for row in lines:
        norm = normalized(row["text"])
        if norm in train_texts:
            reasons["exact training duplicate"] += 1
            continue
        if norm in seen:
            reasons["repeat of an earlier held-out line"] += 1
            continue
        seen.add(norm)
        item, why = make_item(row, known, freq, rng)
        if item is None:
            reasons[why] += 1
        else:
            items.append(item)

    with OUT.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    per_cat = collections.Counter(i["cat"] for i in items)
    print(f"verified mined lines on held-out days: {verified_total}; kept as quiz or val lines: {len(lines)}")
    print("lines by split:", dict(collections.Counter(r["split"] for r in lines)))
    print("dropped before item rules:", dict(split_counts))
    print(f"quiz items: {len(items)}  cats covered: {len(per_cat)}")
    print("items by split:", dict(collections.Counter(i["split"] for i in items)))
    print("items by kind:", dict(collections.Counter(i["kind"] for i in items)))
    print("items per cat (items: number of cats):", dict(sorted(collections.Counter(per_cat.values()).items())))
    print("item rejections:", dict(reasons))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
