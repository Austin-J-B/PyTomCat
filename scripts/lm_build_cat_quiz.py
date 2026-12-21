"""Build the cat-knowledge quiz from held-out real member lines.

Each item is a real line about a cat plus three copies with that cat's name
swapped for a different cat mentioned about as often. A model that knows the
cats should find the real line the most likely of the four (chance is 25%).
The source scene's channel-day is held out by lm_build_corpus.py. Lines that
exactly match a training message or dense training line after case and
whitespace normalization are excluded. Near-duplicates can still occur.

    python scripts/lm_build_cat_quiz.py
"""
from __future__ import annotations

import collections
import json
import math
import random
import re
from pathlib import Path

CORPUS = Path("cache/tomcat_lm/corpus")
KINDS = {"looks", "behavior", "place", "social", "bit"}
MIN_TRAIN_LINES = 20  # only quiz cats the model has had a fair chance to learn


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def main() -> None:
    train = [json.loads(l) for l in (CORPUS / "cat_lines_train.jsonl").open(encoding="utf-8")]
    held = [json.loads(l) for l in (CORPUS / "cat_lines_quiz.jsonl").open(encoding="utf-8")]
    held_texts = {normalized(r["text"]) for r in held}
    duplicates = {normalized(r["text"]) for r in train if normalized(r["text"]) in held_texts}
    with (CORPUS / "sessions.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            session = json.loads(line)
            if session["split"] == "train":
                for msg in session["msgs"]:
                    text = normalized(msg["text"])
                    if text in held_texts:
                        duplicates.add(text)
    freq = collections.Counter(c for r in train for c in r["cats"])
    known = sorted(c for c, n in freq.items() if n >= MIN_TRAIN_LINES)
    rng = random.Random(0)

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

    items = []
    excluded_duplicates = 0
    for r in held:
        if r["kind"] not in KINDS or len(r["text"].split()) < 4:
            continue
        text = r["text"]
        if normalized(text) in duplicates:
            excluded_duplicates += 1
            continue
        named = [c for c in known if occurs(c, text)]
        if len(named) != 1:  # exactly one known cat named, so the swap is clean
            continue
        cat = named[0]
        # A cat's name can also be an ordinary word or another cat's nickname.
        # Require the mining label to identify this cat, rather than guessing.
        if cat not in r["cats"]:
            continue
        if len(re.findall(r"\b" + re.escape(cat) + r"\b", text, flags=re.I)) > 2:
            continue
        # Foils: nearest cats by how often they are mentioned, so frequency alone can't answer it.
        near = sorted((c for c in known if c != cat and not occurs(c, text)),
                      key=lambda c: (abs(math.log(freq[c]) - math.log(freq[cat])), c))[:8]
        if len(near) < 3:
            continue
        foils = rng.sample(near, 3)
        def swap(new: str) -> str:
            return re.sub(r"\b" + re.escape(cat) + r"\b",
                          lambda m: match_case(m.group(), new), text, flags=re.I)

        items.append({"cat": cat, "kind": r["kind"], "day": r["day"], "scene_id": r["scene_id"],
                      "true": text, "foils": [swap(f) for f in foils], "foil_cats": foils})

    with (CORPUS / "cat_quiz.jsonl").open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"quiz items: {len(items)}  cats covered: {len({i['cat'] for i in items})}")
    print(f"eligible held-out lines excluded as exact training duplicates: {excluded_duplicates}")
    print("by kind:", dict(collections.Counter(i["kind"] for i in items)))
    print("most quizzed:", collections.Counter(i["cat"] for i in items).most_common(8))
    for it in rng.sample(items, min(5, len(items))):
        print(f"  [{it['cat']} vs {', '.join(it['foil_cats'])}] {it['true'][:110]}")


if __name__ == "__main__":
    main()
