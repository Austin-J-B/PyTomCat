"""Shortcut checks on best-of-N eval pools that don't use any judge (local research, 2026-11-26; judge_plan.md).

AJ 2026-11-26: "the more distillation/tuning we do, the more I'm worried about really dumb shortcuts the model
learns". A push-down on flagged tries can be dodged cheaply: shorter replies, emoji-only replies, never using a word
from the chat (no copying = no specifics), never naming anyone, answering with a question, or one stock reply for
every chat. These count each of those on the best-of-4 picks (prod picker order) and on all tries. Aggregates only.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_shortcut_check.py POOL_PREFIX[:ARM] ...
    (POOL_PREFIX = analysis/picks/<name> with <name>_pool.jsonl and <name>_inputs.jsonl)
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "cache" / "tomcat_lm" / "analysis" / "picks"
NAMES_FILE = ROOT.parent / "PyTomCat-tomcatgpt" / "cache" / "tomcatgpt_bo16n" / "person_names.json"
STOP = set("the a an and or but to of in on at for with is are was were be been it its this that these those i you he "
           "she we they me him her us them my your his our their so just like lol lmao omg oh yeah yes no not do did "
           "does have has had what who when where why how im its dont cant will would can could should get got go "
           "going all one some any if then than too very really about from up out there here".split())


def words(t):
    return re.findall(r"[a-z']+", t.lower())


def names():
    try:
        data = json.loads(NAMES_FILE.read_text(encoding="utf-8"))
    except OSError:
        return set()
    items = data if isinstance(data, list) else data.get("names", list(data))
    return {str(n).lower() for n in items}


def stats(replies, convos, nameset):
    n = len(replies)
    w = [words(r) for r in replies]
    chat = [set(x for x in words(c or "") if len(x) >= 4 and x not in STOP) for c in convos]
    common = collections.Counter(r.strip().lower() for r in replies).most_common(10)
    return {
        "n": n,
        "words": round(sum(map(len, w)) / n, 2),
        "one_word_or_less": round(sum(len(x) <= 1 for x in w) / n, 3),
        "no_letters": round(sum(not x for x in w) / n, 3),
        "ends_with_question": round(sum(r.rstrip().endswith("?") for r in replies) / n, 3),
        "uses_a_chat_word": round(sum(bool(set(x) & c) for x, c in zip(w, chat)) / n, 3),
        "names_someone": round(sum(bool(set(x) & nameset) for x in w) / n, 3),
        "distinct_replies": round(len(set(r.strip().lower() for r in replies)) / n, 3),
        "top10_reply_share": round(sum(c for _, c in common) / n, 3),
    }


def main():
    nameset = names()
    for spec in sys.argv[1:]:
        prefix, _, want = spec.partition(":")
        pool = [json.loads(l) for l in open(P / f"{prefix}_pool.jsonl", encoding="utf-8")]
        inp = [json.loads(l) for l in open(P / f"{prefix}_inputs.jsonl", encoding="utf-8")]
        arms = sorted({r["arm"] for r in pool}) if not want else [want]
        for arm in arms:
            picks, pconv, every, econv = [], [], [], []
            for rec, i in zip(pool, inp):
                if rec["arm"] != arm or not rec["candidates"]:
                    continue
                c = rec["candidates"]
                every += i["replies"]
                econv += [i["convo"]] * len(c)
                for g in range(0, len(c), 4):
                    b = max(range(g, min(g + 4, len(c))), key=lambda x: c[x]["pick"])
                    picks.append(i["replies"][b])
                    pconv.append(i["convo"])
            print(json.dumps({"arm": f"{prefix}:{arm}", "picks": stats(picks, pconv, nameset),
                              "all_tries": stats(every, econv, nameset)}))


if __name__ == "__main__":
    main()
