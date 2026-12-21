"""Check densified scene output against its source scenes.

A dense line passes only if every word in it already appears in the scene it
came from (cat names from the Catabase roster are also allowed, for pronoun
replacement). This is what keeps agent wording out of the training text.

    python scripts/lm_check_dense.py cache/tomcat_lm/pilot/out_*.jsonl
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
from pathlib import Path

SCENES = Path(os.environ.get("LM_SCENES", "cache/tomcat_lm/scenes.jsonl"))
PROFILES = Path("cache/catabase/profiles.json")
KINDS = {"bit", "behavior", "looks", "place", "social", "event", "sighting", "care"}
WORD = re.compile(r"[a-z0-9']+|[^\sa-z0-9']", re.I)


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text.replace("’", "'"))]


def roster_words() -> set[str]:
    profiles = json.loads(PROFILES.read_text(encoding="utf-8"))["profiles"]
    out: set[str] = set()
    for prof in profiles.values():
        out.update(words(re.sub(r"^\d+\.\s*", "", prof["actual_name"])))
    # possessives typed either way: "coatls", "coatl's"
    return out | {w + "s" for w in out} | {w + "'s" for w in out}


def main(paths: list[str]) -> int:
    scenes = {}
    with SCENES.open(encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            scenes[s["scene_id"]] = s
    names = roster_words()

    kept, rejected, bad_json, empty = [], [], 0, 0
    src_words = 0
    kinds = collections.Counter()
    for path in paths:
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                scene = scenes[obj["scene_id"]]
            except (json.JSONDecodeError, KeyError):
                bad_json += 1
                continue
            by_n = {m["n"]: m["text"] for m in scene["messages"]}
            vocab = set(words("\n".join(by_n.values()))) | names
            src_words += sum(len(t.split()) for t in by_n.values())
            if not obj.get("dense"):
                empty += 1
            for item in obj.get("dense", []):
                text = item.get("text", "")
                novel = sorted(set(words(text)) - vocab)
                problems = []
                if novel:
                    problems.append(f"new words: {novel}")
                if not all(n in by_n for n in item.get("src", [])) or not item.get("src"):
                    problems.append("bad src")
                if item.get("kind") not in KINDS:
                    problems.append(f"bad kind: {item.get('kind')}")
                kinds[item.get("kind")] += 1
                (rejected if problems else kept).append(
                    {"scene_id": obj["scene_id"], **item, "problems": problems})

    total = len(kept) + len(rejected)
    print(f"lines: {total}  kept: {len(kept)}  rejected: {len(rejected)}"
          f"  unparseable rows: {bad_json}  empty scenes: {empty}")
    kept_words = sum(len(k["text"].split()) for k in kept)
    print(f"source words: {src_words}  kept words: {kept_words}"
          f"  ({kept_words / max(src_words, 1):.0%} of source)")
    print("kinds:", dict(kinds))
    for r in rejected:
        print("REJECT", r["scene_id"], r["problems"], "|", r["text"][:140])
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv[1:]))
