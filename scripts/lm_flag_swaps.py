"""Split mined lines into "verbatim" and "name swapped in".

A mined line is risky when a cat's name appears in it but not in the member
messages it was cut from: the agent replaced a pronoun, and may have picked
the wrong cat (as with "eraser laid in my lap", which was about another cat).
Those lines are written out with their surrounding scene for a second look.
Lines that fail the source-word check are dropped here too.

    python scripts/lm_flag_swaps.py --scenes cache/tomcat_lm/export_scenes.jsonl \
        --mined cache/tomcat_lm/export_mine --out cache/tomcat_lm/export_lines
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_check_dense import KINDS, roster_words, words  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=Path, required=True)
    ap.add_argument("--mined", type=Path, required=True, help="folder of out_*.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    scenes = {}
    with args.scenes.open(encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            scenes[s["scene_id"]] = s
    names = roster_words()

    safe, swapped, dropped = [], [], 0
    for path in sorted(args.mined.glob("out_*.jsonl")):
        for raw in path.read_text(encoding="utf-8").splitlines():
            try:
                obj = json.loads(raw)
                scene = scenes[obj["scene_id"]]
            except (json.JSONDecodeError, KeyError):
                continue
            by_n = {m["n"]: m["text"] for m in scene["messages"]}
            vocab = set(words("\n".join(by_n.values()))) | names
            for item in obj.get("dense", []):
                text, src = item.get("text", ""), item.get("src") or []
                if (not text or not src or not all(n in by_n for n in src)
                        or item.get("kind") not in KINDS or set(words(text)) - vocab):
                    dropped += 1
                    continue
                source_text = " ".join(by_n[n] for n in src).lower()
                added = [c for c in item.get("cats", [])
                         if re.search(r"\b" + re.escape(c.lower()), text.lower())
                         and not re.search(r"\b" + re.escape(c.lower()), source_text)]
                row = {"scene_id": obj["scene_id"], "channel": scene["channel"], "day": scene["day"], **item}
                if added:
                    lo, hi = max(1, min(src) - 8), max(src) + 2
                    row["swapped_in"] = added
                    row["context"] = [f"{n} {by_n[n]}" for n in range(lo, hi + 1) if n in by_n]
                    swapped.append(row)
                else:
                    safe.append(row)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("verbatim.jsonl", safe), ("swapped.jsonl", swapped)):
        with (args.out / name).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"verbatim: {len(safe)}  name swapped in: {len(swapped)}  dropped by source check: {dropped}")


if __name__ == "__main__":
    main()
