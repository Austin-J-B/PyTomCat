"""Random slice of one or more lm_train corpora, for small stage-0 data-mix tests (local research, 2026-11-24).

Each SOURCE=MEGABYTES keeps a random share of that corpus's train sessions (by line, seeded) until about MEGABYTES
of sessions.jsonl text, plus up to --val val sessions per source; writes OUT/sessions.jsonl (+ empty
cat_lines_train.jsonl and the first source's cat_quiz.jsonl, which lm_train expects). Build the token cache
afterwards with scripts/lm_build_token_cache.py.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_slice_corpus.py OUT SRC1=700 [SRC2=350 ...]
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
from pathlib import Path


def main() -> None:
    out = Path(sys.argv[1])
    specs = [(Path(s.split("=")[0]), float(s.split("=")[1])) for s in sys.argv[2:]]
    val_cap = 2000 // len(specs)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    with (out / "sessions.jsonl").open("w", encoding="utf-8") as f:
        for src, mb in specs:
            path = src / "sessions.jsonl"
            share = min(1.0, mb * 1e6 / os.path.getsize(path))
            rng = random.Random(f"{src.name}|20261124")
            kept = kept_bytes = vals = 0
            with path.open(encoding="utf-8") as g:
                for line in g:
                    is_val = '"split": "val"' in line[:200] or '"split":"val"' in line[:200]
                    if not is_val:
                        r = json.loads(line)
                        is_val = r.get("split") == "val"
                    if is_val:
                        if vals < val_cap:
                            f.write(line)
                            vals += 1
                        continue
                    if rng.random() < share:
                        f.write(line)
                        kept += 1
                        kept_bytes += len(line)
            summary[str(src)] = {"train_sessions": kept, "train_mb": round(kept_bytes / 1e6), "val_sessions": vals}
            print(json.dumps({str(src): summary[str(src)]}), flush=True)
    (out / "cat_lines_train.jsonl").write_text("", encoding="utf-8")
    quiz = specs[0][0] / "cat_quiz.jsonl"
    if quiz.exists():
        shutil.copy(quiz, out / "cat_quiz.jsonl")
    (out / "build_summary.json").write_text(json.dumps({"slice_of": summary}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
