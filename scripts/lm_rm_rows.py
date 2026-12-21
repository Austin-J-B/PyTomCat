"""Rows for lm_rm_train.py --score-rows from an lm_pick_eval.py --save file (local research, 2026-11-23): one
{"convo", "reply"} row per saved reply, in file order, so the new reviewer can rescore saved best-of-N pools.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_rm_rows.py PICKS.jsonl ROUND OUT.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_judge_auto as auto
import lm_rm_data
import lm_selftrain as st

picks, round_name, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
prompts = {p["id"]: p for p in j.read_jsonl(st.round_dir(round_name) / "prompts.jsonl")}
n = 0
with out.open("w", encoding="utf-8") as f:
    for rec in j.read_jsonl(picks):
        convo = lm_rm_data.convo_text(prompts[rec["id"]])
        for c in rec["candidates"]:
            f.write(json.dumps({"convo": convo, "reply": j.one_line(auto.reply_text({"text": c["text"]}))},
                               ensure_ascii=False) + "\n")
            n += 1
print(json.dumps({"rows": n, "out": str(out)}))
