"""Swap a saved best-of-N pool's reviewer (local research, 2026-11-23): replace each reply's "judge" in an
lm_pick_eval.py --save file with lm_rm_train.py --score-rows scores (same order as lm_rm_rows.py wrote them) and
recompute "pick" with the same non-reviewer terms (length, echo, self-repeat, new cat). The new reviewer's scores
are put on the old one's scale first (matched mean and SD over all replies), so the dashboard picker's 0.38
spread and its bonus weights keep the same balance. The old reviewer's score stays as "judge_v3".

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_rm_repick.py PICKS.jsonl SCORES.txt OUT.jsonl [W]

W (default 1.0): weight of the new reviewer in an average with the old one (both standardized), 1.0 = new only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j

SPREAD = 0.38  # lm_pick_eval.SPREAD

picks, scores_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
w = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
recs = j.read_jsonl(picks)
new = [float(x) for x in scores_path.read_text(encoding="utf-8").split()]
old = [c["judge"] for r in recs for c in r["candidates"]]
assert len(new) == len(old), (len(new), len(old))
mo, so, mn, sn = mean(old), pstdev(old), mean(new), pstdev(new)
k = 0
with out.open("w", encoding="utf-8") as f:
    for r in recs:
        for c in r["candidates"]:
            bonus = c["pick"] - c["judge"] / SPREAD
            z = w * (new[k] - mn) / sn + (1 - w) * (c["judge"] - mo) / so
            c["judge_v3"], c["judge_new_raw"] = c["judge"], new[k]
            c["judge"] = mo + so * z
            c["pick"] = c["judge"] / SPREAD + bonus
            k += 1
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
changed = sum(max(r["candidates"], key=lambda c: c["pick"]) is not max(r["candidates"], key=lambda c: c["judge_v3"] / SPREAD + c["pick"] - c["judge"] / SPREAD)
              for r in recs if r["candidates"])
print(json.dumps({"moments": len(recs), "replies": k, "new_weight": w, "top_pick_changed": changed, "out": str(out)}))
