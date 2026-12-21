"""Build AJ's grading set (local research, 2026-11-24; AJ: "use the most recent bo4 distill model and generate some
replies ... Make them gradable on the UI").

Reads an lm_pick_eval.py --save file with two arms over judge_mk_v3's report-only moments (--judge-unseen: neither
reviewer trained on their grades) and writes cache/tomcat_lm/grading/grade_set.jsonl, one conversation per line:
up to 6 replies, shuffled and blind:
- "pick": the distilled model's best-of-4 pick (what the bot would send), from its first 4 tries;
- "try": 2 other tries from the same 4 (so AJ's grades also say whether the picker picks well);
- "replay": 2 tries from ReplayMuonKahuna (muon_u1, the model before the distill);
- "real": the member's real reply.
Identical texts are dropped (the first source kept). A quarter of conversations are marked "test" (held out from
any reviewer AJ's grades train later). Grades are saved by lm_grade_ui.py to grading/aj_grades.jsonl.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_grade_set.py analysis/picks/grade_pool_unseen.jsonl
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_selftrain as st

PRIVATE = Path(__file__).resolve().parents[1] / "cache" / "tomcat_lm"
OUT = PRIVATE / "grading" / "grade_set.jsonl"
ROUNDS = ["mk_gold", "mk_contrast", "mk_eval", "mk_eval2"]


def main() -> None:
    pool = Path(sys.argv[1])
    if not pool.is_absolute():
        pool = PRIVATE / pool
    arms = {}
    for r in j.read_jsonl(pool):
        arms.setdefault(r["arm"], {})[r["id"]] = r["candidates"]
    new, old = arms["bo16"], arms["u1"]
    items = {it["id"]: it for r in ROUNDS for it in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")}
    rng = random.Random(20261124)
    ids = sorted(set(new) & set(old) & set(items))
    rng.shuffle(ids)
    test = set(ids[: len(ids) // 4])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with OUT.open("w", encoding="utf-8") as f:
        for n, pid in enumerate(ids):
            item = items[pid]
            first4 = new[pid][:4]
            if not first4:
                continue
            pick = max(first4, key=lambda c: c["pick"])
            others = [c for c in first4 if c is not pick]
            rng.shuffle(others)
            replay = list(old[pid])
            rng.shuffle(replay)
            chosen = [("pick", pick)] + [("try", c) for c in others[:2]] + [("replay", c) for c in replay[:2]]
            chosen.append(("real", {"text": item["real"], "judge": None}))
            seen, replies = set(), []
            for source, c in chosen:
                key = " ".join(c["text"].lower().split())
                if not key or key in seen:
                    continue
                seen.add(key)
                replies.append({"source": source, "text": c["text"], "v3": c.get("judge")})
            rng.shuffle(replies)
            for k, r in enumerate(replies):
                r["rid"] = f"{pid}:{k}"
            context = [{"who": f"member{m['s']}", "text": m["text"], "photo": bool(m.get("photo") or m.get("img"))}
                       for m in item["context"]]
            f.write(json.dumps({"id": pid, "order": n, "split": "test" if pid in test else "train",
                                "context": context, "parent": item["parent"],
                                "speaker": f"member{item['speaker']}", "re": f"member{item['re']}",
                                "replies": replies}, ensure_ascii=False) + "\n")
            rows += 1
    print(json.dumps({"conversations": rows, "test": len(test), "out": str(OUT)}))


if __name__ == "__main__":
    main()
