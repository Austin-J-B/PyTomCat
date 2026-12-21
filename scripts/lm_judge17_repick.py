"""Re-pick a best-of-N pool with the kept 1.7B judge's scores (local research, 2026-11-26; judge_plan.md).

AJ 2026-11-26: redo the best-of-16 distill with the new judge, and push the model away from repeating itself and
the weird contradictions. Like lm_rm_repick.py: the judge's score replaces "judge" (put on the old reviewer's
scale: matched mean and SD over all replies, so lm_grade_cond.py's 2.0 floor and 0.5 margin keep their meaning) and
"pick" keeps the old non-reviewer terms (length, echo, self-repeat, new cat). New: a reply the judge's why head flags
as contradicts, repeats or nonsense (cutoffs in j17_final/why_thresholds.json, set on held-out replies) is removed
from the pool before picking, and so is a reply that copies 70%+ of the words of a message already in the chat
(4+ words; AJ: "not as stupid with the repeating itself thing"), unless every reply in the moment is flagged (then the least flagged one stays).
Also writes OUT.neg.jsonl: each moment's removed (flagged) replies with their flags, for lm_grade_cond.py
--negatives (AJ 2026-11-26: push the model down on the flagged tries, not only up on the clean pick).
Also reports, for old picks vs new picks, a plain text check that doesn't use the judge: share of picks that copy
70%+ of the words of a message already in the chat.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge17_repick.py POOL.jsonl SCORES.jsonl INPUTS.jsonl OUT.jsonl
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j

SPREAD = 0.38  # lm_pick_eval.SPREAD
WHY = ("generic", "specific", "wrong", "botlike", "contradicts", "repeats", "funny", "natural", "overdone", "nonsense")
# JUDGE17_BLOCK=contradicts,repeats,nonsense,wrong adds "wrong" (AJ 2026-11-26, round 2 of the push-down).
BLOCK = tuple(os.environ.get("JUDGE17_BLOCK", "contradicts,repeats,nonsense").split(","))
TH = json.loads((Path(__file__).resolve().parents[1] / "cache" / "tomcat_lm" / "reply_judge" / "j17_final" /
                 "why_thresholds.json").read_text())


def overlap(a: str, b: str) -> float:
    x, y = set(a.lower().split()), set(b.lower().split())
    return len(x & y) / max(1, len(x))


def copies_chat(reply: str, convo: str) -> bool:
    if len(reply.split()) < 4:
        return False
    lines = [l.split(": ", 1)[1] for l in convo.split("\n") if ": " in l]
    return any(overlap(reply, l) >= 0.7 for l in lines)


def main() -> None:
    pool, scores_p, inputs_p, out = map(Path, sys.argv[1:5])
    recs = j.read_jsonl(pool)
    sc = {r["id"]: r for r in j.read_jsonl(scores_p)}
    inp = {r["id"]: r for r in j.read_jsonl(inputs_p)}
    old = [c["judge"] for r in recs if r["id"] in sc for c in r["candidates"]]
    new = [x for r in recs if r["id"] in sc for x in sc[r["id"]]["score"]]
    mo, so, mn, sn = mean(old), pstdev(old), mean(new), pstdev(new)
    stats = {"moments": 0, "missing": 0, "changed": 0, "flagged_replies": 0, "replies": 0, "all_flagged": 0,
             "flag_rate": {t: 0 for t in BLOCK + ("copies_chat",)}, "old_pick_copies_chat": 0, "new_pick_copies_chat": 0,
             "old_pick_flagged": 0, "new_pick_flagged": 0, "old_pick_why": [0.0] * 10, "new_pick_why": [0.0] * 10}
    neg = open(out.with_suffix(".neg.jsonl"), "w", encoding="utf-8")
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            if r["id"] not in sc or not r.get("candidates"):
                stats["missing"] += 1
                continue
            s, cands = sc[r["id"]], r["candidates"]
            convo, replies = inp[r["id"]]["convo"], inp[r["id"]]["replies"]
            old_top = max(range(len(cands)), key=lambda k: cands[k]["pick"])
            flags = []
            for k, c in enumerate(cands):
                w = s["why"][k]
                c["why"] = dict(zip(WHY, w))
                fl = [t for t in BLOCK if w[WHY.index(t)] >= TH[t]] + (["copies_chat"] if copies_chat(replies[k], convo) else [])
                flags.append(fl)
                for t in fl:
                    stats["flag_rate"][t] += 1
                bonus = c["pick"] - c["judge"] / SPREAD
                c["judge_old"], c["judge_j17_raw"] = c["judge"], s["score"][k]
                c["judge"] = mo + so * (s["score"][k] - mn) / sn
                c["pick"] = c["judge"] / SPREAD + bonus
            keep = [k for k in range(len(cands)) if not flags[k]]
            if not keep:
                stats["all_flagged"] += 1
                keep = [min(range(len(cands)), key=lambda k: (len(flags[k]), max(s["why"][k][WHY.index(t)] / TH[t] for t in BLOCK)))]
            stats["flagged_replies"] += sum(bool(x) for x in flags)
            stats["replies"] += len(cands)
            new_top = max(keep, key=lambda k: cands[k]["pick"])
            stats["moments"] += 1
            stats["changed"] += new_top != old_top
            for name, k in (("old", old_top), ("new", new_top)):
                stats[f"{name}_pick_copies_chat"] += copies_chat(replies[k], convo)
                stats[f"{name}_pick_flagged"] += bool(flags[k])
                stats[f"{name}_pick_why"] = [a + b for a, b in zip(stats[f"{name}_pick_why"], s["why"][k])]
            bad = [{**cands[k], "flags": flags[k]} for k in range(len(cands)) if flags[k] and k not in keep]
            if bad:
                neg.write(json.dumps({"id": r["id"], "candidates": bad}, ensure_ascii=False) + "\n")
            r = {**r, "candidates": [cands[k] for k in keep]}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    neg.close()
    m = stats["moments"]
    rep = {"moments": m, "missing": stats["missing"], "top_pick_changed": round(stats["changed"] / m, 3),
           "replies_flagged": round(stats["flagged_replies"] / stats["replies"], 3),
           "flag_rate": {t: round(v / stats["replies"], 3) for t, v in stats["flag_rate"].items()},
           "moments_all_flagged": stats["all_flagged"],
           "pick_copies_chat_old_vs_new": [round(stats["old_pick_copies_chat"] / m, 4), round(stats["new_pick_copies_chat"] / m, 4)],
           "pick_flagged_old_vs_new": [round(stats["old_pick_flagged"] / m, 3), round(stats["new_pick_flagged"] / m, 3)],
           "pick_why_mean_old_vs_new": {t: [round(stats["old_pick_why"][k] / m, 3), round(stats["new_pick_why"][k] / m, 3)]
                                        for k, t in enumerate(WHY)}}
    print(json.dumps(rep, indent=1))
    out.with_suffix(".report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
