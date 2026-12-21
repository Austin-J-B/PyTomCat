"""Training data for the 1.7B judge (local research, 2026-11-25; plan in docs/research/judge_plan.md).

Merges the LLM panel's grades (reply_judge/rm_data.jsonl, 0-4) with AJ's /grade stars (grading/aj_grades.jsonl,
1-5), AJ's G/S tags, and the Gemini reply-target labels (H/E/B/N; grading/target_check.jsonl, plus
reply_judge/panel_target.jsonl once the panel's replies are labelled). Writes reply_judge/judge17_data.jsonl:

  {"kind": "grade", "src": "panel"|"aj", "moment", "split", "fold", "source": model|real|pick|try|replay,
   "convo", "reply", "grade", "tags": {"G": 0/1, "S": 0/1} (aj only), "target": H|E|B|N|null,
   "pointer": 0-based index of the chat message the reply answers, or null, "rid",
   "why": 0/1 per WHY tag (Claude Haiku 5.5's reasons, scripts/lm_judge_why_tags.py) or null}
pointer: H -> the marked message; E -> the message Gemini named (an earlier one, or one after the marked message in
interleaved chats); B/N, a missing number or one that names the marked message -> null. Message k is line k + 1 of
"convo" (lm_rm_data.convo_text puts every message on one line).
  {"kind": "repeat", "src", "moment", "split", "fold", "convo_repeat", "convo_control", "reply"}

Splits follow AJ's grading set: AJ's 33 test conversations are test for every source (the panel graded the same
moments), AJ's 97 train conversations and the panel's train rows are train, the panel's val rows are val. "fold"
(0-4) is set for every moment of AJ's 130 conversations, for the 5-fold run; other moments get -1.

Self-repeat pairs: for a model reply X in a training moment, the same speaker is shown saying X earlier in the
conversation ("convo_repeat"), or saying Y, another reply from the same moment, at the same place
("convo_control"). The judge must score X lower after the repeat. Half the repeats drop one word, so near-copies
count too. Real prod self-copies are kept for evaluation only (lm_judge17_data.py writes them to
reply_judge/judge17_prod_repeats.jsonl): the bot's thread, its reply, and the earlier bot message it copied.

Real-vs-model pairs (AJ 2026-11-25: "sounds like a human" is the goal, not "is a good reply"): saved distill pools
whose moments come with the real member reply (selftrain/mk_distill + analysis/picks/mk_distill_u1_16.jsonl, 16
MuonKahuna tries each; selftrain/bon_bk1, 8 older-model tries each). The judge should score the real reply above the
model's tries. Moments that share a real-reply text with any of AJ's or the panel's held-out moments are dropped.
  {"kind": "realpair", "split": "train"|"val", "moment", "convo", "real", "tries": [...]}

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge17_data.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_judge_auto as auto
import lm_rm_data
import lm_selftrain as st
import glob

PRIVATE = Path(__file__).resolve().parents[1] / "cache" / "tomcat_lm"
OUT = PRIVATE / "reply_judge" / "judge17_data.jsonl"
PROD_OUT = PRIVATE / "reply_judge" / "judge17_prod_repeats.jsonl"
PANEL_TARGET = PRIVATE / "reply_judge" / "panel_target.jsonl"
WHY_MODEL = "anthropic_claude-haiku-5.5"
WHY = ("generic", "specific", "wrong", "botlike", "contradicts", "repeats", "funny", "natural", "overdone", "nonsense")
SCRAPE = PRIVATE / "prod_logs" / "botspam_2026-11-24.jsonl"
MARK = "   <-- MESSAGE BEING REPLIED TO"


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def replier(convo: str) -> str:
    m = re.search(r"^(member\d+) replies to ", convo, re.M)
    return m.group(1) if m else "member1"


def insert_line(convo: str, line: str, rng: random.Random) -> str:
    """Put `line` somewhere before the marked message (or before the last message if none is marked)."""
    lines = convo.split("\n")
    msgs = [k for k, l in enumerate(lines) if l.startswith("member") and ": " in l]
    marked = [k for k in msgs if l_marked(lines[k])]
    stop = marked[0] if marked else msgs[-1]
    spots = [k for k in msgs if k <= stop] or [stop]
    at = rng.choice(spots)
    return "\n".join(lines[:at] + [line] + lines[at:])


def l_marked(line: str) -> bool:
    return line.endswith(MARK)


def near_copy(text: str, rng: random.Random) -> str:
    words = text.split()
    if len(words) < 3 or rng.random() < 0.5:
        return text
    del words[rng.randrange(len(words))]
    return " ".join(words)


def prod_repeats() -> list[dict]:
    """Real bot self-copies from the prod thread scrape: bot reply whose text matches an earlier bot message in its
    reply chain (word-set overlap >= 0.5). The judge's check: scored after that thread vs after the same thread with
    the earlier copy removed."""
    if not SCRAPE.exists():
        return []
    msgs = read(SCRAPE)
    by = {m["id"]: m for m in msgs}

    def words(t):
        return set(re.findall(r"[a-z']+", t.lower()))

    out = []
    for m in msgs:
        if not m["bot"] or m["reply_to"] not in by or not m["content"].strip():
            continue
        chain, mid = [], m["reply_to"]
        while mid in by and len(chain) < 12:
            chain.append(by[mid])
            mid = by[mid]["reply_to"]
        chain.reverse()
        a = words(m["content"])
        hit = None
        for k, c in enumerate(chain):
            b = words(c["content"])
            if c["bot"] and a and len(a & b) / len(a | b) >= 0.5:
                hit = k
        if hit is None:
            continue
        speakers = {}
        for c in chain + [m]:
            key = "bot" if c["bot"] else c["author_id"]
            speakers.setdefault(key, len(speakers) + 1)

        def item(ctx):
            return {"context": [{"s": speakers["bot" if c["bot"] else c["author_id"]], "text": c["content"],
                                 "img": bool(c.get("attachments"))} for c in ctx],
                    "parent": len(ctx) - 1, "speaker": speakers["bot"],
                    "re": speakers["bot" if ctx[-1]["bot"] else ctx[-1]["author_id"]]}

        rest = chain[:hit] + chain[hit + 1:]
        if not rest:
            continue
        out.append({"id": m["id"], "reply": j.one_line(m["content"]), "convo_repeat": lm_rm_data.convo_text(item(chain)),
                    "convo_control": lm_rm_data.convo_text(item(rest))})
    return out


def main() -> None:
    rng = random.Random(20261125)
    grade_set = read(PRIVATE / "grading" / "grade_set.jsonl")
    aj = {}
    for g in read(PRIVATE / "grading" / "aj_grades.jsonl"):
        aj[g["rid"]] = g  # latest grade per reply wins
    target = {t["rid"]: (t["label"], t.get("earlier")) for t in read(PRIVATE / "grading" / "target_check.jsonl")}
    panel_target = {(t["round"], t["prompt"], t["reply"]): (t["label"], t.get("earlier")) for t in read(PANEL_TARGET)}
    why_aj = {json.dumps(t["rid"]): t["tags"] for t in read(PRIVATE / "grading" / f"why_{WHY_MODEL}.jsonl")}
    why_panel = {(t["round"], t["prompt"], t["reply"]): t["tags"]
                 for t in read(PRIVATE / "reply_judge" / f"panel_why_{WHY_MODEL}.jsonl")}

    def why(tags):
        return None if tags is None else [int(t in tags) for t in WHY]

    ids = [c["id"] for c in grade_set]
    order = ids[:]
    rng.shuffle(order)
    fold = {pid: k % 5 for k, pid in enumerate(order)}
    aj_split = {c["id"]: c["split"] for c in grade_set}
    items = {it["id"]: it for r in lm_rm_data.ROUNDS for it in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")}
    round_items = {(r, it["id"]): it for r in lm_rm_data.ROUNDS for it in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")}

    def pointer(item, got):
        if not got:
            return None
        label, earlier = got
        if label == "H":
            return item["parent"]
        if label == "E" and isinstance(earlier, int) and 1 <= earlier <= len(item["context"])                 and earlier - 1 != item["parent"]:
            return earlier - 1
        return None

    rows = []
    for c in grade_set:
        convo = lm_rm_data.convo_text(items[c["id"]])
        for r in c["replies"]:
            g = aj[r["rid"]]
            rows.append({"kind": "grade", "src": "aj", "moment": f"aj:{c['id']}", "split": c["split"],
                         "fold": fold[c["id"]], "source": r["source"], "convo": convo,
                         "reply": j.one_line(auto.reply_text({"text": r["text"]})), "grade": float(g["stars"]),
                         "tags": {t: int(t in g["tags"]) for t in ("G", "S")},
                         "target": (target.get(r["rid"]) or (None,))[0],
                         "pointer": pointer(items[c["id"]], target.get(r["rid"])), "rid": r["rid"],
                         "why": why(why_aj.get(json.dumps(r["rid"])))})
    for r in read(PRIVATE / "reply_judge" / "rm_data.jsonl"):
        pid = r["prompt"]
        split = ("test" if aj_split[pid] == "test" else "train") if pid in aj_split else r["split"]
        got = panel_target.get((r["round"], pid, r["reply"]))
        rows.append({"kind": "grade", "src": "panel", "moment": f"panel:{r['round']}:{pid}", "split": split,
                     "fold": fold.get(pid, -1), "source": r["source"], "convo": r["convo"], "reply": r["reply"],
                     "grade": float(r["mean"]), "tags": None,
                     "target": (got or (None,))[0], "pointer": pointer(round_items[(r["round"], pid)], got),
                     "rid": None, "why": why(why_panel.get((r["round"], pid, r["reply"])))})

    by_moment = {}
    for r in rows:
        by_moment.setdefault(r["moment"], []).append(r)
    repeats = []
    for moment, group in by_moment.items():
        head = group[0]
        if head["split"] == "test":
            continue
        model = [r for r in group if r["source"] != "real" and len(r["reply"].split()) >= 1]
        if len(model) < 2:
            continue
        x, y = rng.sample(model, 2)
        who = replier(head["convo"])
        seed = rng.random()
        rep = insert_line(head["convo"], f"{who}: {near_copy(x['reply'], rng)}", random.Random(seed))
        ctl = insert_line(head["convo"], f"{who}: {y['reply']}", random.Random(seed))
        repeats.append({"kind": "repeat", "src": head["src"], "moment": moment, "split": head["split"],
                        "fold": head["fold"], "convo_repeat": rep, "convo_control": ctl, "reply": x["reply"]})

    held = {r["reply"] for r in rows if r["source"] == "real" and (r["split"] != "train" or r["fold"] >= 0)}
    pools = [("mk_distill", PRIVATE / "selftrain" / "mk_distill" / "prompts.jsonl",
              [PRIVATE / "analysis" / "picks" / "mk_distill_u1_16.jsonl"]),
             ("bon_bk1", PRIVATE / "selftrain" / "bon_bk1" / "prompts.jsonl",
              sorted(Path(x) for x in glob.glob(str(PRIVATE / "selftrain" / "bon_bk1" / "candidates.s*.jsonl"))))]
    realpairs = []
    for name, pfile, cfiles in pools:
        cands = {c["id"]: c for f in cfiles for c in read(f)}
        for it in read(pfile):
            if it["id"] not in cands:
                continue
            real = j.one_line(it["real"])
            ctx = {j.one_line(m["text"]) for m in it["context"]}
            if not real.strip() or real in held or ctx & held:
                continue
            tries = []
            for c in cands[it["id"]]["candidates"]:
                t = j.one_line(auto.reply_text({"text": c["text"]}))
                if t.strip() and t != real and t not in tries:
                    tries.append(t)
            if tries:
                realpairs.append({"kind": "realpair", "moment": f"{name}:{it['id']}", "convo": lm_rm_data.convo_text(it),
                                  "real": real, "tries": tries[:8]})
    rng.shuffle(realpairs)
    for k, r in enumerate(realpairs):
        r["split"] = "val" if k < 400 else "train"
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows + repeats + realpairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    prod = prod_repeats()
    with PROD_OUT.open("w", encoding="utf-8") as f:
        for r in prod:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    count = {}
    for r in rows:
        k = f"{r['src']}_{r['split']}"
        count[k] = count.get(k, 0) + 1
    print(json.dumps({"grade_rows": count, "repeat_pairs": len(repeats), "realpair_moments": len(realpairs),
                      "aj_target_labels": sum(r["target"] is not None for r in rows if r["src"] == "aj"),
                      "panel_target_labels": sum(r["target"] is not None for r in rows if r["src"] == "panel"),
                      "pointer_labels": sum(r["pointer"] is not None for r in rows),
                      "why_labels": sum(r["why"] is not None for r in rows),
                      "pointer_is_marked": sum(r["pointer"] is not None and r["target"] == "H" for r in rows),
                      "prod_repeat_checks": len(prod), "out": str(OUT)}))


if __name__ == "__main__":
    main()
