"""Which message does each graded reply answer? (local research, 2026-11-25)

AJ, grading /grade: most tries answer an earlier message in the chat instead of the highlighted one (the highlighted
message changes topic, the tries stay on the old one). A tag added a third of the way through grading would make the
untagged early grades look like "answers the highlighted message", so instead one outside model labels every reply
in grading/grade_set.jsonl, graded or not:
  H  answers the highlighted message
  E  fits an earlier message / the earlier topic better than the highlighted one
  B  fits both about equally (general reaction, or the topics overlap)
  N  fits neither (random, nonsense)
plus, for E, which earlier message. One call per conversation (all its replies listed, shuffled with the page's
order); temperature 0, low reasoning (gemini-3.8-flash cannot turn it off), provider data_collection=deny, raw responses cached so reruns cost nothing.
Writes grading/target_check.jsonl (private), one line per reply: {"rid", "label", "earlier", "model"}. AJ's grades
are never read or changed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_grade_target_check.py --limit 5 --show
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_grade_target_check.py
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_panel_judge as panel

PRIVATE = Path(__file__).resolve().parents[1] / "cache" / "tomcat_lm"
GRADING = PRIVATE / "grading"
SET = GRADING / "grade_set.jsonl"
OUT = GRADING / "target_check.jsonl"
RAW = GRADING / "target_check_raw"
MODEL = "google/gemini-3.8-flash"
LABELS = {"H", "E", "B", "N"}

SYSTEM = """You read a Discord group chat and some candidate replies. One message in the chat is marked >>> as the
message being replied to. For each candidate reply, decide WHICH message it responds to. This is not about quality:
a great reply to the wrong message is still the wrong message, and a dull "lol" can still answer the marked one.

Labels:
H = it responds to the marked message (its topic, question or mood).
E = it fits an EARLIER message or the earlier topic better than the marked message. Give that message's number.
B = it fits both about equally (a general reaction, or the marked message continues the same topic).
N = it fits nothing in the chat.

Answer with one JSON object and nothing else, one entry per reply, like:
{"1": {"label": "H"}, "2": {"label": "E", "earlier": 3}, "3": {"label": "B"}}"""


def user_prompt(c: dict) -> str:
    lines = []
    for k, m in enumerate(c["context"]):
        mark = ">>> " if k == c["parent"] else ""
        text = m["text"] + (" [image]" if m.get("photo") else "")
        lines.append(f"{mark}[{k + 1}] {m['who']}: {text}")
    lines.append("")
    lines.append(f"The replies below are what {c['speaker']} might say next, replying to {c['re']}'s marked "
                 f"message [{c['parent'] + 1}].")
    for k, r in enumerate(c["replies"]):
        lines.append(f"Reply {k + 1}: {r['text']}")
    return "\n".join(lines)


def panel_convos() -> list[dict]:
    """The LLM panel's graded moments (reply_judge/rm_data.jsonl) in the grading set's shape, replies shuffled
    (seeded) so the order carries no hint. rid = (round, prompt, reply text), matching lm_judge17_data.py."""
    import random
    import lm_judge as j
    import lm_rm_data
    import lm_selftrain as st
    items = {}
    for name in lm_rm_data.ROUNDS:
        for it in j.read_jsonl(st.round_dir(name) / "prompts.jsonl"):
            items[(name, it["id"])] = it
    groups = {}
    for line in (PRIVATE / "reply_judge" / "rm_data.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        g = groups.setdefault((r["round"], r["prompt"]), {})
        g.setdefault(r["reply"], r["source"])
    rng = random.Random(20261125)
    out = []
    for (name, pid), replies in groups.items():
        it = items[(name, pid)]
        reps = [{"text": t, "source": s, "rid": [name, pid, t]} for t, s in replies.items()]
        rng.shuffle(reps)
        out.append({"id": f"{name}:{pid}", "parent": it["parent"], "speaker": f"member{it['speaker']}",
                    "re": f"member{it['re']}", "replies": reps,
                    "context": [{"who": f"member{m['s']}", "text": j.one_line(m["text"]),
                                 "photo": bool(m.get("photo") or m.get("img"))} for m in it["context"]]})
    return out


def parse(text: str, n: int) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for k in range(n):
        v = data.get(str(k + 1))
        if not isinstance(v, dict) or v.get("label") not in LABELS:
            return None
        earlier = v.get("earlier") if v["label"] == "E" else None
        out[k] = {"label": v["label"], "earlier": earlier if isinstance(earlier, int) else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=None, help="first N conversations only (spot check)")
    ap.add_argument("--index", type=int, nargs="*", default=None, help="only these conversations (0-based)")
    ap.add_argument("--show", action="store_true", help="print each conversation's labels (private terminal only)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--env", type=Path, default=PRIVATE / "openrouter.env")
    ap.add_argument("--panel", action="store_true",
                    help="label the LLM panel's ~20k graded replies instead (writes reply_judge/panel_target.jsonl)")
    args = ap.parse_args()
    if args.panel:
        convos = panel_convos()
    else:
        convos = [json.loads(l) for l in SET.read_text(encoding="utf-8").splitlines() if l.strip()]
    convos = convos[: args.limit] if args.limit else convos
    if args.index is not None:
        convos, args.limit = [convos[i] for i in args.index], len(args.index)
    session = panel.session_from(args.env)
    RAW.mkdir(parents=True, exist_ok=True)
    cost = [0.0]

    def one(c):
        user = user_prompt(c)
        key = hashlib.sha256(json.dumps([args.model, SYSTEM, user]).encode()).hexdigest()[:20]
        path = RAW / f"{key}.json"
        if path.exists():
            text = json.loads(path.read_text(encoding="utf-8"))["text"]
        else:
            text, usage = panel.call(session, args.model, SYSTEM, user, "low", 3000)
            cost[0] += usage.get("cost", 0)
            path.write_text(json.dumps({"text": text, "usage": usage}), encoding="utf-8")
        return c, parse(text, len(c["replies"]))

    labels, failed = {}, []
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for c, got in pool.map(one, convos):
            if got is None:
                failed.append(c["id"])
                continue
            for k, r in enumerate(c["replies"]):
                labels[json.dumps(r["rid"])] = {"rid": r["rid"], **got[k], "model": args.model, "source": r["source"]}
            if args.show:
                print(c["id"], " ".join(f"{r['source']}={got[k]['label']}" for k, r in enumerate(c["replies"])))
    if not args.limit:
        out = PRIVATE / "reply_judge" / "panel_target.jsonl" if args.panel else OUT
        with out.open("w", encoding="utf-8") as f:
            for row in labels.values():
                if args.panel:
                    name, pid, text = row["rid"]
                    row = {"round": name, "prompt": pid, "reply": text, "label": row["label"],
                           "earlier": row["earlier"], "model": row["model"]}
                else:
                    row = {k: v for k, v in row.items() if k != "source"}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    by = {}
    for row in labels.values():
        by.setdefault(row["source"], []).append(row["label"])
    print(json.dumps({"conversations": len(convos) - len(failed), "failed": len(failed), "replies": len(labels),
                      "cost_usd": round(cost[0], 4)}))
    print("source  |   n |   H     E     B     N")
    for src in ("real", "pick", "try", "replay", "model"):
        ls = by.get(src, [])
        if ls:
            print(f"{src:7} | {len(ls):3} | " + " ".join(f"{ls.count(x) / len(ls):5.0%}" for x in "HEBN"))


if __name__ == "__main__":
    main()
