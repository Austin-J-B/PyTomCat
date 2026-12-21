"""'Why' tags for graded replies, from a big model (local research, 2026-11-25; plan in docs/research/judge_plan.md).

AJ 2026-11-25: distil a big model's reasons into the 1.7B judge, so it says why a reply scores the way it does
instead of only guessing a star rating. The goal is "sounds like a real member", not "is a good reply". One call per
conversation (all its replies listed, shuffled), temperature 0, provider data_collection=deny, raw responses cached
so reruns cost nothing. Tags (any number per reply):
  generic     filler that could follow almost any message (AJ's G tag)
  specific    picks up a concrete detail from the chat (AJ's S tag)
  wrong       misreads the chat, gets a fact wrong, or doesn't make sense in context (AJ's W tag)
  botlike     sounds like an assistant or a bot, not a person in a group chat (AJ's B tag)
  contradicts contradicts itself or something its speaker said earlier (AJ's C tag)
  repeats     mostly echoes or copies a message already in the chat
  funny       actually funny or playful the way members are
  natural     phrasing, length and tone like the members' own messages
  overdone    longer, more elaborate or more enthusiastic than a chat reply would be
  nonsense    garbled, broken or unreadable text
Writes (private) grading/why_<model>.jsonl for AJ's graded set ({"rid", "tags"}), or with --panel
reply_judge/panel_why_<model>.jsonl ({"round", "prompt", "reply", "tags"}). --compare scores a labels file against
AJ's own G/S/W/B tags.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge_why_tags.py --model google/gemini-3.8-flash
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge_why_tags.py --compare grading/why_google_gemini-3.8-flash.jsonl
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
import lm_grade_target_check as tc
import lm_panel_judge as panel

PRIVATE = tc.PRIVATE
TAGS = ("generic", "specific", "wrong", "botlike", "contradicts", "repeats", "funny", "natural", "overdone", "nonsense")
AJ_TAG = {"generic": "G", "specific": "S", "wrong": "W", "botlike": "B", "contradicts": "C"}

SYSTEM = """You read a Discord group chat (a college cat club's server) and some candidate replies. One message is
marked >>> as the message being replied to. Some replies were written by real members, some by a small chat model
imitating them; you are not told which.

The goal for a reply is to sound like a real member of this chat replying: fitting, accurate, casual. It is NOT to be
helpful, polite or polished. Short, lowercase, slangy, swearing, or a single emoji can all be perfectly good replies.
Don't penalize a reply for being short or informal, and don't reward it for being thorough.

Tag each reply with every tag that clearly applies. When unsure, leave the tag off. Most replies get 1 to 3 tags.

generic: filler that would fit after almost any message ("lol", "so cute", "omg same", "that's crazy").
  Not generic: a short reply that still reacts to this message in particular ("rip his tail lmao").
specific: uses a concrete detail from the chat (a name, an event, a thing someone said).
  Not specific: only restating the topic in general words.
wrong: misreads what was said, gets a fact about the chat wrong, or makes no sense as a reply to it.
  Not wrong: a joke, an opinion, or a mild tangent that members would follow.
botlike: reads like an assistant or a customer-service bot (offers help, explains, summarizes, "Great question!").
  Not botlike: simply odd, or simply bad. Use other tags for those.
contradicts: says something that clearly conflicts with itself, or with what its own speaker said earlier.
  Not contradicts: disagreeing with someone else, or changing topic.
repeats: most of the reply copies or closely echoes a message already in the chat.
  Not repeats: quoting a word or two, or answering a question with its own words.
funny: a member would likely laugh or play along.
  Not funny: just using "lol" or an emoji.
natural: wording, length and tone fit right in with the members' own messages.
  Not natural: stiff, too formal, oddly worded, or clearly off in tone.
overdone: much longer, more elaborate, or more excited than a reply in this chat would be.
  Not overdone: a normal one- or two-sentence reply.
nonsense: garbled, broken, cut off mid-word, or unreadable.
  Not nonsense: a reply that is readable but wrong (that is "wrong").

Answer with one JSON object and nothing else, like:
{"1": ["generic", "natural"], "2": ["specific", "funny", "natural"], "3": ["botlike", "overdone"], "4": ["wrong"]}"""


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
        if not isinstance(v, list):
            return None
        out[k] = sorted({t for t in v if t in TAGS})
    return out


def compare(path: Path) -> None:
    """How well the big model's tags match AJ's own tags on AJ's graded replies."""
    aj = {}
    for line in (PRIVATE / "grading" / "aj_grades.jsonl").read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        aj[g["rid"]] = g
    got = {r["rid"]: r["tags"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    rids = [r for r in got if r in aj]
    print(f"{len(rids)} replies with both")
    print("tag          AJ n  model n  both  precision  recall")
    for t, a in AJ_TAG.items():
        y = [a in aj[r]["tags"] for r in rids]
        p = [t in got[r] for r in rids]
        both = sum(x and z for x, z in zip(y, p))
        print(f"{t:12} {sum(y):5} {sum(p):8} {both:5}  {both / max(sum(p), 1):9.2f}  {both / max(sum(y), 1):6.2f}")
    import statistics as st
    print("mean AJ stars by model tag:")
    for t in TAGS:
        on = [aj[r]["stars"] for r in rids if t in got[r]]
        off = [aj[r]["stars"] for r in rids if t not in got[r]]
        if on and off:
            print(f"  {t:12} n={len(on):4}  {st.mean(on):.2f} vs {st.mean(off):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/gemini-3.8-flash")
    ap.add_argument("--reasoning", default="low", help="'low' or 'off'")
    ap.add_argument("--panel", action="store_true", help="tag the LLM panel's ~20k graded replies instead")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--env", type=Path, default=PRIVATE / "openrouter.env")
    ap.add_argument("--compare", type=Path, default=None, help="score this labels file against AJ's tags, no calls")
    args = ap.parse_args()
    if args.compare:
        compare(args.compare if args.compare.is_absolute() else PRIVATE / args.compare)
        return
    convos = tc.panel_convos() if args.panel else \
        [json.loads(l) for l in tc.SET.read_text(encoding="utf-8").splitlines() if l.strip()]
    convos = convos[: args.limit] if args.limit else convos
    session = panel.session_from(args.env)
    raw = PRIVATE / "grading" / "why_raw"
    raw.mkdir(parents=True, exist_ok=True)
    cost = [0.0]

    def one(c):
        user = tc.user_prompt(c)
        key = hashlib.sha256(json.dumps([args.model, args.reasoning, SYSTEM, user]).encode()).hexdigest()[:20]
        path = raw / f"{key}.json"
        if path.exists():
            text = json.loads(path.read_text(encoding="utf-8"))["text"]
        else:
            text, usage = panel.call(session, args.model, SYSTEM, user, args.reasoning if args.reasoning == "low" else None,
                                     4000)
            cost[0] += usage.get("cost", 0)
            path.write_text(json.dumps({"text": text, "usage": usage}), encoding="utf-8")
        return c, parse(text, len(c["replies"]))

    labels, failed = [], 0
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for c, got in pool.map(one, convos):
            if got is None:
                failed += 1
                continue
            for k, r in enumerate(c["replies"]):
                labels.append((r, got[k]))
    slug = args.model.replace("/", "_")
    out = PRIVATE / ("reply_judge" if args.panel else "grading") / f"{'panel_' if args.panel else ''}why_{slug}.jsonl"
    if not args.limit:
        with out.open("w", encoding="utf-8") as f:
            for r, tags in labels:
                if args.panel:
                    name, pid, text = r["rid"]
                    row = {"round": name, "prompt": pid, "reply": text, "tags": tags}
                else:
                    row = {"rid": r["rid"], "tags": tags}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {t: sum(t in tags for _, tags in labels) for t in TAGS}
    print(json.dumps({"conversations": len(convos) - failed, "failed": failed, "replies": len(labels),
                      "cost_usd": round(cost[0], 4), "tag_counts": counts, "out": str(out) if not args.limit else None}))


if __name__ == "__main__":
    main()
