"""How sticky is TomCatGPT on names, and what do soft picker penalties do? (local research, 2026-11-24)

AJ: the bot keeps bringing up one name ("I don't want to block the behavior entirely, just control it"). In the
2026-11-24 #bot-spam scrape (cache/tomcat_lm/prod_logs/botspam_2026-11-24.jsonl, private) 9 of the bot's 17
mentions of that name came after it had already said it in the same reply thread.

Step 1 (--generate): rebuild every TomCatGPT thread from the scrape the way tomcat/handlers/tomcatgpt.py does
(reply chain, bot = speaker 2, people numbered by first appearance, "TomCatGPT," tag stripped), then sample the 4
prod candidates per thread with the prod engine (tomcat.lm.engine from the TomCatGPT checkout + its bundle) and save
each candidate's pick score and the person names it says (name lexicon, lm_name_leak.NameMatcher). Private output.

Step 2 (default): re-pick offline with two soft penalties added to the prod pick score
  - repeat: per person name the bot already said earlier in this thread (stickiness),
  - absent: per person name nobody in this thread said (out of nowhere),
and report, per setting, how often the pick names anyone / an absent person / a name the bot already used, and how
much pick score was given up (mean drop vs the prod pick). Aggregate numbers only; no text or names printed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_name_stickiness.py --generate
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_name_stickiness.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
PRIVATE = ROOT / "cache" / "tomcat_lm"
SCRAPE = PRIVATE / "prod_logs" / "botspam_2026-11-24.jsonl"
OUT = PRIVATE / "analysis" / "names" / "stickiness_candidates.jsonl"
CALL = re.compile(r"^\W*tom\s*cat\s*gpt\b[\s,:.!?-]*", re.I)
REPEAT = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
ABSENT = (0.0, 0.5, 1.0, 2.0)


def threads():
    """(bot reply id, thread messages for the engine, people names said earlier by people / by the bot)."""
    msgs = [json.loads(l) for l in SCRAPE.read_text(encoding="utf-8").splitlines() if l.strip()]
    by = {m["id"]: m for m in msgs}
    out = []
    for m in msgs:
        if not m["bot"] or m["reply_to"] not in by or by[m["reply_to"]]["bot"]:
            continue
        chain, node = [], by[m["reply_to"]]
        while node is not None and len(chain) < 20:
            chain.append(node)
            node = by.get(node["reply_to"])
        chain.reverse()
        speakers, thread = {}, []
        for c in chain:
            if c["bot"]:
                s = 2
            else:
                speakers.setdefault(c["author_id"], 1 if not speakers else min(8, len(speakers) + 2))
                s = speakers[c["author_id"]]
            text = c["content"] if c["bot"] else CALL.sub("", c["content"])
            if text.strip():
                thread.append({"s": s, "text": text[:2000]})
        while thread and thread[0]["s"] == 2:
            thread.pop(0)
        if thread and thread[-1]["s"] != 2:
            out.append((m["id"], thread, [p["author"] for p in chain if not p["bot"]]))
    return out


def generate(args):
    sys.path.insert(0, str(args.engine_root))
    import torch
    from tomcat.lm import engine as E
    from lm_name_leak import NameMatcher, LEXICON
    matcher = NameMatcher(json.loads(LEXICON.read_text(encoding="utf-8"))["names"])
    eng = E.Engine(args.engine_root / "cache" / "tomcatgpt", threads=args.threads, verify=False)
    rows = threads()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for k, (rid, thread, authors) in enumerate(rows):
            tok = eng.tokenizer
            session = {"year": 2026, "channel": E.CHANNEL, "msgs": thread}
            prefix = tok.session_tokens(session, tags=True)[:-1] + [f"<s{E.BOT_SPEAKER}>"]
            item = {"year": 2026, "channel": E.CHANNEL, "context": thread, "speaker": E.BOT_SPEAKER,
                    "re": thread[-1]["s"]}
            gen = torch.Generator().manual_seed(1000 + k)
            n = E.MEOW_CANDIDATES if E.is_meow(thread[-1]["text"]) else E.CANDIDATES
            scored = eng.scored_candidates(prefix, item, thread, gen, n, [])
            people = matcher.present([m["text"] for m in thread if m["s"] != 2] + authors)
            bot_said = set().union(*[matcher.names(m["text"]) for m in thread if m["s"] == 2]) if thread else set()
            cands = [{"score": s, "names": sorted(matcher.names(t))} for s, _, t in scored]
            f.write(json.dumps({"rid": rid, "turns": len(thread), "people": sorted(people),
                                "bot_said": sorted(bot_said), "cands": cands}) + "\n")
            if k % 100 == 0:
                print(json.dumps({"done": k, "of": len(rows)}), flush=True)


def report():
    rows = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["cands"]]
    print(json.dumps({"threads": len(rows), "candidates": sum(len(r["cands"]) for r in rows)}))
    print("repeat absent | names anyone | absent name | repeats own name | score given up")
    for rep in REPEAT:
        for ab in ABSENT:
            stats = [0, 0, 0, 0.0]
            for r in rows:
                said, here = set(r["bot_said"]), set(r["people"]) | set(r["bot_said"])
                best = max(r["cands"], key=lambda c: c["score"])

                def adj(c):
                    names = set(c["names"])
                    return c["score"] - rep * len(names & said) - ab * len(names - here)
                pick = max(r["cands"], key=adj)
                names = set(pick["names"])
                stats[0] += bool(names)
                stats[1] += bool(names - here)
                stats[2] += bool(names & said)
                stats[3] += best["score"] - pick["score"]
            n = len(rows)
            print(f"{rep:6} {ab:6} | {stats[0] / n:12.2%} | {stats[1] / n:11.2%} | {stats[2] / n:16.2%} | "
                  f"{stats[3] / n:.3f}")
    any_c = sum(bool(c["names"]) for r in rows for c in r["cands"]) / sum(len(r["cands"]) for r in rows)
    print(f"all candidates naming anyone: {any_c:.2%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--engine-root", type=Path, default=ROOT.parent / "PyTomCat-tomcatgpt")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    if args.generate:
        generate(args)
    report()


if __name__ == "__main__":
    main()
