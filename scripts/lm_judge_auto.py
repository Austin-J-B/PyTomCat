"""Automatic judges for the reply-judging items, checked against AJ's picks.

Reads cache/tomcat_lm/judge/items.jsonl (built by lm_judge.py) and scores every option
with each judge, so the judges can be compared with what AJ chose:

  context   local, no API: how much more likely our own model finds the reply after
            the conversation than after no conversation (per token), the lm_rerank idea.
            "fluent" adds the plain likelihood after the conversation, so word salad loses.
  llm       an outside model grades each option 0-3 with a rubric written from AJ's notes
            (OpenRouter, provider data_collection=deny; responses cached per prompt).

Checks reported (agreement.json):
  - AJ agreement: on items AJ judged, does the judge's best option match AJ's pick
    (AJ's 0 = "none make sense" counts as a match when the judge gives no option a 3)?
  - Real-reply test: on items that hide the real member's reply, how often does the
    judge rank it first? Free labels, no AJ time (AJ picked the real reply 3 of 4 times).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge_auto.py context
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge_auto.py llm --model deepseek/deepseek-v4-flash
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge_auto.py report
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j

SCORES = j.JUDGE / "auto"
EXTRA = re.compile(r"\s+\[(photo of [^\]]*|image)\]$")

RUBRIC = """You judge replies in a college cat club's Discord server. Members are students; they chat casually about cats they feed and trap (TNR), campus, classes and anything else. You see a few recent messages, one of them marked as the message being replied to, then several candidate replies. Some candidates were written by a small language model, one may be from a real member.

Grade each candidate as a reply to the marked message, given the conversation:
3 = makes sense: a member could plausibly send it as this reply (short replies like "yep" or "yes please" count if they fit).
2 = the right idea: it responds sensibly in intent, but part of the wording is off or doesn't make sense (e.g. "no, I'll be there after work (nonsense in brackets)" to "should I go grab one?").
1 = on topic, but doesn't really respond, or is confused or silly (e.g. "do you want me to get a map of the map?").
0 = gibberish, unrelated, or contradicts the conversation.
Casual style, slang, caps and typos are normal here and are not mistakes. "[photo]" means an image you cannot see; don't penalise a reply for reacting to an image.

Answer with JSON only: {"scores": [one integer per candidate, in order]}"""


def reply_text(option: dict) -> str:
    return EXTRA.sub("", option["text"]).strip()


def context_judge(args) -> None:
    import torch
    import lm_rerank
    import lm_sample
    from lm_tokenizer import Tokenizer

    tokenizer = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    device = torch.device(args.device)
    model, _ = lm_sample.load_model(Path(args.checkpoint), tokenizer, device)
    out = {}
    for item in j.read_jsonl(j.JUDGE / "items.jsonl"):
        session = {"year": item["year"], "channel": item["channel"], "msgs": item["context"]}
        opener = [f"<s{item['speaker']}>", "<re>", f"<s{item['re']}>"]
        prefix = tokenizer.session_tokens(session, tags=True)[:-1] + opener
        prefix = lm_sample.fit(prefix, model.cfg.max_length - 60)
        bare = lm_rerank.no_context_prefix(prefix)
        rows = []
        for option in item["options"]:
            msg = {"s": item["speaker"], "re": item["re"], "text": reply_text(option)}
            full = tokenizer.session_tokens({**session, "msgs": [msg]}, tags=True)[:-1]
            reply = full[full.index("<re>") + 2:][:58]  # message tokens through <eom>
            n = max(1, len(reply))
            with_ctx = lm_rerank.log_prob(model, tokenizer, prefix, reply, device) / n
            without = lm_rerank.log_prob(model, tokenizer, bare, reply, device) / n
            rows.append({"with_ctx": with_ctx, "without": without, "lift": with_ctx - without})
        out[item["id"]] = rows
    SCORES.mkdir(parents=True, exist_ok=True)
    (SCORES / "context.json").write_text(json.dumps({"checkpoint": args.checkpoint, "scores": out}), encoding="utf-8")
    print(f"scored {len(out)} items")


def llm_prompt(item: dict) -> str:
    lines = ["CONVERSATION (oldest first):"]
    for k, m in enumerate(item["context"]):
        extra = " [photo]" if m.get("photo") or m.get("img") else ""
        mark = "   <-- MESSAGE BEING REPLIED TO" if k == item["parent"] else ""
        lines.append(f"member{m['s']}: {j.one_line(m['text'])}{extra}{mark}")
    lines += ["", f"member{item['speaker']} replies to member{item['re']}'s marked message. CANDIDATE REPLIES:"]
    lines += [f"{k}. {j.one_line(reply_text(o))}" for k, o in enumerate(item["options"], 1)]
    return "\n".join(lines) + "\n"


def llm_judge(args) -> None:
    import lm_cat_fact_lines as lines
    import lm_cat_facts_agents as agents

    items = j.read_jsonl(j.JUDGE / "items.jsonl")[: args.limit or None]
    raw = SCORES / "raw" / re.sub(r"[^a-z0-9]+", "_", args.model.lower())
    raw.mkdir(parents=True, exist_ok=True)
    jobs = [(raw / f"{k:04d}.json", llm_prompt(it)) for k, it in enumerate(items)]
    session = agents.session_from(args.env)
    if args.low_reasoning:
        session = lines.low_reasoning(session)
    texts = agents.run_calls(jobs, args.model, RUBRIC, session, args.workers, args.max_tokens)
    out, bad = {}, 0
    for item, text in zip(items, texts):
        got = next((o["scores"] for o in agents.json_lines(text) if isinstance(o, dict) and isinstance(o.get("scores"), list)), None)
        if got is None or len(got) != len(item["options"]) or not all(isinstance(s, (int, float)) for s in got):
            bad += 1
            continue
        out[item["id"]] = [{"grade": float(s)} for s in got]
    name = "llm_" + raw.name
    (SCORES / f"{name}.json").write_text(json.dumps({"model": args.model, "scores": out}), encoding="utf-8")
    print(f"{name}: graded {len(out)} items, {bad} unparsable")


def judges() -> dict[str, dict]:
    """judge name -> {item id: [score per option]}; higher is better."""
    found = {}
    ctx = SCORES / "context.json"
    if ctx.exists():
        scores = json.loads(ctx.read_text(encoding="utf-8"))["scores"]
        found["context lift"] = {i: [r["lift"] for r in rows] for i, rows in scores.items()}
        found["context lift+fluent"] = {i: [r["lift"] + r["with_ctx"] for r in rows] for i, rows in scores.items()}
        found["fluent only"] = {i: [r["with_ctx"] for r in rows] for i, rows in scores.items()}
    for path in sorted(SCORES.glob("llm_*.json")):
        scores = json.loads(path.read_text(encoding="utf-8"))["scores"]
        found[path.stem] = {i: [r["grade"] for r in rows] for i, rows in scores.items()}
    return found


def report(args) -> None:
    items = {it["id"]: it for it in j.read_jsonl(j.JUDGE / "items.jsonl")}
    path = j.JUDGE / "labels.jsonl"
    labels = {l["id"]: l for l in j.read_jsonl(path)} if path.exists() else {}
    result = {}
    for name, scores in judges().items():
        agree = n_aj = top_real = n_real = 0
        picks = collections.Counter()
        for item_id, s in scores.items():
            item = items[item_id]
            sources = [o["source"] for o in item["options"]]
            # Grades tie often (several 3s): every tied-best option gets an equal share of credit.
            tied = [k for k in range(len(s)) if s[k] == max(s)]
            for k in tied:
                picks[sources[k]] += 1 / len(tied)
            if "real" in sources:
                n_real += 1
                top_real += (sources.index("real") in tied) / len(tied)
            if item_id in labels:
                n_aj += 1
                choice = labels[item_id]["choice"]
                if choice == 0:
                    agree += name.startswith("llm_") and max(s) < 3
                else:
                    agree += (choice - 1 in tied) / len(tied)
        picks = {k: round(v, 1) for k, v in picks.items()}
        top_real, agree = round(top_real, 1), round(agree, 1)
        result[name] = {"aj_agree": f"{agree}/{n_aj}", "real_first": f"{top_real}/{n_real}",
                        "real_first_rate": round(top_real / n_real, 3) if n_real else None,
                        "picks_by_source": dict(picks)}
        chance = sum(1 / len(items[i]["options"]) for i in scores if "real" in [o["source"] for o in items[i]["options"]])
        result[name]["real_first_chance"] = round(chance / n_real, 3) if n_real else None
        print(f"{name:34s} AJ agree {agree}/{n_aj}   real reply ranked first {top_real}/{n_real}"
              f" (chance {result[name]['real_first_chance']})   picks {dict(picks)}")
    (SCORES / "agreement.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def best(scores: list[float]) -> set[int]:
    return {k for k in range(len(scores)) if scores[k] == max(scores)}


def disagreements(args) -> None:
    """Items AJ should judge: the two LLM judges' best options don't overlap, or one judge has no answer."""
    found = judges()
    a, b = found[args.a], found[args.b]
    order = [it["id"] for it in j.read_jsonl(j.JUDGE / "items.jsonl")]
    ids = [i for i in order if i not in a or i not in b or not (best(a[i]) & best(b[i]))]
    out = j.JUDGE / "disagreements.json"
    out.write_text(json.dumps({"judges": [args.a, args.b], "ids": ids}, indent=1) + "\n", encoding="utf-8")
    print(f"{len(ids)} items where {args.a} and {args.b} disagree (or one has no answer) -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    c = sub.add_parser("context")
    c.add_argument("--checkpoint", default=str(j.MODELS["d1"]))
    c.add_argument("--device", default="cuda")
    l = sub.add_parser("llm")
    l.add_argument("--model", default="deepseek/deepseek-v4-flash")
    l.add_argument("--env", type=Path, default=j.PRIVATE / "openrouter.env")
    l.add_argument("--workers", type=int, default=8)
    l.add_argument("--limit", type=int, default=0)
    l.add_argument("--max-tokens", type=int, default=4000)
    l.add_argument("--low-reasoning", action="store_true")
    sub.add_parser("report")
    d = sub.add_parser("disagreements")
    d.add_argument("--a", default="llm_google_gemini_3_1_flash_lite")
    d.add_argument("--b", default="llm_deepseek_deepseek_v4_flash")
    args = ap.parse_args()
    {"context": context_judge, "llm": llm_judge, "report": report, "disagreements": disagreements}[args.step](args)


if __name__ == "__main__":
    main()
