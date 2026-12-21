"""AJ as the judge: pick the best reply out of a few, by typing a number.

Local research only; nothing is sent anywhere. Two steps:

  build   pick real conversations (training split) where a member used Discord's
          reply button, and have four models each write a reply to that message.
          On a quarter of the items the real member's reply is hidden among them
          as a fifth option (a calibration check: how often does a model beat a
          real member?). Writes cache/tomcat_lm/judge/items.jsonl.
  judge   show each conversation and its options; type the best option's number,
          0 if none of them makes sense. Answers are appended to
          cache/tomcat_lm/judge/labels.jsonl right away, so quitting and coming
          back later picks up where you left off.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge.py build
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge.py judge

The labels file is kept apart from the training and evaluation splits; using
it for training is a separate, explicit step.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
CORPUS = PRIVATE / "corpus_v2"
JUDGE = PRIVATE / "judge"
SWEEPS = PRIVATE / "sweeps"
MODELS = {
    "r1": SWEEPS / "stage_r_reg" / "r1_drop02_2x" / "model.pt",
    "d1": SWEEPS / "stage_d_finish" / "d1_cat_top2" / "model.pt",
    "e1": SWEEPS / "stage_e_synth" / "e1_top2_syn" / "model.pt",
    "e3": SWEEPS / "stage_e_synth" / "e3_mlp_nosyn" / "model.pt",
}
CONTEXT = 6          # messages shown before the reply
REAL_SHARE = 0.25    # items that also hide the real member's reply among the options
CHANNEL_CAP = 0.15   # most items any one channel may supply
WORDS = re.compile(r"[A-Za-z0-9']+")


def read_jsonl(path: Path) -> list[dict]:
    # split on "\n" only: str.splitlines() also breaks on U+2028 etc. inside message text
    return [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]


def unsuitable(text: str) -> bool:
    low = text.lower()
    return (not text.strip() or "@" in text or "http" in low or low.startswith("tomcat")
            or len(text) > 220)


def candidates(sessions, count: int, seed: int, split: str = "train") -> list[dict]:
    """Reply events from the requested split: one per session, spread over channels."""
    pool = []
    for session in sessions:
        if session.get("split") != split or "bot" in session["channel"]:
            continue
        msgs = session["msgs"]
        events = []
        for i, m in enumerate(msgs):
            target = m.get("re")
            if not i or not target or target == m["s"] or unsuitable(m["text"]) or len(WORDS.findall(m["text"])) < 2:
                continue
            window = msgs[max(0, i - CONTEXT):i]
            parent = next((j for j in range(len(window) - 1, -1, -1) if window[j]["s"] == target), None)
            if parent is None or len(WORDS.findall(window[parent]["text"])) < 3 or unsuitable(window[parent]["text"]):
                continue
            events.append((i, parent))
        if events:
            pool.append((session, events))
    rng = random.Random(seed)
    rng.shuffle(pool)
    # Channels in proportion to how much replying happens there, but no channel above
    # CHANNEL_CAP of the items, so the busiest one can't crowd out the rest.
    cap, per_channel, picked = max(1, int(count * CHANNEL_CAP)), collections.Counter(), []
    for session, events in pool:
        if len(picked) >= count:
            break
        if per_channel[session["channel"]] >= cap:
            continue
        per_channel[session["channel"]] += 1
        i, parent = rng.choice(events)
        msgs = session["msgs"]
        window = msgs[max(0, i - CONTEXT):i]
        picked.append({
            "id": f"{session['id']}:{i}", "channel": session["channel"], "year": session["year"],
            "context": [{k: v for k, v in m.items() if k in ("s", "text", "re", "img", "photo")} for m in window],
            "parent": parent, "speaker": msgs[i]["s"], "re": msgs[i]["re"], "real": msgs[i]["text"]})
    return picked


def build(args) -> None:
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lm_sample
    from lm_tokenizer import Tokenizer

    tokenizer = Tokenizer.load(CORPUS / "tokenizer_6000.json")
    device = torch.device(args.device)
    models = {name: lm_sample.load_model(path, tokenizer, device)[0] for name, path in MODELS.items()}
    banned = lm_sample.chat_banned_ids(tokenizer)
    generator = torch.Generator().manual_seed(args.seed)
    sessions = read_jsonl(CORPUS / "sessions.jsonl")
    items = candidates(sessions, args.count, args.seed)
    rng = random.Random(args.seed + 1)
    JUDGE.mkdir(parents=True, exist_ok=True)
    out = JUDGE / "items.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for n, item in enumerate(items, 1):
            session = {"year": item["year"], "channel": item["channel"], "msgs": item["context"]}
            opener = [f"<s{item['speaker']}>", "<re>", f"<s{item['re']}>"]
            prefix = tokenizer.session_tokens(session, tags=True)[:-1] + opener
            options, seen = [], {item["real"].strip().lower()}
            for name, model in models.items():
                text = ""
                for _ in range(4):  # resample empty replies and duplicates of another option
                    new = lm_sample.generate(model, tokenizer, prefix, device, 1, 80, args.temperature, 0.9,
                                             banned, generator)
                    lines = lm_sample.render(tokenizer, opener + new)
                    text = lines[0].split(": ", 1)[1].replace("  [cut off]", "").strip() if lines and ": " in lines[0] else ""
                    if text and text.lower() not in seen:
                        break
                seen.add(text.lower())
                options.append({"source": name, "text": text})
            if rng.random() < REAL_SHARE:
                options.append({"source": "real", "text": item["real"]})
            rng.shuffle(options)
            fh.write(json.dumps({**item, "options": options}, ensure_ascii=False) + "\n")
            if n % 50 == 0:
                print(f"{n}/{len(items)} built", flush=True)
    print(f"wrote {len(items)} items to {out}")


def one_line(text: str) -> str:
    return " / ".join(part.strip() for part in text.splitlines() if part.strip()) or "(no text)"


def show(item: dict, done: int, total: int) -> None:
    print("\n" + "-" * 72)
    print(f"[{done + 1}/{total}]  #{item['channel']}  {item['year']}")
    for k, m in enumerate(item["context"]):
        mark = "  <- being replied to" if k == item["parent"] else ""
        extra = " [photo]" if m.get("photo") or m.get("img") else ""
        print(f"   s{m['s']}: {one_line(m['text'])}{extra}{mark}")
    print(f"\n  s{item['speaker']} replies to s{item['re']}. Which reply makes the most sense?")
    for k, option in enumerate(item["options"], 1):
        print(f"   {k}) {one_line(option['text'])}")


def tally(labels: list[dict]) -> str:
    wins = collections.Counter(l["pick"] for l in labels)
    shown = collections.Counter(s for l in labels for s in l["sources"])
    parts = [f"{s} {wins[s]}/{shown[s]}" for s in sorted(shown)]
    return f"{len(labels)} judged; none-make-sense {wins['none']}; wins: " + ", ".join(parts)


def judge(args) -> None:
    items = read_jsonl(JUDGE / "items.jsonl")
    if args.only:  # e.g. judge/disagreements.json from lm_judge_auto.py: just the items the LLM judges split on
        wanted = set(json.loads(args.only.read_text(encoding="utf-8"))["ids"])
        items = [it for it in items if it["id"] in wanted]
    path = JUDGE / "labels.jsonl"
    labels = read_jsonl(path) if path.exists() else []
    if args.only:
        keep = {it["id"] for it in items}
        labels = [l for l in labels if l["id"] in keep]  # progress and tally for this queue only
    done = {l["id"] for l in labels}
    queue = [it for it in items if it["id"] not in done]
    print(f"{len(done)} already judged, {len(queue)} to go. Type a number, 0 = none make sense, "
          "s = skip, u = undo last, t = tally, q = quit.")
    k = 0
    while k < len(queue):
        item = queue[k]
        show(item, len(labels), len(items))
        answer = input("  > ").strip().lower()
        if answer == "q":
            break
        if answer == "t":
            print("  " + tally(labels))
            continue
        if answer == "u":
            if labels:
                undone = labels.pop()
                # Rewrite from the whole file (not this queue's view) so other answers survive.
                everything = read_jsonl(path)
                last = max(k for k, l in enumerate(everything) if l["id"] == undone["id"])
                del everything[last]
                path.write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in everything), encoding="utf-8")
                queue.insert(k, next(it for it in items if it["id"] == undone["id"]))
                print("  (undid the last answer)")
            continue
        if answer == "s":
            k += 1
            continue
        if not answer.isdigit() or int(answer) > len(item["options"]):
            print(f"  (type 0-{len(item['options'])}, s, u, t or q)")
            continue
        choice = int(answer)
        label = {"id": item["id"], "choice": choice,
                 "pick": "none" if choice == 0 else item["options"][choice - 1]["source"],
                 "sources": [o["source"] for o in item["options"]]}
        labels.append(label)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(label) + "\n")
        k += 1
        if len(labels) % 25 == 0:
            print("  " + tally(labels))
    print("\n" + tally(labels) + f"\nsaved to {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build")
    b.add_argument("--count", type=int, default=500)
    b.add_argument("--seed", type=int, default=1771)
    b.add_argument("--temperature", type=float, default=0.8)
    b.add_argument("--device", default="cuda")
    jp = sub.add_parser("judge")
    jp.add_argument("--only", type=Path, default=None, help="JSON with an 'ids' list: judge just those items")
    args = ap.parse_args()
    build(args) if args.step == "build" else judge(args)


if __name__ == "__main__":
    main()
