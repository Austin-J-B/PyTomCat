"""Prepare single-message A/B cards from the local G3 checkpoint and training corpus."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from types import SimpleNamespace

import torch

import lm_reply_judge as rj
import lm_reply_judge_v3 as v3
import lm_selftrain as st

ROUND = "ab_single_message_g3"
OUTPUT = rj.j.PRIVATE / "ab_review" / "pool.json"
CHECKPOINT = rj.j.SWEEPS / "stage_g" / "g3_cards_heavy" / "model.pt"
CHANNELS = {"cats-on-campus", "pictures-of-the-cats", "itty-bitty-kitty-commitee",
            "questions-and-suggestions", "general", "feeding-team"}
QUESTION = re.compile(r"^(?:what|who|when|where|which|why|how|do(?:es)?|did|can|could|should|is|are|has|have)\b", re.I)
OPEN_QUESTION = re.compile(r"^(?:what|who|when|where|which|why|how)\b", re.I)
VAGUE = re.compile(r"^(?:what(?:'s| is)|who(?:'s| is)|where(?:'s| is| are)|is|are|do|did|can)\s+"
                   r"(?:this|that|it|he|she|they|those|these)\b", re.I)


def prompts(count, seed, open_ended=False, excluded=()):
    rng = random.Random(seed)
    reservoirs = {channel: [] for channel in CHANNELS}
    seen = Counter()
    with (rj.j.CORPUS / "sessions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            channel = item["channel"]
            if item["split"] != "train" or channel not in reservoirs:
                continue
            suitable = []
            for message in item["msgs"]:
                text = message["text"].strip()
                if (not text.endswith("?") or not QUESTION.match(text) or VAGUE.match(text)
                        or (open_ended and (not OPEN_QUESTION.match(text)
                            or re.search(r"\b(?:this|that|him|her|they|these|those|it)\b", text, re.I)))
                        or not 4 <= len(text.split()) <= 23 or len(text) > 150
                        or rj.j.unsuitable(text) or "\n" in text or "<" in text
                        or message.get("photo") or message.get("img")):
                    continue
                suitable.append(text)
            if not suitable:
                continue
            text = rng.choice(suitable)
            row = {"id": sha256(text.casefold().encode()).hexdigest()[:20], "channel": channel, "year": item["year"],
                   "context": [{"s": 1, "text": text}], "parent": 0, "speaker": 2, "re": 1, "real": ""}
            seen[channel] += 1
            rows = reservoirs[channel]
            if len(rows) < count:
                rows.append(row)
            elif (index := rng.randrange(seen[channel])) < count:
                rows[index] = row
    pool = [row for channel in sorted(reservoirs) for row in reservoirs[channel]]
    rng.shuffle(pool)
    channels, selected = Counter(), {}
    for row in pool:
        if channels[row["channel"]] >= max(1, count // 3) or row["id"] in selected or row["id"] in excluded:
            continue
        selected[row["id"]] = row
        channels[row["channel"]] += 1
        if len(selected) == count:
            break
    print(json.dumps({"prompt_count": len(selected), "channels": channels}), flush=True)
    return list(selected.values())


def score_pool(path, prompt_path):
    quality = v3.ReplyQuality(v3.OUT, torch.device("cuda"))
    source = {p["id"]: p for p in rj.j.read_jsonl(prompt_path)}
    grouped = st.load_candidates(path)
    candidates = [(source[pid], row) for pid, group in grouped.items() if len(group) >= 2 for row in group
                  if len(row["text"]) <= 180 and "<" not in row["text"] and not rj.j.unsuitable(row["text"])]
    scored = [(item, row["tokens"]) for item, row in candidates]
    examples = [{**v3.encode(quality.tokenizer, item, reply, "coherence"), "item": item, "reply": reply}
                for item, reply in scored]
    v2 = rj.predict(quality.backbone, examples, quality.device, quality.tokenizer.id["<pad>"], size=32)
    voice = quality.score(scored, "voice")
    coherence = quality.score(scored, "coherence")
    pool = {}
    for (item, row), base, style, sense in zip(candidates, v2, voice, coherence, strict=True):
        prompt = pool.setdefault(item["id"], {"id": item["id"], "message": item["context"][0]["text"], "options": []})
        text = row["text"]
        prompt["options"].append({"text": text, "features": [round((g - 1.5) / 1.5, 5)
                                                            for g in (base, style, sense)]})
    return pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=181128)
    parser.add_argument("--open-ended", action="store_true", help="Build a separate batch of open-ended questions")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    round_name = f"{ROUND}_open" if args.open_ended else ROUND
    output = OUTPUT.with_name("open_batch.json") if args.open_ended else OUTPUT
    path = st.round_dir(round_name)
    path.mkdir(parents=True, exist_ok=True)
    prompt_path = path / "prompts.jsonl"
    if not prompt_path.exists():
        excluded = {row["id"] for row in json.loads(OUTPUT.read_text(encoding="utf-8"))["prompts"]} if args.open_ended and OUTPUT.is_file() else ()
        st.write_jsonl(prompt_path, prompts(args.count, args.seed, args.open_ended, excluded))
    st.generate(SimpleNamespace(round=round_name, shard="0/1", checkpoint=str(CHECKPOINT), device="cuda", seed=args.seed,
                                n=16, max_tokens=54, temperature=.8, top_p=.95, every=16, show=0))
    pool = score_pool(path, prompt_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    approved_path = output.parent / "approved_prompts.json"
    if args.open_ended:
        approved_path = output.parent / "approved_open_prompts.json"
    approved = set(json.loads(approved_path.read_text(encoding="utf-8"))) if approved_path.is_file() else pool.keys()
    ready = [row for row in pool.values() if row["id"] in approved and len(row["options"]) >= 2]
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps({"checkpoint": "g3_cards_heavy", "prompts": ready}, ensure_ascii=False), encoding="utf-8")
    temp.replace(output)
    print(json.dumps({"cards_available": len(ready), "candidates": sum(len(r["options"]) for r in ready)}), flush=True)


if __name__ == "__main__":
    main()
