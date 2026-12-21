"""Create a separate A/B pool from the experimental ten-block model.

Existing pools and votes are never modified. Reserved evaluation messages and
previous review prompts are excluded by normalized text as well as ID.
"""
import json
from pathlib import Path
import random
import sqlite3
from types import SimpleNamespace

import lm_ab_prepare as p
import lm_preference_followup as followup
import lm_refine_pairs as human
from lm_ab_review import PRIOR, choose_pair, question_kind


def main():
    directory = p.OUTPUT.parent
    output = directory / "deep10_pool.json"
    round_name = "ab_deep10_preference_20261118"
    path = p.st.round_dir(round_name)
    if output.exists() or path.exists():
        raise SystemExit("Batch already exists; refusing to overwrite it.")
    blocked_ids, blocked_text = set(), set()
    for pool_path in (directory / "pool.json", directory / "open_pool.json"):
        if pool_path.exists():
            for row in json.loads(pool_path.read_text(encoding="utf-8"))["prompts"]:
                blocked_ids.add(row["id"])
                blocked_text.add(human.normalize(row["message"]))
    with sqlite3.connect(directory / "votes.sqlite3") as db:
        for prompt_id, message in db.execute("SELECT prompt, message FROM cards"):
            blocked_ids.add(prompt_id)
            blocked_text.add(human.normalize(message))
    for panel in (followup.PANEL, followup.OTHER_PANEL):
        for item in p.rj.j.read_jsonl(panel):
            blocked_ids.add(item["id"])
            blocked_text.add(followup.message(item))
    for row in p.rj.j.read_jsonl(followup.HUMAN / "heldout.jsonl"):
        blocked_ids.add(row["prompt"]["id"])
        blocked_text.add(followup.message(row["prompt"]))
    gold_ids = set(json.loads(followup.GOLD.read_text(encoding="utf-8")))
    blocked_ids.update(gold_ids)
    for name in ("round1", "round1b"):
        for item in p.rj.j.read_jsonl(p.rj.j.PRIVATE / "selftrain" / name / "prompts.jsonl"):
            if item["id"] in gold_ids:
                blocked_text.add(followup.message(item))
    selected = []
    for row in p.prompts(800, 181129, open_ended=True, excluded=blocked_ids):
        text = human.normalize(row["context"][0]["text"])
        if text not in blocked_text:
            selected.append(row)
            blocked_text.add(text)
        if len(selected) == 64:
            break
    if len(selected) < 64:
        raise RuntimeError("Not enough distinct, non-reserved prompts")
    path.mkdir(parents=True, exist_ok=False)
    prompt_path = path / "prompts.jsonl"
    p.st.write_jsonl(prompt_path, selected)
    p.torch.set_num_threads(4)
    p.torch.set_num_interop_threads(1)
    p.torch.cuda.set_per_process_memory_fraction(.45, 0)
    checkpoint = p.rj.j.PRIVATE / "experiments" / "preference_followup_candidate" / "model.pt"
    p.st.generate(SimpleNamespace(round=round_name, shard="0/1", checkpoint=str(checkpoint),
        device="cuda", seed=181129, n=16, max_tokens=54, temperature=.8, top_p=.95, every=16, show=0))
    pool = p.score_pool(path, prompt_path)
    ready = [dict(row, checkpoint="deep10_preference_candidate") for row in pool.values()
             if choose_pair(row["options"], PRIOR, 0, random.Random(0), question_kind(row["message"]))]
    if not ready:
        raise RuntimeError("No usable comparisons produced")
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps({"checkpoint": "deep10_preference_candidate", "prompts": ready},
                                    ensure_ascii=False), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"published_prompts": len(ready),
                      "candidate_replies": sum(len(row["options"]) for row in ready)}), flush=True)


if __name__ == "__main__":
    main()
