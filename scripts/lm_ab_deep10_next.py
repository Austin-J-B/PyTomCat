"""Stage, manually curate, and publish another separate ten-block review pool."""
import json
import random
import sqlite3
import sys
from types import SimpleNamespace

import lm_ab_prepare as p
import lm_preference_followup as followup
import lm_refine_pairs as human
from lm_ab_review import PRIOR, choose_pair, question_kind

directory = p.OUTPUT.parent
round_name = "ab_deep10_followup_20261118"
path = p.st.round_dir(round_name)
output = directory / "deep10_pool_followup.json"
source = path / "proposed.jsonl"
approved = path / "approved_ids.json"


def prepare():
    if output.exists() or (path.exists() and not source.exists()):
        raise SystemExit("Round already exists; refusing to overwrite it.")
    ids, texts = set(), set()
    for file in (directory / "pool.json", directory / "open_pool.json", *directory.glob("deep10_pool*.json")):
        if file.exists():
            for row in json.loads(file.read_text(encoding="utf8"))["prompts"]:
                ids.add(row["id"])
                texts.add(human.normalize(row["message"]))
    with sqlite3.connect((directory / "votes.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as db:
        for pid, message in db.execute("SELECT prompt, message FROM cards"):
            ids.add(pid)
            texts.add(human.normalize(message))
    for file in (followup.PANEL, followup.OTHER_PANEL):
        for item in p.rj.j.read_jsonl(file):
            ids.add(item["id"])
            texts.add(followup.message(item))
    for row in p.rj.j.read_jsonl(followup.HUMAN / "heldout.jsonl"):
        ids.add(row["prompt"]["id"])
        texts.add(followup.message(row["prompt"]))
    gold_ids = set(json.loads(followup.GOLD.read_text(encoding="utf8")))
    ids.update(gold_ids)
    for name in ("round1", "round1b"):
        for item in p.rj.j.read_jsonl(p.rj.j.PRIVATE / "selftrain" / name / "prompts.jsonl"):
            if item["id"] in gold_ids:
                texts.add(followup.message(item))
    selected = p.rj.j.read_jsonl(source) if source.exists() else []
    for row in selected:
        ids.add(row["id"])
        texts.add(human.normalize(row["context"][0]["text"]))
    for seed in (181130, 181131, 181132):
        for row in p.prompts(800, seed, open_ended=True, excluded=ids):
            text = human.normalize(row["context"][0]["text"])
            if text not in texts:
                texts.add(text)
                ids.add(row["id"])
                selected.append(row)
            if len(selected) == 400:
                break
        if len(selected) == 400:
            break
    path.mkdir(parents=True, exist_ok=True)
    p.st.write_jsonl(source, selected)
    print(f"Prepared {len(selected)} prompts for manual screening.", flush=True)


def generate():
    if output.exists():
        raise SystemExit("Pool exists; refusing to overwrite it.")
    allowed = set(json.loads(approved.read_text(encoding="utf8")))
    rows = [row for row in p.rj.j.read_jsonl(source) if row["id"] in allowed]
    if not rows or len(rows) != len(allowed):
        raise ValueError("Manual approval list is empty or invalid")
    prompt_path = path / "prompts.jsonl"
    if prompt_path.exists():
        raise SystemExit("Generation already started; refusing to overwrite it.")
    p.st.write_jsonl(prompt_path, rows)
    p.torch.set_num_threads(4)
    p.torch.set_num_interop_threads(1)
    p.torch.cuda.set_per_process_memory_fraction(.45, 0)
    checkpoint = p.rj.j.PRIVATE / "experiments" / "preference_followup_candidate" / "model.pt"
    p.st.generate(SimpleNamespace(round=round_name, shard="0/1", checkpoint=str(checkpoint),
        device="cuda", seed=181130, n=16, max_tokens=54, temperature=.8, top_p=.95, every=16, show=0))
    pool = p.score_pool(path, prompt_path)
    ready = [dict(row, checkpoint="deep10_preference_candidate") for row in pool.values()
             if choose_pair(row["options"], PRIOR, 0, random.Random(0), question_kind(row["message"]))]
    if not ready:
        raise RuntimeError("No usable comparisons produced")
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps({"checkpoint": "deep10_preference_candidate", "prompts": ready},
                               ensure_ascii=False), encoding="utf8")
    temp.replace(output)
    print(json.dumps({"published_prompts": len(ready), "replies": sum(len(r["options"]) for r in ready)}), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["generate"]:
        generate()
    else:
        raise SystemExit("Use prepare or generate")
