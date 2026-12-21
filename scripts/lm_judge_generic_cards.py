"""Prepare judge-only A/B cards comparing a generic answer with a rated reply.

The user previously marked the substantive answer acceptable. The generic
answer is the exact text of a real server message. Neither outcome is assumed.
"""
from collections import Counter
from hashlib import sha256
import json
import random
import sqlite3

import lm_ab_prepare as p
import lm_refine_pairs as human
from lm_tokenizer import Tokenizer


def main():
    directory = p.OUTPUT.parent
    name = "ab_judge_generic_20261118"
    path = p.st.round_dir(name)
    output = directory / "deep10_pool_judge_generic.json"
    if path.exists() or output.exists():
        raise SystemExit("Round already exists; refusing to overwrite it")
    with sqlite3.connect((directory / "votes.sqlite3").resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        votes = [dict(row) for row in db.execute("SELECT * FROM cards WHERE choice='both' ORDER BY id")]
    sources = human.ab_sources()
    tok = Tokenizer.load(p.rj.j.CORPUS / "tokenizer_6000.json")
    rng = random.Random(181137)
    rng.shuffle(votes)
    prompts, candidates, seen = [], [], set()
    for vote in votes:
        source = next((s for s in sources.get(vote["prompt"], []) if vote["a"] in s[1] and vote["b"] in s[1]), None)
        if source is None:
            continue
        item, options, _ = source
        message = human.normalize(vote["message"])
        if message in seen:
            continue
        substantive = [text for text in (vote["a"], vote["b"]) if len(text.split()) >= 4 and text.casefold() != "idk"]
        if not substantive:
            continue
        chosen = rng.choice(substantive)
        # A new ID allows an additional comparison for an already rated message.
        pid = sha256(("judge-generic-v1 " + vote["prompt"]).encode()).hexdigest()[:20]
        item = {**item, "id": pid, "judge_only": True}
        prompts.append(item)
        candidates.append({"id": pid, "candidates": [
            {"text": chosen, "tokens": options[chosen], "count": 1},
            {"text": "idk", "tokens": p.rj.reply_tokens(tok, item, "idk"), "count": 1}]})
        seen.add(message)
        if len(prompts) == 50:
            break
    if len(prompts) < 10:
        raise ValueError("Too few eligible previously accepted replies")
    path.mkdir(parents=True, exist_ok=False)
    prompt_file = path / "prompts.jsonl"
    p.st.write_jsonl(prompt_file, prompts)
    p.st.write_jsonl(path / "candidates.jsonl", candidates)
    p.torch.set_num_threads(4)
    p.torch.set_num_interop_threads(1)
    p.torch.cuda.set_per_process_memory_fraction(.45, 0)
    pool = p.score_pool(path, prompt_file)
    ready = [dict(row, fixed_pair=True, checkpoint="judge_only_generic_contrast")
             for row in pool.values() if len(row["options"]) == 2]
    if not ready:
        raise ValueError("No usable cards")
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps({"checkpoint": "judge_only", "prompts": ready}, ensure_ascii=False), encoding="utf8")
    temp.replace(output)
    counts = Counter(human.hash_bucket(human.normalize(row["message"])) for row in ready)
    print(json.dumps({"published_cards": len(ready), "split_buckets": dict(counts)}), flush=True)


if __name__ == "__main__":
    main()
