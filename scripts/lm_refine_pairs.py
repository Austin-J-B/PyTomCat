"""Prepare a fixed, prompt-disjoint snapshot of local A/B supervision."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

import lm_ab_review as ab
import lm_dpo
import lm_reply_judge as judge
from lm_tokenizer import Tokenizer


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def hash_bucket(key):
    return int.from_bytes(sha256(("refine-v1 " + key).encode()).digest()[:8], "big") % 5


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ab_sources():
    sources = {}
    for path in sorted((judge.j.PRIVATE / "selftrain").glob("ab_*/candidates.jsonl")):
        items = {p["id"]: p for p in judge.j.read_jsonl(path.parent / "prompts.jsonl")}
        for row in judge.j.read_jsonl(path):
            tokens = {c["text"]: c["tokens"] for c in row["candidates"]}
            sources.setdefault(row["id"], []).append((items[row["id"]], tokens, path.parent.name))
    return sources


def explicit_pair(vote, sources, reviewed, tokenizer):
    a, b = vote["a"], vote["b"]
    item, options, name = next(src for src in sources[vote["prompt"]] if a in src[1] and b in src[1])
    assert normalize(item["context"][item["parent"]]["text"]) == normalize(vote["message"])
    if name.startswith("ab_judge_generic_") or item.get("benchmark_holdout"):
        # These deliberately constructed generic-answer contrasts are for
        # judging the judge, not for directly training the generator.
        return None
    choice = vote["choice"]
    if choice in {"a", "b"}:
        chosen, rejected = (options[a], options[b]) if choice == "a" else (options[b], options[a])
        source = "human_preference"
    elif choice == "neither" and item["id"] in reviewed and item.get("source_id") and item["real"]:
        chosen = judge.reply_tokens(tokenizer, item, item["real"])
        rejected = min([options[a], options[b]], key=lambda r: abs(len(chosen) - len(r)))
        source = "reviewed_member_reply"
    else:
        return None
    if chosen == rejected:
        return None
    return dict(prompt=item, chosen=chosen, rejected=rejected, weight=1., source=source, source_round=name)


def balance_training(rows):
    # Preserve most small-data preferences while making the weighted mean token gap zero.
    gaps = [len(r["chosen"]) - len(r["rejected"]) for r in rows]
    totals = {s: sum(abs(g) for g in gaps if g*s > 0) for s in (-1, 1)}
    for row, gap in zip(rows, gaps, strict=True):
        if gap:
            row["weight"] = min(totals.values()) / totals[1 if gap > 0 else -1]
    return [r for r in rows if r["weight"] > 0]


def prepare(output):
    review = judge.j.PRIVATE / "ab_review"
    with closing(sqlite3.connect((review / "votes.sqlite3").resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        votes = [dict(row) for row in db.execute("SELECT * FROM cards WHERE choice IS NOT NULL ORDER BY id")]
    sources = ab_sources()
    # Benchmark votes remain in SQLite but never update the preference snapshot
    # or become generator-training pairs.
    benchmark_votes = [v for v in votes if any(item.get("benchmark_holdout")
                       for item, _, _ in sources.get(v["prompt"], []))]
    votes = [v for v in votes if not any(item.get("benchmark_holdout")
             for item, _, _ in sources.get(v["prompt"], []))]
    held = {normalize(v["message"]) for v in votes if hash_bucket(normalize(v["message"])) == 0}
    train_votes = [v for v in votes if normalize(v["message"]) not in held]
    weights, counts, _, decisive, prior, learned = ab.replay_preferences(train_votes)
    snapshot = dict(weights=weights, votes=counts, decisive=decisive, prior_matches=prior, before_vote_matches=learned)
    reviewed_path = review / "reviewed_member_answers.json"
    reviewed = set(json.loads(reviewed_path.read_text(encoding="utf-8"))) if reviewed_path.exists() else set()
    tokenizer = Tokenizer.load(judge.j.CORPUS / "tokenizer_6000.json")
    training, test = [], []
    discarded = Counter()
    matches = Counter()
    for vote in votes:
        is_test = normalize(vote["message"]) in held
        if is_test and vote["choice"] in {"a", "b"}:
            direction = 1 if vote["choice"] == "a" else -1
            a, b = (json.loads(vote[k]) for k in ("a_features", "b_features"))
            for label, w in (("prior", ab.PRIOR), ("personalized", weights[ab.question_kind(vote["message"])])):
                margin = direction * (ab.score(w, a) - ab.score(w, b))
                matches[label] += float(margin > 0) + .5 * (margin == 0)
        pair = explicit_pair(vote, sources, reviewed, tokenizer)
        if pair is None:
            continue
        if is_test:
            if pair["source"] == "human_preference":
                test.append(pair)
        elif abs(len(pair["chosen"]) - len(pair["rejected"])) <= max(2, .35 * max(len(pair["chosen"]), len(pair["rejected"]))):
            training.append(pair)
        else:
            discarded[pair["source"]] += 1
    training = balance_training(training)
    report = dict(votes=dict(Counter(v["choice"] for v in votes)), train=lm_dpo.length_stats(training),
                  heldout=lm_dpo.length_stats(test), train_sources=dict(Counter(r["source"] for r in training)),
                  train_dropped_length=dict(discarded), judge_heldout_matches=dict(matches),
                  judge_heldout_pairs=len(test), heldout_prompt_groups=len(held))
    if not training or not test:
        raise ValueError("Missing training or held-out comparisons")
    output.mkdir(parents=True, exist_ok=True)
    judge.st.write_jsonl(output/"train.jsonl", training)
    judge.st.write_jsonl(output/"heldout.jsonl", test)
    judge.st.write_jsonl(output/"votes.jsonl", [{k:v[k] for k in v if k != "token"} for v in votes])
    write_json(output/"judgesnapshot.json", snapshot)
    all_excluded = votes + benchmark_votes
    write_json(output/"exclusions.json", dict(ids=sorted({v["prompt"] for v in all_excluded}),
                                               normalized_messages=sorted({normalize(v["message"]) for v in all_excluded})))
    write_json(output/"report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output)
