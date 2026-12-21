"""Build local DPO pairs from real reply events and a candidate generator's own replies."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

import torch

import lm_ab_review as ab
import lm_dpo as dpo
import lm_judge as j
import lm_reply_judge as v2
import lm_reply_judge_v3 as v3
import lm_sample as sample
import lm_selftrain as st
from lm_tokenizer import Tokenizer
from lm_train import sha256_file


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def sample_events(count, seed, excluded, *, split='train', questions=False):
    """Use explicit Discord reply IDs and one target per training session."""
    rng = random.Random(seed)
    events = []
    with (j.PRIVATE / "corpus_with_reply_ids" / "sessions.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            session = json.loads(line)
            if session["split"] != split or "bot" in session["channel"]:
                continue
            choices = []
            msgs = session["msgs"]
            for index, reply in enumerate(msgs):
                target = reply.get("reply_to_id")
                if not target or j.unsuitable(reply["text"]) or not 3 <= len(reply["text"].split()) <= 35:
                    continue
                window = msgs[max(0, index - j.CONTEXT):index]
                parent = next((i for i, m in enumerate(window) if m.get("source_id") == target), None)
                if parent is None or window[parent]["s"] == reply["s"]:
                    continue
                if questions and "?" not in window[parent]["text"]:
                    continue
                if any(m.get("img") or m.get("photo") or "<" in m["text"] or j.unsuitable(m["text"])
                       for m in (*window, reply)):
                    continue
                if len(window[parent]["text"].split()) < 3 or any(normalized(m["text"]) in excluded for m in (*window, reply)):
                    continue
                # The serialized reply opener only points to a speaker.
                if any(m["s"] == window[parent]["s"] for m in window[parent + 1:]):
                    continue
                choices.append((index, parent))
            if choices:
                index, parent = rng.choice(choices)
                window = msgs[max(0, index - j.CONTEXT):index]
                events.append({"id": f"{session['id']}:{index}", "channel": session["channel"], "year": session["year"],
                               "context": [{k: m[k] for k in ("s", "re", "text") if k in m} for m in window],
                               "parent": parent, "re": window[parent]["s"], "speaker": msgs[index]["s"],
                               "real": msgs[index]["text"]})
    rng.shuffle(events)
    picked, used = [], set()
    for item in events:
        key = normalized(item["context"][item["parent"]]["text"])
        if key in used:
            continue
        picked.append(item)
        used.add(key)
        if len(picked) >= count:
            break
    return picked


@torch.inference_mode()
def generate(model, tok, items, n, device, seed):
    banned = sample.banned_ids(tok)
    groups = []
    for index, item in enumerate(items):
        opener = [f"<s{item['speaker']}>", "<re>", f"<s{item['re']}>"]
        prefix = tok.session_tokens({**item, "msgs": item["context"]})[:-1] + opener
        rng = torch.Generator(device=device).manual_seed(seed + index)
        replies = sample.generate_replies(model, tok, prefix, n, 54, .8, .95, banned, rng)
        real = item["real"]
        options = [{"text": real, "tokens": v2.reply_tokens(tok, item, real), "source": "member"}]
        seen = {normalized(real)}
        for tokens in replies:
            if not tokens or {"<photo>", "<img>"} & set(tokens):
                continue
            text = st.reply_text(tok, opener, tokens)
            key = normalized(text)
            if not key or key in seen or j.unsuitable(text):
                continue
            seen.add(key)
            options.append({"text": text, "tokens": tokens, "source": "generated"})
        groups.append(options)
        if (index + 1) % 32 == 0:
            print(json.dumps({"generated_prompts": index + 1, "of": len(items)}), flush=True)
    return groups


def select_pairs(item, options, judge, snapshot):
    grades = judge.score([(item, o["text"]) for o in options])
    message = item["context"][item["parent"]]["text"]
    weights = snapshot["weights"][ab.question_kind(message)]
    for option, grade in zip(options, grades, strict=True):
        option["judge"] = grade
        option["preference"] = v3.personalized_grade(grade, weights)

    real = options[0]
    positives = [] if real["judge"]["grounding"]["status"] == "contradicted" else [real]
    plausible = [o for o in options[1:] if o["judge"]["grounding"]["status"] == "supported"
                 and min(o["judge"]["coherence"], o["judge"]["base_v2"]) >= 2.
                 and o["preference"] >= 1.75]
    # Require the independent actual response to support the generated content too.
    evidence = judge.grounding.entailment([(real["text"], o["text"]) for o in plausible])
    verified = []
    for option, support in zip(plausible, evidence, strict=True):
        option["real_reply_support"] = support
        if support >= .9:
            verified.append(option)
    if verified:
        positives.append(max(verified, key=lambda o: o["preference"]))

    pairs = []
    for chosen in positives:
        length = len(chosen["tokens"])
        negatives = [r for r in options[1:] if r is not chosen and chosen["preference"] - r["preference"] >= .25
                     and abs(length - len(r["tokens"])) <= max(2, .25 * length)
                     and r["judge"]["grounding"]["status"] != "supported"]
        if not negatives:
            continue
        rejected = min(negatives, key=lambda o: (abs(length - len(o["tokens"])), o["preference"]))
        pairs.append({"prompt": item, "chosen": chosen["tokens"], "rejected": rejected["tokens"],
                      "weight": 1. if chosen["source"] == "member" else .5, "source": chosen["source"]})
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--exclude", action="append", type=Path, required=True)
    parser.add_argument("--count", type=int, default=192)
    parser.add_argument("--replies", type=int, default=12)
    parser.add_argument("--seed", type=int, default=181124)
    args = parser.parse_args()
    if min(args.count, args.replies) < 1:
        parser.error("count and replies must be positive")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    excluded = set()
    for path in args.exclude:
        entries = json.loads(path.read_text(encoding="utf8"))
        if isinstance(entries, dict):
            entries = entries["normalized_messages"]
        excluded.update(normalized(t) for t in entries)
    snapshot = json.loads(args.snapshot.read_text(encoding="utf8"))
    items = sample_events(args.count, args.seed, excluded)
    if len(items) < args.count:
        print(f"Selected {len(items)} distinct eligible prompts of {args.count} requested.", flush=True)
    tok = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    model, _ = sample.load_model(args.model, tok, device)
    groups = generate(model, tok, items, args.replies, device, args.seed)
    del model
    torch.cuda.empty_cache()
    judge = v3.Judge(v3.OUT, device)
    pairs = []
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "candidates.jsonl").open("w", encoding="utf8") as out:
        for index, (item, options) in enumerate(zip(items, groups, strict=True), 1):
            pairs.extend(select_pairs(item, options, judge, snapshot))
            out.write(json.dumps({"prompt": item, "options": options}, ensure_ascii=False) + "\n")
            if index % 32 == 0:
                print(json.dumps({"scored_prompts": index, "of": len(items)}), flush=True)
    balanced = dpo.balance_lengths(pairs)
    texts = [i["context"][i["parent"]]["text"] for i in items]
    (args.output / "prompts.json").write_text(json.dumps(texts), encoding="utf8")
    st.write_jsonl(args.output / "train.jsonl", balanced)
    report = {"model": str(args.model), "model_sha256": sha256_file(args.model),
              "snapshot_sha256": sha256_file(args.snapshot), "seed": args.seed,
              "split": "train", "sampled": len(items) * args.replies, "prompts": len(items),
              "generated_retained": sum(len(opts)-1 for opts in groups),
              "before_balance": dpo.length_stats(pairs), "after_balance": dpo.length_stats(balanced),
              "chosen_by_source": dict(Counter(p["source"] for p in balanced))}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
