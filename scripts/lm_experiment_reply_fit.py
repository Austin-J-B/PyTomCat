"""Experimental prompt-reply fit head using real replies and matched alternatives.

The fit head uses the frozen judge-v2 backbone. Its training labels are weak:
an unrelated member reply can also be suitable for the message it is paired with.
Human choices and Claude grades are reserved for evaluation, never optimization.
All inputs and results stay under cache/tomcat_lm.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import random
import re
from statistics import mean

import torch
from torch.nn import functional as F

import lm_judge as corpus
import lm_reply_judge as v2
import lm_reply_judge_v3 as v3
import lm_selftrain as selftrain
from lm_tokenizer import Tokenizer
from lm_train import save_checkpoint, sha256_file


ROOT = corpus.SWEEPS / "stage_g"
DEEP = ROOT / "refine_deep10_20261118"
HUMAN = ROOT / "refine_20261118/data"
GOLD = corpus.PRIVATE / "judge_gold"


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def session_id(item):
    return item["id"].rsplit(":", 1)[0]


def prompt_text(item):
    return item["context"][item.get("parent", 0)]["text"]


def candidate(item, tokens, text=None):
    if text is None:
        opener = [f"<s{item['speaker']}>", "<re>", f"<s{item['re']}>"]
        text = selftrain.reply_text(TOKENIZER, opener, tokens)
    return {"item": item, "tokens": tokens, "text": text}


def distinct_rows(rows, forbidden_sessions, forbidden_prompts, forbidden_replies):
    selected, seen_sessions, seen_prompts = [], set(), set()
    for row in rows:
        sid = session_id(row)
        question = normalized(prompt_text(row))
        reply = normalized(candidate(row, row["tokens"])["text"])
        if (not question or not reply or sid in forbidden_sessions or question in forbidden_prompts
                or reply in forbidden_replies or sid in seen_sessions or question in seen_prompts):
            continue
        seen_sessions.add(sid)
        seen_prompts.add(question)
        selected.append(row)
    return selected


def matched_pairs(rows, seed, limit):
    """Exact-token-length, same-channel replies from different sessions."""
    rng = random.Random(seed)
    order = list(rows)
    rng.shuffle(order)
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["channel"], len(row["tokens"]))].append(row)
    pairs = []
    for row in order:
        own_reply = normalized(candidate(row, row["tokens"])["text"])
        matches = [other for other in buckets[(row["channel"], len(row["tokens"]))]
                   if session_id(other) != session_id(row)
                   and normalized(candidate(other, other["tokens"])["text"]) != own_reply]
        if not matches:
            continue
        other = rng.choice(matches)
        pairs.append((candidate(row, row["tokens"]), candidate(row, other["tokens"])))
        if len(pairs) >= limit:
            break
    return pairs


def data(seed, train_count):
    round_prompts = {}
    for name in ("round1", "round1b"):
        for item in corpus.read_jsonl(corpus.PRIVATE / "selftrain" / name / "prompts.jsonl"):
            round_prompts.setdefault(item["id"], item)
    gold_rows = json.loads((GOLD / "gold.json").read_text(encoding="utf-8"))
    gold = [(round_prompts[row["id"]], row) for row in gold_rows
            if row["id"] in round_prompts and row.get("claude")]
    human_rows = corpus.read_jsonl(HUMAN / "heldout.jsonl")
    protected_items = [row["prompt"] for row in human_rows]
    protected_items += [item for item, _ in gold]
    for path in (ROOT / "refine_answer_type_20261118/data/eval.jsonl",
                 ROOT / "refine_question_lr_20261118/panel.jsonl"):
        protected_items.extend(corpus.read_jsonl(path))
    forbidden_sessions = {session_id(item) for item in protected_items}
    forbidden_prompts = {normalized(prompt_text(item)) for item in protected_items}
    forbidden_prompts.update(json.loads((HUMAN / "exclusions.json").read_text(encoding="utf-8"))["normalized_messages"])
    forbidden_replies = {normalized(row["text"]) for _, row in gold}
    for row in human_rows:
        forbidden_replies.update(normalized(candidate(row["prompt"], row[key])["text"])
                                 for key in ("chosen", "rejected"))

    val_raw = corpus.read_jsonl(DEEP / "reply_validation.jsonl")
    valid_rows = distinct_rows(val_raw, forbidden_sessions, forbidden_prompts, forbidden_replies)
    val_sessions = {session_id(row) for row in valid_rows}
    val_prompts = {normalized(prompt_text(row)) for row in valid_rows}
    val_replies = {normalized(candidate(row, row["tokens"])["text"]) for row in valid_rows}
    train_raw = corpus.read_jsonl(DEEP / "member_replies.jsonl")
    random.Random(seed).shuffle(train_raw)
    train_rows = distinct_rows(train_raw, forbidden_sessions | val_sessions,
                               forbidden_prompts | val_prompts, forbidden_replies | val_replies)
    training = matched_pairs(train_rows, seed + 1, train_count)
    validation = matched_pairs(valid_rows, seed + 2, len(valid_rows))
    if not training or not validation:
        raise ValueError("Missing exact-length, same-channel training or validation pairs")

    human = [(candidate(row["prompt"], row["chosen"]), candidate(row["prompt"], row["rejected"]))
             for row in human_rows]
    gold_candidates = [candidate(item, v2.reply_tokens(TOKENIZER, item, row["text"]), row["text"])
                       for item, row in gold]
    groups = defaultdict(list)
    for index, (item, row) in enumerate(gold):
        groups[item["id"]].append((index, mean(row["claude"])))
    gold_pairs = []
    for entries in groups.values():
        for (a, grade_a), (b, grade_b) in itertools.combinations(entries, 2):
            if abs(grade_a - grade_b) < 1:
                continue
            left, right = (a, b) if grade_a > grade_b else (b, a)
            x, y = len(gold_candidates[left]["tokens"]), len(gold_candidates[right]["tokens"])
            if abs(x - y) <= max(2, .25 * max(x, y)):
                gold_pairs.append((left, right))
    return training, validation, human, gold_candidates, gold_pairs


def encode_candidates(quality, items, device):
    examples = []
    for row in items:
        encoded = v3.encode(TOKENIZER, row["item"], row["tokens"], "coherence")
        examples.append({**encoded, "item": row["item"], "reply": row["tokens"]})
    vectors = v3.representations(quality.backbone.lm, examples, TOKENIZER.id["<pad>"], device)
    return vectors, examples


def pair_metric(scores, pairs, lengths):
    wins = ties = shorter = longer = exact = 0
    for a, b in pairs:
        wins += scores[a] > scores[b]
        ties += scores[a] == scores[b]
        shorter += lengths[a] < lengths[b]
        longer += lengths[a] > lengths[b]
        exact += lengths[a] == lengths[b]
    count = len(pairs)
    return {"pairs": count, "wins": wins, "ties": ties,
            "accuracy_tie_adjusted": (wins + .5 * ties) / count if count else None,
            "chosen_shorter": shorter, "chosen_longer": longer, "equal_length": exact}


def paired_scores(head, vectors):
    head.eval()
    with torch.inference_mode():
        return head(vectors).flatten().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=181128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--check-data", action="store_true", help="Count eligible examples without training or writing")
    args = parser.parse_args()
    if min(args.train_pairs, args.epochs, args.batch_size) <= 0:
        parser.error("training pairs, epochs and batch size must be positive")
    if not args.output.resolve().is_relative_to(corpus.PRIVATE.resolve()):
        parser.error("output must be under cache/tomcat_lm")
    global TOKENIZER
    TOKENIZER = Tokenizer.load(corpus.CORPUS / "tokenizer_6000.json")
    train, val, human, gold, gold_pairs = data(args.seed, args.train_pairs)
    print(json.dumps({"train_pairs": len(train), "validation_pairs": len(val),
                      "human_pairs": len(human), "claude_replies": len(gold),
                      "claude_length_matched_pairs": len(gold_pairs),
                      "claude_prompts": len({x["item"]["id"] for x in gold})}), flush=True)
    if args.check_data:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    def status(text):
        tmp = args.output / "status.tmp"
        tmp.write_text(json.dumps({"phase": text}), encoding="utf-8")
        tmp.replace(args.output / "status.json")
    status("Preparing frozen judge representations")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.45, torch.cuda.current_device())
    quality = v3.ReplyQuality(v3.OUT, device)
    quality.backbone.requires_grad_(False)
    train_items = [item for pair in train for item in pair]
    val_items = [item for pair in val for item in pair]
    x_train, _ = encode_candidates(quality, train_items, device)
    x_val, _ = encode_candidates(quality, val_items, device)
    head = v3.make_head(x_train.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    best, history = None, []
    rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        status(f"Training reply-fit head: epoch {epoch}/{args.epochs}")
        head.train()
        order = rng.sample(range(len(train)), len(train))
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            indices = torch.tensor([[2 * i, 2 * i + 1] for i in batch])
            scores = head(x_train[indices].to(device)).squeeze(-1)
            loss = F.softplus(scores[:, 1] - scores[:, 0]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scores = paired_scores(head.cpu(), x_val)
        metric = pair_metric(scores, [(2*i, 2*i+1) for i in range(len(val))],
                             [len(x["tokens"]) for x in val_items])
        history.append({"epoch": epoch, **metric})
        print(json.dumps(history[-1]), flush=True)
        if best is None or metric["accuracy_tie_adjusted"] > best["score"]:
            best = {"score": metric["accuracy_tie_adjusted"], "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in head.state_dict().items()}}
        head.to(device)
    head.load_state_dict(best["state"])
    head.cpu()

    status("Comparing with existing judges on saved ratings")
    evaluation_items = [item for pair in human for item in pair] + gold
    vectors, examples = encode_candidates(quality, evaluation_items, device)
    predicted = paired_scores(head, vectors)
    base = v2.predict(quality.backbone, examples, device, TOKENIZER.id["<pad>"], size=32)
    with torch.inference_mode():
        voice = (quality.heads["voice"](vectors).flatten().sigmoid() * 3).tolist()
        coherence = (quality.heads["coherence"](vectors).flatten().sigmoid() * 3).tolist()
    from lm_reply_grounding import GroundingChecker
    ground = GroundingChecker(device).score([(row["item"], row["text"]) for row in evaluation_items])
    third = [v3.ranking_grade(b, v, c, g) for b, v, c, g in zip(base, voice, coherence, ground, strict=True)]
    n = len(human) * 2
    human_pairs = [(2*i, 2*i+1) for i in range(len(human))]
    lengths = [len(row["tokens"]) for row in evaluation_items]
    exact_gold = [(a, b) for a, b in gold_pairs if lengths[n+a] == lengths[n+b]]
    reports = {}
    for label, scores in (("fit_head", predicted), ("judge_v2", base), ("judge_v3", third)):
        reports[label] = {"human": pair_metric(scores[:n], human_pairs, lengths[:n]),
                          "claude_close_length": pair_metric(scores[n:], gold_pairs, lengths[n:]),
                          "claude_equal_length": pair_metric(scores[n:], exact_gold, lengths[n:])}
    saved = {"state": best["state"], "epoch": best["epoch"], "seed": args.seed,
             "backbone_sha256": sha256_file(v3.BASE), "tokenizer_sha256": sha256_file(corpus.CORPUS / "tokenizer_6000.json")}
    save_checkpoint(args.output / "fit_head.pt", saved)
    report = {"training_pairs": len(train), "validation_pairs": len(val), "history": history,
              "selected_epoch": best["epoch"], "test": reports,
              "limitations": ["Same-channel swapped replies are noisy negatives and may also fit.",
                              "The head is selected on a small real-reply validation set.",
                              "Human and Claude labels are used for evaluation only.",
                              "The human test is small and may include unequal-length replies."]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    status("Complete: reply-fit experiment results saved")
    print(json.dumps(reports), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import sys
        if "--output" in sys.argv:
            output = Path(sys.argv[sys.argv.index("--output") + 1])
            if output.is_dir():
                (output / "status.json").write_text(json.dumps({"phase": "Stopped: experiment error; see its console output"}), encoding="utf-8")
        raise
