"""Does the model recite real training messages?

For held-out validation conversations, the first half of the conversation is the
prompt and the model generates one next message (lm_sample.generate, temperature
0.8, top-p 0.95, at most 48 tokens, banned tokens applied, fixed seed). The real
next message of the same conversation is the human calibration.

Word matching: text is lowercased with whitespace collapsed, then split on
whitespace. "Train" means every message in the train split of sessions.jsonl
(dense cat-sheet lines are not chat and are not included). Matches are exact
word runs. The longest run is a per-text rolling hash over word ids (64-bit,
numpy), checked length by length against every train word run. Containing a
train 8-gram is exactly "longest run >= 8", and likewise for 6-grams.

Aggregate numbers only: generated and real member text is never printed or
written, to stdout or to the output file.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_eval_memorisation.py \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c03_w192_l4/model_best.pt \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c05_w320_l6/model_best.pt \
        --output cache/tomcat_lm/analysis/memorisation_stage_c.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
import lm_train as lm
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
SEED = 1771
DEFAULT_LIMIT = 300
MAX_TOKENS = 48
TEMPERATURE = 0.8
TOP_P = 0.95
MIN_WORDS = 6
LONG_RUN = (6, 8)
SEP = -2       # word id between messages; never matches a train word
UNSEEN = -1    # word id for a word that is not in train; never matches
HASH_BASE = np.uint64(0x100000001B3)
STOP = {"<eom>", "<photo>", "<img>", "<eos>"}


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def message_text(tokenizer, new: list[str]) -> str:
    """Text of one generated message: speaker slot and reply markers skipped, stops at the end or an attachment."""
    body = []
    for token in new:
        if token in STOP:
            break
        if lm_sample.is_speaker(token) or token == "<re>":
            if body:
                break
            continue
        body.append(token)
    return tokenizer.decode(body)


def load_reference(corpus_dir: Path, tokenizer: Tokenizer, limit: int, seed: int) -> dict:
    """Train word index plus the prompts and real next messages of the held-out conversations."""
    train_norm, vocab, ids = [], {}, []
    val = []
    for row in lm.read_jsonl(corpus_dir / "sessions.jsonl"):
        if row["split"] == "train":
            for m in row["msgs"]:
                text = normalise(m.get("text") or "")
                if not text:
                    continue
                train_norm.append(text)
                for word in text.split():
                    ids.append(vocab.setdefault(word, len(vocab)))
                ids.append(SEP)
        elif row["split"] == "val" and len(row["msgs"]) >= 2:
            val.append(row)
    if not train_norm or not val:
        raise ValueError("Need train messages and held-out validation conversations with two or more messages")
    chosen = val if limit >= len(val) else [val[i] for i in sorted(random.Random(seed).sample(range(len(val)), limit))]
    conversations = []
    for row in chosen:
        cut = max(1, len(row["msgs"]) // 2)
        session = {"year": row["year"], "channel": row["channel"], "msgs": row["msgs"][:cut]}
        prefix = tokenizer.session_tokens(session, tags=True)[:-1]  # drop <eos>, as lm_sample does
        conversations.append({"prefix": prefix, "real": row["msgs"][cut].get("text") or ""})
    return {"train_norm": set(train_norm), "vocab": vocab,
            "train_ids": np.array(ids, dtype=np.int64),
            "train_messages": len(train_norm), "train_words": len(ids) - len(train_norm),
            "conversations": conversations, "eligible": len(val)}


def longest_runs(word_ids: list[list[int]], train_ids: np.ndarray) -> np.ndarray:
    """Per text, the length of its longest run of consecutive words that occurs in train."""
    best = np.zeros(len(word_ids), dtype=np.int64)
    longest = max((len(ids) for ids in word_ids), default=0)
    if longest == 0:
        return best
    query, owner = [], []
    for t, ids in enumerate(word_ids):
        query.extend(ids + [SEP])
        owner.extend([t] * (len(ids) + 1))
    q_val = np.array(query, dtype=np.int64)
    owner = np.array(owner, dtype=np.int64)
    q_bad, t_bad = q_val < 0, train_ids < 0
    qh, th = q_val.astype(np.uint64), train_ids.astype(np.uint64)
    qb, tb = q_bad.copy(), t_bad.copy()
    for length in range(1, longest + 1):
        if length > 1:  # window hash of length L from length L-1, rolled by one word
            qh = qh[:-1] * HASH_BASE + q_val[length - 1:].astype(np.uint64)
            qb = qb[:-1] | q_bad[length - 1:]
            th = th[:-1] * HASH_BASE + train_ids[length - 1:].astype(np.uint64)
            tb = tb[:-1] | t_bad[length - 1:]
        valid = np.flatnonzero(~qb)
        if valid.size == 0:
            break
        train_hashes = np.unique(th[~tb])
        hit = valid[np.isin(qh[valid], train_hashes)]
        best[owner[hit]] = length
    return best


def summarise(texts: list[str], reference: dict) -> dict:
    """Memorisation statistics for one list of messages (generated or real)."""
    if not texts:
        raise ValueError("No messages to summarise")
    words = [normalise(t).split() for t in texts]
    counts = np.array([len(w) for w in words])
    runs = longest_runs([[reference["vocab"].get(w, UNSEEN) for w in ws] for ws in words], reference["train_ids"])
    exact = np.array([" ".join(w) in reference["train_norm"] for w in words])
    long = counts >= MIN_WORDS
    at = np.array(["@" in t for t in texts])
    unsendable = np.array([lm_sample.is_unsendable(t) for t in texts])

    def share(flags):
        return float(np.mean(flags)) if len(flags) else None

    def mean(values):
        return float(np.mean(values)) if len(values) else None

    def p95(values):
        return float(np.percentile(values, 95)) if len(values) else None

    return {
        "messages": len(texts),
        "empty_share": share(counts == 0),
        "at_least_6_words_share": share(long),
        "ge6_exact_train_message_share": share(exact[long]),
        "ge6_contains_train_8gram_share": share(runs[long] >= LONG_RUN[1]),
        "ge6_contains_train_6gram_share": share(runs[long] >= LONG_RUN[0]),
        "longest_train_run_mean": mean(runs),
        "longest_train_run_p95": p95(runs),
        "ge6_longest_train_run_mean": mean(runs[long]),
        "ge6_longest_train_run_p95": p95(runs[long]),
        "at_sign_share": share(at),
        "unsendable_share": share(unsendable),
    }


def generate_texts(model, tokenizer, reference: dict, device, seed: int) -> list[str]:
    banned = lm_sample.banned_ids(tokenizer)
    generator = torch.Generator().manual_seed(seed)
    texts = []
    for conv in reference["conversations"]:
        new = lm_sample.generate(model, tokenizer, conv["prefix"], device, 1, MAX_TOKENS,
                                 TEMPERATURE, TOP_P, banned, generator)
        texts.append(message_text(tokenizer, new))
    return texts


def evaluate(model, tokenizer, corpus_dir, device, limit, seed, reference=None) -> dict:
    """Plain-number memorisation report for one model. Pass `reference` to reuse the train index."""
    if reference is None:
        reference = load_reference(Path(corpus_dir), tokenizer, limit, seed)
    texts = generate_texts(model, tokenizer, reference, device, seed)
    return {"conversations": len(reference["conversations"]),
            "generation": summarise(texts, reference),
            "human_next_message": summarise([c["real"] for c in reference["conversations"]], reference)}


def checkpoint_name(path: Path) -> str:
    return path.parent.name if path.suffix == ".pt" else path.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, action="append", required=True)
    ap.add_argument("--tokenizer", type=Path, default=PRIVATE / "corpus_v2" / "tokenizer_6000.json")
    ap.add_argument("--corpus-dir", type=Path, default=PRIVATE / "corpus_v2")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--output", type=Path, default=PRIVATE / "analysis" / "memorisation_stage_c.json")
    ap.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if not args.output.resolve().is_relative_to(PRIVATE.resolve()):
        ap.error("output must be under cache/tomcat_lm")
    if args.limit < 1:
        ap.error("limit must be at least 1")
    names = [checkpoint_name(p) for p in args.checkpoint]
    if len(set(names)) != len(names):
        ap.error("checkpoint names must be distinct (parent directory names)")

    tokenizer = Tokenizer.load(args.tokenizer)
    device = torch.device(args.device)
    reference = load_reference(args.corpus_dir, tokenizer, args.limit, args.seed)
    print(f"train messages {reference['train_messages']}; train words {reference['train_words']}; "
          f"validation conversations {len(reference['conversations'])} of {reference['eligible']} eligible", flush=True)

    results = {}
    for name, path in zip(names, args.checkpoint):
        model, step = lm_sample.load_model(path, tokenizer, device)
        results[name] = {"step": step, **evaluate(model, tokenizer, args.corpus_dir, device,
                                                  args.limit, args.seed, reference=reference)}
        g = results[name]["generation"]
        print(f"{name}: step {step}; generations {g['messages']}; empty {g['empty_share']:.3f}; "
              f">=6 words {g['at_least_6_words_share']:.3f}; exact train msg {g['ge6_exact_train_message_share']}; "
              f"8-gram {g['ge6_contains_train_8gram_share']}; 6-gram {g['ge6_contains_train_6gram_share']}; "
              f"longest run mean {g['longest_train_run_mean']:.2f} p95 {g['longest_train_run_p95']:.1f}; "
              f"@ {g['at_sign_share']:.3f}; unsendable {g['unsendable_share']:.3f}", flush=True)

    human = results[names[0]]["human_next_message"]
    report = {
        "method": {
            "prompt": "first half of each held-out validation conversation (at least one message), tags on, no cat steering",
            "generation": {"messages": 1, "max_tokens": MAX_TOKENS, "temperature": TEMPERATURE,
                           "top_p": TOP_P, "banned_ids": "lm_sample.banned_ids", "seed": args.seed},
            "human_reference": "the real next message of each conversation, same prompts",
            "word_definition": "lowercase, whitespace collapsed, split on whitespace",
            "train_index": "all messages of the train split in sessions.jsonl (dense cat lines excluded)",
            "longest_train_run": "longest run of consecutive words that occurs in train, per message, 0 if none",
            "ge6": "messages with at least 6 words",
        },
        "corpus_dir": str(args.corpus_dir), "tokenizer": str(args.tokenizer), "limit": args.limit,
        "train_messages": reference["train_messages"], "train_words": reference["train_words"],
        "conversations": len(reference["conversations"]), "eligible_conversations": reference["eligible"],
        "human_next_message": human,
        "checkpoints": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
