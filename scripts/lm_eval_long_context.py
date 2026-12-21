"""Compare 256/512 models on held-out messages with long prior conversations.

Research only: no training, Discord access or private text in results. The same
targets are scored by both models and by the 512 model with its history capped
at 256 tokens. Different training token counts can still confound model-to-model
comparisons; the within-512 comparison isolates the history available at test.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

import lm_sample
import lm_train
import pretrain_ccc_causal as pilot
from lm_tokenizer import Tokenizer

PRIVATE = Path("cache/tomcat_lm").resolve()


def collect_events(sessions, selected, tokenizer, others, count, seed):
    """Reservoir-sample exact text targets with over 256 tokens of history."""
    rng, events, seen = random.Random(seed), [], 0
    forbidden = {"<unk>", "<emoji_rare>", "<xemoji>"}
    with sessions.open("rb") as fh:
        for _, offset in selected["val"]:
            fh.seek(offset)
            row = json.loads(fh.readline())
            header = lm_train.ids_for_session(tokenizer, {**row, "msgs": []}, True)[:-1]
            earlier, kept_tokens, total_tokens = [], 0, len(header)
            for message in row["msgs"]:
                blank = {**message, "text": ""}
                body = lm_train.ids_for_session(tokenizer, {**row, "msgs": [blank]}, False)[2:-2]
                prefix_len = 3 if message.get("re") else 1
                prefix, suffix = body[:prefix_len], body[prefix_len:]
                text = message["text"]
                pieces = tokenizer.tokens(text)
                ids = [tokenizer.id[t] for t in pieces]
                exact = bool(text) and tokenizer.decode(pieces) == text and not forbidden.intersection(pieces)
                if exact:
                    for other in others:
                        tokens = other.tokens(text)
                        if other.decode(tokens) != text or forbidden.intersection(tokens):
                            exact = False
                            break
                if exact and 1 <= len(ids) <= 64 and total_tokens + len(prefix) > 256:
                    seen += 1
                    event = ((header, list(earlier), prefix), ids, len(text.encode("utf-8")))
                    if len(events) < count:
                        events.append(event)
                    else:
                        j = rng.randrange(seen)
                        if j < count:
                            events[j] = event
                earlier.append(prefix + ids + suffix + [tokenizer.id["<eom>"]])
                kept_tokens += len(earlier[-1])
                total_tokens += len(earlier[-1])
                while kept_tokens > 512:
                    kept_tokens -= len(earlier.pop(0))
    return events, seen


@torch.inference_mode()
def score(model, history, targets, length):
    """history = (header, earlier whole messages, current prefix); context built as lm_train scores it."""
    header, earlier, prefix = history
    context = lm_train.text_context(header, earlier, prefix, len(targets), length)
    if not context:
        raise ValueError("scoring needs at least one context token")
    ids = torch.tensor([context + targets[:-1]], dtype=torch.long)
    logits = model(ids)[0, len(context) - 1:].float()
    wanted = torch.tensor(targets, dtype=torch.long)
    return -F.log_softmax(logits, dim=-1).gather(1, wanted[:, None]).sum().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--small", type=Path, required=True)
    ap.add_argument("--large", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--events", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = args.output.resolve()
    paths = [args.small.resolve(strict=True), args.large.resolve(strict=True)]
    if any(not p.is_relative_to(PRIVATE) for p in [out, *paths]) or out.exists() or args.events < 1:
        ap.error("checkpoints and new output must be in cache/tomcat_lm; events must be positive")
    corpus = PRIVATE / "corpus"
    tokenizer_path = corpus / "tokenizer_4000.json"
    sessions = corpus / "sessions.jsonl"
    tokenizer = Tokenizer.load(tokenizer_path)
    others = [Tokenizer.load(corpus / f"tokenizer_{n}.json") for n in (2000, 6000)]
    actual = {"sessions": lm_train.sha256_file(sessions), "tokenizer": lm_train.sha256_file(tokenizer_path),
              "tokenizer_code": lm_train.sha256_file(Path(lm_train.__file__).with_name("lm_tokenizer.py")),
              "model_code": lm_train.sha256_file(Path(pilot.__file__))}
    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=False)
        expected = data.get("input_sha256") or data.get("run_settings", {}).get("input_sha256", {})
        if any(expected.get(k) != v for k, v in actual.items()):
            raise SystemExit(f"Checkpoint data/tokenizer hashes do not match: {path.name}")
    torch.set_num_threads(2)
    small, small_step = lm_sample.load_model(paths[0], tokenizer, torch.device("cpu"))
    large, large_step = lm_sample.load_model(paths[1], tokenizer, torch.device("cpu"))
    if small.cfg.max_length != 256 or large.cfg.max_length != 512:
        raise SystemExit("Expected a 256-token small model and a 512-token large model")
    index, _ = lm_train.index_sessions(sessions)
    selected = lm_train.validation_index(index, 64, "spread")
    events, available = collect_events(sessions, selected, tokenizer, others, args.events, args.seed)
    if not events:
        raise SystemExit("No eligible long-context validation messages")
    totals = {"model_256": 0., "model_512_capped_256": 0., "model_512_full": 0.}
    byte_count = 0
    for history, targets, byte_len in events:
        totals["model_256"] += score(small, history, targets, 256)
        totals["model_512_capped_256"] += score(large, history, targets, 256)
        totals["model_512_full"] += score(large, history, targets, 512)
        byte_count += byte_len
    bits = {key: value / (byte_count * math.log(2)) for key, value in totals.items()}
    report = {"events": len(events), "available_events": available, "utf8_bytes": byte_count,
              "seed": args.seed, "small_step": small_step, "large_step": large_step,
              "data_sha256": actual, "bits_per_byte": bits,
              "within_512_extra_history_gain": bits["model_512_capped_256"] - bits["model_512_full"],
              "limitations": ["Validation only; sampled long-history messages with at most 64 target tokens.",
                              "Canonical tokenization loss, not a direct measure of coherent replies.",
                              "Different models may have seen different amounts of training data in equal time."]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote comparison for {len(events)} long-context messages to {out}")


if __name__ == "__main__":
    main()
