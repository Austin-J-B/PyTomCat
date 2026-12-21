"""Compare exact-reply checkpoints and write a private, blinded review packet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch

import lm_exact_replies as exact
import lm_sample
import lm_train as lm


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, action="append", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=lm.PRIVATE / "corpus_with_reply_ids/sessions.jsonl")
    ap.add_argument("--pairs", type=Path, default=lm.PRIVATE / "reply_pairs_v1")
    ap.add_argument("--base-tokenizer", type=Path, default=lm.PRIVATE / "corpus/tokenizer_4000.json")
    ap.add_argument("--artifacts", type=Path, default=lm.PRIVATE / "exact_replies_v1")
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--panel-size", type=int, default=64)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1771)
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()
    if args.samples < 0 or args.max_tokens < 1 or args.panel_size < 1:
        ap.error("invalid review sample/token/panel count")
    for p in [*args.checkpoint, args.output]:
        if not p.resolve().is_relative_to(lm.PRIVATE.resolve()):
            ap.error("checkpoints and review output must stay in cache/tomcat_lm")
    if args.output.exists():
        ap.error("choose a new review directory")
    saved = torch.load(args.checkpoint[0], map_location="cpu", weights_only=False)
    config = saved.get("config") or saved["run_settings"]["config"]
    reserve = saved["reply_format"]["response_reserve"]
    data = exact.prepare_data(args.source, args.pairs, args.base_tokenizer, args.artifacts,
                               config["max_length"], reserve, args.panel_size)
    tokenizer = data["tokenizer"]
    torch.set_num_threads(2)
    device = torch.device(args.device)
    order = list(range(len(args.checkpoint)))
    random.Random(args.seed).shuffle(order)
    labels = {n: f"Model {i + 1}" for i, n in enumerate(order)}
    results, key, review = {}, {}, []
    for n, path in enumerate(args.checkpoint):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        hashes = saved.get("input_sha256") or saved["run_settings"]["input_sha256"]
        if (hashes["tokenizer"] != lm.sha256_file(data["tokenizer_path"])
                or hashes["panel"] != lm.sha256_file(data["panel_path"])):
            raise ValueError("Checkpoint tokenizer or frozen panel does not match this evaluation")
        model, step = lm_sample.load_model(path, tokenizer, device)
        if model.cfg.max_length != config["max_length"] or model.reply_format["response_reserve"] != reserve:
            raise ValueError("Checkpoints use different context/reserve settings")
        label = labels[n]
        results[label] = exact.score_panel(model, data["datasets"]["val"], data["panel"], device)
        key[label] = {"checkpoint": str(path.resolve()), "sha256": lm.sha256_file(path), "step": step}
        for i, record in enumerate(data["panel"][:args.samples]):
            ref = exact.ReplyReference(**{k: record[k] for k in exact.ReplyReference.__dataclass_fields__})
            ex = data["datasets"]["val"].example(ref)
            prefix = [tokenizer.vocab[t] for t in ex["prefix"]]
            generated = lm_sample.generate(model, tokenizer, prefix, device, 1,
                min(args.max_tokens, reserve), 0.8, 0.95, lm_sample.banned_ids(tokenizer),
                torch.Generator().manual_seed(args.seed + i))
            context = [t for t in prefix[:-3] if t != exact.TARGET]
            first_speaker = next(i for i, t in enumerate(context) if lm_sample.is_speaker(t))
            review.append({"event": i + 1, "model": label, "source": record,
                "conversation": lm_sample.render(tokenizer, context[first_speaker:]),
                "addressed_message": lm_sample.render(tokenizer,
                    [tokenizer.vocab[t] for t in exact.clean_body(
                        data["datasets"]["val"].body(ref.session, ref.parent), tokenizer)]),
                "context_tokens": prefix, "actual_reply": tokenizer.decode(ex["target"][:-1]),
                "generated": lm_sample.render(tokenizer, [tokenizer.vocab[ex["prefix"][-3]], *generated]),
                "ratings": {"understandable_thought": None, "fits_parent": None,
                            "entity_consistency": None, "negation_time_uncertainty_preserved": None,
                            "unsupported_claim": None, "notes": ""}})
        del model
    args.output.mkdir(parents=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (args.output / "key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    review.sort(key=lambda r: (r["event"], r["model"]))
    (args.output / "review.json").write_text(json.dumps(review, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output / "instructions.txt").write_text(
        "Private blinded development review. Rate each reply before opening key.json.\n"
        "Use 1 (poor) through 5 (good) for understandable_thought, fits_parent, and entity_consistency.\n"
        "For negation_time_uncertainty_preserved, use true/false, or null when inapplicable.\n"
        "For unsupported_claim, use true/false, or null if the available evidence cannot decide.\n"
        "A different response from the actual member reply can be valid. A fitting joke or idk is allowed.\n"
        "Record empty replies and malformed text as failures; do not silently drop them.\n"
        "Some source replies themselves are jokes or mistakes. These are not factual gold answers.\n",
        encoding="utf-8")
    print(json.dumps({"review_directory": str(args.output), "metrics": {
        label: {k: v for k, v in result.items() if k != "events"} for label, result in results.items()}}))


if __name__ == "__main__":
    main()
