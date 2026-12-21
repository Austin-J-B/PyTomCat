r"""Try the local CCC research model as a sentence autocompleter.

Run from the project directory:
    .\.venv\Scripts\python.exe scripts\ccc_autocomplete_demo.py

This loads local research weights, runs on CPU, and does not connect to Discord.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from ccc_causal_cached import infer
from ccc_emoji_tokenizer import load_tokenizer
from feeding_domain_model import CLS, MASK, PAD, SEP
from pretrain_ccc_causal import CausalConfig, CausalLM

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "cache/feeding_language/ccc_causal_modern_8000"
TOKENIZER = ROOT / "cache/feeding_language/ccc_pretrain/tokenizer.json"


def load_model():
    checkpoint_path = MODEL_DIR / "model.pt"
    report_path = MODEL_DIR / "report.json"
    for path in (checkpoint_path, report_path, TOKENIZER):
        if not path.is_file():
            raise FileNotFoundError(f"Research model file not found: {path}")
    tokenizer = load_tokenizer(TOKENIZER)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()
    if report.get("tokenizer_sha256") != digest or checkpoint.get("tokenizer_sha256", digest) != digest:
        raise ValueError("Research model and tokenizer do not match")
    if checkpoint["config"]["vocab_size"] != tokenizer.vocab_size:
        raise ValueError("Research model and tokenizer vocabulary sizes differ")
    model = CausalLM(CausalConfig(**checkpoint["config"])).eval()
    model.load_state_dict(checkpoint["state_dict"])
    return model, tokenizer


@torch.inference_mode()
def complete(model, tokenizer, text, max_tokens=48, temperature=0.8, top_k=40):
    """Continue the current message, rather than answering it as a new turn."""
    prefix = [CLS, SEP] + tokenizer.encode(text)
    available = model.cfg.max_length - len(prefix)
    if available < 1:
        raise ValueError("That text is too long for the model's 128-token window; try a shorter prefix.")
    logits, cache = infer(model, torch.tensor([prefix], dtype=torch.long))
    generated = []
    for index in range(min(max_tokens, available)):
        scores = logits[0, -1].clone() / temperature
        scores[[PAD, CLS, MASK]] = -torch.inf
        values, indices = scores.topk(min(top_k, scores.numel()))
        token = indices[torch.multinomial(values.softmax(-1), 1)].item()
        if token == SEP:
            break
        generated.append(token)
        if index + 1 < min(max_tokens, available):
            logits, cache = infer(model, torch.tensor([[token]], dtype=torch.long), cache)
    return tokenizer.decode(generated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="Complete one prefix and exit")
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40, help="Use 1 for greedy decoding")
    parser.add_argument("--seed", type=int, help="Optional repeatable sampling seed")
    args = parser.parse_args()
    if args.max_tokens < 1 or args.top_k < 1 or args.temperature <= 0:
        parser.error("max-tokens, temperature, and top-k must be positive")
    torch.set_num_threads(1)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    try:
        model, tokenizer = load_model()
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"Could not load the local model: {exc}\n")

    def show(text):
        try:
            continuation = complete(model, tokenizer, text, args.max_tokens, args.temperature, args.top_k)
        except ValueError as exc:
            print(exc)
            return False
        if continuation:
            print(f"\nCompletion: {text}{continuation}\n")
        else:
            print(f"\nCompletion: {text}\n[The model stopped without adding text.]\n")
        return True

    if args.prompt is not None:
        if not args.prompt.strip():
            parser.error("prompt must not be empty")
        return 0 if show(args.prompt) else 1

    print("CCC autocomplete research demo — runs locally on CPU.")
    print("Type the beginning of a sentence and press Enter. Type /quit to exit.")
    while True:
        try:
            text = input("\nYour text> ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if text.strip().casefold() in {"/quit", "/exit"}:
            print("Goodbye.")
            break
        if text.strip():
            show(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
