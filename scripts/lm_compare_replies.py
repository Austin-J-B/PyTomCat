"""Create a blind, local-only comparison of responses to synthetic contexts.

This is a qualitative research aid, not a training source or a numerical score.
The prompts are invented and the generated responses stay in private cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

import lm_sample
from lm_tokenizer import Tokenizer

PRIVATE = Path("cache/tomcat_lm").resolve()

# Synthetic prompts: judge conversational fit, including ordinary uncertainty,
# rather than requiring a factual answer or elaborate assistant-style response.
PROMPTS = [
    {"channel": "cats-on-campus", "msgs": [{"s": 1, "text": "has anyone seen eraser today"}]},
    {"channel": "cats-on-campus", "msgs": [{"s": 1, "text": "eraser is sitting in the box again", "photo": ["eraser"]}]},
    {"channel": "feeding-team", "msgs": [{"s": 1, "text": "is anyone free to feed later"}]},
    {"channel": "cats-on-campus", "msgs": [{"s": 1, "text": "i think i saw eggs by the library"},
                                             {"s": 2, "text": "was she with anyone"}]},
    {"channel": "cats-on-campus", "msgs": [{"s": 1, "text": "the cats have more friends on campus than i do"}]},
    {"channel": "feeding-team", "msgs": [{"s": 1, "text": "i can take the evening route"},
                                          {"s": 2, "text": "thank you so much"}]},
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_file(path: Path) -> Path:
    if path.is_dir():
        path = path / "model.pt" if (path / "model.pt").exists() else path / "checkpoint.pt"
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=Path("cache/tomcat_lm/corpus/tokenizer_4000.json"))
    ap.add_argument("--output", type=Path, required=True, help="new directory inside cache/tomcat_lm")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(PRIVATE) or out == PRIVATE:
        ap.error("output must be a directory inside cache/tomcat_lm")
    if out.exists():
        ap.error("output directory already exists; choose a new one")
    if args.samples < 1:
        ap.error("samples must be positive")
    files = [model_file(path).resolve(strict=True) for path in args.models]
    if len(set(files)) != len(files) or any(not f.is_relative_to(PRIVATE) for f in files):
        ap.error("models must be distinct checkpoints under cache/tomcat_lm")
    tokenizer = Tokenizer.load(args.tokenizer)
    device = torch.device("cpu")
    torch.set_num_threads(2)
    order = list(range(len(files)))
    random.Random(args.seed).shuffle(order)
    labels = {index: f"Model {i + 1}" for i, index in enumerate(order)}
    records = []
    mapping = {}
    for index, path in enumerate(files):
        model, step = lm_sample.load_model(path, tokenizer, device)
        label = labels[index]
        mapping[label] = {"checkpoint": str(path), "sha256": digest(path), "step": step}
        for p, prompt in enumerate(PROMPTS):
            session = {"year": 2026, **prompt}
            prefix = tokenizer.session_tokens(session, tags=True)[:-1]
            speaker = next(i for i in range(1, 9) if i not in {m["s"] for m in prompt["msgs"]})
            prefix.append(f"<s{speaker}>")
            for sample in range(args.samples):
                seed = args.seed + p * 1000 + sample
                generated = lm_sample.generate(model, tokenizer, prefix, device, 1, 80, 0.8, 0.95,
                                               lm_sample.banned_ids(tokenizer), torch.Generator().manual_seed(seed))
                records.append({"prompt": p + 1, "model": label, "sample": sample + 1,
                                "response": lm_sample.render(tokenizer, [prefix[-1], *generated]) if generated else []})
    out.mkdir(parents=True)
    # The key is separate so the text file can be reviewed without knowing the model.
    (out / "key.json").write_text(json.dumps({"models": mapping, "tokenizer_sha256": digest(args.tokenizer),
                                               "seed": args.seed}, indent=2) + "\n", encoding="utf-8")
    lines = ["Synthetic conversation prompts; judge natural fit, not factual completeness.\n"]
    for p, prompt in enumerate(PROMPTS, 1):
        lines.append(f"PROMPT {p} ({prompt['channel']})")
        for m in prompt["msgs"]:
            image = f" [photo: {', '.join(m['photo'])}]" if m.get("photo") else ""
            lines.append(f"  member {m['s']}: {m['text']}{image}")
        for item in sorted((r for r in records if r["prompt"] == p), key=lambda r: (r["model"], r["sample"])):
            lines.append(f"  {item['model']} / {item['sample']}: {' | '.join(item['response']) or '[no safe response]'}")
        lines.append("")
    (out / "responses.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(records)} responses for {len(files)} checkpoints to {out}")


if __name__ == "__main__":
    main()
