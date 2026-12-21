"""Research-only handling of generated cat-photo markers; no Discord access.

A generated ``<photo> ▁eraser`` means a photo labeled Eraser, not a specific
visual feature or a specific image. Selection uses only the existing human-
labeled ``by_cat`` pool and local image files; model guesses never populate it.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

try:
    from .lm_tokenizer import SP, Tokenizer
except ImportError:  # direct execution from scripts/
    from lm_tokenizer import SP, Tokenizer

_SERIAL = re.compile(r"[A-Za-z0-9_-]+\Z")
_EXTENSIONS = (".jpg", ".png", ".jpeg", ".webp")


def split_generated_photo_tokens(tokenizer: Tokenizer, generated: list[int] | list[str]) -> tuple[list[str], list[tuple[str, ...]]]:
    """Separate generated text tokens and labeled photo requests through EOM.

    Each cat is one protected, space-prefixed vocabulary token. Empty, unknown
    and generic ``<img>`` markers do not become photo requests. Other output
    validation (e.g. mentions and loops) remains the caller's responsibility.
    """
    tokens: list[str] = []
    for item in generated:
        if isinstance(item, int):
            if not 0 <= item < len(tokenizer.vocab):
                raise ValueError("Generated token ID is outside the vocabulary")
            tokens.append(tokenizer.vocab[item])
        else:
            tokens.append(item)
    text: list[str] = []
    requests: list[tuple[str, ...]] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in ("<eom>", "<eos>"):
            break
        if token == "<img>":
            i += 1
            continue
        if token != "<photo>":
            text.append(token)
            i += 1
            continue
        i += 1
        cats = []
        while i < len(tokens) and tokens[i].startswith(SP) and tokens[i][1:] in tokenizer.protected:
            cat = tokens[i][1:]
            if cat not in cats:
                cats.append(cat)
            i += 1
        if cats:
            requests.append(tuple(cats))
    return text, requests


def choose_labeled_photo(cats: tuple[str, ...], by_cat: dict[str, list[str]],
                         image_dir: Path, rng: random.Random) -> Path | None:
    """Choose an existing image labeled for all requested cats, or None."""
    if not cats:
        return None
    candidates = None
    for cat in cats:
        serials = {str(s) for s in by_cat.get(cat, ()) if _SERIAL.fullmatch(str(s))}
        candidates = serials if candidates is None else candidates & serials
    root = image_dir.resolve()
    eligible = []
    for serial in sorted(candidates or ()):
        for ext in _EXTENSIONS:
            path = (root / f"{serial}{ext}").resolve()
            if path.is_relative_to(root) and path.is_file():
                eligible.append(path)
                break
    return rng.choice(eligible) if eligible else None
