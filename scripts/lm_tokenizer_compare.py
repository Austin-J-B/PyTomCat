"""Compare tokenizer sizes for Nerman (12k / 16k / 24k; docs/research/nerman_plan.md, "Tokenizer selection").

For each tokenizer file, on held-out (val) text of each corpus given:
  - UTF-8 bytes per token (higher = shorter sequences, so more text fits in the context window);
  - how often the pieces added since the previous (smaller) size are used: the share of tokens they make up, and
    their median count. When a bigger size mostly adds pieces that almost never appear, the extra size is wasted;
  - how many pieces each word of a fixed list (coat words, cat words, slang, tone indicators) takes;
  - the embedding size at Nerman's width (vocab x 768) and its share of a ~147M model.

    python scripts/lm_tokenizer_compare.py --tokenizer a.json b.json c.json \\
        --corpus cache/tomcat_lm/corpus_v2q --corpus cache/tomcat_lm/public/corpus_clean

Prints JSON with counts and ratios only, never corpus text. The word list is generic (no member text).
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

from lm_tokenizer import SP, Tokenizer

WIDTH = 768
MODEL_PARAMS = 147e6
WORDS = ("tabby tabbies calico calicos tortoiseshell tortie torties tuxedo tuxie orange ginger kitten kittens "
         "kitty whiskers meow meowing purr purring zoomies loaf chonky chonk floof void tnr trapped feeding "
         "station vet neutered spayed adopted foster fostering colony feral stray lowkey highkey ngl deadass "
         "bussin slay rizz istg fr rn tmrw pls ur omg lmaooo hahaha /j /lh /srs").split()


def val_texts(corpus: Path, limit_chars: int):
    """Message texts of the val split, up to limit_chars characters."""
    total = 0
    with (corpus / "sessions.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            if s["split"] != "val":
                continue
            for m in s["msgs"]:
                yield m["text"]
                total += len(m["text"])
            if total >= limit_chars:
                return


def measure(tok: Tokenizer, texts: list[str]) -> tuple[float, collections.Counter]:
    used: collections.Counter = collections.Counter()
    nbytes = 0
    for text in texts:
        ids = tok.encode(text)
        used.update(ids)
        nbytes += len(text.encode("utf-8"))
    return nbytes / max(sum(used.values()), 1), used


def pieces(tok: Tokenizer, word: str) -> int:
    """Tokens for the word as it appears mid-message (after a space), cap markers excluded."""
    toks = tok.tokens(" " + word)
    return sum(1 for t in toks if t not in (SP, "<cap>", "<caps>"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", type=Path, nargs="+", required=True, help="smallest first")
    ap.add_argument("--corpus", type=Path, action="append", required=True)
    ap.add_argument("--chars", type=int, default=3_000_000, help="val characters per corpus")
    args = ap.parse_args()
    toks = [(p, Tokenizer.load(p)) for p in args.tokenizer]
    toks.sort(key=lambda pt: len(pt[1].vocab))
    texts = {str(c): list(val_texts(c, args.chars)) for c in args.corpus}
    out = {"corpora": {c: {"messages": len(t), "chars": sum(map(len, t))} for c, t in texts.items()}, "tokenizers": []}
    previous = None
    for path, tok in toks:
        row = {"file": str(path), "vocab": len(tok.vocab), "embedding_params": len(tok.vocab) * WIDTH,
               "embedding_share_of_147m": round(len(tok.vocab) * WIDTH / MODEL_PARAMS, 3), "corpora": {}}
        new = {i for i, t in enumerate(tok.vocab) if t not in previous} if previous else set()
        for c, t in texts.items():
            bpt, used = measure(tok, t)
            entry = {"bytes_per_token": round(bpt, 4)}
            if new:
                # Pieces this size has and the previous one did not: share of all tokens, and how often each is used.
                added = {i: used.get(i, 0) for i in new if tok.vocab[i] not in tok.atomic}
                entry.update(added_pieces=len(added),
                             added_token_share=round(sum(added.values()) / max(sum(used.values()), 1), 4),
                             added_median_count=statistics.median(added.values()) if added else 0,
                             added_never_used=sum(1 for v in added.values() if v == 0))
            row["corpora"][c] = entry
        row["word_pieces"] = {w: pieces(tok, w) for w in WORDS}
        row["word_pieces_mean"] = round(statistics.mean(row["word_pieces"].values()), 3)
        out["tokenizers"].append(row)
        previous = set(tok.vocab)  # ids differ per file: compare by piece
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
