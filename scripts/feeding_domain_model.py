"""Research-only, randomly initialized domain encoder and train-only byte BPE.

No pretrained weights, transformers package, bot imports, or runtime wiring.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F

PAD, CLS, SEP, MASK = 256, 257, 258, 259
BASE_VOCAB = 260
PIECES = re.compile(r"\s+|[^\W\d_]+|\d+|_+|[^\w\s]", re.UNICODE)


def clean(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().replace("’", "'")


def merge_pair(seq, pair, new):
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i+1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class DomainBPE:
    def __init__(self, merges=()):
        self.merges = [tuple(p) for p in merges]
        self.ranks = {p: BASE_VOCAB + i for i, p in enumerate(self.merges)}

    @property
    def vocab_size(self):
        return BASE_VOCAB + len(self.merges)

    @classmethod
    def train(cls, texts, vocab_size=1024):
        pieces = Counter(tuple(p.encode("utf-8")) for t in texts for p in PIECES.findall(clean(t)))
        merges = []
        for index in range(vocab_size - BASE_VOCAB):
            pairs = Counter()
            for piece, count in pieces.items():
                for a, b in zip(piece, piece[1:]):
                    pairs[(a, b)] += count
            if not pairs:
                break
            pair, frequency = min(pairs.items(), key=lambda x: (-x[1], x[0]))
            if frequency < 2:
                break
            new_pieces = Counter()
            for piece, count in pieces.items():
                new_pieces[merge_pair(piece, pair, BASE_VOCAB + index)] += count
            pieces = new_pieces
            merges.append(pair)
        return cls(merges)

    @lru_cache(maxsize=16384)
    def encode_piece(self, text):
        seq = tuple(text.encode("utf-8"))
        while len(seq) > 1:
            candidates = [(self.ranks[p], p) for p in zip(seq, seq[1:]) if p in self.ranks]
            if not candidates:
                break
            new, pair = min(candidates)
            seq = merge_pair(seq, pair, new)
        return seq

    def encode(self, text):
        return [i for p in PIECES.findall(clean(text)) for i in self.encode_piece(p)]

    def decode(self, tokens):
        table = {i: bytes([i]) for i in range(256)}
        for index, (a, b) in enumerate(self.merges):
            table[BASE_VOCAB + index] = table[a] + table[b]
        return b"".join(table[i] for i in tokens if i in table).decode("utf-8", errors="replace")

    def save(self, path: Path):
        path.write_text(json.dumps({"normalization": "NFKC, casefold, curly apostrophe fold", "merges": self.merges}) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path):
        obj=json.loads(path.read_text(encoding="utf-8"))
        if obj.get("kind") is not None:
            raise ValueError("Special-token tokenizer must be loaded with its matching implementation")
        return cls(obj["merges"])


@dataclass
class Config:
    vocab_size: int = 1024
    width: int = 192
    layers: int = 4
    heads: int = 4
    feedforward: int = 512
    max_length: int = 256
    dropout: float = 0.1


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.heads = cfg.heads
        self.norm1 = nn.LayerNorm(cfg.width)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.out = nn.Linear(cfg.width, cfg.width)
        self.up = nn.Linear(cfg.width, cfg.feedforward)
        self.down = nn.Linear(cfg.feedforward, cfg.width)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, valid):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, width // self.heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :],
                                                  dropout_p=self.dropout.p if self.training else 0.0)
        x = x + self.dropout(self.out(attended.transpose(1, 2).reshape(batch, length, width)))
        return x + self.dropout(self.down(F.gelu(self.up(self.norm2(x)))))


class FeedingEncoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.width % cfg.heads:
            raise ValueError("width must divide evenly across attention heads")
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab_size, cfg.width, padding_idx=PAD)
        self.position = nn.Embedding(cfg.max_length, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.mlm_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        # Structured heads are added only when reviewed supervised data exists.
        self.apply(self._init)
        with torch.no_grad():
            self.token.weight[PAD].zero_()

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        if ids.shape[1] > self.cfg.max_length:
            raise ValueError("Input exceeds the declared context length; window it explicitly")
        valid = ids.ne(PAD)
        x = self.token(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))[None]
        for block in self.blocks:
            x = block(x, valid)
        return self.norm(x)

    def mlm(self, ids):
        return F.linear(self(ids), self.token.weight, self.mlm_bias)

    def checkpoint(self):
        return {"config": asdict(self.cfg), "state_dict": self.state_dict()}
