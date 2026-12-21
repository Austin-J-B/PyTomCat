"""Research comparison: one-pass transformer, bidirectional GRU, and dilated CNN.

All are station-conditioned binary text classifiers, not bot action handlers.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from feeding_domain_model import PAD, Config, FeedingEncoder


class Classifier(nn.Module):
    def __init__(self, kind: str, cfg: Config, encoder_state=None, pooling="mean", gru_hidden=None):
        super().__init__()
        self.kind = kind
        self.cfg = cfg
        self.pooling = pooling
        if gru_hidden is not None and gru_hidden < 1:
            raise ValueError("Recurrent hidden width must be positive")
        self.gru_hidden = gru_hidden or cfg.width // 2
        output_width = cfg.width
        if kind.startswith("transformer"):
            self.encoder = FeedingEncoder(cfg)
            if encoder_state is not None:
                self.encoder.load_state_dict(encoder_state)
        else:
            self.embedding = nn.Embedding(cfg.vocab_size, cfg.width, padding_idx=PAD)
            if kind.startswith("bigru"):
                self.rnn = nn.GRU(cfg.width, self.gru_hidden, num_layers=2, dropout=.1,
                                  bidirectional=True, batch_first=True)
                output_width = 2 * self.gru_hidden
            elif kind == "cnn":
                self.convs = nn.ModuleList(nn.Conv1d(cfg.width, cfg.width, 3, padding=d, dilation=d)
                                           for d in (1, 2, 4, 8, 16, 32))
                self.norms = nn.ModuleList(nn.LayerNorm(cfg.width) for _ in self.convs)
            else:
                raise ValueError(kind)
        self.dropout = nn.Dropout(.1)
        self.head = nn.Sequential(nn.Linear(output_width * (2 if pooling == "target" else 1), 96), nn.GELU(), nn.Dropout(.1), nn.Linear(96, 2))

    def forward(self, ids, target_mask=None):
        valid = ids.ne(PAD)
        if self.kind.startswith("transformer"):
            x = self.encoder(ids)
        else:
            x = self.embedding(ids)
            if self.kind.startswith("bigru"):
                packed = pack_padded_sequence(x, valid.sum(1).cpu(), batch_first=True, enforce_sorted=False)
                x, _ = self.rnn(packed)
                x, _ = pad_packed_sequence(x, batch_first=True, total_length=ids.shape[1])
            else:
                for conv, norm in zip(self.convs, self.norms):
                    x = x * valid[..., None]
                    x = norm(x + self.dropout(F.gelu(conv(x.transpose(1, 2)).transpose(1, 2))))
        pooled = (x * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        if self.pooling == "target":
            if target_mask is None:
                raise ValueError("Target pooling requires explicit mention positions")
            weights = target_mask & valid
            target = (x * weights[..., None]).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)
            pooled = torch.cat([pooled, target], dim=-1)
        return self.head(pooled)
