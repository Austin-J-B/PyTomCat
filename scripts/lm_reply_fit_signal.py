"""Reusable experimental message/reply fit signal.

This is a relative signal trained on real-versus-swapped replies. It does not
verify facts, and a low score does not prove a reply is unacceptable.
"""
from pathlib import Path

import torch

import lm_reply_judge_v3 as v3
from lm_train import sha256_file

DEFAULT = v3.v2.j.PRIVATE / "experiments/reply_fit_20261118/fit_head.pt"


class ReplyFitSignal:
    def __init__(self, checkpoint: Path = DEFAULT, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["backbone_sha256"] != sha256_file(v3.BASE):
            raise ValueError("Reply-fit head requires its original judge backbone")
        tokenizer_path = v3.v2.j.CORPUS / "tokenizer_6000.json"
        if state["tokenizer_sha256"] != sha256_file(tokenizer_path):
            raise ValueError("Reply-fit head requires its original tokenizer")
        self.quality = v3.ReplyQuality(v3.OUT, self.device)
        self.head = v3.make_head(self.quality.backbone.lm.cfg.width * 2)
        self.head.load_state_dict(state["state"])
        self.head.eval()

    @torch.inference_mode()
    def score(self, candidates):
        """Return relative fit scores for (prompt item, reply text or tokens)."""
        if not candidates:
            return []
        tok = self.quality.tokenizer
        encoded = [v3.encode(tok, prompt, reply, "coherence") for prompt, reply in candidates]
        vectors = v3.representations(self.quality.backbone.lm, encoded, tok.id["<pad>"], self.device)
        return self.head(vectors).flatten().tolist()
