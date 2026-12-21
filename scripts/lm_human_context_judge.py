"""Load the experimental human-guided context judge for local evaluation.

Scores are relative logits, not calibrated probabilities or verified facts.
This module does not deploy the judge or use its output for model training.
"""
from pathlib import Path
import re

import torch

import lm_judge_context_human as experiment
import lm_reply_judge_v3 as v3
from lm_train import sha256_file


GENERIC_UNCERTAINTY = re.compile(
    r"^(?:idk|i\s+(?:do\s+not|don['’]?t|dont)\s+know|i\s*['’]?m\s+not\s+sure|"
    r"im\s+not\s+sure|not\s+sure|dunno|no\s+idea|unsure)[\s.!?…]*$", re.I)


def ranking_adjustment(text, generic_penalty=0.2):
    """A small, optional preference against a standalone generic answer.

    This is not an acceptability or factuality score. Detailed uncertainty is
    untouched, and users can choose a zero penalty to disable it.
    """
    if not 0 <= generic_penalty <= 1:
        raise ValueError("generic_penalty must be between 0 and 1")
    return -generic_penalty if GENERIC_UNCERTAINTY.fullmatch(text.strip()) else 0.0


class HumanContextJudge:
    def __init__(self, path: Path = experiment.OUT / "model.pt", device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["base_sha256"] != sha256_file(v3.BASE):
            raise ValueError("Context judge requires its original v2 backbone")
        if saved["tokenizer_sha256"] != sha256_file(v3.v2.j.CORPUS / "tokenizer_6000.json"):
            raise ValueError("Context judge requires its original tokenizer")
        if saved["use_features"]:
            raise ValueError("Feature-based context heads are not supported by this scorer")
        self.quality = v3.ReplyQuality(v3.OUT, self.device)
        self.head = experiment.Head(saved["width"], False)
        self.head.load_state_dict(saved["state"])
        self.head.eval()

    @torch.inference_mode()
    def score(self, candidates):
        """Score (recorded prompt item, reply text or reply tokens) pairs."""
        if not candidates:
            return []
        tokenizer = self.quality.tokenizer
        examples = [v3.encode(tokenizer, item, reply, "coherence") for item, reply in candidates]
        vectors = v3.representations(self.quality.backbone.lm, examples, tokenizer.id["<pad>"], self.device)
        return self.head(vectors, torch.zeros((len(vectors), 3))).tolist()

    def ranking_scores(self, candidates, generic_penalty=0.2):
        """Return raw judgment and separately adjusted ranking for text replies."""
        if any(not isinstance(reply, str) for _, reply in candidates):
            raise ValueError("ranking_scores requires text replies")
        raw = self.score(candidates)
        return [{"judge_score": score,
                 "ranking_score": score + ranking_adjustment(reply, generic_penalty)}
                for (_, reply), score in zip(candidates, raw, strict=True)]
