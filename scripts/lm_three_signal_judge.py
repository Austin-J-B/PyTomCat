"""Load the experimental three-signal judge for controlled evaluation.

Scores are uncalibrated logits; none is a factuality guarantee. This does not
promote the judge or connect it to automatic generator training.
"""
from pathlib import Path

import torch

import lm_judge_three_signals as trial
import lm_reply_judge_v3 as v3
from lm_train import sha256_file


class ThreeSignalJudge:
    def __init__(self, checkpoint: Path = trial.OUT / "model.pt", device=None):
        self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if saved["backbone_sha256"]!=sha256_file(v3.BASE) or saved["fit_sha256"]!=sha256_file(trial.FIT):
            raise ValueError("Judge requires the backbone and fit head used for training")
        self.quality=v3.ReplyQuality(v3.OUT,self.device)
        self.acceptance=trial.Head(saved["width"]); self.acceptance.load_state_dict(saved["acceptance"]); self.acceptance.eval()
        self.preference=trial.Head(saved["width"]); self.preference.load_state_dict(saved["preference"]); self.preference.eval()
        fit=torch.load(trial.FIT,map_location="cpu",weights_only=True)
        self.fit=v3.make_head(saved["width"]); self.fit.load_state_dict(fit["state"]); self.fit.eval()
        self.preference_weight=saved["preference_weight"]

    @torch.inference_mode()
    def score(self,candidates):
        if not candidates: return []
        tok=self.quality.tokenizer
        encoded=[v3.encode(tok,item,reply,"coherence") for item,reply in candidates]
        vectors=v3.representations(self.quality.backbone.lm,encoded,tok.id["<pad>"],self.device)
        acceptance=self.acceptance(vectors).tolist()
        preference=self.preference(vectors).tolist()
        fit=self.fit(vectors).flatten().tolist()
        return [{"acceptance":a,"preference":p,"fit":f,"ranking":a+self.preference_weight*p}
                for a,p,f in zip(acceptance,preference,fit,strict=True)]
