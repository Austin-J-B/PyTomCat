"""Explore separate reply acceptance and preference with contextual likelihood.

No new text or automatic training labels are generated. Both/neither supervise
acceptability; A/B supervises preference. The reference LM supplies descriptive
features, not a ground-truth claim that an answer is factual or appropriate.
"""
from collections import Counter
import json
import math
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

import lm_judge_context_human as context
import lm_judge_human_trial as previous
import lm_reply_judge as v2
import lm_reply_judge_v3 as v3
import lm_sample
from lm_tokenizer import Tokenizer
from lm_train import sha256_file

OUT = context.corpus.PRIVATE / "experiments/two_axis_judge_20261118"
REF = context.corpus.PRIVATE / "experiments/preference_followup_candidate/model.pt"


def status(phase):
    temp = OUT / "status.tmp"
    temp.write_text(json.dumps({"phase": phase}), encoding="utf8")
    temp.replace(OUT / "status.json")
    print(phase, flush=True)


class TwoAxis(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(size, 12), nn.Tanh(), nn.Dropout(.15))
        self.accept = nn.Linear(12, 1)
        self.prefer = nn.Linear(12, 1)

    def forward(self, x):
        h = self.hidden(x)
        return self.accept(h).squeeze(-1), self.prefer(h).squeeze(-1)


def loss_for(model, x, labels, indexes):
    a, ap = model(x[2 * indexes])
    b, bp = model(x[2 * indexes + 1])
    label = labels[indexes]
    absolute = label >= 2
    relative = ~absolute
    losses = []
    if absolute.any():
        direction = torch.where(label[absolute] == 2, 1., -1.)
        losses.append((F.softplus(-direction*a[absolute]) + F.softplus(-direction*b[absolute])).mean() / 2)
    if relative.any():
        direction = torch.where(label[relative] == 0, 1., -1.)
        # Acceptance remains a distinct veto-like signal while preference learns
        # which of two responses the user chose. It is not a fact checker.
        combined_a = a[relative] + ap[relative]
        combined_b = b[relative] + bp[relative]
        losses.append(F.softplus(-direction * (combined_a - combined_b)).mean())
    return torch.stack(losses).mean()


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    status("Loading human choices and their original messages")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rows, missing = context.get_rows()
    for i, row in enumerate(rows):
        row["index"] = i
    splits = {name: [i for i, row in enumerate(rows) if row["split"] == name]
              for name in ("train", "validation", "test")}
    if min(map(len, splits.values())) < 10:
        raise ValueError("Not enough cards in each split")
    labels = torch.tensor([{"a": 0, "b": 1, "both": 2, "neither": 3}[row["choice"]] for row in rows])
    quality = torch.tensor([json.loads(row[side+"_features"])[:3] for row in rows for side in ("a", "b")])
    status("Measuring reply likelihood with and without the message")
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    tokenizer = Tokenizer.load(context.corpus.CORPUS / "tokenizer_6000.json")
    lm, _ = lm_sample.load_model(REF, tokenizer, device)
    lm.eval().requires_grad_(False)
    examples = []
    for row in rows:
        for side in ("a", "b"):
            reply = row[side+"_tokens"]
            examples.append({**v3.encode(tokenizer, row["item"], reply, "coherence"),
                             "item": row["item"], "reply": reply})
    v2.fit_features(lm, tokenizer, examples, device, lm.cfg.max_length, size=16, progress="two_axis")
    likelihood = torch.tensor([e["feat"][:4] for e in examples])
    del lm, examples
    torch.cuda.empty_cache()
    status("Training separate acceptability and preference heads")
    candidates = []
    # Compare feature sets on the same validation split. Length itself is not an input.
    for use_context in (False, True):
        raw = torch.cat((quality, likelihood), dim=1) if use_context else quality
        fit_rows = torch.tensor([2*i+j for i in splits["train"] for j in (0, 1)])
        center = raw[fit_rows].mean(0)
        scale = raw[fit_rows].std(0).clamp(min=.05)
        x = (raw - center) / scale
        for seed in (181138, 181139, 181140):
            torch.manual_seed(seed)
            rng = random.Random(seed)
            model = TwoAxis(x.shape[1])
            optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.04)
            best, best_loss, patience = None, math.inf, 0
            for epoch in range(1, 201):
                model.train()
                indexes = rng.sample(splits["train"], len(splits["train"]))
                for start in range(0, len(indexes), 48):
                    batch = torch.tensor(indexes[start:start+48])
                    loss = loss_for(model, x, labels, batch)
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optim.step()
                model.eval()
                with torch.no_grad():
                    val = loss_for(model, x, labels, torch.tensor(splits["validation"])).item()
                if val < best_loss - .0001:
                    best_loss, patience = val, 0
                    best = {"state": {k: v.detach().clone() for k,v in model.state_dict().items()}, "epoch": epoch}
                else:
                    patience += 1
                if patience >= 25:
                    break
            candidates.append({"context": use_context, "seed": seed, "val_loss": best_loss,
                               "center": center, "scale": scale, **best})
            print(json.dumps({"context": use_context, "seed": seed, "epoch": best["epoch"], "val_loss": best_loss}), flush=True)
    selected = min(candidates, key=lambda row: row["val_loss"])
    raw = torch.cat((quality, likelihood), dim=1) if selected["context"] else quality
    x = (raw - selected["center"]) / selected["scale"]
    model = TwoAxis(x.shape[1])
    model.load_state_dict(selected["state"])
    model.eval()
    with torch.inference_mode():
        acceptance, preference = model(x)
        ranking = acceptance + preference
    test = [rows[i] for i in splits["test"]]
    def metric(subset, score):
        return previous.evaluate(subset, lambda row, side: float(score[2*row["index"] + (side == "b")]))
    # Separate acceptance from relative ranking when reporting quality.
    accept_metric = metric(test, acceptance)
    rank_metric = metric(test, ranking)
    close = [row for row in test if abs(len(row["a"].split()) - len(row["b"].split())) <= 1]
    close_metric = metric(close, ranking)
    pmi_metric = metric(test, likelihood[:, 2])
    result = {"cards": len(rows), "missing_sources": missing,
              "split_counts": {name: dict(Counter(rows[i]["choice"] for i in indexes)) for name,indexes in splits.items()},
              "selection": {"context_likelihood": selected["context"], "seed": selected["seed"],
                            "epoch": selected["epoch"], "validation_loss": selected["val_loss"]},
              "validation_trials": [{k: trial[k] for k in ("context", "seed", "epoch", "val_loss")} for trial in candidates],
              "test": {"acceptability": accept_metric, "preference": rank_metric,
                       "preference_within_one_word": close_metric, "pmi_alone": pmi_metric},
              "limitations": ["Exploratory message split reused by earlier experiments, not an untouched lockbox.",
                              "Likelihood change is not an independently verified measure of understanding or truth.",
                              "Replies within a card and repeated prompt variants are not independent.",
                              "Acceptance and preference logits are not calibrated factuality probabilities.",
                              "No length input does not eliminate indirect length bias."]}
    torch.save({"state": selected["state"], "use_context": selected["context"],
                "center": selected["center"], "scale": selected["scale"],
                "reference_sha256": sha256_file(REF)}, OUT / "model.pt")
    (OUT / "report.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    status("Complete: two-axis judge evaluated; not promoted")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if OUT.is_dir():
            status(f"Stopped: {type(exc).__name__}: {exc}")
        raise
