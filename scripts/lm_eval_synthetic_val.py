"""Held-out phrasings: does the model know a trained cat fact when it is worded differently?

Scores cat_facts_quiz/synthetic/synthetic_val.jsonl, which holds 20% of each cat's generated
lines, never trained on and sharing no 6-word run with that cat's training lines. Reports mean
nats per token over the message text (header and tag positions not scored), both
  tagged    <bos> <tag> ... as in training
  untagged  <bos> ...       as at deployment
Lower is better. Intervals: 95% bootstrap over cats (2000 resamples).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_eval_synthetic_val.py \
        --checkpoint r1=cache/tomcat_lm/sweeps/stage_r_reg/r1_drop02_2x/model.pt --device cuda
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
import lm_train
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
VAL = PRIVATE / "cat_facts_quiz" / "synthetic" / "synthetic_val.jsonl"
TOKENIZER = PRIVATE / "corpus_v2" / "tokenizer_6000.json"


def windows(tokenizer, row, tag):
    """(ids, scored mask): message-text positions only."""
    session = {"year": int(row["year"]), "channel": row["channel"], "cats": [], "msgs": row["msgs"]}
    ids = lm_train.ids_for_session(tokenizer, session, False)
    header = lm_train.ids_for_session(tokenizer, {**session, "msgs": []}, False)[:-1]
    if tag is not None:
        ids = ids[:1] + [tag] + ids[1:]
        start = len(header) + 1
    else:
        start = len(header)
    return ids, start


@torch.inference_mode()
def score(model, tokenizer, rows, tag, device):
    per_cat = collections.defaultdict(lambda: [0.0, 0])
    for row in rows:
        ids, start = windows(tokenizer, row, tag)
        ids = ids[:model.cfg.max_length + 1]
        x = torch.tensor([ids[:-1]], device=device)
        logp = F.log_softmax(model(x)[0].float(), dim=-1)
        y = torch.tensor(ids[1:], device=device)
        nll = -logp.gather(1, y[:, None])[:, 0]
        part = nll[max(0, start - 1):]
        c = per_cat[row["cats"][0]]
        c[0] += float(part.sum())
        c[1] += int(part.numel())
    return per_cat


def summary(per_cat):
    cats = sorted(per_cat)
    s = np.array([per_cat[c][0] for c in cats])
    n = np.array([per_cat[c][1] for c in cats])
    rng = np.random.default_rng(1771)
    boots = [(s[i].sum() / n[i].sum()) for i in (rng.integers(0, len(cats), len(cats)) for _ in range(2000))]
    return {"nats_per_token": float(s.sum() / n.sum()), "interval_95_cats": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
            "cats": len(cats), "tokens": int(n.sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", action="append", required=True, help="NAME=PATH")
    ap.add_argument("--val", type=Path, default=VAL)
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    ap.add_argument("--tag", default="<0x01>")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--output", type=Path, default=PRIVATE / "analysis" / "synthetic_val.json")
    args = ap.parse_args()
    tokenizer = Tokenizer.load(args.tokenizer)
    rows = [json.loads(l) for l in args.val.read_text(encoding="utf-8").splitlines()]
    device = torch.device(args.device)
    report = {"val": str(args.val), "rows": len(rows), "checkpoints": {}}
    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        model, step = lm_sample.load_model(Path(path), tokenizer, device)
        out = {"step": step}
        for mode, tag in (("tagged", tokenizer.id[args.tag]), ("untagged", None)):
            out[mode] = summary(score(model, tokenizer, rows, tag, device))
        report["checkpoints"][name] = out
        print(f"{name}: tagged {out['tagged']['nats_per_token']:.3f} {[round(x, 3) for x in out['tagged']['interval_95_cats']]}"
              f"  untagged {out['untagged']['nats_per_token']:.3f} "
              f"{[round(x, 3) for x in out['untagged']['interval_95_cats']]}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
