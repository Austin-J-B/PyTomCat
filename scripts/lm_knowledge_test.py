"""Everyday common-sense test from minimal pairs (local research, 2026-11-24; eval only, never trained on).

AJ asked for a knowledge test without having to write it ("can we have haiku do that"). Claude Haiku wrote 360
true/false minimal pairs in 9 categories (cache/tomcat_lm/analysis/understanding/knowledge_pairs_haiku.json; food
and drink, animals, cat care, campus life, weather and time, objects and physics, cause and effect, numbers and
sizes, feelings). Pairs changing more than 3 words are dropped. This is a test only: none of it goes into training.

An item passes when the true statement is the more likely one (lm_category_test.logp: one chat message after a
header). Two scores:
- raw: total log p of the statement;
- calibrated: log p of the statement minus log p of its changed words alone as a message, so a false option
  doesn't lose just for using a rarer word ("pancakes are cooked in a bath": "bath" is rarer than "pan"). Same idea
  as the category test's calibration (Zhao et al. 2021).
Headers as lm_category_test.py: "english" (public 2025) and "server" (cats-on-campus 2026, what the chat uses).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_knowledge_test.py --checkpoint NAME=PATH ...
"""
from __future__ import annotations

import argparse
import difflib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
from lm_category_test import CORPUS, OUT, header, logp
from lm_tokenizer import Tokenizer

PAIRS = OUT / "knowledge_pairs_haiku.json"


def changed(a: str, b: str) -> tuple[str, str, int]:
    x, y = a.split(), b.split()
    ops = [o for o in difflib.SequenceMatcher(a=x, b=y).get_opcodes() if o[0] != "equal"]
    span_a = " ".join(w for o in ops for w in x[o[1]:o[2]])
    span_b = " ".join(w for o in ops for w in y[o[3]:o[4]])
    return span_a, span_b, sum(max(o[2] - o[1], o[4] - o[3]) for o in ops)


def run(model, tok, device, english, pairs):
    head = header(english)
    texts = [t for p in pairs for t in (p["true"], p["false"], p["span_true"], p["span_false"])]
    lp = logp(model, tok, head, texts, device)
    raw, cal = defaultdict(list), defaultdict(list)
    for k, p in enumerate(pairs):
        t, f, st_, sf = lp[4 * k:4 * k + 4]
        raw[p["category"]].append(t > f)
        cal[p["category"]].append(t - st_ > f - sf)
    acc = lambda d: round(sum(sum(v) for v in d.values()) / sum(len(v) for v in d.values()), 4)
    return {"raw": acc(raw), "calibrated": acc(cal),
            "by_category_raw": {c: round(sum(v) / len(v), 3) for c, v in raw.items()},
            "by_category_calibrated": {c: round(sum(v) / len(v), 3) for c, v in cal.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", nargs="+", required=True, help="NAME=PATH")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=OUT / "knowledge_test.json")
    args = ap.parse_args()
    device = torch.device(args.device)
    tok = Tokenizer.load(CORPUS / "tokenizer_6000.json")
    pairs = []
    for p in json.loads(PAIRS.read_text(encoding="utf-8")):
        a, b, n = changed(p["true"].lower(), p["false"].lower())
        if 1 <= n <= 3 and a and b:
            pairs.append({**p, "true": p["true"].lower(), "false": p["false"].lower(), "span_true": a, "span_false": b})
    results = {"pairs": len(pairs), "chance": 0.5, "models": {}}
    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        model, _ = lm_sample.load_model(Path(path), tok, device)
        results["models"][name] = {"checkpoint": path, "english": run(model, tok, device, True, pairs),
                                   "server": run(model, tok, device, False, pairs)}
        r = results["models"][name]
        print(json.dumps({"name": name, "pairs": len(pairs),
                          "english_raw": r["english"]["raw"], "english_cal": r["english"]["calibrated"],
                          "server_raw": r["server"]["raw"], "server_cal": r["server"]["calibrated"]}), flush=True)
        del model
        torch.cuda.empty_cache()
    args.out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
