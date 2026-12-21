"""Catabase rank: which cat does this Catabase fact belong to? No LLM, no rewording.

Each item is one real Catabase record (cache/tomcat_lm/catabase/catabase_lines.jsonl)
for a cat the chat corpus knows (the cat-rank roster, lm_eval_cat_rank.roster, matched
case-insensitively). For every roster cat, one candidate line is built:

    "{name}: {fact}"   all lowercase, the fact text identical for every candidate

so only the name differs. Wording, grammar and typos of the fact are the same in every
candidate and cannot give the answer away. The model ranks the candidates by summed log
likelihood (lm_eval_cat_rank.batch_scores). "corrected" subtracts the score of the
carrier "{name}:" alone, so names the model likes in general don't win.

Candidates that share the fact are removed, since they are not wrong: an exact text
match for any field, and for location any shared place (split on , / & and "and").

Fields: physical_description, behavior, location, nicknames. "comments" is skipped
(mostly adoption dates). Summaries, intervals and pairwise verdicts are
lm_eval_cat_rank's (whole-cat bootstrap). Aggregate numbers only.

Note: if Catabase lines are later used as training text, this measures recall of those
lines, not knowledge learned from chat; lm_eval_cat_rank stays the chat-based check.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_eval_catabase_rank.py \
        --checkpoint cache/tomcat_lm/sweeps/stage_c/c05_w320_l6/model_best.pt \
        --output cache/tomcat_lm/analysis/catabase_rank.json
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_eval_cat_rank as rank  # roster, batch_scores, rank_terms, summaries, unchanged
import lm_eval_quiz as evalq
import lm_sample
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
LINES = PRIVATE / "catabase" / "catabase_lines.jsonl"
FIELDS = ("physical_description", "behavior", "location", "nicknames")
YEAR = "2025"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def places(text: str) -> set[str]:
    return {p for p in (norm(x) for x in re.split(r",|/|&|\band\b", text, flags=re.I)) if p}


def build_items(lines_path: Path, known: list[str]):
    """(items, roster): roster is the known cats that have Catabase records, lowercased."""
    by_lower = {k.lower(): k for k in known}
    records = collections.defaultdict(dict)
    for line in lines_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        cat = r["cat"].lower()
        if cat in by_lower and r["field"] in FIELDS and r["text"].strip():
            records[cat][r["field"]] = r["text"]
    roster = sorted(records)
    items = []
    for cat in roster:
        for field, text in records[cat].items():
            candidates = []
            for other in roster:
                value = records[other].get(field)
                if other != cat and value is not None:
                    same = places(value) & places(text) if field == "location" else norm(value) == norm(text)
                    if same:
                        continue
                candidates.append(other)
            if len(candidates) > 1:
                items.append({"cat": cat, "field": field, "fact": norm(text), "candidates": candidates})
    return items, roster


def score_items(model, tokenizer, items, device):
    cache = {}
    out = {"cats": [], "fields": [], "ranking": {m: collections.defaultdict(list) for m in ("raw", "corrected")}}
    for item in items:
        names = item["candidates"]
        raw = rank.batch_scores(model, tokenizer, [f"{n}: {item['fact']}" for n in names], YEAR, device)
        missing = [n for n in names if n not in cache]
        for n, v in zip(missing, rank.batch_scores(model, tokenizer, [f"{n}:" for n in missing], YEAR, device)):
            cache[n] = v
        corrected = [r - cache[n] for r, n in zip(raw, names)]
        t = names.index(item["cat"])
        out["cats"].append(item["cat"])
        out["fields"].append(item["field"])
        for mode, scores in (("raw", raw), ("corrected", corrected)):
            for k, v in rank.rank_terms(scores, t).items():
                out["ranking"][mode][k].append(v)
    for mode in out["ranking"]:
        out["ranking"][mode] = {k: np.asarray(v, dtype=float) for k, v in out["ranking"][mode].items()}
    return out


def subset(data, keep):
    keep = np.asarray(keep)
    return {k: v[keep] for k, v in data.items()}


def evaluate(model, tokenizer, corpus_dir, device, lines_path=LINES) -> dict:
    """Plain-number summary for one model (corrected and raw MRR / top-1 / top-5), for importers."""
    items, _ = build_items(Path(lines_path), rank.roster(Path(corpus_dir)))
    data = score_items(model, tokenizer, items, device)
    index = rank.CatIndex(data["cats"])
    return {"items": len(items), **{f"{m}_{k}": v for m in data["ranking"]
                                    for k, v in rank.summarize_ranking(data["ranking"][m], index).items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, action="append", required=True)
    ap.add_argument("--tokenizer", type=Path, default=rank.DEFAULT_CORPUS / "tokenizer_6000.json")
    ap.add_argument("--corpus-dir", type=Path, default=rank.DEFAULT_CORPUS)
    ap.add_argument("--lines", type=Path, default=LINES)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()
    rank.check_output(args.output)
    names = [evalq.checkpoint_name(p) for p in args.checkpoint]
    if len(set(names)) != len(names):
        ap.error("checkpoint names must be distinct (parent directory names)")

    items, roster = build_items(args.lines, rank.roster(args.corpus_dir))
    print(f"{len(items)} items, {len(roster)} cats, fields {dict(collections.Counter(i['field'] for i in items))}, "
          f"mean candidates {np.mean([len(i['candidates']) for i in items]):.1f}", flush=True)
    tokenizer = Tokenizer.load(args.tokenizer)
    device = torch.device(args.device)
    datas, checkpoints = {}, {}
    for name, path in zip(names, args.checkpoint):
        model, step = lm_sample.load_model(path, tokenizer, device)
        datas[name] = score_items(model, tokenizer, items, device)
        print(f"{name}: scored", flush=True)
        checkpoints[name] = {"checkpoint": str(path), "step": step}
    index = rank.CatIndex(datas[names[0]]["cats"])
    fields = datas[names[0]]["fields"]
    for name in names:
        d = datas[name]
        checkpoints[name].update({m: rank.summarize_ranking(d["ranking"][m], index) for m in ("raw", "corrected")})
        checkpoints[name]["by_field_corrected_mrr"] = {
            f: float(subset(d["ranking"]["corrected"], [x == f for x in fields])["rr"].mean()) for f in FIELDS
            if f in fields}
    pairs = [{"A": a, "B": b, **{m: rank.compare_ranking(a, datas[a]["ranking"][m], b, datas[b]["ranking"][m], index)
                                 for m in ("raw", "corrected")}} for a, b in itertools.combinations(names, 2)]
    report = {"items": len(items), "cats": len(roster), "fields": dict(collections.Counter(fields)),
              "carrier": "{name}: {fact}, lowercased; corrected subtracts '{name}:' alone",
              "checkpoints": checkpoints, "pairs": pairs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in names:
        for m in ("raw", "corrected"):
            s = checkpoints[name][m]
            print(f"{name} {m}: MRR {s['mrr']['value']:.3f} {[round(x, 3) for x in s['mrr']['interval_95_cats']]} "
                  f"top1 {s['top1']['value']:.3f} top5 {s['top5']['value']:.3f} "
                  f"median rank {s['median_rank']['value']:.1f} of {s['candidates_mean']['value']:.1f}")
        print(f"{name} by field (corrected MRR): {checkpoints[name]['by_field_corrected_mrr']}")
    for p in pairs:
        c = p["corrected"]
        print(f"{p['A']} - {p['B']} corrected: MRR diff {c['mrr_diff_A_minus_B']:+.4f} "
              f"{[round(x, 4) for x in c['interval_95_cats']]} -> {c['verdict']}")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
