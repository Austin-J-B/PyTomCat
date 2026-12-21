"""Local entailment-teacher diagnostic; never generates training gold or actions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cache/feeding_language/vendor"))
sys.path.insert(0, str(ROOT / "cache/feeding_language/vendor_nli"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "cache/feeding_language/nli_teacher_diagnostic.json")
    parser.add_argument("--hypothesis", choices=["report", "short"], default="report")
    parser.add_argument("--panel", type=Path, help="Optional local reviewed station panel, for diagnostics only")
    args = parser.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    path = ROOT / "cache/feeding_language/teacher_modernbert"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True,
               use_safetensors=True, torch_dtype=torch.bfloat16,
               reference_compile=False, attn_implementation="sdpa").to("cuda").eval()
    entailment = model.config.label2id["entailment"]
    rows = []
    if args.panel:
        for row in (json.loads(line) for line in args.panel.read_text(encoding="utf-8").splitlines()):
            start,end = row["target_span"]
            text = row["source_text"][:start] + row["station"] + row["source_text"][end:]
            rows.append({"case":row["message_id"], "text":text, "station":row["station"], "expected_completed":row["completed"]})
    else:
        corpus = json.loads((ROOT / "docs/research/feeding_completion_cases.json").read_text())
        for case in corpus["cases"]:
            if len(case["messages"]) != 1 or case["messages"][0].get("image"):
                continue
            expected = {station for station, day in case["expected"]}
            for station in corpus["stations"]:
                rows.append({"case": case["id"], "text": case["messages"][0]["text"],
                             "station": station["name"], "expected_completed": station["name"] in expected})
    for row in rows:
        station = row["station"]
        row["hypothesis"] = (f"{station} has already been fed." if args.hypothesis == "short" else
                             f"The speaker reports that feeding at {station} has already been completed.")
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            batch = rows[start:start+16]
            tokens = tokenizer([r["text"] for r in batch], [r["hypothesis"] for r in batch],
                               padding=True, truncation=False, return_tensors="pt").to("cuda")
            probabilities = model(**tokens).logits.float().softmax(-1)[:, entailment].cpu().tolist()
            for row, p in zip(batch, probabilities):
                row["entailment_score"] = p
    summaries = []
    for threshold in (.5, .9, .99):
        tp = sum(r["entailment_score"] >= threshold and r["expected_completed"] for r in rows)
        fp = sum(r["entailment_score"] >= threshold and not r["expected_completed"] for r in rows)
        fn = sum(r["entailment_score"] < threshold and r["expected_completed"] for r in rows)
        tn = len(rows) - tp - fp - fn
        summaries.append({"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                          "precision": tp / max(tp+fp,1), "recall": tp / max(tp+fn,1)})
    report = {"purpose": "Exposed text-only station entailment diagnostic, excluding date/photo/context correctness",
              "teacher": json.loads((path / "research_provenance.json").read_text()),
              "hypothesis_style": args.hypothesis, "local_panel": bool(args.panel),
              "station_decisions": len(rows), "thresholds": summaries, "results": rows,
              "limits": ["Model scores are not calibrated feeding probabilities.",
                         "These are exposed authored challenges, not blind natural-channel accuracy.",
                         "Predictions remain weak-label suggestions, never gold labels or action authority."]}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
