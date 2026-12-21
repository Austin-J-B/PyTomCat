"""Score synthetic-trained classifiers on a small agent-reviewed real panel.

Oracle station spans are supplied. Dates/photos are not evaluated. This local
panel is diagnostic validation, not a human-adjudicated operational test set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from compare_feeding_architectures import metrics, predict
from feeding_architecture_models import Classifier
from feeding_domain_model import CLS, SEP, Config, DomainBPE

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "cache/feeding_language/june_classifier_report.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    tokenizer = DomainBPE.load(ROOT / "cache/feeding_language/ccc_pretrain/tokenizer.json")
    rows = [json.loads(line) for line in (ROOT / "cache/feeding_language/june_station_panel.jsonl").read_text(encoding="utf-8").splitlines()]
    marker = tokenizer.encode("[target]")
    for row in rows:
        row["tokens"] = [CLS] + tokenizer.encode(row["text"]) + [SEP]
        row["target_mask"] = [False] * len(row["tokens"])
        if len(row["tokens"]) > 128:
            raise ValueError("Panel exceeds trained length; no silent truncation allowed")
        for start in range(len(row["tokens"]) - len(marker) + 1):
            if row["tokens"][start:start+len(marker)] == marker:
                row["target_mask"][start:start+len(marker)] = [True] * len(marker)
        assert any(row["target_mask"])
    results = []
    for run in args.runs:
        report = json.loads((run / "report.json").read_text())
        for item in report["results"]:
            path = run / f"{item['kind']}_{item['seed']}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = Classifier(checkpoint["kind"], Config(**checkpoint["config"]), pooling=checkpoint.get("pooling", "mean"),gru_hidden=checkpoint.get("gru_hidden"))
            model.load_state_dict(checkpoint["state_dict"])
            probabilities = predict(model, rows, torch.device("cpu"))
            results.append({"kind": item["kind"], "seed": item["seed"], "pooling": item.get("pooling", "mean"),
                            "run": run.name,
                            "gru_hidden": checkpoint.get("gru_hidden"),
                            "metrics_default": metrics(rows, probabilities),
                            "errors": [{"message_id": r["message_id"], "station": r["station"], "completed": r["completed"], "p": p}
                                       for r,p in zip(rows,probabilities) if (p>=.5) != r["completed"]]})
    output = {"purpose": "Real June text diagnostic; no fine-tuning or threshold selection on this panel",
              "messages_with_station_decisions": len({r["message_id"] for r in rows}), "station_decisions": len(rows),
              "positive_decisions": sum(r["completed"] for r in rows),
              "review_status": "Agent-reviewed drafts; independent human adjudication still needed",
              "limits": ["Oracle entity spans exclude station extraction errors.",
                         "June validation text was excluded from CCC pretraining; no July-August test inference was run.",
                         "The small enriched panel cannot establish operational error rates.",
                         "Other station names remain in natural wording, unlike the normalized authored templates.",
                         "No dates or photo contents are adjudicated."], "results": results}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"station_decisions":len(rows),"models":len(results),"results":[{k:v for k,v in r.items() if k!='errors'} for r in results]},indent=2))


if __name__ == "__main__":
    main()
