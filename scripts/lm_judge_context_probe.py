"""Exploratory generic-answer and context-swap checks for the new judge."""
import json
from statistics import mean

import torch

import lm_judge_context_human as experiment
import lm_reply_judge_v3 as v3


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    saved = torch.load(experiment.OUT / "model.pt", map_location="cpu", weights_only=True)
    if saved["use_features"]:
        raise ValueError("Probe requires a representation-only judge")
    model = experiment.Head(saved["width"], False)
    model.load_state_dict(saved["state"])
    model.eval()
    quality = v3.ReplyQuality(v3.OUT, device)
    tok = quality.tokenizer
    rows, _ = experiment.get_rows()
    rows = [row for row in rows if row["split"] == "test" and row["choice"] == "both"]
    examples = []
    for row in rows:
        for text in (row["a_tokens"], row["b_tokens"], "i dont know", "im not sure"):
            examples.append(v3.encode(tok, row["item"], text, "coherence"))
    with torch.inference_mode():
        vectors = v3.representations(quality.backbone.lm, examples, tok.id["<pad>"], device)
        scores = model(vectors, torch.zeros((len(vectors), 3))).reshape(-1, 4)
    result = {"prompts": len(rows), "human_accepted_replies": 2 * len(rows),
              "idk_ranked_over_accepted": int((scores[:, 2:3] > scores[:, :2]).sum()),
              "not_sure_ranked_over_accepted": int((scores[:, 3:4] > scores[:, :2]).sum()),
              "idk_accepted_by_zero_threshold": int((scores[:, 2] > 0).sum()),
              "not_sure_accepted_by_zero_threshold": int((scores[:, 3] > 0).sum()),
              "limitation": "Generic replies were not human-rated on these prompts; outranking is a diagnostic, not an error count."}
    # Same generated reply, changed message from a different rated card. No
    # claim that the new message makes the reply incorrect is made here.
    examples = []
    for i, row in enumerate(rows):
        other = rows[(i + 1) % len(rows)]
        examples.extend((v3.encode(tok, row["item"], row["a_tokens"], "coherence"),
                         v3.encode(tok, other["item"], row["a_tokens"], "coherence")))
    with torch.inference_mode():
        vectors = v3.representations(quality.backbone.lm, examples, tok.id["<pad>"], device)
        swaps = model(vectors, torch.zeros((len(vectors), 3))).reshape(-1, 2)
    deltas = (swaps[:, 0] - swaps[:, 1]).abs().tolist()
    result["context_swaps"] = {"comparisons": len(deltas), "mean_absolute_score_change": mean(deltas),
                               "changed_over_0_1": sum(x > .1 for x in deltas)}
    (experiment.OUT / "context_probe.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
