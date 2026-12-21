"""Simpler teacher calibration: forced-choice text evidence per station.

This excludes photos and sequences, and does not evaluate date resolution.
Diagnostic choices are not calibrated probabilities or reviewed gold labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cache/feeding_language/vendor"))

PROMPT = """Decide whether the message reports that the TARGET station has ALREADY been fed.
A = yes, completed feeding at TARGET
B = no, only future plans, negation, question, speculation, or unrelated discussion
Only use the message as evidence. Do not invent a completion.

Message: "The bowls at north are full now, I just refilled them."
TARGET: north
Answer: A

Message: "South should be fed after my meeting."
TARGET: south
Answer: B

Message: "I did east but west still needs doing."
TARGET: west
Answer: B

Message: "I did east but west still needs doing."
TARGET: east
Answer: A

Message: {message}
TARGET: {target}
Answer:"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "cache/feeding_language/teacher_choices.json")
    args = parser.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    model_path = ROOT / "cache/feeding_language/teacher_smollm2_1_7b"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
                                                use_safetensors=True, torch_dtype=torch.float16).to("cuda").eval()
    choices = [tokenizer.encode(" " + answer, add_special_tokens=False) for answer in ("A", "B")]
    if any(len(ids) != 1 for ids in choices):
        raise ValueError("Expected single-token answer choices")
    corpus = json.loads((ROOT / "docs/research/feeding_completion_cases.json").read_text())
    results = []
    for case in corpus["cases"]:
        if len(case["messages"]) != 1 or case["messages"][0].get("image"):
            continue
        expected = {pair[0] for pair in case["expected"]}
        for station in corpus["stations"]:
            prompt = PROMPT.format(message=json.dumps(case["messages"][0]["text"]), target=station["name"])
            # Few-shot completion prompt; no generated JSON or action schema.
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
            with torch.inference_mode():
                logits = model(ids).logits[0, -1, [ids[0] for ids in choices]].float()
            decision = logits.argmax().item() == 0
            results.append({"case": case["id"], "station": station["name"], "expected_completed": station["name"] in expected,
                            "predicted_completed": decision, "choice_logits": logits.tolist()})
    report = {"purpose": "Open diagnostic, text-only station completion; date/photo/context behavior excluded",
              "teacher": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
              "station_decisions": len(results),
              "correct": sum(r["predicted_completed"] == r["expected_completed"] for r in results),
              "false_positives": sum(r["predicted_completed"] and not r["expected_completed"] for r in results),
              "false_negatives": sum(not r["predicted_completed"] and r["expected_completed"] for r in results),
              "prompt": PROMPT, "results": results,
              "limits": "Few-shot prompt was revised after inspecting the exposed challenge; this is not blind held-out accuracy."}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in {"results", "prompt"}}, indent=2))


if __name__ == "__main__":
    main()
