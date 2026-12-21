"""Compare judges on real versus same-length replies from another session.

Swapped server replies are weak negatives: some may also suit the new prompt.
"""
import json

import torch

import lm_experiment_reply_fit as fit
import lm_judge_paid_transfer as transfer
import lm_judge_context_human as context
import lm_reply_judge as v2
import lm_reply_judge_v3 as v3
from lm_tokenizer import Tokenizer


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    tokenizer = Tokenizer.load(context.corpus.CORPUS / "tokenizer_6000.json")
    fit.TOKENIZER = tokenizer
    _, pairs, _, _, _ = fit.data(181128, 4000)
    quality = v3.ReplyQuality(v3.OUT, device)
    candidates = [item for pair in pairs for item in pair]
    examples = [{**v3.encode(tokenizer, row["item"], row["tokens"], "coherence"),
                 "item": row["item"], "reply": row["tokens"]} for row in candidates]
    with torch.inference_mode():
        vectors = v3.representations(quality.backbone.lm, examples, tokenizer.id["<pad>"], device)
        base = v2.predict(quality.backbone, examples, device, tokenizer.id["<pad>"], size=32)
    pair_index = [(2*i, 2*i+1) for i in range(len(pairs))]
    lengths = [len(row["tokens"]) for row in candidates]
    scores = {"v2": fit.pair_metric(base, pair_index, lengths)}
    for name, path in (("human_only", transfer.OUT / "human_only.pt"),
                       ("paid_then_human", transfer.OUT / "paid_then_human.pt"),
                       ("previous_context", context.OUT / "model.pt")):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = context.Head(saved["width"], saved["use_features"])
        if saved["use_features"]:
            raise ValueError("This check supports representation-only heads")
        model.load_state_dict(saved["state"])
        model.eval()
        with torch.inference_mode():
            prediction = model(vectors, torch.zeros((len(vectors),3))).tolist()
        scores[name] = fit.pair_metric(prediction, pair_index, lengths)
    report = {"judges": scores, "limitations": [
        "Swapped replies may also fit, so these are noisy comparisons rather than human labels.",
        "One matched reply per selected validation prompt; only 43 comparisons.",
        "The earlier experimental fit head was selected using this set, so this is exploratory."]}
    (transfer.OUT / "reply_swap_check.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
