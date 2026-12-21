"""Check agreement between paid-trained v2 and a human-trained judge.

Agreement is selective, not proof of correctness or acceptance. The two judges
share a backbone and their mistakes may be correlated.
"""
import json

import torch

import lm_experiment_reply_fit as fit
import lm_judge_context_human as context
import lm_judge_paid_transfer as transfer
import lm_reply_judge as v2
import lm_reply_judge_v3 as v3
from lm_tokenizer import Tokenizer

OUT = transfer.OUT / "committee_check.json"


def pair_report(pairs, a, b):
    kept = correct = available = 0
    for good, bad in pairs:
        da, db = a[good] - a[bad], b[good] - b[bad]
        available += 1
        if da * db > 0:
            kept += 1
            correct += da > 0
    return {"pairs": available, "agreement": kept,
            "coverage": kept / available if available else None,
            "agreed_correct": correct, "agreement_accuracy": correct / kept if kept else None}


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.45, 0)
    tok = Tokenizer.load(context.corpus.CORPUS / "tokenizer_6000.json")
    fit.TOKENIZER = tok
    _, _, _, gold, gold_pairs = fit.data(181128, 4000)
    rows, missing = context.get_rows()
    protected = {fit.normalized(row["message"]) for row in rows}
    gold_pairs = [(a,b) for a,b in gold_pairs
                  if fit.normalized(fit.prompt_text(gold[a]["item"])) not in protected]
    test = [row for row in rows if row["split"] == "test" and row["choice"] in ("a","b")]
    examples = []
    for row in test:
        for side in ("a","b"):
            tokens = row[side+"_tokens"]
            examples.append({**v3.encode(tok,row["item"],tokens,"coherence"),"item":row["item"],"reply":tokens})
    for row in gold:
        examples.append({**v3.encode(tok,row["item"],row["tokens"],"coherence"),"item":row["item"],"reply":row["tokens"]})
    quality = v3.ReplyQuality(v3.OUT,device)
    with torch.inference_mode():
        vectors = v3.representations(quality.backbone.lm,examples,tok.id["<pad>"],device)
        v2_scores = v2.predict(quality.backbone,examples,device,tok.id["<pad>"],size=32)
    saved = torch.load(transfer.OUT / "human_only.pt",map_location="cpu",weights_only=True)
    model = context.Head(saved["width"],False)
    model.load_state_dict(saved["state"]); model.eval()
    with torch.inference_mode():
        human_scores = model(vectors,torch.zeros((len(vectors),3))).tolist()
    human_pairs = [(2*i + (row["choice"] == "b"),2*i + (row["choice"] == "a"))
                   for i,row in enumerate(test)]
    close = [pair for pair,row in zip(human_pairs,test,strict=True)
             if abs(len(row["a"].split()) - len(row["b"].split())) <= 1]
    offset = 2 * len(test)
    gold_indices = [(a+offset,b+offset) for a,b in gold_pairs]
    lengths = [len(row["tokens"]) for row in gold]
    gold_exact = [(a+offset,b+offset) for a,b in gold_pairs if lengths[a] == lengths[b]]
    report = {"human":pair_report(human_pairs,v2_scores,human_scores),
              "human_within_one_word":pair_report(close,v2_scores,human_scores),
              "claude_close_length":pair_report(gold_indices,v2_scores,human_scores),
              "claude_exact_length":pair_report(gold_exact,v2_scores,human_scores),
              "missing_sources":missing,
              "limitations":["The test sets are exploratory and have been inspected before.",
                             "The judges share a backbone and are not independent.",
                             "A relative winner can still be unacceptable; this is not a factuality test.",
                             "Pairs within a Claude prompt are correlated."]}
    OUT.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
