"""Evaluate frozen judge candidates on reserved human benchmark votes.

Benchmark votes are never used here for optimization or model selection. Some
cards compare a real member reply with a generated reply; that provenance is
not shown to the rater and is not assumed to decide which reply is better.
"""
from collections import Counter
from contextlib import closing
import json
import sqlite3

import torch

import lm_judge_benchmark as benchmark
import lm_judge_context_human as data
import lm_judge_human_trial as metric
import lm_judge_three_signals as three
import lm_judge_paid_transfer as transfer
import lm_refine_pairs as human
import lm_reply_judge as v2
import lm_reply_judge_v3 as v3
from lm_train import sha256_file


def main():
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    db_path=data.corpus.PRIVATE / "ab_review/votes.sqlite3"
    with closing(sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.row_factory=sqlite3.Row
        votes=[dict(r) for r in db.execute("SELECT * FROM cards WHERE choice IN ('a','b','both','neither') ORDER BY id")]
    sources=human.ab_sources()
    rows=[]
    for vote in votes:
        source=next((s for s in sources.get(vote["prompt"],[]) if s[0].get("benchmark_holdout")
                     and vote["a"] in s[1] and vote["b"] in s[1]),None)
        if source is None: continue
        item,tokens,_=source
        if human.normalize(item["context"][item["parent"]]["text"])!=human.normalize(vote["message"]):
            raise ValueError("Benchmark prompt mismatch")
        rows.append({**vote,"item":item,"a_tokens":tokens[vote["a"]],"b_tokens":tokens[vote["b"]],"index":len(rows)})
    if not rows:
        print(json.dumps({"status":"waiting_for_votes","cards":0})); return
    device=torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(.45,0)
    quality=v3.ReplyQuality(v3.OUT,device); tok=quality.tokenizer
    examples=[{**v3.encode(tok,r["item"],r[side+"_tokens"],"coherence"),
               "item":r["item"],"reply":r[side+"_tokens"]} for r in rows for side in ("a","b")]
    with torch.inference_mode():
        vectors=v3.representations(quality.backbone.lm,examples,tok.id["<pad>"],device)
        v2_values=v2.predict(quality.backbone,examples,device,tok.id["<pad>"],size=32)
    saved=torch.load(three.OUT / "model.pt",map_location="cpu",weights_only=True)
    if saved["backbone_sha256"]!=sha256_file(v3.BASE) or saved["fit_sha256"]!=sha256_file(three.FIT):
        raise ValueError("Three-signal judge dependency mismatch")
    acc=three.Head(saved["width"]); acc.load_state_dict(saved["acceptance"]); acc.eval()
    pref=three.Head(saved["width"]); pref.load_state_dict(saved["preference"]); pref.eval()
    fit_saved=torch.load(three.FIT,map_location="cpu",weights_only=True)
    fit_head=v3.make_head(saved["width"]); fit_head.load_state_dict(fit_saved["state"]); fit_head.eval()
    previous=torch.load(transfer.OUT / "human_only.pt",map_location="cpu",weights_only=True)
    human_head=data.Head(previous["width"],False); human_head.load_state_dict(previous["state"]); human_head.eval()
    with torch.inference_mode():
        acceptance=acc(vectors); preference=pref(vectors)
        score_sets={"three_acceptance":acceptance.tolist(),
                    "three_ranking":(acceptance+saved["preference_weight"]*preference).tolist(),
                    "fit_signal":fit_head(vectors).flatten().tolist(),
                    "human_context":human_head(vectors,torch.zeros((len(vectors),3))).tolist(),
                    "v2":v2_values}
    def evaluate(scores,subset):
        return metric.evaluate(subset,lambda row,side:scores[2*row["index"]+(side=="b")])
    close=[r for r in rows if abs(len(r["a"].split())-len(r["b"].split()))<=1]
    report={"status":"partial" if len(rows)<len(json.loads(benchmark.OUTPUT.read_text(encoding="utf8"))["prompts"]) else "complete",
            "rated_cards":len(rows),"choices":dict(Counter(r["choice"] for r in rows)),
            "models":{name:{"all":evaluate(scores,rows),"within_one_word":evaluate(scores,close)}
                      for name,scores in score_sets.items()},
            "length_only":metric.evaluate(rows,lambda row,side:-len(row[side].split())),
            "model_sha256":{"three_signal":sha256_file(three.OUT/"model.pt"),
                            "human_context":sha256_file(transfer.OUT/"human_only.pt"),"v2":sha256_file(v3.BASE)},
            "limitations":["Only completed benchmark cards are included; small partial results are unstable.",
              "Both/neither supplies validity labels, while A/B supplies relative preferences only.",
              "All candidates share the same backbone; scores are not independent or factuality guarantees.",
              "Some replies are real member text; real does not automatically mean the best answer."]}
    (benchmark.ROOT / "evaluation.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report),flush=True)


if __name__=="__main__": main()
