"""New server-test-split reply-swap diagnostic for experimental judges.

Real replies are compared with length-matched replies from other sessions.
A swapped reply may still fit; scores measure this proxy, not human preference.
"""
from collections import Counter
import json
import random
from pathlib import Path
import sys

import torch

import lm_experiment_reply_fit as fit
import lm_judge_context_human as context
import lm_judge_paid_transfer as transfer
import lm_reply_judge as v2
import lm_reply_judge_v3 as v3
from lm_tokenizer import Tokenizer

OUT = context.corpus.PRIVATE / "experiments/fresh_reply_fit_20261118"


def status(phase):
    tmp=OUT / "status.tmp"
    tmp.write_text(json.dumps({"phase":phase}),encoding="utf8")
    tmp.replace(OUT / "status.json")
    print(phase,flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    status("Collecting fresh test-split server reply events")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tok=Tokenizer.load(context.corpus.CORPUS / "tokenizer_6000.json")
    fit.TOKENIZER=tok
    rated,_=context.get_rows()
    blocked={fit.normalized(row["message"]) for row in rated}
    previous=fit.corpus.SWEEPS / "stage_g/refine_deep10_20261118/reply_validation.jsonl"
    blocked.update(fit.normalized(fit.prompt_text(row)) for row in context.corpus.read_jsonl(previous))
    source=context.corpus.PRIVATE / "corpus_with_reply_ids/sessions.jsonl"
    rng=random.Random(181146)
    rows=[]; sessions=Counter()
    with source.open(encoding="utf8") as stream:
        for line in stream:
            session=json.loads(line)
            split=session.get("split")
            if split not in ("test","quiz") or "bot" in session["channel"]:
                continue
            sessions[split]+=1
            seen={}; options=[]
            for i,message in enumerate(session["msgs"]):
                parent=seen.get(str(message.get("reply_to_id"))) if message.get("reply_to_id") else None
                if message.get("source_id"):
                    seen[str(message["source_id"])]=i
                if parent is None or message.get("img") or message.get("photo"):
                    continue
                question=session["msgs"][parent]
                qtext,atext=question["text"].strip(),message["text"].strip()
                if (question["s"]==message["s"] or question.get("img") or question.get("photo")
                    or context.corpus.unsuitable(qtext) or context.corpus.unsuitable(atext)
                    or len(qtext.split())<4 or len(atext.split())<3 or len(atext.split())>24
                    or fit.normalized(qtext) in blocked):
                    continue
                item={"id":f"{session['id']}:{i}","channel":session["channel"],"year":session["year"],
                      "context":[{"s":1,"text":qtext}],"speaker":2,"re":1}
                item["tokens"]=v2.reply_tokens(tok,item,atext)
                options.append(item)
            if options:
                rows.append(rng.choice(options))
    rows=fit.distinct_rows(rows,set(),blocked,set())
    rng.shuffle(rows)
    pairs=fit.matched_pairs(rows,181147,1000)
    print(json.dumps({"source_sessions":dict(sessions),"eligible_events":len(rows),"pairs":len(pairs)}),flush=True)
    if len(pairs)<20:
        raise ValueError("Insufficient same-length reply pairs in the separate test split")
    status("Scoring same-length authentic and swapped replies")
    device=torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(.45,0)
    quality=v3.ReplyQuality(v3.OUT,device)
    candidates=[item for pair in pairs for item in pair]
    examples=[{**v3.encode(tok,r["item"],r["tokens"],"coherence"),"item":r["item"],"reply":r["tokens"]} for r in candidates]
    with torch.inference_mode():
        vectors=v3.representations(quality.backbone.lm,examples,tok.id["<pad>"],device)
        baseline=v2.predict(quality.backbone,examples,device,tok.id["<pad>"],size=32)
    pair_ids=[(2*i,2*i+1) for i in range(len(pairs))]
    lengths=[len(row["tokens"]) for row in candidates]
    metrics={"judge_v2":fit.pair_metric(baseline,pair_ids,lengths)}
    for name,path in (("human_only",transfer.OUT / "human_only.pt"),
                      ("paid_then_human",transfer.OUT / "paid_then_human.pt")):
        saved=torch.load(path,map_location="cpu",weights_only=True)
        model=context.Head(saved["width"],False); model.load_state_dict(saved["state"]); model.eval()
        with torch.inference_mode():
            prediction=model(vectors,torch.zeros((len(vectors),3))).tolist()
        metrics[name]=fit.pair_metric(prediction,pair_ids,lengths)
    saved=torch.load(context.corpus.PRIVATE / "experiments/reply_fit_20261118/fit_head.pt",map_location="cpu",weights_only=True)
    model=v3.make_head(vectors.shape[1]); model.load_state_dict(saved["state"]); model.eval()
    with torch.inference_mode():
        prediction=model(vectors).flatten().tolist()
    metrics["fit_only"]=fit.pair_metric(prediction,pair_ids,lengths)
    margins=[prediction[a]-prediction[b] for a,b in pair_ids]
    selective={}
    for threshold in (0.,.25,.5,1.,2.):
        confident=[margin for margin in margins if abs(margin)>threshold]
        selective[str(threshold)]={"pairs":len(confident),"coverage":len(confident)/len(margins),
                                   "correct":sum(margin>0 for margin in confident),
                                   "accuracy":sum(margin>0 for margin in confident)/len(confident) if confident else None}
    result={"source_sessions":dict(sessions),"eligible_events":len(rows),"metrics":metrics,
            "fit_confidence_exploratory":selective,
            "seed":181147,"limitations":["Swapped replies can also be appropriate; this is a noisy proxy.",
            "Same channel and exact token length are matched; no factual judgments are implied.",
            "Test and quiz source splits are distinct from the train split, subject to corpus split quality.",
            "Only exact in-session reply links are sampled; population coverage may be narrow."]}
    (OUT / "report.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    status("Complete: fresh reply-fit check saved")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    try:
        if len(sys.argv)==3 and sys.argv[1]=="--output":
            requested=Path(sys.argv[2]).resolve()
            if not requested.is_relative_to((context.corpus.PRIVATE / "experiments").resolve()):
                raise ValueError("Output must remain under the experiments directory")
            OUT=requested
        elif len(sys.argv)!=1:
            raise ValueError("Use --output PATH to select a new experiment directory")
        main()
    except Exception as exc:
        if OUT.is_dir(): status(f"Stopped: {type(exc).__name__}: {exc}")
        raise
