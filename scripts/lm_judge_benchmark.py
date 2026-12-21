"""Prepare a permanently reserved, blind human judge benchmark.

Prompts and member replies come from corpus test/quiz sessions. Generated
replies are sampled locally. Cards are fixed and selected without using judge
scores. All benchmark items carry benchmark_holdout and are not training data.
"""
from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256
import json
import random
import re
import sys
from types import SimpleNamespace

import lm_ab_prepare as p
import lm_ab_review as review
import lm_judge_context_human as human_judge
import lm_preference_followup as followup
import lm_refine_pairs as human
from lm_tokenizer import Tokenizer

NAME="ab_judge_benchmark_20261118"
ROOT=p.st.round_dir(NAME)
OUTPUT=p.OUTPUT.with_name("deep10_pool_benchmark.json")
PROPOSED=ROOT / "proposed.jsonl"
APPROVED=ROOT / "approved_ids.json"


def prepare():
    if OUTPUT.exists() or (ROOT.exists() and not PROPOSED.exists()):
        raise SystemExit("Benchmark already exists; refusing to overwrite it")
    prior,_=human_judge.get_rows()
    excluded={human.normalize(row["message"]) for row in prior}
    for panel in (followup.PANEL,followup.OTHER_PANEL):
        excluded.update(followup.message(item) for item in p.rj.j.read_jsonl(panel))
    for row in p.rj.j.read_jsonl(followup.HUMAN / "heldout.jsonl"):
        excluded.add(followup.message(row["prompt"]))
    source=p.rj.j.PRIVATE / "corpus_with_reply_ids/sessions.jsonl"
    rng=random.Random(181154)
    rows=[]; seen=set()
    with source.open(encoding="utf8") as stream:
        for line in stream:
            session=json.loads(line)
            if session.get("split") not in ("test","quiz") or "bot" in session["channel"]:
                continue
            previous={}; options=[]
            for i,message in enumerate(session["msgs"]):
                parent=previous.get(str(message.get("reply_to_id"))) if message.get("reply_to_id") else None
                if message.get("source_id"): previous[str(message["source_id"])]=i
                if parent is None or message.get("img") or message.get("photo"): continue
                question=session["msgs"][parent]
                q=question["text"].strip(); answer=message["text"].strip(); key=human.normalize(q)
                if (question["s"]==message["s"] or question.get("img") or question.get("photo")
                    or p.rj.j.unsuitable(q) or p.rj.j.unsuitable(answer)
                    or not 4<=len(q.split())<=24 or not 3<=len(answer.split())<=20
                    or "\n" in q or "<" in q or key in excluded or key in seen): continue
                pid=sha256(("benchmark-20261118 "+session["id"]+":"+str(i)).encode()).hexdigest()[:20]
                options.append({"id":pid,"source_session_id":session["id"],"source_split":session["split"],
                                "benchmark_holdout":True,"channel":session["channel"],"year":session["year"],
                                "context":[{"s":1,"text":q}],"parent":0,"speaker":2,"re":1,"real":answer})
            if options:
                row=rng.choice(options); rows.append(row); seen.add(human.normalize(row["context"][0]["text"]))
    rng.shuffle(rows)
    ROOT.mkdir(parents=True,exist_ok=True)
    p.st.write_jsonl(PROPOSED,rows[:300])
    print(json.dumps({"proposed":min(len(rows),300),"eligible_sessions":len(rows),
                      "splits":dict(Counter(r["source_split"] for r in rows[:300]))}),flush=True)


def generate():
    if OUTPUT.exists(): raise SystemExit("Benchmark pool exists; refusing to overwrite it")
    allowed=set(json.loads(APPROVED.read_text(encoding="utf8")))
    rows=[r for r in p.rj.j.read_jsonl(PROPOSED) if r["id"] in allowed]
    if not rows or len(rows)!=len(allowed): raise ValueError("Invalid manually screened prompt list")
    prompts=ROOT / "prompts.jsonl"
    if prompts.exists():
        old=p.rj.j.read_jsonl(prompts)
        if [x["id"] for x in old]!=[x["id"] for x in rows]:
            raise ValueError("Existing generation prompts differ from screened selection")
    else: p.st.write_jsonl(prompts,rows)
    p.torch.set_num_threads(4); p.torch.set_num_interop_threads(1)
    p.torch.cuda.set_per_process_memory_fraction(.45,0)
    ck=p.rj.j.PRIVATE / "experiments/preference_followup_candidate/model.pt"
    p.st.generate(SimpleNamespace(round=NAME,shard="0/1",checkpoint=str(ck),device="cuda",seed=181155,
                                 n=16,max_tokens=54,temperature=.8,top_p=.95,every=16,show=0))
    token=Tokenizer.load(p.rj.j.CORPUS / "tokenizer_6000.json")
    candidate_path=ROOT / "candidates.jsonl"
    candidate_rows=p.rj.j.read_jsonl(candidate_path)
    by_id={r["id"]:r for r in rows}
    for row in candidate_rows:
        item=by_id[row["id"]]; text=item["real"]
        if not any(c["text"].casefold()==text.casefold() for c in row["candidates"]):
            row["candidates"].append({"text":text,"tokens":p.rj.reply_tokens(token,item,text),"count":1,"origin":"member"})
        else:
            # A copied real answer cannot be used as a distinct comparison.
            next(c for c in row["candidates"] if c["text"].casefold()==text.casefold())["origin"]="member"
    temp=candidate_path.with_suffix(".tmp")
    p.st.write_jsonl(temp,candidate_rows); temp.replace(candidate_path)
    scored=p.score_pool(ROOT,prompts)
    rng=random.Random(181156)
    ready=[]; provenance={}; short=Counter()
    for pid,row in scored.items():
        options=row["options"]
        if len(options)<2: continue
        real=by_id[pid]["real"].casefold()
        member=[o for o in options if o["text"].casefold()==real]
        generated=[o for o in options if o["text"].casefold()!=real]
        pool=[]
        for i,a in enumerate(options):
            for b in options[i+1:]:
                wa,wb=len(a["text"].split()),len(b["text"].split())
                if abs(wa-wb)>1: continue
                aa=re.sub(r"\W+"," ",a["text"].casefold()).strip()
                bb=re.sub(r"\W+"," ",b["text"].casefold()).strip()
                if not aa or not bb or SequenceMatcher(None,aa,bb).ratio()>=.86: continue
                pool.append((a,b))
        if not pool: continue
        use_member=len(ready)%2==0
        preferred=[pair for pair in pool if any(o["text"].casefold()==real for o in pair)==use_member]
        a,b=rng.choice(preferred or pool)
        rng.shuffle(pair:=[a,b])
        ready.append({**row,"options":pair,"fixed_pair":True,"benchmark_holdout":True,"checkpoint":"reserved_judge_benchmark"})
        provenance[pid]={o["text"]:("member" if o["text"].casefold()==real else "model") for o in pair}
        short["member_included" if any(o["text"].casefold()==real for o in pair) else "model_only"]+=1
    if not ready: raise ValueError("No length-matched comparison cards")
    (ROOT / "provenance.json").write_text(json.dumps(provenance,ensure_ascii=False),encoding="utf8")
    tmp=OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"checkpoint":"benchmark_holdout","prompts":ready},ensure_ascii=False),encoding="utf8")
    tmp.replace(OUTPUT)
    print(json.dumps({"published":len(ready),"comparison_types":dict(short)}),flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]: prepare()
    elif sys.argv[1:]==["generate"]: generate()
    else: raise SystemExit("Use prepare or generate")
