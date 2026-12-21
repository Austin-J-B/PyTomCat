"""Compare a supervised server-reply warmup and three DPO peak rates on shared question panels."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import lm_refine_generate as gen
import lm_refine_eval as ev
import torch

root = gen.j.SWEEPS / "stage_g"
prior = root / "refine_questions_v2_20261118"
data = root / "refine_20261118/data"
out = Path(sys.argv[1]).resolve()
device = torch.device("cuda")


def phase(text):
    tmp = out/"status.tmp"
    tmp.write_text(json.dumps({"phase":text}), encoding="utf8")
    tmp.replace(out/"status.json")
    print(text,flush=True)


def train(name, parent, file, rate, warm=False):
    phase(f"Training {name}")
    args = ["--beta","0","--anchor","0","--sft","1"] if warm else ["--sft","0"]
    subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("lm_dpo.py")),"--init",str(parent),
                    "--pairs-file",str(file),"--output",str(out/name),"--lr",str(rate),
                    "--epochs","1" if warm else "2","--batch-size","8","--seed","83",
                    "--cuda-memory-fraction",".45",*args],check=True)
    return out/name/"model.pt"


def run():
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.45,0)
    tok = gen.Tokenizer.load(gen.j.CORPUS/"tokenizer_6000.json")
    phase("Preparing authentic question and reply examples")
    pairs = gen.j.read_jsonl(data/"train.jsonl")
    for r in (1,2):
        pairs.extend(gen.j.read_jsonl(prior/f"round_{r}/pairs.jsonl"))
    exclude = set(json.loads((data/"exclusions.json").read_text())["normalized_messages"])
    for p in pairs:
        exclude.update(gen.normalized(m["text"]) for m in p["prompt"]["context"])
    pool = gen.sample_events(2000,183,exclude,questions=True)
    panel = gen.sample_events(100,183,exclude,split="val",questions=True)
    # Supplement the small corpus validation split with questions reserved from this sweep.
    panel += pool[:64]
    reserved = {gen.normalized(m["text"]) for p in panel for m in p["context"]}
    warm = []
    for item in pool[64:]:
        if any(gen.normalized(m["text"]) in reserved for m in item["context"]):
            continue
        reply = gen.v2.reply_tokens(tok,item,item["real"])
        # beta=0 and anchor=0 give exactly supervised reply cross-entropy gradients.
        warm.append(dict(prompt=item,chosen=reply,rejected=reply,weight=1))
    gen.st.write_jsonl(out/"warm.jsonl",warm)
    gen.st.write_jsonl(out/"preferences.jsonl",pairs)
    gen.st.write_jsonl(out/"panel.jsonl",panel)
    base = prior/"round_2/model.pt"
    warmed = train("member_reply_warmup",base,out/"warm.jsonl",3e-5,True)
    models = {"baseline":base,"member_reply_warmup":warmed}
    for rate in (1e-5,3e-5,1e-4):
        for tag,parent in (("direct",base),("two_phase",warmed)):
            name=f"{tag}_{rate:.0e}"
            models[name]=train(name,parent,out/"preferences.jsonl",rate)
    votes=gen.j.read_jsonl(data/"heldout.jsonl")
    judge=gen.v3.Judge(gen.v3.OUT,device)
    results={}
    for name,path in models.items():
        phase(f"Evaluating {name} on {len(panel)} first answers")
        replies,margins=ev.measure(path,tok,panel,votes,device,6187)
        grades=ev.score_replies(judge,panel,replies)
        results[name]={"replies":replies,"human_margins":margins,"grades":grades}
        (out/"measurements.json").write_text(json.dumps(results),encoding="utf8")
    summary={}
    for name,row in results.items():
        summary[name]={k:ev.paired_summary([g[k] for g in results["baseline"]["grades"]],
                                            [g[k] for g in row["grades"]],83) for k in ("base_v2","voice","coherence")}
        summary[name]["human_picks"]=sum(x>0 for x in row["human_margins"])
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    phase("Complete: six training settings evaluated against both controls")


if __name__=="__main__":
    if (out/"status.json").exists():
        raise SystemExit("Choose a new run directory")
    try:
        run()
    except Exception as exc:
        phase(f"Failed: {exc}")
        raise
