"""Experimental judge with independent acceptance, preference and fit signals.

Both/neither train acceptance. Only decisive A/B votes train preference. A
previously trained real-reply-versus-swap head supplies a separate fit signal.
No signal verifies factuality, and this script does not train the generator.
"""
from collections import Counter
import json
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

import lm_judge_context_human as data
import lm_judge_human_trial as baseline
import lm_reply_judge_v3 as v3
from lm_train import sha256_file

OUT = data.corpus.PRIVATE / "experiments/three_signal_judge_20261118"
FIT = data.corpus.PRIVATE / "experiments/reply_fit_20261118/fit_head.pt"


def status(phase):
    tmp = OUT / "status.tmp"
    tmp.write_text(json.dumps({"phase": phase}), encoding="utf8")
    tmp.replace(OUT / "status.json")
    print(phase, flush=True)


class Head(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.GELU(),
                                 nn.Dropout(.2), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def decisive_weight(row, counts):
    chosen = row[row["choice"]]
    rejected = row["b" if row["choice"] == "a" else "a"]
    delta = len(chosen.split()) - len(rejected.split())
    if not delta:
        return 1.
    side = 1 if delta > 0 else -1
    return min(counts[-1], counts[1]) / counts[side] if counts[side] else 0.


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    status("Preparing independent acceptance and preference labels")
    rows, missing = data.get_rows()
    for i,row in enumerate(rows): row["index"] = i
    groups = {s: [i for i,r in enumerate(rows) if r["split"] == s] for s in ("train","validation","test")}
    absolute = {s:[i for i in ix if rows[i]["choice"] in ("both","neither")] for s,ix in groups.items()}
    relative = {s:[i for i in ix if rows[i]["choice"] in ("a","b")] for s,ix in groups.items()}
    if min(len(absolute[s]) for s in groups)<5 or min(len(relative[s]) for s in groups)<5:
        raise ValueError("Insufficient independent acceptance or preference labels")
    counts=Counter()
    for i in relative["train"]:
        r=rows[i]; win=r[r["choice"]]; lose=r["b" if r["choice"]=="a" else "a"]
        delta=len(win.split())-len(lose.split())
        if delta: counts[1 if delta>0 else -1]+=1
    if not counts[-1] or not counts[1]:
        raise ValueError("Cannot balance both directions of length differences")
    weights=torch.ones(len(rows))
    for i in relative["train"]: weights[i]=decisive_weight(rows[i],counts)
    status("Encoding message/reply pairs and the separate fit signal")
    device=torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(.45,0)
    quality=v3.ReplyQuality(v3.OUT,device); tok=quality.tokenizer
    examples=[v3.encode(tok,r["item"],r[side+"_tokens"],"coherence") for r in rows for side in ("a","b")]
    vectors=v3.representations(quality.backbone.lm,examples,tok.id["<pad>"],device)
    saved=torch.load(FIT,map_location="cpu",weights_only=True)
    if saved["backbone_sha256"]!=sha256_file(v3.BASE): raise ValueError("Fit backbone mismatch")
    fit_head=v3.make_head(vectors.shape[1]); fit_head.load_state_dict(saved["state"]); fit_head.eval()
    with torch.inference_mode(): fit_scores=fit_head(vectors).flatten()
    del quality; torch.cuda.empty_cache()
    status("Training separate acceptance and preference heads")
    outputs={}
    for kind in ("acceptance","preference"):
        best_candidates=[]
        for seed in (181151,181152,181153):
            torch.manual_seed(seed); rng=random.Random(seed)
            head=Head(vectors.shape[1]); optim=torch.optim.AdamW(head.parameters(),lr=.0003,weight_decay=.04)
            best_loss=math.inf; best=None; patience=0
            pool=absolute if kind=="acceptance" else relative
            for epoch in range(1,151):
                head.train(); order=rng.sample(pool["train"],len(pool["train"]))
                for start in range(0,len(order),32):
                    i=torch.tensor(order[start:start+32]); a=head(vectors[2*i]); b=head(vectors[2*i+1])
                    if kind=="acceptance":
                        sign=torch.tensor([1. if rows[j]["choice"]=="both" else -1. for j in i.tolist()])
                        loss=((F.softplus(-sign*a)+F.softplus(-sign*b))/2).mean()
                    else:
                        sign=torch.tensor([1. if rows[j]["choice"]=="a" else -1. for j in i.tolist()])
                        loss=(F.softplus(-sign*(a-b))*weights[i]).sum()/weights[i].sum().clamp(min=.001)
                    optim.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(head.parameters(),1.); optim.step()
                head.eval()
                with torch.no_grad():
                    i=torch.tensor(pool["validation"]); a=head(vectors[2*i]); b=head(vectors[2*i+1])
                    if kind=="acceptance":
                        sign=torch.tensor([1. if rows[j]["choice"]=="both" else -1. for j in i.tolist()])
                        val=((F.softplus(-sign*a)+F.softplus(-sign*b))/2).mean().item()
                    else:
                        sign=torch.tensor([1. if rows[j]["choice"]=="a" else -1. for j in i.tolist()])
                        close=torch.tensor([abs(len(rows[j]["a"].split())-len(rows[j]["b"].split()))<=2 for j in i.tolist()])
                        val=F.softplus(-sign[close]*(a[close]-b[close])).mean().item()
                if val<best_loss-.0001:
                    best_loss=val; patience=0; best={"state":{k:v.detach().clone() for k,v in head.state_dict().items()},"epoch":epoch}
                else: patience+=1
                if patience>=18: break
            best_candidates.append({"seed":seed,"val_loss":best_loss,**best})
        best=min(best_candidates,key=lambda c:c["val_loss"])
        head=Head(vectors.shape[1]); head.load_state_dict(best["state"]); head.eval()
        with torch.inference_mode(): scores=head(vectors)
        outputs[kind]={"model":head,"scores":scores,"selected":best}
        print(json.dumps({"axis":kind,"seed":best["seed"],"epoch":best["epoch"],"validation_loss":best["val_loss"]}),flush=True)
    # Choose a mixing weight only on the validation comparisons. Fit remains a
    # separately reported signal, not an assumed truth or mandatory bonus.
    acc=outputs["acceptance"]["scores"]; pref=outputs["preference"]["scores"]
    val=relative["validation"]
    def rank_loss(alpha):
        scores=acc+alpha*pref
        i=torch.tensor(val)
        sign=torch.tensor([1. if rows[j]["choice"]=="a" else -1. for j in val])
        close=torch.tensor([abs(len(rows[j]["a"].split())-len(rows[j]["b"].split()))<=2 for j in val])
        return F.softplus(-sign[close]*(scores[2*i][close]-scores[2*i+1][close])).mean().item()
    alpha=min((0.,.25,.5,1.),key=rank_loss)
    ranking=acc+alpha*pref
    test=[rows[i] for i in groups["test"]]
    def metric(scores,subset):
        return baseline.evaluate(subset,lambda r,side:float(scores[2*r["index"]+(side=="b")]))
    near=[r for r in test if abs(len(r["a"].split())-len(r["b"].split()))<=1]
    report={"cards":len(rows),"missing_sources":missing,
      "split_counts":{s:dict(Counter(rows[i]["choice"] for i in ix)) for s,ix in groups.items()},
      "decisive_training_length_directions":dict(counts),
      "selected":{"acceptance_epoch":outputs["acceptance"]["selected"]["epoch"],
                  "preference_epoch":outputs["preference"]["selected"]["epoch"],"preference_weight":alpha,
                  "validation_losses":{str(a):rank_loss(a) for a in (0.,.25,.5,1.)}},
      "test":{"acceptance":metric(acc,test),"preference":metric(pref,test),"combined":metric(ranking,test),
              "combined_within_one_word":metric(ranking,near),"fit_signal":metric(fit_scores,test)},
      "limitations":["The held-out messages have been inspected in prior experiments; results are exploratory.",
                     "Relative preference does not imply an acceptable or truthful winner.",
                     "The fit signal was trained on noisy real-versus-swapped member replies.",
                     "Word-length balancing does not guarantee freedom from length bias.",
                     "No component is a factuality verifier; the model is not deployed."]}
    torch.save({"acceptance":outputs["acceptance"]["selected"]["state"],
                "preference":outputs["preference"]["selected"]["state"],"width":vectors.shape[1],
                "preference_weight":alpha,"backbone_sha256":sha256_file(v3.BASE),"fit_sha256":sha256_file(FIT)},OUT/"model.pt")
    (OUT/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    status("Complete: three signals evaluated; not promoted")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    try: main()
    except Exception as exc:
        if OUT.is_dir(): status(f"Stopped: {type(exc).__name__}: {exc}")
        raise
