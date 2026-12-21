"""Bounded on-policy DPO on authentic question/reply events, with a held-out answer-fit probe."""
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from statistics import fmean

import torch
import lm_refine_generate as gen
import lm_refine_eval as ev
import lm_reply_judge_v3 as v3

root = gen.j.SWEEPS / "stage_g"
previous = root / "refine_4096_20261118"
data = root / "refine_20261118/data"
out = Path(sys.argv[1]).resolve()
device = torch.device("cuda")


def question(item):
    return item["context"][item["parent"]]["text"]


def save(name, obj):
    path = out / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    temp.replace(path)


def status(phase):
    save("status.json", {"phase": phase})
    print(phase, flush=True)


def contrasts(items):
    """Choose another same-channel member answer with similar length and topical overlap."""
    rows = []
    for item in items:
        words = set(gen.normalized(question(item)).split()) - set("what when who how the is are a you i to of do".split())
        n = len(item["real"].split())
        eligible = [r for r in items if r is not item and r["channel"] == item["channel"]
                    and gen.normalized(r["real"]) != gen.normalized(item["real"])
                    and abs(n-len(r["real"].split())) <= max(2, .25*n)]
        if eligible:
            other = max(eligible, key=lambda r: (len(words.intersection(gen.normalized(question(r)).split())),
                                                 -abs(n-len(r["real"].split()))))
            rows.append((item, item["real"], other["real"]))
    return rows


def features(quality, examples):
    encoded = [v3.encode(quality.tokenizer, item, text, "coherence") for item, text in examples]
    return v3.representations(quality.backbone.lm, encoded, quality.tokenizer.id["<pad>"], device)


def fit_probe(quality, train, valid):
    rows = contrasts(train)
    x = features(quality, [(item, text) for item, a, b in rows for text in (a,b)])
    head = v3.make_head(x.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=.0005)
    for _ in range(5):
        for idx in torch.randperm(len(rows)).split(32):
            values = head(x.reshape(len(rows), 2, -1)[idx]).squeeze(-1)
            loss = torch.nn.functional.softplus(values[:,1]-values[:,0]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    head.eval().requires_grad_(False)
    rows = contrasts(valid)
    scores = head(features(quality, [(i,t) for i,a,b in rows for t in (a,b)])).reshape(-1,2)
    accuracy = (scores[:,0] > scores[:,1]).float().mean().item()
    torch.save(head.state_dict(), out / "answer_fit_head.pt")
    save("probe.json", {"training_questions":len(train), "test_contrasts":len(rows),"accuracy":accuracy})
    return head, accuracy


def run():
    status("Preparing question rounds")
    torch.set_num_threads(4)
    torch.manual_seed(731)
    torch.cuda.set_per_process_memory_fraction(.45,0)
    excluded = set(json.loads((data/"exclusions.json").read_text())["normalized_messages"])
    for folder in (previous, data.parent):
        excluded.update(gen.normalized(q) for q in json.loads((folder/"fresh/prompts.json").read_text()))
    unseen = gen.sample_events(100,731,excluded,split="val",questions=True)
    excluded.update(gen.normalized(question(i)) for i in unseen)
    pool = gen.sample_events(4000,731,excluded,questions=True)
    # Reserve complete sessions for this experiment before fitting the probe or building DPO pairs.
    anchor = pool[:128]
    calibration = pool[128:256]
    cut = 256 + (len(pool)-256)//3
    train = pool[256:cut]
    remaining = pool[cut:]
    if len(remaining)<180:
        raise ValueError(f"Only {len(remaining)} fresh questions for generator training")
    judge = v3.Judge(v3.OUT,device)
    tok = judge.quality.tokenizer
    head, accuracy = fit_probe(judge.quality,train,calibration)
    snapshot = json.loads((data/"judgesnapshot.json").read_text())
    votes = gen.j.read_jsonl(data/"heldout.jsonl")
    parent = previous/"self_refined/model.pt"
    report = []
    for k in range(3):
        folder = out/f"round_{k+1}"
        folder.mkdir()
        items = remaining[k::3]
        status(f"Round {k+1} of 3: sampling 16 replies for {len(items)} questions")
        model,_ = gen.sample.load_model(parent,tok,device)
        options = gen.generate(model,tok,items,16,device,2840+k)
        del model
        torch.cuda.empty_cache()
        status(f"Round {k+1} of 3: screening replies")
        pairs = []
        for i,(item,opts) in enumerate(zip(items,options,strict=True),1):
            selected = gen.select_pairs(item,opts,judge,snapshot)
            for pair in selected:
                if accuracy >= .60:
                    values = head(features(judge.quality,[(item,pair[key]) for key in ("chosen","rejected")])).flatten()
                    if values[0] < values[1]:
                        continue
                pairs.append(pair)
            if i%32==0:
                print(json.dumps({"scored_prompts":i,"of":len(items)}),flush=True)
        balanced = gen.dpo.balance_lengths(pairs)
        if len(balanced)<12:
            status(f"Complete: round {k+1} yielded only {len(balanced)} balanced pairs")
            break
        gen.st.write_jsonl(folder/"pairs.jsonl",balanced)
        status(f"Round {k+1} of 3: training on {len(balanced)} balanced pairs")
        subprocess.run([sys.executable,"-u",str(Path(__file__).with_name("lm_dpo.py")),"--init",str(parent),
                        "--output",str(folder),"--pairs-file",str(folder/"pairs.jsonl"),"--epochs","2",
                        "--batch-size","8","--lr","2e-5","--cuda-memory-fraction",".45"],check=True)
        status(f"Round {k+1} of 3: evaluating first answers")
        panel = anchor[k::3] + unseen[k::3]
        reference_pairs = [{"prompt":i, "chosen":gen.v2.reply_tokens(tok,i,a), "rejected":gen.v2.reply_tokens(tok,i,b)}
                           for i,a,b in contrasts(panel)]
        measurements = []
        for path in (parent, folder/"model.pt"):
            replies,margins = ev.measure(path,tok,panel,votes+reference_pairs,device,9200+k)
            grades = ev.score_replies(judge,panel,replies)
            fit = head(features(judge.quality,list(zip(panel,replies)))).flatten().tolist()
            measurements.append({"replies":replies,"grades":grades,"fit":fit,"margins":margins[:len(votes)],"contrast":margins[len(votes):]})
        a,b = measurements
        fit = ev.paired_summary(a["fit"],b["fit"],730)
        coherence = ev.paired_summary([r["coherence"] for r in a["grades"]],[r["coherence"] for r in b["grades"]],730)
        contrast = ev.paired_summary(a["contrast"], b["contrast"], 730)
        human = ev.paired_summary(a["margins"], b["margins"], 730)
        improved = (contrast["delta"] > 0 and coherence["delta"] >= 0 and human["paired_bootstrap_95"][1] >= 0
                    and (accuracy < .60 or fit["delta"] > 0))
        report.append({"round":k+1,"parent":str(parent),"pairs":len(balanced),"carried_forward":improved,
                       "panel":len(panel),"authentic_reply_margin":contrast,"human_margin":human,"fit":fit,"coherence":coherence})
        save("rounds.json",report)
        gen.st.write_jsonl(folder/"first_answers.jsonl",[{"question":question(it),"member":it["real"],"parent":x,"candidate":y}
                              for it,x,y in zip(panel,a["replies"],b["replies"],strict=True)])
        if improved:
            parent = folder/"model.pt"
        elif len(report)>=2 and not report[-2]["carried_forward"]:
            status("Complete: two consecutive candidates missed the progression criteria")
            break
    else:
        status("Complete: three question rounds evaluated")


if __name__=="__main__":
    if (out/"status.json").exists():
        raise SystemExit("Use a fresh run directory")
    try:
        run()
    except Exception as exc:
        status(f"Failed: {exc}")
        raise
