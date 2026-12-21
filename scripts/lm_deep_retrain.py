"""Train a deeper 10M TomCat model on server text, then emphasize directly linked member replies."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import lm_judge as j
from lm_reply_judge import reply_tokens
from lm_tokenizer import Tokenizer

ROOT = j.SWEEPS / "stage_g"
TYPED = ROOT / "refine_answer_type_20261118"
SCRIPTS = Path(__file__).resolve().parent
TOKENIZER = j.CORPUS / "tokenizer_6000.json"


def normalize(text):
    return " ".join(text.casefold().split())


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf8")
    tmp.replace(path)


def prepare(folder):
    corpus = folder / "corpus"
    corpus.mkdir()
    tok = Tokenizer.load(TOKENIZER)
    reserved = j.read_jsonl(TYPED / "data/eval.jsonl") + j.read_jsonl(ROOT / "refine_question_lr_20261118/panel.jsonl")
    blocked_ids = {r["id"].rsplit(":",1)[0] for r in reserved}
    blocked_text = {normalize(r["context"][r["parent"]]["text"]) for r in reserved}
    held = j.read_jsonl(ROOT / "refine_20261118/data/heldout.jsonl")
    blocked_text.update(normalize(r["prompt"]["context"][r["prompt"]["parent"]]["text"]) for r in held)
    counts = Counter()
    source = j.PRIVATE / "corpus_with_reply_ids/sessions.jsonl"
    with source.open(encoding="utf8") as inp, (corpus/"sessions.jsonl").open("w",encoding="utf8") as sessions, (folder/"member_replies.jsonl").open("w",encoding="utf8") as replies:
        for line in inp:
            s = json.loads(line)
            train = s["split"]=="train"
            if train and (s["id"] in blocked_ids or any(normalize(m["text"]) in blocked_text for m in s["msgs"])):
                counts["reserved_sessions"] += 1
                continue
            sessions.write(line)
            if not train:
                continue
            counts["training_sessions"] += 1
            counts["training_messages"] += len(s["msgs"])
            if "bot" in s["channel"]:
                continue
            previous = {}
            for i,m in enumerate(s["msgs"]):
                parent = previous.get(m.get("reply_to_id"))
                if m.get("source_id"):
                    previous[m["source_id"]] = i
                if parent is None or j.unsuitable(m["text"]) or m.get("img") or m.get("photo"):
                    continue
                q = s["msgs"][parent]
                if q["s"]==m["s"] or j.unsuitable(q["text"]) or q.get("img") or q.get("photo"):
                    continue
                # Encode the actual parent directly and keep its own words as context.
                row = {"id":f"{s['id']}:{i}","channel":s["channel"],"year":s["year"],"context":[{"s":1,"text":q["text"]}],"speaker":2,"re":1}
                row["tokens"] = reply_tokens(tok,row,m["text"])
                row["weight"] = 2 if "?" in q["text"] else 1
                replies.write(json.dumps(row,ensure_ascii=False)+"\n")
                counts["member_replies"] += 1
                counts["question_replies"] += int(row["weight"]==2)
    # No dense-line sampler in either phase. The trainer fingerprints this file.
    (corpus/"cat_lines_train.jsonl").touch()
    shutil.copyfile(j.CORPUS/"cat_quiz.jsonl",corpus/"cat_quiz.jsonl")
    write_json(folder/"data_summary.json", counts)
    return counts


def run(folder, start_reply=False):
    def status(text):
        write_json(folder/"status.json",{"phase":text})
        print(text,flush=True)

    def task(script, args):
        with (folder/"worker.log").open("a",encoding="utf8") as log:
            subprocess.run([sys.executable,"-u",str(SCRIPTS/script), *map(str,args)],stdout=log,stderr=subprocess.STDOUT,check=True)

    try:
        status("Preparing full corpus and authentic reply targets")
        summary = folder/"data_summary.json"
        counts = json.loads(summary.read_text()) if summary.exists() else prepare(folder)
        early_stop = folder/"pretrain/early_stop.json"
        if start_reply and not early_stop.exists():
            import torch
            checkpoint = folder/"pretrain/model_best.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError("No best pretraining checkpoint is available")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved.get("step") is None or saved.get("val_loss") is None:
                raise ValueError("Best pretraining checkpoint is missing its step or validation loss")
            write_json(early_stop, {"reason": "User requested the reply curriculum after validation gains slowed",
                                    "step": saved["step"], "val_loss": saved["val_loss"],
                                    "checkpoint": str(checkpoint)})
        for name,steps,lr,fraction,warmup,interval,patience in (
            ("pretrain",48000,.0004,.12,800,1000,5),("reply_curriculum",12000,.00008,.45,200,500,5)):
            destination = folder/name
            if name == "pretrain" and early_stop.exists():
                if not (destination/"model_best.pt").is_file():
                    raise FileNotFoundError("Early-stopped pretraining checkpoint is missing")
                status("Pretraining ended early; using its best checkpoint for the reply curriculum")
                continue
            if (destination/"report.json").is_file() and (destination/"model_best.pt").is_file():
                continue
            status(f"{name}: up to {steps:,} updates on {counts['training_messages']:,} server messages")
            init = ["--init-from",folder/"pretrain/model_best.pt"] if name=="reply_curriculum" else []
            args = ["--corpus",folder/"corpus","--tokenizer",TOKENIZER,"--output",destination,
                    "--width",256,"--heads",4,"--layers",10,"--feedforward",1024,"--context",256,"--dropout",.15,
                    "--batch-size",24,"--steps",steps,"--seconds",0,"--bf16","--cuda-memory-fraction",.45,
                    "--learning-rate",lr,"--lr-schedule","cosine","--warmup-steps",warmup,"--decay-steps",steps,
                    "--eval-every",interval,"--patience-evals",patience,"--eval-sessions",384,"--validation-sessions",256,
                    "--checkpoint-every",1000,"--dense-fraction",0,"--no-cat-tags","--mask-non-chat","--mask-placeholders",
                    "--selftrain",folder/"member_replies.jsonl","--selftrain-fraction",fraction,"--seed",740 if not init else 741,*init]
            if (destination/"checkpoint.pt").is_file():
                args.append("--resume")
            task("lm_train.py",args)
        status("Evaluating best reply-curriculum weights against the six-block model")
        candidate = folder/"reply_curriculum/model_best.pt"
        task("lm_answer_type_eval.py",["--baseline",TYPED/"all_six_blocks/model.pt","--candidate",candidate,
                                     "--panel",TYPED/"data/eval.jsonl","--output",folder/"first_answers.json"])
        final = folder/"selected"
        final.mkdir(exist_ok=True)
        tmp = final/"model.tmp"
        shutil.copyfile(candidate,tmp)
        os.replace(tmp,final/"model.pt")
        result=json.loads((folder/"first_answers.json").read_text(encoding="utf8"))["answer_type"]
        status(f"Complete: requested answer form on {result['candidate_matches']} of {result['questions']} first attempts (baseline {result['baseline_matches']})")
    except Exception as exc:
        status(f"Failed: {exc}")
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--start-reply",action="store_true",help="End pretraining at its best saved checkpoint")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/"status.json").exists() and not args.resume:
        parser.error("Choose an unused experiment directory")
    if args.start_reply and not args.resume:
        parser.error("--start-reply requires --resume")
    run(args.output.resolve(), start_reply=args.start_reply)
