"""Compare transformer freezing policies for supervision on explicitly answered member questions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import lm_dpo as dpo
import lm_refine_generate as gen

SCRIPTS = Path(__file__).resolve().parent


def status(folder, phase):
    tmp = folder / "status.tmp"
    tmp.write_text(json.dumps({"phase": phase}), encoding="utf8")
    tmp.replace(folder / "status.json")
    print(phase, flush=True)


def invoke(folder, script, *args):
    with (folder / "worker.log").open("a", encoding="utf8") as log:
        subprocess.run([sys.executable, "-u", str(SCRIPTS / script), *map(str, args)],
                       check=True, stdout=log, stderr=subprocess.STDOUT)


def run(folder, baseline):
    train = gen.j.read_jsonl(folder / "data/train.jsonl")
    panel = gen.j.read_jsonl(folder / "data/eval.jsonl")
    def question(item):
        return gen.normalized(item["context"][item["parent"]]["text"])
    if not train or not panel or set(map(question, train)) & set(map(question, panel)):
        raise ValueError("Expected nonempty train and evaluation sets with distinct questions")
    tok = gen.Tokenizer.load(gen.j.CORPUS / "tokenizer_6000.json")
    cases = []
    for item in train:
        reply = gen.v2.reply_tokens(tok, item, item["real"])
        ids, start = dpo.row(tok,item,reply,256)
        if start < 4 or not reply or ids[start:] != [tok.id[t] for t in reply]:
            raise ValueError("Invalid supervised reply span")
        cases.append(dict(prompt=item, chosen=reply, rejected=reply, weight=1.))
    gen.st.write_jsonl(folder / "supervision.jsonl", cases)
    print(json.dumps({"examples":len(train),"reserved":len(panel),"training_types":Counter(i["answer_type"] for i in train)}))
    for freeze,label in [(4,"top_two_blocks"),(0,"all_six_blocks")]:
        candidate = folder / label
        status(folder, f"Training {label.replace('_',' ')} on {len(train)} verified member replies")
        # With beta and context anchor zero, only the reply-token supervised loss has a gradient.
        invoke(folder,"lm_dpo.py","--init",baseline,"--pairs-file",folder/"supervision.jsonl",
               "--output",candidate,"--beta",0,"--anchor",0,"--sft",1,"--lr","3e-5","--epochs",3,
               "--batch-size",8,"--freeze-layers",freeze,"--seed",183,"--cuda-memory-fraction",.45)
        status(folder, f"Checking first replies from {label.replace('_',' ')} on {len(panel)} held-out questions")
        invoke(folder,"lm_answer_type_eval.py","--baseline",baseline,"--candidate",candidate/"model.pt",
               "--panel",folder/"data/eval.jsonl","--output",candidate/"type_evaluation.json")
    status(folder, "Complete: both freeze settings evaluated on held-out questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--baseline",required=True,type=Path)
    args = parser.parse_args()
    if any((args.output / name / "model.pt").exists() for name in ("top_two_blocks","all_six_blocks")):
        parser.error("Use a fresh output directory")
    try:
        run(args.output.resolve(),args.baseline.resolve())
    except Exception as exc:
        status(args.output, f"Failed: {exc}")
        raise
