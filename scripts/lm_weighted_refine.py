"""Train and compare a reply-weighted continuation of the deep model."""
from collections import Counter
import json
from pathlib import Path
import random
import subprocess
import sys

import lm_deep_retrain as deep
import lm_judge as judge
import lm_selftrain as selftrain
from lm_reply_judge import reply_tokens
from lm_tokenizer import Tokenizer


RUN = deep.ROOT / "refine_deep10_20261118"
EXPERIMENT = judge.PRIVATE / "experiments/deep10_reply_weighted_20261118"
HELDOUT = RUN / "reply_validation.jsonl"
PANEL = deep.TYPED / "data/eval.jsonl"
HUMAN_HELDOUT = deep.ROOT / "refine_20261118/data/heldout.jsonl"
SCRIPTS = Path(__file__).resolve().parent


def prepare_validation():
    tokenizer = Tokenizer.load(deep.TOKENIZER)
    blocked = {deep.normalize(row["context"][0]["text"])
               for row in judge.read_jsonl(RUN / "member_replies.jsonl")}
    heldout = judge.read_jsonl(PANEL) + judge.read_jsonl(deep.ROOT / "refine_question_lr_20261118/panel.jsonl")
    blocked.update(deep.normalize(row["context"][row["parent"]]["text"]) for row in heldout)
    blocked.update(deep.normalize(row["prompt"]["context"][row["prompt"]["parent"]]["text"])
                   for row in judge.read_jsonl(HUMAN_HELDOUT))
    excluded_sessions = {row["id"].rsplit(":", 1)[0] for row in heldout}
    candidates = []
    with (RUN / "corpus/sessions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            session = json.loads(line)
            if session["split"] != "val" or session["id"] in excluded_sessions or "bot" in session["channel"]:
                continue
            previous = {}
            for number, message in enumerate(session["msgs"]):
                parent = previous.get(message.get("reply_to_id"))
                if message.get("source_id"):
                    previous[message["source_id"]] = message
                if not parent or parent["s"] == message["s"]:
                    continue
                if any(judge.unsuitable(item["text"]) or item.get("img") or item.get("photo")
                       for item in (parent, message)):
                    continue
                if deep.normalize(parent["text"]) in blocked:
                    continue
                row = {"id": f"{session['id']}:{number}", "channel": session["channel"],
                       "year": session["year"], "context": [{"s": 1, "text": parent["text"]}],
                       "speaker": 2, "re": 1, "weight": 1.0}
                row["tokens"] = reply_tokens(tokenizer, row, message["text"])
                candidates.append(row)
    random.Random(181127).shuffle(candidates)
    selected, sessions, messages = [], set(), set()
    for row in candidates:
        session_id = row["id"].rsplit(":", 1)[0]
        parent = deep.normalize(row["context"][0]["text"])
        if session_id in sessions or parent in messages:
            continue
        selected.append(row)
        sessions.add(session_id)
        messages.add(parent)
        if len(selected) == 256:
            break
    if len(selected) < 100:
        raise ValueError(f"Only {len(selected)} independent reply validation examples were found")
    selftrain.write_jsonl(HELDOUT, selected)
    print(json.dumps({"validation_replies": len(selected), "channels": len(Counter(row["channel"] for row in selected)),
                      "distinct_sessions": len(sessions)}), flush=True)


def status(phase):
    deep.write_json(RUN / "status.json", {"phase": phase})
    print(phase, flush=True)


def invoke(log, script, args):
    with log.open("a", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-u", str(SCRIPTS / script), *map(str, args)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def run():
    if not HELDOUT.is_file():
        status("Preparing held-out member replies")
        prepare_validation()
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    baseline = RUN / "pretrain/model_best.pt"
    candidate = EXPERIMENT / "model_best.pt"
    status("Training reply-weighted model: up to 12,000 updates")
    arguments = ["--corpus", RUN / "corpus", "--tokenizer", deep.TOKENIZER, "--output", EXPERIMENT,
                 "--init-from", baseline, "--width", 256, "--heads", 4, "--layers", 10,
                 "--feedforward", 1024, "--context", 256, "--dropout", .15, "--batch-size", 24,
                 "--steps", 12000, "--seconds", 0, "--bf16", "--cuda-memory-fraction", .45,
                 "--learning-rate", .00008, "--lr-schedule", "cosine", "--warmup-steps", 200,
                 "--decay-steps", 12000, "--eval-every", 500, "--patience-evals", 5,
                 "--eval-sessions", 384, "--validation-sessions", 256, "--checkpoint-every", 1000,
                 "--dense-fraction", 0, "--no-cat-tags", "--mask-non-chat", "--mask-placeholders",
                 "--selftrain", RUN / "member_replies.jsonl", "--selftrain-fraction", .45,
                 "--reply-loss-share", .25, "--reply-validation", HELDOUT, "--seed", 741]
    if (EXPERIMENT / "checkpoint.pt").is_file():
        arguments.append("--resume")
    if not (EXPERIMENT / "report.json").is_file():
        invoke(RUN / "weighted_worker.log", "lm_train.py", arguments)
    if not candidate.is_file():
        raise FileNotFoundError("Reply-weighted best checkpoint missing")
    status("Comparing reply-weighted model with its pretraining checkpoint")
    invoke(RUN / "weighted_worker.log", "lm_answer_type_eval.py",
           ["--baseline", baseline, "--candidate", candidate, "--panel", PANEL,
            "--human-pairs", HUMAN_HELDOUT, "--output", EXPERIMENT / "evaluation.json"])
    status("Reply-weighted training complete; reviewing comparison")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        status(f"Failed: {exc}")
        raise
