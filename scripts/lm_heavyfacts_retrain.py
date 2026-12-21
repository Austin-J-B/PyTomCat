"""Fresh 10M pretrain on the deep10 shape with Catabase cards, mined cat facts and a scrubbed corpus.

Scrubbing (all training text, cards and fact chats):
  - members' full names (private list from the membership sheet) and "Eryn" become "@user",
    which the sampler can never produce;
  - messages containing a slur (private stem list) are removed outright.
The private lists live in cache/tomcat_lm/blocklist (git-ignored).

Arms (one GPU job at a time; the dashboard shows the newest stage_g/refine_* folder):
  A  cards on 50% of windows with a known cat, cat balance 0.3, real cat lines 10%, fact chats 10%
  B  same, cards on every such window
Both: weight decay 0.1 on weight matrices only. When an arm finishes, its best checkpoint is
scored with the locked scorecard (scripts/lm_scorecard.py).

  python scripts/lm_heavyfacts_retrain.py --arm A --output cache/tomcat_lm/sweeps/stage_g/refine_heavyfacts_A_20261119
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import lm_judge as j
import lm_sample
from lm_reply_judge import reply_tokens
from lm_tokenizer import Tokenizer

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
TOKENIZER = j.CORPUS / "tokenizer_6000.json"
SOURCE = j.PRIVATE / "corpus_with_reply_ids"
CARDS = j.PRIVATE / "catabase" / "catabase_lines.jsonl"
FACT_CHATS = j.PRIVATE / "cat_facts_quiz" / "synthetic" / "synthetic_sessions.jsonl"
ARMS = {"A": 0.5, "B": 1.0}
KEEP_FIELDS = {"source_id", "reply_to_id", "s", "re"}


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf8")
    tmp.replace(path)


class Scrubber:
    def __init__(self):
        names, slurs = lm_sample.load_blocklist()
        if names is None or slurs is None:
            raise FileNotFoundError(f"Private blocklist missing in {lm_sample.BLOCKLIST_DIR}")
        self.names = [names, re.compile(r"(?<![^\W_])eryn\w*", re.IGNORECASE)]
        self.slurs = slurs
        self.counts = Counter()

    def text(self, value):
        for pattern in self.names:
            value, n = pattern.subn("@user", value)
            self.counts["names_replaced"] += n
        return value

    def message(self, m):
        """Scrubbed copy of a message dict, or None when it must be dropped."""
        if any(isinstance(v, str) and self.slurs.search(v) for k, v in m.items() if k not in KEEP_FIELDS):
            self.counts["slur_messages_dropped"] += 1
            return None
        return {k: (self.text(v) if isinstance(v, str) and k not in KEEP_FIELDS else v) for k, v in m.items()}

    def session(self, s):
        msgs = [x for x in (self.message(m) for m in s["msgs"]) if x is not None]
        return {**s, "msgs": msgs} if msgs else None

    def line_rows(self, src, dst, field="text"):
        kept = 0
        with src.open(encoding="utf8") as inp, dst.open("w", encoding="utf8") as out:
            for line in inp:
                row = json.loads(line)
                if self.slurs.search(row.get(field, "")):
                    self.counts[f"{src.name}_dropped"] += 1
                    continue
                row[field] = self.text(row[field])
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
        return kept


def prepare(folder):
    corpus = folder / "corpus"
    corpus.mkdir()
    tok = Tokenizer.load(TOKENIZER)
    scrub = Scrubber()
    counts = Counter()
    with (SOURCE / "sessions.jsonl").open(encoding="utf8") as inp, \
            (corpus / "sessions.jsonl").open("w", encoding="utf8") as sessions, \
            (folder / "member_replies.jsonl").open("w", encoding="utf8") as replies:
        for line in inp:
            s = scrub.session(json.loads(line))
            if s is None:
                continue
            sessions.write(json.dumps(s, ensure_ascii=False) + "\n")
            if s["split"] != "train":
                continue
            counts["training_sessions"] += 1
            counts["training_messages"] += len(s["msgs"])
            if "bot" in s["channel"]:
                continue
            previous = {}
            for i, m in enumerate(s["msgs"]):
                parent = previous.get(m.get("reply_to_id"))
                if m.get("source_id"):
                    previous[m["source_id"]] = i
                if parent is None or j.unsuitable(m["text"]) or m.get("img") or m.get("photo"):
                    continue
                q = s["msgs"][parent]
                if q["s"] == m["s"] or j.unsuitable(q["text"]) or q.get("img") or q.get("photo"):
                    continue
                row = {"id": f"{s['id']}:{i}", "channel": s["channel"], "year": s["year"],
                       "context": [{"s": 1, "text": q["text"]}], "speaker": 2, "re": 1}
                row["tokens"] = reply_tokens(tok, row, m["text"])
                row["weight"] = 2 if "?" in q["text"] else 1
                replies.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts["member_replies"] += 1
    counts["cat_lines"] = scrub.line_rows(SOURCE / "cat_lines_train.jsonl", corpus / "cat_lines_train.jsonl")
    counts["cards"] = scrub.line_rows(CARDS, folder / "catabase_lines.jsonl")
    with FACT_CHATS.open(encoding="utf8") as inp, (folder / "fact_chats.jsonl").open("w", encoding="utf8") as out:
        for line in inp:
            s = scrub.session(json.loads(line))
            if s is not None:
                out.write(json.dumps(s, ensure_ascii=False) + "\n")
                counts["fact_chats"] += 1
    shutil.copyfile(j.CORPUS / "cat_quiz.jsonl", corpus / "cat_quiz.jsonl")
    counts.update(scrub.counts)
    write_json(folder / "data_summary.json", counts)
    return counts


def run(folder, arm):
    def status(text):
        write_json(folder / "status.json", {"phase": text, "arm": arm})
        print(text, flush=True)

    def task(script, args, log="worker.log"):
        with (folder / log).open("a", encoding="utf8") as out:
            subprocess.run([sys.executable, "-u", str(SCRIPTS / script), *map(str, args)], stdout=out,
                           stderr=subprocess.STDOUT, check=True, cwd=ROOT,
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})

    try:
        status(f"Arm {arm}: scrubbing corpus and building Catabase/fact data")
        summary = folder / "data_summary.json"
        counts = json.loads(summary.read_text()) if summary.exists() else prepare(folder)
        dest = folder / "pretrain"
        steps = 48000
        if not ((dest / "report.json").is_file() and (dest / "model_best.pt").is_file()):
            status(f"Arm {arm}: pretraining, up to {steps:,} updates on {counts['training_messages']:,} messages"
                   f" (cards on {ARMS[arm]:.0%} of cat windows)")
            args = ["--corpus", folder / "corpus", "--tokenizer", TOKENIZER, "--output", dest,
                    "--width", 256, "--heads", 4, "--layers", 10, "--feedforward", 1024, "--context", 256,
                    "--dropout", .15, "--weight-decay", .1, "--decay-matrices-only",
                    "--batch-size", 24, "--steps", steps, "--seconds", 0, "--bf16", "--cuda-memory-fraction", .45,
                    "--learning-rate", .0004, "--lr-schedule", "cosine", "--warmup-steps", 800,
                    "--decay-steps", steps, "--eval-every", 1000, "--patience-evals", 5, "--eval-sessions", 384,
                    "--validation-sessions", 256, "--checkpoint-every", 1000, "--quiz-limit", 0,
                    "--mask-non-chat", "--mask-placeholders",
                    "--dense-fraction", .1, "--cat-balance", .3,
                    "--catabase-cards", folder / "catabase_lines.jsonl", "--card-rate", ARMS[arm], "--card-tokens", 56,
                    "--synthetic-sessions", folder / "fact_chats.jsonl", "--synthetic-fraction", .1,
                    "--selftrain", folder / "member_replies.jsonl", "--selftrain-fraction", .12, "--seed", 760]
            if (dest / "checkpoint.pt").is_file():
                args.append("--resume")
            task("lm_train.py", args)
        status(f"Arm {arm}: scoring the best checkpoint on the locked scorecard")
        name = f"heavy_{arm.lower()}"
        task("lm_scorecard.py", ["score", "--checkpoint", f"{name}={dest / 'model_best.pt'}", "--device", "cuda"],
             log="scorecard.log")
        task("lm_scorecard.py", ["report"], log="scorecard.log")
        status(f"Complete: arm {arm} trained and scored as {name} (see scorecard_v1/report.md)")
    except Exception as exc:
        status(f"Failed: {exc}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "status.json").exists() and not args.resume:
        parser.error("Choose an unused experiment directory, or pass --resume")
    if args.prepare_only:
        print(json.dumps(prepare(args.output.resolve()), indent=1))
    else:
        run(args.output.resolve(), args.arm)
