"""Score a best-of-N pool with the kept 1.7B judge (local research, 2026-11-26; docs/research/judge_plan.md).

AJ 2026-11-26: redo the best-of-16 distill with the new judge, and push the model away from repeating itself and
contradicting itself. Step 1 (.venv, needs the chat-log helpers) writes the judge's inputs; step 2 (hf_venv, GPU)
scores them. Output, one line per moment in the pool's order: {"id", "score": [...], "why": [[10 probs], ...]}.
Resumable: moments already in OUT are skipped.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge17_score.py prep POOL.jsonl ROUND INPUTS.jsonl
    PYTHONIOENCODING=utf-8 cache/tomcat_lm/hf_venv/Scripts/python.exe scripts/lm_judge17_score.py score INPUTS.jsonl OUT.jsonl
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def prep(pool: Path, rnd: str, out: Path) -> None:
    import lm_judge as j
    import lm_judge_auto as auto
    import lm_rm_data
    import lm_selftrain as st
    prompts = {p["id"]: p for p in j.read_jsonl(st.round_dir(rnd) / "prompts.jsonl")}
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for rec in j.read_jsonl(pool):
            convo = lm_rm_data.convo_text(prompts[rec["id"]]) if rec["id"] in prompts else None
            replies = [j.one_line(auto.reply_text({"text": c["text"]})) for c in rec.get("candidates") or []]
            f.write(json.dumps({"id": rec["id"], "convo": convo, "replies": replies}, ensure_ascii=False) + "\n")
            n += 1
    print(json.dumps({"moments": n, "out": str(out)}))


def score(inputs: Path, out: Path, run: Path, bs: int = 16) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import lm_judge17_train as jt
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(jt.BASE)
    enc = jt.SpanEncoder(tok, 512)
    base = AutoModelForSequenceClassification.from_pretrained(jt.BASE, dtype=torch.bfloat16, num_labels=1)
    base.config.use_cache = False
    pad = base.config.pad_token_id
    model = PeftModel.from_pretrained(base.to(device), run / "best").eval()
    heads = jt.Heads(base.config.hidden_size).to(device)
    heads.load_state_dict(torch.load(run / "best" / "heads.pt"))
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    recs = [json.loads(l) for l in inputs.read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = [r for r in recs if r["id"] not in done and r["convo"]]
    t0, n = time.perf_counter(), 0
    with out.open("a", encoding="utf-8") as f, torch.inference_mode():
        for r in todo:
            seqs = [enc(r["convo"], x or " ")[0] for x in r["replies"]]
            scores, why = [], []
            for k in range(0, len(seqs), bs):
                raw, hid, _, _ = jt.forward(model, seqs[k:k + bs], pad, device)
                scores += heads.grade(raw, "panel").tolist()
                why += torch.sigmoid(heads.why(hid)).tolist()
            f.write(json.dumps({"id": r["id"], "score": [round(x, 4) for x in scores],
                                "why": [[round(p, 4) for p in w] for w in why]}) + "\n")
            n += 1
            if n % 100 == 0:
                f.flush()
                el = time.perf_counter() - t0
                print(json.dumps({"done": n, "of": len(todo), "min": round(el / 60, 1),
                                  "eta_min": round(el / n * (len(todo) - n) / 60, 1)}), flush=True)
    print(json.dumps({"scored": n, "skipped_done": len(done), "out": str(out)}), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    else:
        score(Path(sys.argv[2]), Path(sys.argv[3]),
              Path(sys.argv[4]) if len(sys.argv) > 4 else
              Path(__file__).resolve().parents[1] / "cache" / "tomcat_lm" / "reply_judge" / "j17_final")
