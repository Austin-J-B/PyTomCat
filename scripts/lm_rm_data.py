"""Panel-graded replies as text, for fine-tuning an outside pretrained reward model (lm_rm_train.py; local research,
2026-11-23; AJ: "try that pretraining backbone. Fine tune it real quick and see how it compares to our LLM panel").

Writes cache/tomcat_lm/reply_judge/rm_data.jsonl, one row per graded reply:
{"round", "prompt", "split", "source": model|real, "passes": {pass: grade}, "mean", "convo", "reply", "v3"}
convo is the conversation the way the panel saw it (lm_judge_auto.llm_prompt: memberN lines, marked message);
split: "test" = judge_mk_v3's report-only moments (test_prompts, never trained on by v3), "val" = 10% of the rest
by prompt id (step picking), "train" = the rest. "v3" = judge_mk_v3's score, so lm_rm_train.py reports the old
reviewer on exactly the same rows. Passes per round as judge_mk_v3: mk_gold g38a+ds, the others g38a+g38b+ds.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_rm_data.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from statistics import mean

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_judge_auto as auto
import lm_rank_round as rr
import lm_reply_judge as rj
import lm_selftrain as st
from lm_tokenizer import Tokenizer

PRIVATE = Path(__file__).resolve().parents[1] / "cache" / "tomcat_lm"
JUDGE = PRIVATE / "reply_judge" / "judge_mk_v3.pt"
ROUNDS = {"mk_gold": ["g38a", "ds"], "mk_contrast": ["g38a", "g38b", "ds"], "mk_eval": ["g38a", "g38b", "ds"],
          "mk_eval2": ["g38a", "g38b", "ds"]}


def convo_text(item: dict) -> str:
    """The panel's view of the moment (lm_judge_auto.llm_prompt without the candidate list)."""
    lines = ["CONVERSATION (oldest first):"]
    for k, m in enumerate(item["context"]):
        extra = " [photo]" if m.get("photo") or m.get("img") else ""
        mark = "   <-- MESSAGE BEING REPLIED TO" if k == item["parent"] else ""
        lines.append(f"member{m['s']}: {j.one_line(m['text'])}{extra}{mark}")
    lines += ["", f"member{item['speaker']} replies to member{item['re']}'s marked message."]
    return "\n".join(lines)


def main() -> None:
    device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda")
    tok = Tokenizer.load(PRIVATE / "corpus_v2" / "tokenizer_6000.json")
    judge = rj.load_judge(JUDGE, tok, device)
    judge.tokenizer = tok
    test = set(torch.load(JUDGE, map_location="cpu", weights_only=False)["test_prompts"])
    rows = []
    for name, passes in ROUNDS.items():
        out = st.round_dir(name)
        full, cands = rr.load_graded(out, passes)
        prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
        for pid, g in full.items():
            item = prompts[pid]
            opts = [(c["tokens"], c["text"], {p: g[p]["candidates"][k] for p in passes}, "model")
                    for k, c in enumerate(cands[pid])]
            opts.append((rj.reply_tokens(tok, item, item["real"]), item["real"], {p: g[p]["real"] for p in passes}, "real"))
            convo = convo_text(item)
            for tokens, text, votes, source in opts:
                rows.append({"round": name, "prompt": pid, "source": source, "passes": votes,
                             "mean": mean(votes.values()), "convo": convo,
                             "reply": j.one_line(auto.reply_text({"text": text})), "_item": item, "_tokens": tokens})
    ids = sorted({r["prompt"] for r in rows} - test)
    val = set(random.Random(0).sample(ids, len(ids) // 10))
    for r in rows:
        r["split"] = "test" if r["prompt"] in test else "val" if r["prompt"] in val else "train"
    scored = [r for r in rows if r["split"] != "train"]
    ex = []
    for r in scored:
        idx, start, end = rj.encode(tok, r["_item"], r["_tokens"], judge.lm.cfg.max_length)
        ex.append({"ids": idx, "start": start, "end": end, "item": r["_item"], "reply": r["_tokens"]})
    with torch.inference_mode():
        for k in range(0, len(ex), 64):
            for r, s in zip(scored[k:k + 64], rj.predict(judge, ex[k:k + 64], device, tok.id["<pad>"], size=64)):
                r["v3"] = round(float(s), 4)
    path = PRIVATE / "reply_judge" / "rm_data.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
    count = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    print(json.dumps({"rows": len(rows), **count, "test_moments": len({r["prompt"] for r in rows if r["split"] == "test"}),
                      "out": str(path)}))


if __name__ == "__main__":
    main()
