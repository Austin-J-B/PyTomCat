"""Local reply check with the dashboard's picker (local research, 2026-11-23; no OpenRouter).

For every moment of the given rounds' prompts, each arm samples --n replies the dashboard way (contrast 1.0,
T 0.6, top-p 0.9, chat bans), drops copies of the chat, and scores every reply with the local reviewer
(judge_mk_v3: expected panel grade 0-4). The pick score is the dashboard's MuonKahuna picker: judge / 0.38
+ 0.5 ln(distinct words) - 0.5 x echo of the last 3 messages - 3 x self-repeat share - 3 if it names a cat the chat
didn't. Reported per arm: mean reviewer grade of one reply, of the best-of-4 pick (the 16 replies split into four
groups of 4, averaged) and of the best-of-16 pick, plus words.

The reviewer was trained on mk_gold's grades, so it is a proxy for the panel, not the panel.

Arms: NAME=CHECKPOINT[@tag], tag = "top" for the grade tag of lm_grade_cond.py (lm_grade_cond.TOP_TAG).
--leak N: also sample N moments with the grade tags NOT banned and count how often one is written.
--save PATH: write every moment's scored replies (jsonl) for lm_pick_distill.py.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_pick_eval.py --rounds mk_eval mk_eval2 \
        --arm base=cache/tomcat_lm/experiments/muon_u1/model.pt --arm gc=cache/tomcat_lm/experiments/muon_u1_gc1/model.pt@top --out X.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from statistics import mean

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_grade_cond as gc
import lm_judge as j
import lm_reply_judge as rj
import lm_sample
import lm_selftrain as st
import lm_watch
from lm_tokenizer import Tokenizer

PRIVATE = Path(__file__).resolve().parents[1] / "cache" / "tomcat_lm"
JUDGE = PRIVATE / "reply_judge" / "judge_mk_v3.pt"
SPREAD, LENGTH_BONUS, ECHO, SELF_REPEAT, NEW_CAT = 0.38, 0.5, 0.5, 3.0, 3.0  # dashboard MuonKahuna settings
TEMPERATURE, TOP_P, MAX_TOKENS, CONTRAST = 0.6, 0.9, 80, 1.0


def pick_bonus(tok, item, text, text_tokens):
    """The dashboard picker's non-judge terms (lm_watch.score_candidates with MuonKahuna's CHAT_SETTINGS)."""
    recent = {w for m in item["context"][-3:] for w in lm_watch.content_words(m["text"])}
    bonus = LENGTH_BONUS * math.log(max(1, len(set(text.split()))))
    bonus -= ECHO * lm_watch.repeat_share(text, recent)
    if not lm_watch.is_meow(text):
        words = lm_watch.content_words(text)
        if len(words) > 1:
            bonus -= SELF_REPEAT * (1 - len(set(words)) / len(words))
    chat_cats = {t for m in item["context"] for t in tok.tokens(m["text"]) if t in tok.protected}
    if any(t in tok.protected and t not in chat_cats for t in text_tokens):
        bonus -= NEW_CAT
    return bonus


def sample_scored(model, tok, judge, item, tag, n, gen, device, banned):
    opener = st.opener_tokens(item)
    head = tok.session_tokens({"year": item["year"], "channel": item["channel"], "msgs": item["context"]}, tags=True)[:-1]
    prefix = gc.with_tag(head, tag) + opener
    rows = lm_sample.generate_replies_steered(model, tok, prefix, n, MAX_TOKENS, TEMPERATURE, TOP_P, banned, gen,
                                              contrast=CONTRAST)
    blocked = lm_watch.copy_blocked_texts(item["context"])
    out, seen = [], set()
    for tokens in rows:
        if not tokens or len(tokens) < 2 or tuple(tokens) in seen:
            continue
        seen.add(tuple(tokens))
        text = st.reply_text(tok, opener, tokens)
        if not text or lm_watch.copy_key(text) in blocked:
            continue
        out.append({"tokens": tokens, "text": text})
    if out:
        ex = []
        for c in out:
            ids, start, end = rj.encode(tok, item, c["tokens"], judge.lm.cfg.max_length)
            ex.append({"ids": ids, "start": start, "end": end, "item": item, "reply": c["tokens"]})
        with torch.inference_mode():
            scores = rj.predict(judge, ex, device, tok.id["<pad>"], size=len(ex))
        for c, s in zip(out, scores):
            text_tokens = [t for t in c["tokens"] if t != "<eom>"]
            c["judge"] = s
            c["pick"] = s / SPREAD + pick_bonus(tok, item, c["text"].lower(), text_tokens)
            c["words"] = len(c["text"].split())
    return out, len(rows)


def best(cands):
    return max(cands, key=lambda c: c["pick"]) if cands else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", nargs="+", default=["mk_eval", "mk_eval2"])
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--judge-unseen", action="store_true",
                    help="only the reviewer's report-only moments (test_prompts in the judge checkpoint), whose grades it never trained on")
    ap.add_argument("--leak", type=int, default=0)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1771)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    tok = Tokenizer.load(PRIVATE / "corpus_v2" / "tokenizer_6000.json")
    items = [it for r in args.rounds for it in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")]
    if args.judge_unseen:
        unseen = set(torch.load(JUDGE, map_location="cpu", weights_only=False)["test_prompts"])
        items = [it for it in items if it["id"] in unseen]
        items = list({it["id"]: it for it in items}.values())  # mk_eval and mk_eval2 share prompts
    items = items[: args.limit or None]
    judge = rj.load_judge(JUDGE, tok, device)
    judge.tokenizer = tok
    banned = lm_sample.chat_banned_ids(tok)
    tag_ids = {tok.id[t] for t in gc.GRADE_TAGS}
    assert tag_ids <= set(banned)
    report = {"moments": len(items), "n": args.n, "rounds": args.rounds, "judge": str(JUDGE),
              "judge_unseen_only": args.judge_unseen, "arms": {}}
    save = args.save.open("w", encoding="utf-8") if args.save else None
    for spec in args.arm:
        name, _, rest = spec.partition("=")
        path, _, tag = rest.partition("@")
        tag = gc.TOP_TAG if tag == "top" else (tag or None)
        model, _ = lm_sample.load_model(Path(path), tok, device)
        t0 = time.perf_counter()
        single, b4, b16, w1, w4, w16, empty, sampled = [], [], [], [], [], [], 0, 0
        per = {}
        for k, item in enumerate(items):
            gen = torch.Generator(device=device).manual_seed(random.Random(f"{item['id']}|{args.seed}").randrange(1 << 30))
            cands, got = sample_scored(model, tok, judge, item, tag, args.n, gen, device, banned)
            sampled += got
            if save:
                save.write(json.dumps({"arm": name, "id": item["id"], "candidates": cands}, ensure_ascii=False) + "\n")
            if not cands:
                empty += 1
                continue
            single.append(mean(c["judge"] for c in cands))
            w1.append(mean(c["words"] for c in cands))
            groups = [g for g in (cands[i::4] for i in range(4)) if g]
            b4.append(mean(best(g)["judge"] for g in groups))
            w4.append(mean(best(g)["words"] for g in groups))
            top = best(cands)
            b16.append(top["judge"])
            w16.append(top["words"])
            per[item["id"]] = [round(single[-1], 4), round(b4[-1], 4), round(b16[-1], 4)]
            if (k + 1) % 100 == 0:
                el = time.perf_counter() - t0
                print(f"{name}: {k + 1}/{len(items)}, {el / (k + 1):.2f} s each", flush=True)
        leak = None
        if args.leak:
            unbanned = sorted(set(banned) - tag_ids)
            written = total = 0
            for item in items[: args.leak]:
                gen = torch.Generator(device=device).manual_seed(random.Random(f"leak|{item['id']}").randrange(1 << 30))
                opener = st.opener_tokens(item)
                head = tok.session_tokens({"year": item["year"], "channel": item["channel"], "msgs": item["context"]},
                                          tags=True)[:-1]
                rows = lm_sample.generate_replies_steered(model, tok, gc.with_tag(head, tag) + opener, args.n,
                                                          MAX_TOKENS, TEMPERATURE, TOP_P, unbanned, gen,
                                                          contrast=CONTRAST)
                total += len(rows)
                written += sum(any(t in gc.GRADE_TAGS for t in r) for r in rows if r)
            leak = {"replies": total, "with_a_grade_tag": written}
        report["arms"][name] = {"checkpoint": path, "tag": tag, "moments_scored": len(single), "no_usable_reply": empty,
                                "sampled": sampled,
                                "single_reply_grade": round(mean(single), 4), "best_of_4_grade": round(mean(b4), 4),
                                "best_of_16_grade": round(mean(b16), 4), "words_single": round(mean(w1), 2),
                                "words_best_of_4": round(mean(w4), 2), "words_best_of_16": round(mean(w16), 2),
                                "tag_leak_unbanned": leak, "seconds": round(time.perf_counter() - t0),
                                "per_moment_single_b4_b16": per}
        print(json.dumps({name: {k: v for k, v in report["arms"][name].items() if k != "per_moment_single_b4_b16"}}), flush=True)
        del model
        torch.cuda.empty_cache()
    if save:
        save.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
