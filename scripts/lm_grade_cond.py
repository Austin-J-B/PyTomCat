"""Grade-conditioned training (local research, 2026-11-23; AJ: "do the conditioned training locally just make sure it
doesn't output the number tag though").

Every panel-graded reply of the training round(s) (the model's own replies and the hidden real reply; rubric v2,
0-4, mean over the passes, rounded) is trained as ordinary next-token text with its grade written as a hidden tag
in the conversation header: <bos> <year> <#channel> <grade tag> messages... reply. The model learns what a reply
of each grade looks like; at chat time the header carries the top tag, so it writes like a 4. Same idea as Quark
(Lu et al. 2022, reward quantiles as control tokens) and conditional training (Korbak et al. 2023, "Pretraining
Language Models with Human Preferences"); every graded reply is used, the bad ones too, and nothing is a pair.

The grade tags are five byte tokens that never occur in any chat (<0x01>..<0x05> = grade 0..4; zero uses in the
server corpus). They are only ever in the header, never a training target, and lm_sample.NEVER bans them, so
generation can't write one.

Picker distillation (--picks, AJ 2026-11-23: "distill best-of-16 contrast 1.0 replies into best-of-4"):
lm_pick_eval.py --save writes 16 scored replies per moment; each moment's dashboard pick (highest pick score) is
trained under the top tag, the same way as a graded reply (rejection-sampling fine-tuning: RAFT, Dong et al. 2023;
ReST, Gulcehre et al. 2023; BOND, Sessa et al. 2024 distils best-of-N the same direction). --pick-keep 3 also keeps
a 2nd/3rd that still fits (AJ: "it is very realistic for there to be more than one possible correct response";
"I dont want it to be robotically consistent"): a runner-up (by pick score) is kept when the reviewer grades it
>= --pick-floor and within --pick-margin grade of the top reply, and it isn't a near-copy of a kept reply (word
overlap >= 0.7); kept runners-up count fully. Mixed with the graded rows so the tags keep
their meaning, and with replay.
--negatives (AJ 2026-11-26, the "educated" version): the tries the 1.7B judge's why head flagged (contradicts,
repeats, nonsense) or that copy a chat line, for the same moments, get a capped push-down: each one's nats/token is
raised until it is --neg-margin above the starting model's, then left alone (unlikelihood, Welleck et al. 2019,
bounded by a reference like DPO's, but on the flagged try alone, no pairs).

Loss: reply tokens of graded rows (+ their <eom>), plus untagged server-chat windows from the corpus's train token
cache at full loss (--replay-rows per step), which keeps the model's voice and next-message skill. Only the five
tag embeddings are trained in the embedding table (higher lr); every other weight trains at --lr.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_grade_cond.py --init cache/tomcat_lm/experiments/muon_u1/model.pt \
        --output cache/tomcat_lm/experiments/muon_u1_gc1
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

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_reply_judge as rj
import lm_sample
import lm_selftrain as st
import lm_train
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
GRADE_TAGS = ("<0x01>", "<0x02>", "<0x03>", "<0x04>", "<0x05>")  # grade 0 .. 4
TOP_TAG = GRADE_TAGS[-1]


def with_tag(prefix: list[str], tag: str | None) -> list[str]:
    """The prompt with the grade tag right after the header (before the first message), where fit() and
    bare_prefix() both keep it."""
    if tag is None:
        return list(prefix)
    starts = lm_sample.message_starts(prefix)
    at = starts[0] if starts else len(prefix)
    return prefix[:at] + [tag] + prefix[at:]


def graded_rows(rounds, passes, tok, limit, holdout_share, seed):
    rows, held = [], []
    rng = random.Random(seed)
    for name in rounds:
        out = st.round_dir(name)
        grades = json.loads((out / "grades_v2.json").read_text(encoding="utf-8"))
        cands = st.load_candidates(out)
        prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
        for pid in sorted(grades):
            g = grades[pid]
            if not all(p in g for p in passes) or pid not in cands or pid not in prompts:
                continue
            if any(len(g[p]["candidates"]) != len(cands[pid]) for p in passes):
                continue
            item = prompts[pid]
            opts = [(c["tokens"], mean(g[p]["candidates"][x] for p in passes)) for x, c in enumerate(cands[pid])]
            if all(isinstance(g[p].get("real"), (int, float)) for p in passes):
                opts.append((rj.reply_tokens(tok, item, item["real"]), mean(g[p]["real"] for p in passes)))
            dest = held if rng.random() < holdout_share else rows
            for reply, grade in opts:
                reply = reply[: limit // 2 - 1] + ["<eom>"] if len(reply) > limit // 2 else reply
                ids, start = encode(tok, item, reply, limit, GRADE_TAGS[min(4, max(0, round(grade)))])
                dest.append({"ids": ids, "start": start, "grade": grade, "moment": pid, "item": item, "reply": reply})
    return rows, held


def word_overlap(a: str, b: str) -> float:
    x, y = set(a.lower().split()), set(b.lower().split())
    return len(x & y) / max(1, len(x | y))


def pick_rows(path, rounds, tok, limit, minimum, seed, holdout_share, keep=1, margin=0.5, tag=TOP_TAG, floor=2.0):
    """Each moment's best-of-N pick of an lm_pick_eval.py --save file (under tag), plus up to keep-1 runners-up that
    still fit: reviewer grade >= floor and within margin of the top reply's, not a near-copy."""
    prompts = {p["id"]: p for r in rounds for p in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")}
    rows, held, rng = [], [], random.Random(seed)
    for rec in j.read_jsonl(Path(path)):
        cands = rec.get("candidates") or []
        if not cands or rec["id"] not in prompts:
            continue
        ranked = sorted(cands, key=lambda c: -c["pick"])
        top = ranked[0]
        if top["judge"] < minimum:
            continue
        kept = [(top, 1.0)]
        for c in ranked[1:]:
            if len(kept) >= keep:
                break
            if (c["judge"] >= max(minimum, floor) and top["judge"] - c["judge"] <= margin
                    and all(word_overlap(c["text"], k["text"]) < 0.7 for k, _ in kept)):
                kept.append((c, 1.0))
        item = prompts[rec["id"]]
        dest = held if rng.random() < holdout_share else rows
        for rank, (c, weight) in enumerate(kept):
            if dest is held and rank:
                break  # held-out check: the top pick only
            reply = list(c["tokens"])
            reply = reply[: limit // 2 - 1] + ["<eom>"] if len(reply) > limit // 2 else reply
            ids, start = encode(tok, item, reply, limit, tag)
            dest.append({"ids": ids, "start": start, "grade": c["judge"], "moment": rec["id"], "item": item,
                         "reply": reply, "tag": tag, "weight": weight, "rank": rank + 1})
    return rows, held


def neg_rows(path, rounds, tok, limit, tag, skip):
    """Flagged tries (lm_judge17_repick.py OUT.neg.jsonl) of moments not in skip: rows to push down."""
    prompts = {p["id"]: p for r in rounds for p in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")}
    rows = []
    for rec in j.read_jsonl(Path(path)):
        if rec["id"] not in prompts or rec["id"] in skip:
            continue
        for c in rec["candidates"]:
            reply = list(c["tokens"])
            reply = reply[: limit // 2 - 1] + ["<eom>"] if len(reply) > limit // 2 else reply
            ids, start = encode(tok, prompts[rec["id"]], reply, limit, tag)
            rows.append({"ids": ids, "start": start, "moment": rec["id"], "flags": c["flags"]})
    return rows


def encode(tok, item, reply, limit, tag):
    """(ids, reply start): header + tag + conversation + opener + reply, oldest messages dropped to fit."""
    opener = st.opener_tokens(item)
    msgs = list(item["context"])
    while True:
        head = tok.session_tokens({"year": item["year"], "channel": item["channel"], "msgs": msgs}, tags=True)[:-1]
        tokens = with_tag(head, tag) + opener + reply
        if len(tokens) <= limit or len(msgs) <= 1:
            break
        msgs = msgs[1:]
    if len(tokens) > limit:
        raise ValueError("reply does not fit")
    return [tok.id[t] for t in tokens], len(tokens) - len(reply)


class Replay:
    """Untagged server-chat windows from the corpus's train token cache (header + whole messages)."""

    def __init__(self, corpus, tok, limit, seed, cache_name="token_cache_tokenizer_6000.npz"):
        with np.load(corpus / cache_name, allow_pickle=False) as d:
            self.cache = lm_train.TokenCache(d["tokens"], d["msg_end"], d["sess_msg"], json.loads(str(d["meta"])))
        self.tok, self.limit, self.rng, self.headers = tok, limit, random.Random(seed), {}
        sm = self.cache.sess_msg
        self.sessions = [s for s in range(len(sm) - 1) if sm[s + 1] - sm[s] >= 2]

    def window(self):
        c = self.cache
        s = self.rng.choice(self.sessions)
        key = (c.years[s], c.channels[s])
        if key not in self.headers:
            self.headers[key] = lm_train.ids_for_session(self.tok, {"year": key[0], "channel": key[1], "msgs": []}, True)[:-1]
        head = self.headers[key]
        first, last = int(c.sess_msg[s]), int(c.sess_msg[s + 1])
        m = self.rng.randrange(first, last)
        a = int(c.msg_end[m - 1]) if m else 0
        z = min(int(c.msg_end[last - 1]), a + self.limit - len(head))
        return head + c.tokens[a:z].tolist(), len(head)


def batch(rows, pad, device):
    """ids [B, T], loss mask [B, T-1] (the row's weight, default 1, on targets that count)."""
    width = max(len(r[0]) for r in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), width - 1))
    for i, (r, start, end, *weight) in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        mask[i, start - 1:end - 1] = weight[0] if weight else 1
    return ids.to(device), mask.to(device)


@torch.inference_mode()
def reply_nats(model, rows, pad, device, bs=32):
    """Mean nats/token of each row's reply, [N]."""
    out = []
    for k in range(0, len(rows), bs):
        ids, mask = batch([(r[0], r[1], len(r[0])) for r in rows[k:k + bs]], pad, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(ids[:, :-1])
        nll = F.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:], reduction="none")
        out += ((nll * mask).sum(1) / mask.sum(1)).tolist()
    return out


def tag_check(model, held, tok, limit, pad, device):
    """How much the tags matter on held-out moments: nats/token of each reply under its own grade's tag, under the
    top tag and under the bottom tag. A grade-4 reply should be likelier under the top tag than the bottom one,
    and a grade-0 reply the other way round."""
    res = {}
    for name, tag in (("own", None), ("top", TOP_TAG), ("bottom", GRADE_TAGS[0])):
        rows = [encode(tok, r["item"], r["reply"], limit, tag or GRADE_TAGS[min(4, max(0, round(r["grade"])))])
                for r in held]
        res[name] = reply_nats(model, rows, pad, device)
    out = {}
    for lo, hi, label in ((-1, 0.5, "grade 0"), (0.5, 2.5, "grade 1-2"), (2.5, 9, "grade 3-4")):
        pick = [i for i, r in enumerate(held) if lo <= r["grade"] < hi]
        if pick:
            out[label] = {"replies": len(pick), **{k: round(mean(v[i] for i in pick), 4) for k, v in res.items()},
                          "top_minus_bottom": round(mean(res["top"][i] - res["bottom"][i] for i in pick), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rounds", nargs="*", default=["mk_gold"])
    ap.add_argument("--picks", type=Path, help="lm_pick_eval.py --save file: train each moment's pick under the top tag")
    ap.add_argument("--pick-rounds", nargs="+", default=["mk_distill"], help="prompt rounds of --picks")
    ap.add_argument("--pick-min", type=float, default=0.0, help="skip picks the reviewer grades below this")
    ap.add_argument("--pick-tag", choices=["top", "none"], default="top",
                    help="none: picks train untagged (plain distillation, no grade tag at chat time)")
    ap.add_argument("--pick-keep", type=int, default=1, help="top pick + up to keep-1 close runners-up per moment")
    ap.add_argument("--pick-margin", type=float, default=0.5, help="runner-up kept if within this reviewer grade of the top")
    ap.add_argument("--pick-floor", type=float, default=2.0, help="runner-up kept only if the reviewer grades it >= this")
    ap.add_argument("--negatives", type=Path, help="lm_judge17_repick.py OUT.neg.jsonl: flagged tries to push down")
    ap.add_argument("--neg-rows", type=int, default=8, help="flagged tries per step")
    ap.add_argument("--neg-weight", type=float, default=0.5)
    ap.add_argument("--neg-margin", type=float, default=0.5,
                    help="push a flagged try down until its nats/token are this far above the starting model's")
    ap.add_argument("--passes", default="g38a,ds")
    ap.add_argument("--corpus", type=Path, default=PRIVATE / "style" / "ccc_corpus")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--tag-lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--graded-rows", type=int, default=24, help="graded replies per step")
    ap.add_argument("--replay-rows", type=int, default=6, help="untagged server-chat windows per step")
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--holdout-share", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()
    assert set(GRADE_TAGS) <= set(lm_sample.NEVER), "grade tags must be banned in lm_sample.NEVER"

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    tok = Tokenizer.load(PRIVATE / "corpus_v2" / "tokenizer_6000.json")
    model, _ = lm_sample.load_model(args.init, tok, device)
    model.train()
    pad, limit = tok.id["<pad>"], model.cfg.max_length
    rows, held = graded_rows(args.rounds, args.passes.split(","), tok, limit, args.holdout_share, args.seed)
    if args.picks:
        model.eval()
        p_rows, p_held = pick_rows(args.picks, args.pick_rounds, tok, limit, args.pick_min, args.seed + 2, 0.05,
                                   args.pick_keep, args.pick_margin, TOP_TAG if args.pick_tag == "top" else None,
                                   args.pick_floor)
        print(json.dumps({"stage": "picks", "rows": len(p_rows), "held_out": len(p_held),
                          "rows_by_rank": {k: sum(r["rank"] == k for r in p_rows) for k in range(1, args.pick_keep + 1)},
                          "mean_reviewer_grade": round(mean(r["grade"] for r in p_rows), 3),
                          "held_nats_before": round(mean(reply_nats(model, [(r["ids"], r["start"]) for r in p_held],
                                                                    pad, device)), 4)}), flush=True)
        rows += p_rows
        negs, n_held = [], []
        if args.negatives:
            tag = TOP_TAG if args.pick_tag == "top" else None
            held_ids = {r["moment"] for r in p_held}
            negs = neg_rows(args.negatives, args.pick_rounds, tok, limit, tag, held_ids)
            n_held = [r for r in neg_rows(args.negatives, args.pick_rounds, tok, limit, tag, set())
                      if r["moment"] in held_ids]
            ref = reply_nats(model, [(r["ids"], r["start"]) for r in negs], pad, device)
            for r, x in zip(negs, ref):
                r["ref"] = x
            n_held_before = round(mean(reply_nats(model, [(r["ids"], r["start"]) for r in n_held], pad, device)), 4)
            print(json.dumps({"stage": "negatives", "rows": len(negs), "held_out": len(n_held),
                              "by_flag": {t: sum(t in r["flags"] for r in negs) for t in
                                          ("contradicts", "repeats", "nonsense", "copies_chat")},
                              "held_nats_before": n_held_before}), flush=True)
        model.train()
    replay = Replay(args.corpus, tok, limit, args.seed + 1)
    tag_ids = torch.tensor([tok.id[t] for t in GRADE_TAGS], device=device)
    counts = {t: sum(1 for r in rows if r.get("tag", GRADE_TAGS[min(4, max(0, round(r["grade"])))]) == t) for t in GRADE_TAGS}
    info = {"stage": "data", "graded_rows": len(rows), "held_out_rows": len(held),
            "moments": len({r["moment"] for r in rows}), "held_out_moments": len({r["moment"] for r in held}),
            "rows_per_tag": {f"grade {k}": counts[t] for k, t in enumerate(GRADE_TAGS)},
            "replay_sessions": len(replay.sessions), "context": limit}
    print(json.dumps(info), flush=True)

    model.eval()
    before = tag_check(model, held, tok, limit, pad, device)
    print(json.dumps({"stage": "tag check before", **before}), flush=True)
    model.train()

    emb = model.token.weight
    keep = torch.zeros(emb.shape[0], 1, device=device)
    keep[tag_ids] = 1
    emb.register_hook(lambda g: g * keep)  # only the tag rows of the (tied) embedding move
    body = [p for n, p in model.named_parameters() if p is not emb]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": [emb], "lr": args.tag_lr}],
                            weight_decay=0.0, fused=device.type == "cuda")
    steps = math.ceil(args.epochs * len(rows) / args.graded_rows)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.tag_lr], total_steps=steps,
                                                pct_start=0.1)
    rng = random.Random(args.seed)
    order = [k for _ in range(math.ceil(args.epochs) + 1) for k in rng.sample(range(len(rows)), len(rows))]
    args.output.mkdir(parents=True, exist_ok=True)
    log, t0, acc = [], time.perf_counter(), np.zeros(4)
    negs = negs if args.picks else []
    nrng = random.Random(args.seed + 3)
    for step in range(1, steps + 1):
        picked = [rows[k] for k in order[(step - 1) * args.graded_rows:step * args.graded_rows]]
        g_ids, g_mask = batch([(r["ids"], r["start"], len(r["ids"]), r.get("weight", 1.0)) for r in picked], pad, device)
        windows = [replay.window() for _ in range(args.replay_rows)]
        r_ids, r_mask = batch([(w, h, len(w)) for w, h in windows], pad, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            g_logits = model(g_ids[:, :-1])
            r_logits = model(r_ids[:, :-1])
        g_nll = F.cross_entropy(g_logits.float().transpose(1, 2), g_ids[:, 1:], reduction="none")
        r_nll = F.cross_entropy(r_logits.float().transpose(1, 2), r_ids[:, 1:], reduction="none")
        g_loss = (g_nll * g_mask).sum() / g_mask.sum()
        r_loss = (r_nll * r_mask).sum() / r_mask.sum()
        loss = g_loss + args.replay_weight * r_loss
        n_loss = torch.zeros((), device=device)
        if negs:
            # Bounded push-down (unlikelihood with a cap): raise each flagged try's mean nats/token until it is
            # neg_margin above where the starting model had it, then stop, so the model can't wreck shared tokens.
            nb = nrng.sample(negs, min(args.neg_rows, len(negs)))
            n_ids, n_mask = batch([(r["ids"], r["start"], len(r["ids"])) for r in nb], pad, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                n_logits = model(n_ids[:, :-1])
            n_nll = F.cross_entropy(n_logits.float().transpose(1, 2), n_ids[:, 1:], reduction="none")
            per = (n_nll * n_mask).sum(1) / n_mask.sum(1)
            ref = torch.tensor([r["ref"] for r in nb], device=device)
            n_loss = F.relu(ref + args.neg_margin - per).mean()
            loss = loss + args.neg_weight * n_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        acc += [g_loss.item(), r_loss.item(), n_loss.item(), 1]
        if step % args.log_every == 0 or step == steps:
            el = time.perf_counter() - t0
            entry = {"step": step, "of": steps, "graded_reply_nats": round(acc[0] / acc[3], 4),
                     "replay_nats": round(acc[1] / acc[3], 4), "neg_gap_left": round(acc[2] / acc[3], 4), "seconds": round(el), "eta_min": round(el / step * (steps - step) / 60, 1)}
            log.append(entry)
            print(json.dumps(entry), flush=True)
            acc[:] = 0
    model.eval()
    after = tag_check(model, held, tok, limit, pad, device)
    print(json.dumps({"stage": "tag check after", **after}), flush=True)
    if args.picks:
        after["held_out_pick_nats"] = round(mean(reply_nats(model, [(r["ids"], r["start"]) for r in p_held], pad, device)), 4)
        print(json.dumps({"stage": "picks after", "held_nats": after["held_out_pick_nats"]}), flush=True)
        if negs:
            after["held_out_neg_nats"] = [n_held_before, round(mean(reply_nats(model, [(r["ids"], r["start"])
                                                                                     for r in n_held], pad, device)), 4)]
            print(json.dumps({"stage": "negatives after", "held_nats_before_after": after["held_out_neg_nats"]}),
                  flush=True)
    saved = torch.load(args.init, map_location="cpu", weights_only=False)
    payload = {k: v for k, v in saved.items() if k not in ("state_dict", "run_settings", "optimizer")}
    if "config" not in payload:
        payload["config"] = saved["run_settings"]["config"]
    payload.update(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   grade_conditioned={"tags": list(GRADE_TAGS),
                                      "chat_tag": None if (args.picks and args.pick_tag == "none" and not args.rounds) else TOP_TAG, "init": str(args.init),
                                      "init_sha256": lm_train.sha256_file(args.init), "steps": steps,
                                      **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                      "data": info, "tag_check_before": before, "tag_check_after": after})
    lm_train.save_checkpoint(args.output / "model.pt", payload)
    (args.output / "train_log.json").write_text(json.dumps({"data": info, "log": log, "tag_check_before": before,
                                                             "tag_check_after": after}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "saved", "model": str(args.output / "model.pt")}), flush=True)


if __name__ == "__main__":
    main()
