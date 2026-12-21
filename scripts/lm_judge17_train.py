"""Train the 1.7B judge (local research, 2026-11-25; plan in docs/research/judge_plan.md).

Runs in cache/tomcat_lm/hf_venv. Backbone Skywork-Reward-V2-Qwen3-1.7B + LoRA (every attention/MLP projection) +
the reward head, plus small heads on the last hidden state: AJ's G/S tags and the reply target (H/E/B/N).
Data: reply_judge/judge17_data.jsonl (scripts/lm_judge17_data.py).

Loss per conversation (all its replies in one micro-batch):
- grade: squared error on the source's own scale (panel 0-4, AJ 1-5; one learned scale per source) plus the
  within-conversation pairwise loss (the reply graded higher by >= 0.5 panel / >= 1 AJ star should score higher);
- tags (AJ rows): binary cross-entropy on G generic and S specific;
- target (rows with a Gemini label): cross-entropy over H/E/B/N;
- pointer (rows with a Gemini H label or a named message): which chat message the reply answers, as a softmax over
  the messages (reply end vs each message's mean hidden state);
- self-repeat pairs: the same reply must score lower after the speaker already said it than after the control line.
AJ's conversations are shown --aj-repeat times per pass (oversampling instead of a big loss weight).
--real-weight w: real-vs-model pairs (AJ 2026-11-25: the goal is "sounds like a real member"): in saved distill pools
the real member reply should score above the model's tries. --real-per-step moments per step, 3 tries each.
--g-shift c (AJ 2026-11-25: penalize generic replies): a generic reply is worth c points less in the grade and pairwise
terms. AJ rows use AJ's G tag; panel rows (no tags) use the tag head's own G probability, detached, after the first
15% of steps (before that the head is untrained). The 5-fold runs without it picked G-tagged replies 51% of the time
(random pick 39%), and AJ's stars barely separate G replies (3.05 vs 3.12), so the stars alone can't teach this.

Splits: --test-fold -1 uses AJ's 97/33 split; val = AJ train conversations in fold 0 + the panel's val rows.
--test-fold k tests on AJ fold k (with the panel rows of those moments); val = AJ fold (k+1) % 5 + panel val.
The checkpoint with the best val score (AJ pair agreement + panel r) is kept; test is scored once, at the end.

    cache/tomcat_lm/hf_venv/Scripts/python.exe scripts/lm_judge17_train.py --out cache/tomcat_lm/reply_judge/j17_a
    ... --smoke 30     # 30 steps, tiny eval, to check memory and speed
    ... --full --lr 1e-5   # full fine-tune instead of LoRA (fp32 weights + bf16 autocast; ~50 GB on an A100)
    ... --init-from DIR --aj-only --aj-repeat 1 --epochs 4 --lr 3e-5 --eval-every 20
        # final stage on AJ's grades only, starting from a finished run (AJ 2026-11-25: AJ's ~550 train rows were
        # outweighed ~30:1 by the panel's). The starting checkpoint counts as a candidate, so it can't make val worse.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import lm_rm_train as rm

PRIVATE = rm.PRIVATE
BASE = PRIVATE / "hf_models" / "Skywork-Reward-V2-Qwen3-1.7B"
TARGETS = ("H", "E", "B", "N")
# "why" tags from Claude Haiku 5.5 (scripts/lm_judge_why_tags.py), on AJ's and the panel's graded replies
WHY = ("generic", "specific", "wrong", "botlike", "contradicts", "repeats", "funny", "natural", "overdone", "nonsense")
TAGS = ("G", "S")
PAIR_GAP = {"panel": 0.5, "aj": 1.0}


class SpanEncoder:
    """Token ids for (conversation, reply), plus each chat message's token span, for the pointer output. Same text
    as lm_rm_train.Encoder (chat template, reply cut to 96 tokens); inputs are short (longest ~360 tokens), so
    nothing is dropped at the 512 limit. If one ever is, it is cut from the front and its spans are dropped."""

    def __init__(self, tok, limit):
        self.tok, self.limit = tok, limit

    def __call__(self, convo, reply):
        reply = self.tok.decode(self.tok(reply, add_special_tokens=False)["input_ids"][:96])
        user = rm.INSTRUCTION + convo
        text = self.tok.apply_chat_template([{"role": "user", "content": user}, {"role": "assistant", "content": reply}],
                                            tokenize=False)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        if len(ids) > self.limit:
            return ids[-self.limit:], None
        lines = convo.split("\n")
        if "" not in lines:
            return ids, None
        start = text.index(user) + len(rm.INSTRUCTION)
        char, spans = 0, []
        bounds = []
        for line in lines:
            bounds.append((start + char, start + char + len(line)))
            char += len(line) + 1
        for cs, ce in bounds[1:lines.index("")]:
            toks = [k for k, (a, b) in enumerate(offs) if b > cs and a < ce]
            spans.append((toks[0], toks[-1] + 1) if toks else None)
        return ids, (spans if all(spans) else None)


class Heads(torch.nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.tags = torch.nn.Linear(hidden, len(TAGS))
        self.target = torch.nn.Linear(hidden, len(TARGETS))
        self.why = torch.nn.Linear(hidden, len(WHY))
        # pointer: which chat message the reply answers (reply end vs each message's mean hidden state)
        self.ptr_q = torch.nn.Linear(hidden, 256)
        self.ptr_k = torch.nn.Linear(hidden, 256)
        # grade = exp(log_a) * raw + b, per source
        self.scale = torch.nn.ParameterDict({"panel": torch.nn.Parameter(torch.tensor([0.0, 2.0])),
                                             "aj": torch.nn.Parameter(torch.tensor([0.0, 3.0]))})

    def grade(self, raw, src):
        a, b = self.scale[src]
        return a.exp() * raw + b

    def pointer_logits(self, full, row, n_pad, spans):
        """Logits over the chat's messages for one row of the batch (full: [B, T, H] last hidden states)."""
        h = full[row]
        keys = torch.stack([h[n_pad + a: n_pad + b].mean(0) for a, b in spans])
        return self.ptr_k(keys) @ self.ptr_q(h[-1]) / 16.0


def forward(model, seqs, pad, device):
    """Raw reward score, the last hidden state, all last-layer hidden states and each row's left-pad length
    (left padding: the last position is the reply's end)."""
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, width - len(s):] = torch.tensor(s)
        att[i, width - len(s):] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True)
    full = out.hidden_states[-1].float()
    return out.logits[:, 0].float(), full[:, -1], full, [width - len(s) for s in seqs]


def pearson(a, b):
    return rm.pearson(a, b) if len(a) > 2 else float("nan")


def pair_agree(groups, key):
    ag = tot = 0
    for g in groups:
        for i in range(len(g)):
            for k in range(i + 1, len(g)):
                d = g[i]["grade"] - g[k]["grade"]
                if d:
                    tot += 1
                    ag += (d > 0) == (key(g[i]) > key(g[k]))
    return ag / tot if tot else float("nan"), tot


def report(rows, label):
    """rows carry "score" (grade units), "tag_p", "target_p"."""
    res = {"set": label}
    for src in ("aj", "panel"):
        rs = [r for r in rows if r["src"] == src and r["kind"] == "grade"]
        if not rs:
            continue
        by = {}
        for r in rs:
            if r["source"] != "real":
                by.setdefault(r["moment"], []).append(r)
        groups = [g for g in by.values() if len(g) >= 2]
        flat = [r for g in groups for r in g]
        agree, pairs = pair_agree(groups, lambda r: r["score"])
        out = {"moments": len(groups), "pair_agree": round(agree, 4), "pairs": pairs,
               "r_model": round(pearson([r["grade"] for r in flat], [r["score"] for r in flat]), 3),
               "pick": round(mean(max(g, key=lambda r: r["score"])["grade"] for g in groups), 3),
               "random": round(mean(mean(r["grade"] for r in g) for g in groups), 3),
               "best": round(mean(max(r["grade"] for r in g) for g in groups), 3),
               "score_vs_length_r": round(pearson([len(r["reply"]) for r in flat], [r["score"] for r in flat]), 3)}
        if src == "aj":
            out["aj_vs_length_r"] = round(pearson([len(r["reply"]) for r in flat], [r["grade"] for r in flat]), 3)
            g_on = [r["score"] for r in flat if r["tags"]["G"]]
            g_off = [r["score"] for r in flat if not r["tags"]["G"]]
            out["score_G_tagged_minus_rest"] = round(mean(g_on) - mean(g_off), 3) if g_on and g_off else None
            out["pick_G_rate"] = round(mean(max(g, key=lambda r: r["score"])["tags"]["G"] for g in groups), 3)
            out["random_G_rate"] = round(mean(mean(r["tags"]["G"] for r in g) for g in groups), 3)
            out["mean_by_source"] = {s: round(mean(r["score"] for r in rs if r["source"] == s), 3)
                                     for s in ("real", "replay", "pick", "try") if any(r["source"] == s for r in rs)}
            for k, t in enumerate(TAGS):
                ys = [(r["tags"][t], r["tag_p"][k]) for r in rs]
                pos = [p for y, p in ys if y]
                neg = [p for y, p in ys if not y]
                out[f"tag_{t}_auc"] = round(sum(p > n for p in pos for n in neg) / (len(pos) * len(neg)), 3) \
                    if pos and neg else None
        wl = [r for r in rs if r.get("why") is not None and r.get("why_p") is not None]
        if wl:
            aucs = {}
            for k, t in enumerate(WHY):
                pos = [r["why_p"][k] for r in wl if r["why"][k]]
                neg = [r["why_p"][k] for r in wl if not r["why"][k]]
                if len(pos) >= 5 and neg:
                    aucs[t] = round(sum(p > q for p in pos for q in neg) / (len(pos) * len(neg)), 3)
            out["why_auc"] = aucs
        lab = [r for r in rs if r["target"]]
        if lab:
            out["target_acc"] = round(mean(TARGETS[max(range(4), key=lambda k: r["target_p"][k])] == r["target"]
                                           for r in lab), 3)
            out["target_labelled"] = len(lab)
        ptr = [r for r in rs if r.get("pointer") is not None and r.get("ptr_pred") is not None]
        if ptr:
            out["pointer_acc"] = round(mean(r["ptr_pred"] == r["pointer"] for r in ptr), 3)
            out["pointer_always_marked_acc"] = round(mean(r["target"] == "H" for r in ptr), 3)
            off = [r for r in ptr if r["target"] == "E"]
            out["pointer_acc_on_E"] = round(mean(r["ptr_pred"] == r["pointer"] for r in off), 3) if off else None
            out["pointer_labelled"] = len(ptr)
        res[src] = out
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=PRIVATE / "reply_judge" / "judge17_data.jsonl")
    ap.add_argument("--prod-repeats", type=Path, default=PRIVATE / "reply_judge" / "judge17_prod_repeats.jsonl")
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-fold", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--moments-per-step", type=int, default=4)
    ap.add_argument("--aj-repeat", type=int, default=4, help="times each AJ conversation is shown per pass")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--pair-weight", type=float, default=1.0)
    ap.add_argument("--tag-weight", type=float, default=0.3)
    ap.add_argument("--target-weight", type=float, default=0.3)
    ap.add_argument("--why-weight", type=float, default=0.3, help="weight of the Haiku why-tag head (0 = off)")
    ap.add_argument("--pointer-weight", type=float, default=0.3)
    ap.add_argument("--repeat-weight", type=float, default=0.5)
    ap.add_argument("--repeats-per-step", type=int, default=2)
    ap.add_argument("--real-weight", type=float, default=0.0, help="weight of the real-vs-model pair term (0 = off)")
    ap.add_argument("--real-per-step", type=int, default=2)
    ap.add_argument("--init-from", type=Path, default=None, help="start from DIR/best (a finished LoRA run)")
    ap.add_argument("--aj-only", action="store_true", help="train on AJ's rows only (repeat pairs kept)")
    ap.add_argument("--g-shift", type=float, default=0.0, help="grade points taken off generic replies (0 = off)")
    ap.add_argument("--limit", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0, help="run this many steps with a tiny eval, then stop")
    ap.add_argument("--score-only", action="store_true", help="load --out/best and score val+test, no training")
    ap.add_argument("--no-ckpt", action="store_true", help="no gradient checkpointing (faster; needs a big GPU)")
    ap.add_argument("--full", action="store_true", help="full fine-tune (every weight) instead of LoRA")
    ap.add_argument("--eval-bs", type=int, default=12)
    ap.add_argument("--final", action="store_true", help="train on 4 of AJ's 5 folds (fold 0 picks the checkpoint)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    prod = [json.loads(l) for l in args.prod_repeats.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if args.prod_repeats.exists() else []

    def role(r):
        if args.final and r["fold"] >= 0:  # the model we keep: AJ fold 0 only picks the checkpoint, rest is train
            return "val" if r["fold"] == 0 else "train"
        if r["fold"] >= 0 and args.test_fold >= 0:
            if r["fold"] == args.test_fold:
                return "test"
            if r["fold"] == (args.test_fold + 1) % 5:
                return "val"
            return "train"
        if r["src"] == "aj" and r["split"] == "train" and r["fold"] == 0:
            return "val"
        return r["split"]

    for r in rows:
        if r["kind"] != "realpair":
            r["role"] = role(r)
    grade = [r for r in rows if r["kind"] == "grade"]
    rep = [r for r in rows if r["kind"] == "repeat"]
    realp = {s: [r for r in rows if r["kind"] == "realpair" and r["split"] == s] for s in ("train", "val")}
    split = {s: [r for r in grade if r["role"] == s] for s in ("train", "val", "test")}
    if args.final:
        split["test"] = split["val"]  # no held-out test; numbers on it are not a measurement
    if args.aj_only:
        split["train"] = [r for r in split["train"] if r["src"] == "aj"]
    rep_split = {s: [r for r in rep if r["role"] == s] for s in ("train", "val")}
    if args.smoke:
        split["val"] = [r for r in split["val"] if r["src"] == "aj"][:60] + [r for r in split["val"] if r["src"] == "panel"][:60]
        rep_split["val"] = rep_split["val"][:20]
        prod = prod[:20]
    print(json.dumps({"rows": {s: len(v) for s, v in split.items()}, "repeat_pairs": {s: len(v) for s, v in rep_split.items()},
                      "prod_checks": len(prod)}), flush=True)

    tok = AutoTokenizer.from_pretrained(args.base)
    enc = SpanEncoder(tok, args.limit)
    def load_best():
        if args.full:
            m = AutoModelForSequenceClassification.from_pretrained(args.out / "best", dtype=torch.bfloat16, num_labels=1)
            m.config.use_cache = False
            return m.to(device)
        b = AutoModelForSequenceClassification.from_pretrained(args.base, dtype=torch.bfloat16, num_labels=1)
        b.config.use_cache = False
        return PeftModel.from_pretrained(b, args.out / "best").to(device)

    def save_best():
        if args.full:  # fp32 while training; saved in bf16 (3.4 GB), the dtype every other run scores in
            model.save_pretrained(args.out / "best", state_dict={k: v.to(torch.bfloat16) for k, v in model.state_dict().items()})
        else:
            model.save_pretrained(args.out / "best")
        torch.save(heads.state_dict(), args.out / "best" / "heads.pt")

    base = AutoModelForSequenceClassification.from_pretrained(
        args.base, dtype=torch.float32 if args.full and not args.score_only else torch.bfloat16, num_labels=1)
    base.config.use_cache = False
    pad = base.config.pad_token_id
    heads = Heads(base.config.hidden_size).to(device)
    if args.score_only:
        del base
        model = load_best()
        heads.load_state_dict(torch.load(args.out / "best" / "heads.pt"), strict=False)
    elif args.full:
        base.to(device)
        if not args.no_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = base
    else:
        base.to(device)
        if not args.no_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="SEQ_CLS",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                         modules_to_save=["score"])
        if args.init_from:
            model = PeftModel.from_pretrained(base, args.init_from / "best", is_trainable=True)
            heads.load_state_dict(torch.load(args.init_from / "best" / "heads.pt"), strict=False)
        else:
            model = get_peft_model(base, cfg)
    cache = {}

    def encoded(convo, reply):
        key = (convo, reply)
        if key not in cache:
            cache[key] = enc(convo, reply)
        return cache[key]

    def seq(convo, reply):
        return encoded(convo, reply)[0]

    def ptr_loss_and_pred(rs, full, pads, train):
        """Pointer cross-entropy over rows with a pointer label (train) / predicted message per row (eval)."""
        losses, preds = [], []
        for i, r in enumerate(rs):
            spans = encoded(r["convo"], r["reply"])[1]
            if not spans or len(spans) < 2:
                preds.append(None)
                continue
            logits = heads.pointer_logits(full, i, pads[i], spans)
            preds.append(None if train else int(logits.argmax()))  # no per-row GPU sync while training
            if train and r.get("pointer") is not None and r["pointer"] < len(spans):
                losses.append(F.cross_entropy(logits[None], torch.tensor([r["pointer"]], device=device)))
        return (torch.stack(losses).mean() if losses else None), preds

    @torch.inference_mode()
    def score(rs, bs=args.eval_bs):
        model.eval()
        for k in range(0, len(rs), bs):
            chunk = rs[k:k + bs]
            raw, hid, full, pads = forward(model, [seq(r["convo"], r["reply"]) for r in chunk], pad, device)
            tags = torch.sigmoid(heads.tags(hid)).tolist()
            tgt = torch.softmax(heads.target(hid), -1).tolist()
            why = torch.sigmoid(heads.why(hid)).tolist()
            _, ptr = ptr_loss_and_pred(chunk, full, pads, train=False)
            for r, x, t, g, q in zip(chunk, raw.tolist(), tags, tgt, ptr):
                r["raw"], r["score"], r["tag_p"], r["target_p"] = x, heads.grade(torch.tensor(x, device=device), r["src"]).item(), t, g
                r["ptr_pred"] = q
            for r, w in zip(chunk, why):
                r["why_p"] = w
        model.train()

    @torch.inference_mode()
    def repeat_check(pairs, bs=args.eval_bs):
        model.eval()
        wins = 0
        for k in range(0, len(pairs), bs):
            chunk = pairs[k:k + bs]
            a = forward(model, [seq(p["convo_repeat"], p["reply"]) for p in chunk], pad, device)[0]
            b = forward(model, [seq(p["convo_control"], p["reply"]) for p in chunk], pad, device)[0]
            wins += int((a < b).sum())
        model.train()
        return round(wins / len(pairs), 3) if pairs else None

    @torch.inference_mode()
    def real_check(moments, bs=args.eval_bs):
        """Share of (real, try) pairs where the real member reply scores higher."""
        model.eval()
        seqs, owner = [], []
        for k, m in enumerate(moments):
            for t in [m["real"]] + m["tries"][:3]:
                seqs.append(seq(m["convo"], t))
                owner.append(k)
        raw = []
        for k in range(0, len(seqs), bs):
            raw += forward(model, seqs[k:k + bs], pad, device)[0].tolist()
        model.train()
        wins = tot = 0
        k = 0
        for m in moments:
            n = 1 + len(m["tries"][:3])
            wins += sum(raw[k] > x for x in raw[k + 1:k + n])
            tot += n - 1
            k += n
        return round(wins / tot, 3) if tot else None

    def evaluate(name):
        score(split[name])
        res = report(split[name], f"{name}")
        if name == "val" and realp["val"]:
            res["real_above_model"] = real_check(realp["val"][:60] if args.smoke else realp["val"])
        res["repeat_lower"] = repeat_check(rep_split.get(name, []))
        res["prod_repeat_lower"] = repeat_check(prod)
        return res

    def val_key(v):
        return (v.get("aj", {}).get("pair_agree", 0) or 0) + (v.get("panel", {}).get("r_model", 0) or 0) / 2

    if args.score_only:
        for name in ("val", "test"):
            print(json.dumps(evaluate(name)), flush=True)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    zero = evaluate("val")
    print(json.dumps({"untuned": zero}), flush=True)
    by = {}
    for r in split["train"]:
        by.setdefault(r["moment"], []).append(r)
    moments = list(by.values())
    per_pass = [m for m in moments for _ in range(args.aj_repeat if m[0]["src"] == "aj" else 1)]
    steps = args.smoke or math.ceil(args.epochs * len(per_pass) / args.moments_per_step)
    order = [m for _ in range(math.ceil(args.epochs) + 1) for m in rng.sample(per_pass, len(per_pass))]
    body = [p for n, p in model.named_parameters() if p.requires_grad and "score" not in n]
    head = [p for n, p in model.named_parameters() if p.requires_grad and "score" in n] + list(heads.parameters())
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.head_lr}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.head_lr], total_steps=steps, pct_start=0.06)
    best, log, t0 = None, [{"untuned": zero}], time.perf_counter()
    if args.init_from:  # the starting checkpoint is a candidate too
        best = (val_key(zero), 0)
        save_best()
    model.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        tot = {"mse": 0.0, "pair": 0.0, "tag": 0.0, "target": 0.0, "pointer": 0.0, "repeat": 0.0, "real": 0.0, "why": 0.0}
        n = args.moments_per_step
        for m in order[(step - 1) * n: step * n]:
            src = m[0]["src"]
            raw, hid, full, pads = forward(model, [seq(r["convo"], r["reply"]) for r in m], pad, device)
            pred = heads.grade(raw, src)
            y = torch.tensor([r["grade"] for r in m], device=device)
            if args.g_shift:
                if src == "aj":
                    y = y - args.g_shift * torch.tensor([float(r["tags"]["G"]) for r in m], device=device)
                elif step > 0.15 * steps:
                    y = y - args.g_shift * torch.sigmoid(heads.tags(hid)[:, 0]).detach()
            mse = F.mse_loss(pred, y)
            diff = y[:, None] - y[None, :]
            mask = (diff >= PAIR_GAP[src]).float()
            pair = (-(F.logsigmoid(pred[:, None] - pred[None, :])) * mask).sum() / mask.sum().clamp(min=1)
            loss = mse + args.pair_weight * pair
            if src == "aj":
                ty = torch.tensor([[r["tags"][t] for t in TAGS] for r in m], device=device, dtype=torch.float)
                tag = F.binary_cross_entropy_with_logits(heads.tags(hid), ty)
                loss = loss + args.tag_weight * tag
                tot["tag"] += tag.item() / n
            wl = [k for k, r in enumerate(m) if r.get("why") is not None]
            if wl and args.why_weight:
                wy = torch.tensor([m[k]["why"] for k in wl], device=device, dtype=torch.float)
                wls = F.binary_cross_entropy_with_logits(heads.why(hid[wl]), wy)
                loss = loss + args.why_weight * wls
                tot["why"] += wls.item() / n
            lab = [k for k, r in enumerate(m) if r["target"]]
            if lab:
                tgt = F.cross_entropy(heads.target(hid[lab]), torch.tensor([TARGETS.index(m[k]["target"]) for k in lab],
                                                                            device=device))
                loss = loss + args.target_weight * tgt
                tot["target"] += tgt.item() / n
            pl, _ = ptr_loss_and_pred(m, full, pads, train=True)
            if pl is not None:
                loss = loss + args.pointer_weight * pl
                tot["pointer"] += pl.item() / n
            (loss / n).backward()
            tot["mse"] += mse.item() / n
            tot["pair"] += pair.item() / n
        if rep_split["train"] and args.repeat_weight:
            ps = rng.sample(rep_split["train"], min(args.repeats_per_step, len(rep_split["train"])))
            a = forward(model, [seq(p["convo_repeat"], p["reply"]) for p in ps], pad, device)[0]
            b = forward(model, [seq(p["convo_control"], p["reply"]) for p in ps], pad, device)[0]
            rl = -F.logsigmoid(b - a).mean()
            (args.repeat_weight * rl).backward()
            tot["repeat"] = rl.item()
        if realp["train"] and args.real_weight:
            ms = rng.sample(realp["train"], args.real_per_step)
            seqs = []
            for m in ms:
                seqs += [seq(m["convo"], t) for t in [m["real"]] + rng.sample(m["tries"], min(3, len(m["tries"])))]
            raw = forward(model, seqs, pad, device)[0]
            losses, k = [], 0
            for m in ms:
                n = 1 + min(3, len(m["tries"]))
                losses.append(-F.logsigmoid(raw[k] - raw[k + 1:k + n]).mean())
                k += n
            rl2 = torch.stack(losses).mean()
            (args.real_weight * rl2).backward()
            tot["real"] = rl2.item()
        torch.nn.utils.clip_grad_norm_(body + head, 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0 or step == steps:
            el = time.perf_counter() - t0
            print(json.dumps({"step": step, "of": steps, **{k: round(v, 4) for k, v in tot.items()},
                              "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                              "eta_min": round(el / step * (steps - step) / 60, 1)}), flush=True)
        if step % args.eval_every == 0 or step == steps:
            v = evaluate("val")
            v["step"] = step
            log.append(v)
            print(json.dumps(v), flush=True)
            if best is None or val_key(v) > best[0]:
                best = (val_key(v), step)
                save_best()
    (args.out / "val_log.json").write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
    if args.smoke:
        return
    del model, base, opt, sched, body, head  # the full run's optimizer holds ~28 GB
    torch.cuda.empty_cache()
    model = load_best()
    heads.load_state_dict(torch.load(args.out / "best" / "heads.pt"), strict=False)
    test = evaluate("test")
    test["best_val_step"] = best[1]
    print(json.dumps({"test": test}, indent=1), flush=True)
    with (args.out / "test_scores.jsonl").open("w", encoding="utf-8") as f:
        for r in split["test"]:
            f.write(json.dumps({"moment": r["moment"], "src": r["src"], "source": r["source"], "rid": r["rid"],
                                "score": r["score"], "tag_p": r["tag_p"], "target_p": r["target_p"], "ptr_pred": r["ptr_pred"],
                                "why_p": r.get("why_p")}) + "\n")
    (args.out / "report.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                      "val_log": log, "test": test}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
