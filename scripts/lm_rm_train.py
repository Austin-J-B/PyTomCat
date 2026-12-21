"""Fine-tune an outside pretrained reward model on the panel's grades (local research, 2026-11-23; AJ: "try that
pretraining backbone. Fine tune it real quick and see how it compares to our LLM panel").

Runs in the separate research venv (cache/tomcat_lm/hf_venv: torch 2.7 + transformers 4.57; the project venv stays
on torch 2.4 without transformers). Backbone: Skywork/Skywork-Reward-V2-Qwen3-0.6B (Apache-2.0, a Qwen3-0.6B reward
model trained on human preference pairs), LoRA on every attention/MLP projection + the full score head.

Input: the panel's view of the moment (lm_rm_data.py) as the user turn, the reply as the assistant turn. Score is
in grade units. Loss per moment (all its graded replies in one micro-batch): MSE to the panel's mean grade plus a
within-moment pairwise loss (Bradley-Terry: the reply the panel graded higher, by >= 0.5, should score higher),
because a best-of-N picker only uses the ranking inside a moment.

Report (val during training, test at the end; same rows and same numbers as judge_mk_v3's checkpoint metrics):
r with the panel's mean over model replies, panel grade of the reply each scorer picks per prompt (model replies
only), against random and the best available; and agreement with each panel grader next to the graders' agreement
with each other.

    cache/tomcat_lm/hf_venv/Scripts/python.exe scripts/lm_rm_train.py --out cache/tomcat_lm/reply_judge/rm_skywork06

--score-only: load a trained reviewer from --out/best and write --out/{val,test}_scores.jsonl (no training).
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
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
BASE = PRIVATE / "hf_models" / "Skywork-Reward-V2-Qwen3-0.6B"
INSTRUCTION = ("This is a casual group chat in a college cat club's Discord server (students who feed and trap "
               "campus cats). Write the next message.\n\n")


def pearson(a, b):
    ma, mb = mean(a), mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else float("nan")


class Encoder:
    def __init__(self, tok, limit):
        self.tok, self.limit = tok, limit

    def __call__(self, convo, reply):
        reply_ids = self.tok(reply, add_special_tokens=False)["input_ids"][:96]
        reply = self.tok.decode(reply_ids)
        lines = convo.split("\n")
        while True:  # drop the oldest conversation lines until it fits
            msgs = [{"role": "user", "content": INSTRUCTION + "\n".join(lines)}, {"role": "assistant", "content": reply}]
            ids = self.tok.apply_chat_template(msgs, tokenize=True)
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
            if len(ids) <= self.limit or len(lines) <= 4:
                return ids[-self.limit:]
            lines = lines[:1] + lines[2:]


def moments(rows):
    by = {}
    for r in rows:
        by.setdefault((r["round"], r["prompt"]), []).append(r)
    return list(by.values())


def forward(model, seqs, pad, device):
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):  # left padding: the score is read at the last position
        ids[i, width - len(s):] = torch.tensor(s)
        att[i, width - len(s):] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits[:, 0]
    return out.float()


@torch.inference_mode()
def score_rows(model, rows, enc, pad, device, bs=16):
    model.eval()
    out = []
    for k in range(0, len(rows), bs):
        chunk = rows[k:k + bs]
        out += forward(model, [enc(r["convo"], r["reply"]) for r in chunk], pad, device).tolist()
    model.train()
    return out


def report(rows, scores, label):
    """judge_mk_v3's pick_report numbers (by prompt id, model replies only) + per-grader agreement."""
    by = {}
    for r, s in zip(rows, scores):
        if r["source"] == "model":
            by.setdefault(r["prompt"], []).append((r, s))
    groups = [v for v in by.values() if len(v) >= 2]
    flat = [(r, s) for r, s in zip(rows, scores) if r["source"] == "model"]
    res = {"set": label, "moments": len(groups),
           "random": round(mean(mean(r["mean"] for r, _ in v) for v in groups), 3),
           "pick": round(mean(max(v, key=lambda t: t[1])[0]["mean"] for v in groups), 3),
           "best_available": round(mean(max(r["mean"] for r, _ in v) for v in groups), 3),
           "r_model_replies": round(pearson([r["mean"] for r, _ in flat], [s for _, s in flat]), 3)}
    agree = {}
    for g in ("g38a", "g38b", "ds"):
        both = [(r, s) for r, s in flat if g in r["passes"] and len(r["passes"]) >= 2]
        if len(both) < 50:
            continue
        others = [mean(v for p, v in r["passes"].items() if p != g) for r, _ in both]
        agree[g] = {"grader_vs_other_graders": round(pearson([r["passes"][g] for r, _ in both], others), 3),
                    "reviewer_vs_other_graders": round(pearson([s for _, s in both], others), 3), "replies": len(both)}
    res["leave_one_grader_out"] = agree
    return res


def load_trained(base, adapter, device):
    from peft import PeftModel
    model = AutoModelForSequenceClassification.from_pretrained(base, torch_dtype=torch.bfloat16, num_labels=1)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, adapter).to(device)
    aff = torch.load(adapter / "affine.pt")["affine"]
    return model, (math.exp(aff[0].item()), aff[1].item())


def write_scores(path, rows, scores):
    with path.open("w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"round": r["round"], "prompt": r["prompt"], "source": r["source"], "score": s}) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=PRIVATE / "reply_judge" / "rm_data.jsonl")
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--moments-per-step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--pair-weight", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=640, help="max tokens per reply input")
    ap.add_argument("--eval-every", type=int, default=100, help="optimizer steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zero-shot", action="store_true", help="only report the untuned reward model")
    ap.add_argument("--score-only", action="store_true", help="score val+test with --out/best, no training")
    ap.add_argument("--score-rows", type=Path, help="with --score-only: also score this jsonl of {convo, reply} rows")
    ap.add_argument("--score-out", type=Path, help="where --score-rows scores go (one float per line, same order)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    tok = AutoTokenizer.from_pretrained(args.base)
    enc = Encoder(tok, args.limit)
    if args.score_only:
        model, (a, b) = load_trained(args.base, args.out / "best", device)
        pad = model.config.pad_token_id
        for name in ("val", "test"):
            sc = [a * x + b for x in score_rows(model, split[name], enc, pad, device)]
            write_scores(args.out / f"{name}_scores.jsonl", split[name], sc)
            print(json.dumps(report(split[name], sc, f"{name} {args.out.name}")), flush=True)
        if args.score_rows:
            extra = [json.loads(l) for l in args.score_rows.read_text(encoding="utf-8").splitlines() if l.strip()]
            t0, out = time.perf_counter(), []
            for k in range(0, len(extra), 2000):
                out += [a * x + b for x in score_rows(model, extra[k:k + 2000], enc, pad, device, bs=32)]
                print(json.dumps({"scored": len(out), "of": len(extra),
                                  "eta_min": round((time.perf_counter() - t0) / len(out) * (len(extra) - len(out)) / 60, 1)}),
                      flush=True)
            args.score_out.write_text("\n".join(f"{x:.4f}" for x in out) + "\n", encoding="utf-8")
        return
    model = AutoModelForSequenceClassification.from_pretrained(args.base, torch_dtype=torch.bfloat16, num_labels=1)
    pad = model.config.pad_token_id
    model.config.use_cache = False
    model.to(device)
    old = {s: report(split[s], [r["v3"] for r in split[s]], f"{s} judge_mk_v3") for s in ("val", "test")}
    print(json.dumps(old), flush=True)
    zero = report(split["val"], score_rows(model, split["val"], enc, pad, device), "val untuned")
    print(json.dumps(zero), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.zero_shot:
        zt = report(split["test"], score_rows(model, split["test"], enc, pad, device), "test untuned")
        print(json.dumps(zt), flush=True)
        return

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="SEQ_CLS",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                     modules_to_save=["score"])
    model = get_peft_model(model, cfg)
    head = [p for n, p in model.named_parameters() if p.requires_grad and "score" in n]
    body = [p for n, p in model.named_parameters() if p.requires_grad and "score" not in n]
    # the reward model's raw scale is arbitrary: learn grade = a * raw + b in a separate tiny affine
    affine = torch.nn.Parameter(torch.tensor([0.0, 2.0], device=device))  # log a, b
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head + [affine], "lr": args.head_lr}],
                            weight_decay=0.0)
    train = moments(split["train"])
    steps = math.ceil(args.epochs * len(train) / args.moments_per_step)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.head_lr], total_steps=steps, pct_start=0.06)
    rng = random.Random(args.seed)
    order = [m for _ in range(math.ceil(args.epochs) + 1) for m in rng.sample(train, len(train))]
    cache = {}
    best, log, t0 = None, [], time.perf_counter()
    model.train()

    def grade(raw):
        return affine[0].exp() * raw + affine[1]

    def val_scores():
        with torch.no_grad():
            raw = torch.tensor(score_rows(model, split["val"], enc, pad, device), device=device)
            return grade(raw).tolist()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        tot = {"mse": 0.0, "pair": 0.0}
        for m in order[(step - 1) * args.moments_per_step: step * args.moments_per_step]:
            seqs = []
            for r in m:
                key = (r["round"], r["prompt"], r["source"], r["reply"])
                if key not in cache:
                    cache[key] = enc(r["convo"], r["reply"])
                seqs.append(cache[key])
            target = torch.tensor([r["mean"] for r in m], device=device)
            pred = grade(forward(model, seqs, pad, device))
            mse = F.mse_loss(pred, target)
            diff = target[:, None] - target[None, :]
            mask = (diff >= 0.5).float()
            pair = (-(F.logsigmoid(pred[:, None] - pred[None, :])) * mask).sum() / mask.sum().clamp(min=1)
            loss = (mse + args.pair_weight * pair) / args.moments_per_step
            loss.backward()
            tot["mse"] += mse.item() / args.moments_per_step
            tot["pair"] += pair.item() / args.moments_per_step
        torch.nn.utils.clip_grad_norm_(body + head + [affine], 1.0)
        opt.step()
        sched.step()
        if step % 20 == 0:
            el = time.perf_counter() - t0
            print(json.dumps({"step": step, "of": steps, **{k: round(v, 4) for k, v in tot.items()},
                              "eta_min": round(el / step * (steps - step) / 60, 1)}), flush=True)
        if step % args.eval_every == 0 or step == steps:
            v = report(split["val"], val_scores(), f"val step {step}")
            log.append(v)
            print(json.dumps(v), flush=True)
            if best is None or v["r_model_replies"] + v["pick"] > best[0]:
                best = (v["r_model_replies"] + v["pick"], step)
                model.save_pretrained(args.out / "best")
                torch.save({"affine": affine.detach().cpu(), "step": step}, args.out / "best" / "affine.pt")
    # test with the best val checkpoint
    from peft import PeftModel
    del model
    torch.cuda.empty_cache()
    base = AutoModelForSequenceClassification.from_pretrained(args.base, torch_dtype=torch.bfloat16, num_labels=1)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, args.out / "best").to(device)
    aff = torch.load(args.out / "best" / "affine.pt")["affine"]
    raw = score_rows(model, split["test"], enc, pad, device)
    scores = [math.exp(aff[0].item()) * s + aff[1].item() for s in raw]
    vraw = score_rows(model, split["val"], enc, pad, device)
    write_scores(args.out / "val_scores.jsonl", split["val"], [math.exp(aff[0].item()) * s + aff[1].item() for s in vraw])
    test = report(split["test"], scores, f"test (best val step {best[1]})")
    print(json.dumps({"old": old["test"], "new": test}, indent=1), flush=True)
    (args.out / "report.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                      "judge_mk_v3": old, "untuned_val": zero, "val_log": log,
                                                      "test": test, "best_step": best[1]}, indent=1) + "\n",
                                          encoding="utf-8")
    with (args.out / "test_scores.jsonl").open("w", encoding="utf-8") as f:
        for r, s in zip(split["test"], scores):
            f.write(json.dumps({"round": r["round"], "prompt": r["prompt"], "source": r["source"], "score": s}) + "\n")


if __name__ == "__main__":
    main()
