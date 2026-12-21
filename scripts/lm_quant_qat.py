"""Quantization-aware fine-tune of the chat model for int8 (local research, 2026-11-24; pin 6, AJ's "educated
quantization": "a little retrain instead of just blindly shortening precision").

The student is a copy of the full-precision model whose Linear layers run with simulated int8: weights rounded to
8 bits per output row (symmetric, like torch's per-channel dynamic qint8) and inputs rounded to 8 bits per tensor
(like dynamic quantization does at run time), with straight-through gradients. It learns to match the frozen
full-precision teacher's next-token distributions (KL(teacher || student)) on
- the reviewer-picked replies the distill was trained on (lm_grade_cond.pick_rows on the 50/50-reviewer rescored
  best-of-16 file, top pick + close runners-up), reply tokens only, and
- server-chat windows (lm_grade_cond.Replay), all tokens,
so the int8 model keeps the full model's predictions where they matter most. Held-out picks (5% of moments) give
the before/after KL. The saved weights are full precision (training), meant for
torch.ao.quantization.quantize_dynamic(..., {nn.Linear: per_channel_dynamic_qconfig}); check the exported int8 model
with scripts/lm_quant_eval.py (--per-channel) and the reviewer (lm_pick_eval) before using it.
Aggregate numbers only; no text is printed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_quant_qat.py \
        --init cache/tomcat_lm/experiments/muon_u1_bo16/model.pt --output cache/tomcat_lm/experiments/muon_u1_bo16_qat
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_grade_cond as gc
import lm_sample
from lm_tokenizer import Tokenizer

PRIVATE = Path(__file__).resolve().parents[1] / "cache" / "tomcat_lm"


def round_ste(x):
    return x + (torch.round(x) - x).detach()


class FakeInt8Linear(torch.nn.Module):
    """nn.Linear with simulated dynamic int8: per-row symmetric weights, per-tensor affine inputs (7-bit, as fbgemm)."""

    def __init__(self, linear: torch.nn.Linear):
        super().__init__()
        self.weight, self.bias = linear.weight, linear.bias

    def forward(self, x):
        w = self.weight
        ws = w.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127
        wq = round_ste(w / ws).clamp(-127, 127) * ws
        lo, hi = x.detach().amin().clamp(max=0), x.detach().amax().clamp(min=0)
        xs = ((hi - lo) / 127).clamp(min=1e-8)  # fbgemm dynamic quant uses reduce_range: 7-bit inputs
        zero = torch.round(-lo / xs)
        xq = (round_ste(x / xs) + zero).clamp(0, 127)
        xq = (xq - zero) * xs
        return F.linear(xq, wq.to(xq.dtype), None if self.bias is None else self.bias.to(xq.dtype))


def fake_quantize(model):
    for block in model.blocks:
        for name, child in list(block.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(block, name, FakeInt8Linear(child))
    return model


def unwrap(model):
    for block in model.blocks:
        for name, child in list(block.named_children()):
            if isinstance(child, FakeInt8Linear):
                lin = torch.nn.Linear(child.weight.shape[1], child.weight.shape[0], bias=child.bias is not None)
                lin.weight, lin.bias = child.weight, child.bias
                setattr(block, name, lin)
    return model


def kl_loss(teacher, student, ids, mask):
    on = ids.device.type == "cuda"
    with torch.no_grad(), torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=on):
        t = teacher(ids[:, :-1]).float().log_softmax(-1)
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=on):
        s = student(ids[:, :-1]).float().log_softmax(-1)
    kl = (t.exp() * (t - s)).sum(-1)
    return (kl * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def held_kl(teacher, student, rows, pad, device, bs=32):
    total = count = 0.0
    for k in range(0, len(rows), bs):
        ids, mask = gc.batch([(r["ids"], r["start"], len(r["ids"])) for r in rows[k:k + bs]], pad, device)
        total += float(kl_loss(teacher, student, ids, mask)) * float(mask.sum())
        count += float(mask.sum())
    return total / count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=PRIVATE / "corpus_v2" / "tokenizer_6000.json")
    ap.add_argument("--picks", type=Path, default=PRIVATE / "analysis" / "picks" / "mk_distill_u1_16_avg.jsonl",
                    help="reviewer-picked replies (MuonKahuna's distill); 'none' trains and scores on server-chat "
                         "windows only (Nerman, end of stage 2)")
    ap.add_argument("--held-windows", type=int, default=300,
                    help="with --picks none: held-out server-chat windows for the before/after KL")
    ap.add_argument("--pick-rounds", nargs="+", default=["mk_distill"])
    ap.add_argument("--corpus", type=Path, default=PRIVATE / "style" / "ccc_corpus")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--pick-rows", type=int, default=16)
    ap.add_argument("--replay-rows", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--held-limit", type=int, default=0, help="score only this many held-out rows (smoke tests)")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    tok = Tokenizer.load(args.tokenizer)
    pad = tok.id["<pad>"]
    teacher, _ = lm_sample.load_model(args.init, tok, device)
    teacher.requires_grad_(False)
    limit = teacher.cfg.max_length
    cache_name = f"token_cache_{args.tokenizer.stem}.npz"
    replay = gc.Replay(args.corpus, tok, limit, args.seed + 1, cache_name)
    if str(args.picks).lower() == "none":
        rows, args.pick_rows = [], 0
        held_replay = gc.Replay(args.corpus, tok, limit, args.seed + 7, cache_name)
        held = []
        for _ in range(args.held_windows):
            ids, head = held_replay.window()
            held.append({"ids": ids, "start": head})
    else:
        rows, held = gc.pick_rows(args.picks, args.pick_rounds, tok, limit, 0.0, args.seed + 2, 0.05, keep=3,
                                  tag=None)
    held = held[:args.held_limit] if args.held_limit else held
    student = fake_quantize(copy.deepcopy(teacher)).train().requires_grad_(True)
    for m in student.modules():  # no dropout: match the teacher's eval-mode predictions
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    student.eval()
    log = [{"step": 0, "held_kl_int8": round(held_kl(teacher, student, held, pad, device), 5),
            "train_rows": len(rows), "held_rows": len(held)}]
    print(json.dumps(log[-1]), flush=True)
    student.train()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / 50)
        for g in opt.param_groups:
            g["lr"] = lr
        picks = [(r["ids"], r["start"], len(r["ids"])) for r in rng.sample(rows, args.pick_rows)] if rows else []
        windows = []
        for _ in range(args.replay_rows):
            ids, head = replay.window()
            windows.append((ids, head, len(ids)))
        ids, mask = gc.batch(picks + windows, pad, device)
        loss = kl_loss(teacher, student, ids, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            student.eval()
            log.append({"step": step, "train_kl": round(float(loss), 5),
                        "held_kl_int8": round(held_kl(teacher, student, held, pad, device), 5),
                        "seconds": round(time.time() - t0)})
            print(json.dumps(log[-1]), flush=True)
            student.train()
    args.output.mkdir(parents=True, exist_ok=True)
    saved = torch.load(args.init, map_location="cpu", weights_only=False)
    out = unwrap(student).cpu()
    saved["state_dict"] = out.state_dict()
    saved["quantization"] = {"qat": "int8 per-channel weights, per-tensor dynamic inputs", "from": str(args.init),
                             "steps": args.steps, "lr": args.lr}
    torch.save(saved, args.output / "model.pt")
    (args.output / "qat_log.json").write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
