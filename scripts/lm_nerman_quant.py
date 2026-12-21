"""Int8 for Nerman, layer group by layer group (local research, 2026-11-28; AJ: "Can we 'smart quantize' it to int8
too?").

Nerman was pretrained outlier-safe for this (single-scale RMSNorm + embedding projections + Muon; nerman_plan.md
"Quantization-ready training"): MuonKahuna's int8 loss came from activation outliers wrecking the per-tensor input
scale of PyTorch's dynamic int8. This checks what each part costs and keeps only the sensitive parts in fp32.

  scan   On CPU, against the fp32 model on held-out server-chat windows (val split of nerman/server): KL(fp32 ||
         int8) per token, top-1 agreement, nats per token, for int8 everywhere, each layer group alone, and a mixed
         model (every group except the most sensitive ones, until the KL is at most half of int8 everywhere); plus
         the saved size and the CPU time of one best-of-16 reply (contrast decoding, as the dashboard).
Groups: attn_qkv (q, k, v), attn_out (proj), head_gate, ff_in (gate, up), ff_out (down), embed_proj (embed_in,
embed_out). Weights per output channel (per_channel_dynamic_qconfig), inputs per tensor at run time.
Aggregates only.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_nerman_quant.py scan --checkpoint C --out J
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_nerman_picker as npk  # noqa: E402
import lm_sample  # noqa: E402

GROUPS = {"attn_qkv": ("q", "k", "v"), "attn_out": ("proj",), "head_gate": ("head_gate",),
          "ff_in": ("gate", "up"), "ff_out": ("down", "normal"), "embed_proj": ("embed_in", "embed_out")}


def linear_names(model, groups):
    want = {leaf for g in groups for leaf in GROUPS[g]}
    return [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in want]


def quantize(model, groups=tuple(GROUPS)):
    """Copy of model with the given groups' Linear layers as dynamic int8 (per-channel weights)."""
    from torch.ao.quantization import per_channel_dynamic_qconfig, quantize_dynamic
    q = copy.deepcopy(model).eval()
    names = linear_names(q, groups)
    if names:
        quantize_dynamic(q, {n: per_channel_dynamic_qconfig for n in names}, dtype=torch.qint8, inplace=True)
    return q


def windows_of(tok, split, n, length, seed):
    rows = []
    with npk.SESSIONS.open(encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if s["split"] == split and len(s["msgs"]) >= 3:
                rows.append(s)
    random.Random(seed).shuffle(rows)
    out = []
    for s in rows:
        ids = [tok.id.get(t, tok.id["<unk>"]) for t in tok.session_tokens({**s, "channel": "other"}, tags=True)]
        if len(ids) >= 64:
            out.append(ids[:length])
        if len(out) == n:
            break
    return out


@torch.inference_mode()
def down_amax(model, windows, pad):
    """Per block, max |input| of each feed-forward down channel over the calibration windows."""
    amax = {}
    hooks = [b.down.register_forward_pre_hook(
        lambda mod, inp, i=i: amax.__setitem__(i, torch.maximum(amax.get(i, torch.zeros(inp[0].shape[-1])),
                                                                inp[0].detach().abs().flatten(0, -2).amax(0).float())))
             for i, b in enumerate(model.blocks)]
    logprobs(model, windows, pad)
    for h in hooks:
        h.remove()
    return amax


class SplitDown(torch.nn.Module):
    """LLM.int8()-style decomposition with a fixed outlier set: the k input channels with the largest calibrated
    magnitude stay fp32, the rest go through `normal` (an nn.Linear that quantize() turns into int8)."""

    def __init__(self, down, outliers):
        super().__init__()
        n = down.weight.shape[1]
        mask = torch.ones(n, dtype=torch.bool)
        mask[outliers] = False
        self.register_buffer("keep", mask.nonzero().squeeze(1))
        self.register_buffer("out", outliers.sort().values)
        self.normal = torch.nn.Linear(int(mask.sum()), down.weight.shape[0], bias=False)
        self.normal.weight = torch.nn.Parameter(down.weight[:, self.keep].clone())
        self.register_buffer("w_out", down.weight[:, self.out].clone())

    def forward(self, x):
        return self.normal(x.index_select(-1, self.keep)) + F.linear(x.index_select(-1, self.out), self.w_out)


@torch.inference_mode()
def split_outliers(model, windows, pad, k):
    m = copy.deepcopy(model).eval()
    amax = down_amax(m, windows, pad)
    for i, b in enumerate(m.blocks):
        b.down = SplitDown(b.down, amax[i].topk(k).indices)
    return m


@torch.inference_mode()
def smooth(model, windows, pad, alpha=0.5):
    """SmoothQuant for the feed-forward down projection, folded exactly into the weights: down's input is
    silu(gate(x)) * up(x), so dividing channel j of up's output by s_j and multiplying column j of down by s_j
    leaves the fp32 model unchanged while flattening the input outlier channels that a single per-tensor int8
    scale can't hold. s_j = max|input_j|^alpha / max|down[:, j]|^(1 - alpha), from calibration windows."""
    m = copy.deepcopy(model).eval()
    amax = {}
    hooks = [b.down.register_forward_pre_hook(
        lambda mod, inp, i=i: amax.__setitem__(i, torch.maximum(amax.get(i, torch.zeros(inp[0].shape[-1])),
                                                                inp[0].detach().abs().flatten(0, -2).amax(0).float())))
             for i, b in enumerate(m.blocks)]
    logprobs(m, windows, pad)
    for h in hooks:
        h.remove()
    for i, b in enumerate(m.blocks):
        w = b.down.weight.abs().amax(0).clamp_min(1e-5)
        sc = (amax[i].clamp_min(1e-5) ** alpha / w ** (1 - alpha)).clamp(1e-2, 1e3)
        b.up.weight.div_(sc[:, None])
        b.down.weight.mul_(sc[None, :])
    return m


def int8_model(model, tok, mode="mixed"):
    """The int8 Nerman to serve (CPU). "mixed": every Linear int8 except the feed-forward down projection (its input
    has the outlier channels); "split16": down too, with its 16 largest input channels per block kept fp32."""
    if mode == "mixed":
        q = quantize(model, tuple(g for g in GROUPS if g != "ff_out"))
    elif mode.startswith("split"):
        q = quantize(split_outliers(model, windows_of(tok, "train", 32, 384, 1), tok.id["<pad>"], int(mode[5:])))
    else:
        raise ValueError(mode)
    q.int8 = mode
    q.reply_format = getattr(model, "reply_format", None)
    return q


def parse_groups(spec):
    """"all" | "all-ff_out,attn_qkv" (all but those) | "ff_in,ff_out" (only those)."""
    if spec == "all":
        return tuple(GROUPS)
    if spec.startswith("all-"):
        drop = set(spec[4:].split(","))
        return tuple(g for g in GROUPS if g not in drop)
    return tuple(spec.split(","))


@torch.inference_mode()
def logprobs(model, windows, pad, bs=4):
    out = []
    for k in range(0, len(windows), bs):
        chunk = windows[k:k + bs]
        width = max(map(len, chunk))
        ids = torch.full((len(chunk), width), pad, dtype=torch.long)
        for i, w in enumerate(chunk):
            ids[i, :len(w)] = torch.tensor(w)
        lp = torch.log_softmax(model(ids).float(), -1)
        for i, w in enumerate(chunk):
            out.append(lp[i, :len(w) - 1].to(torch.bfloat16))
    return out


def compare(ref, got, windows):
    kl = agree = nats_r = nats_g = n = 0.0
    for r, g, w in zip(ref, got, windows):
        r, g = r.float(), g.float()
        tgt = torch.tensor(w[1:])
        kl += float((r.exp() * (r - g)).sum())
        agree += float((r.argmax(-1) == g.argmax(-1)).sum())
        nats_r += float(-r.gather(1, tgt[:, None]).sum())
        nats_g += float(-g.gather(1, tgt[:, None]).sum())
        n += len(tgt)
    return {"kl": round(kl / n, 4), "top1_agree": round(agree / n, 4), "nats": round(nats_g / n, 4),
            "nats_fp32": round(nats_r / n, 4)}


def state_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(buf.tell() / 2 ** 20, 1)


def reply_seconds(model, tok, prefix, runs=3):
    banned = lm_sample.chat_banned_ids(tok)
    times = []
    for r in range(runs):
        gen = torch.Generator().manual_seed(r)
        t = time.perf_counter()
        lm_sample.generate_replies_steered(model, tok, prefix, 16, npk.MAX_TOKENS, npk.TEMPERATURE, npk.TOP_P, banned,
                                           gen, contrast=npk.CONTRAST)
        times.append(time.perf_counter() - t)
    return round(sorted(times)[len(times) // 2], 2)


def cmd_scan(args):
    torch.set_num_threads(args.threads)
    model, tok, step = npk.load_nerman(torch.device("cpu"), args.checkpoint)
    model.eval()
    pad = tok.id["<pad>"]
    windows = windows_of(tok, "val", args.sessions, args.length, 0)
    calib = windows_of(tok, "train", args.calib, args.length, 1)
    t0 = time.perf_counter()
    ref = logprobs(model, windows, pad)
    prefix = tok.session_tokens({"year": 2026, "channel": "other",
                                 "msgs": [{"s": 1, "text": "what are you up to tonight"}]}, tags=True)[:-1] + ["<s2>", "<re>", "<s1>"]
    report = {"checkpoint": str(args.checkpoint), "step": step, "windows": len(windows),
              "tokens": sum(len(w) - 1 for w in windows), "threads": args.threads,
              "fp32": {"state_mb": state_mb(model), "best_of_16_reply_s": reply_seconds(model, tok, prefix),
                       "seconds_per_pass": round(time.perf_counter() - t0, 1)}}
    print(json.dumps({"fp32": report["fp32"]}), flush=True)

    def run(name, groups, timing=False, base=None):
        q = quantize(base if base is not None else model, groups)
        t = time.perf_counter()
        r = compare(ref, logprobs(q, windows, pad), windows)
        r["seconds_per_pass"] = round(time.perf_counter() - t, 1)
        r["groups"] = list(groups)
        if timing:
            r["state_mb"] = state_mb(q)
            r["best_of_16_reply_s"] = reply_seconds(q, tok, prefix)
        report[name] = r
        print(json.dumps({name: r}), flush=True)
        del q
        return r

    full = run("int8_all", tuple(GROUPS), timing=True)
    solo = {g: run(f"only_{g}", (g,)) for g in GROUPS}
    keep, mixed = [], tuple(GROUPS)
    for g in sorted(GROUPS, key=lambda g: -solo[g]["kl"]):
        if report.get("mixed") and report["mixed"]["kl"] <= full["kl"] / 2:
            break
        keep.append(g)
        mixed = tuple(x for x in GROUPS if x not in keep)
        report["mixed"] = run("mixed", mixed, timing=True) if mixed else None
        report["mixed_fp32_groups"] = list(keep)
        if not mixed:
            break
    # SmoothQuant fold for the down projection, then int8 everywhere
    for alpha in args.alphas:
        sm = smooth(model, calib, pad, alpha)
        report[f"smooth_{alpha}_fp32_check"] = compare(ref, logprobs(sm, windows[:8], pad), windows[:8])["kl"]
        run(f"smooth_{alpha}_int8_all", tuple(GROUPS), timing=alpha == args.alphas[0], base=sm)
        del sm
    # fp32 outlier channels in the down projection (optionally after smoothing), int8 everywhere else
    for k in args.outliers:
        for alpha in [None] + args.alphas[:1]:
            base = smooth(model, calib, pad, alpha) if alpha else model
            sp = split_outliers(base, calib, pad, k)
            name = f"split{k}" + (f"_smooth_{alpha}" if alpha else "") + "_int8"
            run(name, tuple(GROUPS), timing=False, base=sp)
            del sp, base
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "mixed_fp32_groups": keep}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("scan")
    a.add_argument("--checkpoint", type=Path, default=npk.NERMAN)
    a.add_argument("--sessions", type=int, default=60)
    a.add_argument("--length", type=int, default=384)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--calib", type=int, default=32, help="train-split windows for the smoothing scales")
    a.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.75])
    a.add_argument("--outliers", type=int, nargs="+", default=[16, 64], help="fp32 down channels per block")
    a.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"scan": cmd_scan}[args.cmd](args)


if __name__ == "__main__":
    main()
