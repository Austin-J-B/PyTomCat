"""CPU reply time and memory for candidate model shapes (local research, 2026-11-24; random weights, no training).

AJ (~4:30 AM): "If I am fine with <200M networks, what shape should we go for". Prod runs the chat model on a
3-vCPU / 4 GB box, best of 4. This times one dashboard-style reply on CPU with N threads: a ~200-token prompt run
once, then 4 rows sampled together for 40 tokens (no early stop), using lm_sample.PromptRows (the same code the
chat uses). Random weights, so speed and memory only; quality is a separate question. The laptop CPU is not the
prod CPU: compare shapes against the current MuonKahuna shape (640x10) on the same machine, not absolute seconds.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_shape_latency.py --threads 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
import lm_train
import pretrain_ccc_causal as pilot

SHAPES = {  # name: (width, heads, layers, feedforward); "modern" blocks use SwiGLU (gate+up+down)
    "MuonKahuna 640x10": (640, 8, 10, 2560),
    "768x20 ff2048": (768, 12, 20, 2048),
    "768x20 ff3072": (768, 12, 20, 3072),
    "1024x12 ff2752": (1024, 16, 12, 2752),
    "576x30 ff1536": (576, 9, 30, 1536),
    "896x24 ff2400": (896, 14, 24, 2400),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--prompt", type=int, default=200)
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    results = {}
    for name, (w, h, l, ff) in SHAPES.items():
        cfg = pilot.CausalConfig(vocab_size=7618, width=w, heads=h, layers=l, feedforward=ff, max_length=512,
                                 dropout=0.0, variant="modern")
        model = lm_train.build_model(cfg, 0).eval()
        params = sum(p.numel() for p in model.parameters())
        times = []
        with torch.inference_mode():
            for r in range(args.repeats + 1):
                ids = torch.randint(10, 7000, (args.prompt,)).tolist()
                t0 = time.perf_counter()
                rows = lm_sample.PromptRows(model, ids, args.rows)
                tok = torch.randint(10, 7000, (args.rows,))
                for _ in range(args.tokens):
                    rows.step(tok)
                if r:  # first run is warm-up
                    times.append(time.perf_counter() - t0)
        results[name] = {"params_M": round(params / 1e6, 1), "fp32_weights_MB": round(params * 4 / 1e6),
                         "reply_seconds": round(sorted(times)[len(times) // 2], 2)}
        print(json.dumps({name: results[name]}), flush=True)
        del model
    base = results["MuonKahuna 640x10"]["reply_seconds"]
    for v in results.values():
        v["vs_muonkahuna"] = round(v["reply_seconds"] / base, 2)
    report = {"threads": args.threads, "prompt_tokens": args.prompt, "new_tokens": args.tokens, "rows": args.rows,
              "shapes": results}
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
