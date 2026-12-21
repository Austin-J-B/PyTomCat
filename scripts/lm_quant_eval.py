"""What quantizing the deployed MuonKahuna costs, on CPU (local research, 2026-11-24).

Compares the fp32 model with a bf16 copy and dynamic int8 copies of all nn.Linear layers (per-tensor and per-channel
weight scales; optionally a quantization-aware fine-tuned model, --qat). Per variant it reports
quality on validation sessions (nats per token, KL and top-1 agreement against fp32), the saved state size, and
the time to reply (a 200-token prompt, 4 rows, 40 greedy steps). CPU only. Prints and writes aggregate numbers
only: no message text, tokens or decoded output.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_quant_eval.py --sessions 200
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import sys
import time
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
import lm_train
from lm_tokenizer import Tokenizer

TOKENIZER = ROOT / "cache/tomcat_lm/corpus_v2/tokenizer_6000.json"
CORPUS = ROOT / "cache/tomcat_lm/style/ccc_corpus/sessions.jsonl"
DEFAULT_CKPT = "cache/tomcat_lm/experiments/muon_u1_bo16/model.pt"
DEFAULT_OUT = "cache/tomcat_lm/analysis/quant/quant_eval.json"
SPEED_PROMPT = 200
SPEED_STEPS = 40
SPEED_ROWS = 4


def repo_path(text: str) -> Path:
    path = Path(text)
    return path if path.is_absolute() else ROOT / path


def val_sessions(tok, wanted: int, max_len: int) -> tuple[list[list[int]], list[int]]:
    """First `wanted` validation sessions (ids, at least 16 each), plus the first session with 200+ ids for timing."""
    out, long_ids = [], None
    with CORPUS.open(encoding="utf-8") as fh:
        for line in fh:
            s = json.loads(line)
            if s.get("split") != "val":
                continue
            ids = lm_train.ids_for_session(tok, s, tags=True)[:max_len]
            if len(ids) < 16:
                continue
            if len(out) < wanted:
                out.append(ids)
            if long_ids is None and len(ids) >= SPEED_PROMPT:
                long_ids = ids[:SPEED_PROMPT]
            if len(out) >= wanted and long_ids is not None:
                break
    if long_ids is None:
        raise SystemExit("no validation session with 200 or more ids")
    return out, long_ids


@torch.inference_mode()
def logits_of(model, ids: list[int]) -> torch.Tensor:
    return model(torch.tensor([ids], dtype=torch.long)).float()[0]


def per_channel(model):
    qconfig = torch.ao.quantization.per_channel_dynamic_qconfig
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {torch.nn.Linear: qconfig})


def state_mb(model) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return round(buf.getbuffer().nbytes / 1e6, 1)


@torch.inference_mode()
def reply_seconds(model, prompt: list[int]) -> float:
    def run():
        rows = lm_sample.PromptRows(model, prompt, SPEED_ROWS)
        for _ in range(SPEED_STEPS):
            rows.step(rows.logits.argmax(-1))

    run()  # warm-up
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    return round(median(times), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", default=DEFAULT_CKPT)
    parser.add_argument("--tokenizer", default=str(TOKENIZER))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--sessions", type=int, default=200)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--qat", help="quantization-aware fine-tuned weights (lm_quant_qat.py): adds qat_int8_pc, "
                                      "compared against the --checkpoint fp32 model")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    tok = Tokenizer.load(repo_path(args.tokenizer))
    fp32, _ = lm_sample.load_model(repo_path(args.checkpoint), tok, device)
    max_len = fp32.cfg.max_length
    sessions, speed_prompt = val_sessions(tok, args.sessions, max_len)

    variants = {
        "fp32": fp32,
        "bf16": copy.deepcopy(fp32).to(torch.bfloat16),
        "int8": torch.ao.quantization.quantize_dynamic(copy.deepcopy(fp32), {torch.nn.Linear}, dtype=torch.qint8),
        "int8_pc": per_channel(fp32),  # per-output-row weight scales (what lm_quant_qat.py trains for)
    }
    if args.qat:
        qat, _ = lm_sample.load_model(repo_path(args.qat), tok, device)
        variants["qat_int8_pc"] = per_channel(qat)

    # Quality: one pass per session; fp32 logits are the reference for every variant.
    nats = {k: 0.0 for k in variants}
    kl = {k: 0.0 for k in variants}
    agree = {k: 0.0 for k in variants}
    tokens = 0
    for ids in sessions:
        tgt = torch.tensor(ids[1:], dtype=torch.long)
        with torch.inference_mode():
            ref = logits_of(fp32, ids)[:-1]
            ref_lp = F.log_softmax(ref, dim=-1)
            ref_p, ref_top = ref_lp.exp(), ref.argmax(dim=-1)
            for name, model in variants.items():
                lg = logits_of(model, ids)[:-1]
                lp = F.log_softmax(lg, dim=-1)
                nats[name] += -lp.gather(1, tgt[:, None]).sum().item()
                kl[name] += (ref_p * (ref_lp - lp)).sum().item()
                agree[name] += (lg.argmax(dim=-1) == ref_top).float().sum().item()
        tokens += len(ids) - 1

    result = {"checkpoint": args.checkpoint, "threads": args.threads, "sessions": len(sessions), "tokens": tokens,
              "variants": {}}
    for name, model in variants.items():
        result["variants"][name] = {
            "nats": round(nats[name] / tokens, 4),
            "kl_vs_fp32": round(kl[name] / tokens, 5),
            "top1_agree_vs_fp32": round(agree[name] / tokens, 4),
            "state_bytes_MB": state_mb(model),
            "reply_seconds": reply_seconds(model, speed_prompt),
        }

    text = json.dumps(result, indent=2)
    print(text)
    out = repo_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
