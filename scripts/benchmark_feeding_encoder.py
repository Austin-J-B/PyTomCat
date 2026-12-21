"""Measure the research encoder on this computer's CPU, not the Hetzner host."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import platform
import statistics
import time

import psutil
import torch
from feeding_domain_model import Config, FeedingEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    process = psutil.Process()
    baseline = process.memory_info().rss
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = FeedingEncoder(Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    del checkpoint
    model.eval()
    if args.int8:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    gc.collect()
    loaded_rss = process.memory_info().rss
    timings = []
    with torch.inference_mode():
        for length in (32, 64, 128, 256):
            ids = torch.randint(0, 256, (1, length))
            for _ in range(20):
                model(ids)
            samples = []
            for _ in range(150):
                start = time.perf_counter_ns()
                model(ids)
                samples.append((time.perf_counter_ns() - start) / 1e6)
            timings.append({"batch": 1, "tokens": length, "repetitions": len(samples),
                            "p50_ms": statistics.median(samples), "p95_ms": sorted(samples)[int(.95*len(samples))]})
    report = {"computer": "local Windows development machine; not production provider",
              "platform": platform.platform(), "processor": platform.processor(),
              "threads": 1, "model": "custom domain encoder", "int8_linear_layers": args.int8,
              "baseline_rss_bytes_after_torch_import": baseline,
              "loaded_rss_bytes": loaded_rss, "post_warmup_rss_bytes": process.memory_info().rss,
              "incremental_loaded_rss_bytes": loaded_rss - baseline,
              "timings": timings,
              "scope": "Warm encoder only, excludes tokenization, queueing, station/date heads, and concurrent bot workloads"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
