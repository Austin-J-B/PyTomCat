"""Warm CPU latency for an offline classifier checkpoint; not the live bot."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import time

import psutil
import torch

from feeding_architecture_models import Classifier
from feeding_domain_model import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--int8", action="store_true", help="Dynamically quantize recurrent and linear layers")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    proc = psutil.Process()
    baseline = proc.memory_info().rss
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Classifier(checkpoint["kind"], Config(**checkpoint["config"]), pooling=checkpoint.get("pooling", "mean"),gru_hidden=checkpoint.get("gru_hidden"))
    model.load_state_dict(checkpoint["state_dict"])
    kind, pooling = checkpoint["kind"], checkpoint.get("pooling", "mean")
    del checkpoint
    model.eval()
    parameters = sum(p.numel() for p in model.parameters())
    if args.int8:
        model = torch.ao.quantization.quantize_dynamic(model,{torch.nn.GRU,torch.nn.Linear},dtype=torch.qint8)
    gc.collect()
    loaded = proc.memory_info().rss
    timings = []
    with torch.inference_mode():
        for length in (32,64,128):
            ids = torch.randint(0,256,(1,length))
            target_mask = torch.zeros_like(ids,dtype=torch.bool)
            target_mask[:,4:8] = True
            for _ in range(20):model(ids,target_mask)
            samples=[]
            for _ in range(150):
                start=time.perf_counter_ns()
                model(ids,target_mask)
                samples.append((time.perf_counter_ns()-start)/1e6)
            timings.append({"tokens":length,"batch":1,"p50_ms":statistics.median(samples),"p95_ms":sorted(samples)[int(.95*len(samples))]})
    report={"computer":"Local Windows development CPU; not Hetzner","kind":kind,"pooling":pooling,
            "gru_hidden":model.gru_hidden if kind.startswith('bigru') else None,
            "parameters":parameters,"int8":args.int8,"threads":1,"repetitions":150,
            "loaded_incremental_rss_bytes":loaded-baseline,"warm_incremental_rss_bytes":proc.memory_info().rss-baseline,
            "timings":timings,"limits":"Exploratory warm measurements; int8 uses dynamic GRU/linear quantization with floating-point embeddings. Excludes tokenizer, queueing, aliases, dates, and concurrent bot work."}
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
