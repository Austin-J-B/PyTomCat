"""Local CPU-only timing for the research decoder, not a host capacity test."""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import time

import psutil
import torch

from pretrain_ccc_causal import CausalConfig, CausalLM
from ccc_causal_cached import infer as cached_infer


def percentile(values, q):
    ordered=sorted(values)
    return ordered[min(len(ordered)-1,max(0,math.ceil(len(ordered)*q)-1))]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(1)
    process=psutil.Process()
    before=process.memory_info().rss
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=CausalLM(CausalConfig(**ckpt['config'])).eval()
    model.load_state_dict(ckpt['state_dict'])
    del ckpt
    gc.collect()
    # A fixed synthetic token stream prevents exposing training messages.
    ids=(torch.arange(128).unsqueeze(0)%128)+1
    with torch.inference_mode():
        for _ in range(10):model(ids)
        warm=process.memory_info().rss
        timings=[]
        for _ in range(100):
            start=time.perf_counter();model(ids);timings.append((time.perf_counter()-start)*1000)
        # No KV cache: recompute the whole growing prompt on every next token.
        gen=[]
        for _ in range(10):
            context=ids[:,:64]
            start=time.perf_counter()
            for _ in range(20):
                next_id=model(context)[:,-1].argmax(-1,keepdim=True)
                context=torch.cat([context,next_id],dim=1)
            gen.append((time.perf_counter()-start)*1000)
        full_context=context
        cached_timings=[]
        for _ in range(10):
            start=time.perf_counter()
            logits,cache=cached_infer(model,ids[:,:64])
            generated=[]
            for index in range(20):
                next_id=logits[:,-1].argmax(-1,keepdim=True)
                generated.append(next_id)
                if index<19:logits,cache=cached_infer(model,next_id,cache)
            cached_timings.append((time.perf_counter()-start)*1000)
        if not torch.equal(torch.cat([ids[:,:64],*generated],dim=1),full_context):
            raise RuntimeError('Cached and full-context greedy tokens do not match')
        reference=ids[:,:64]
        logits,verification_cache=cached_infer(model,reference)
        max_error=(logits-model(reference)).abs().max().item()
        for token in generated[:-1]:
            reference=torch.cat((reference,token),dim=1)
            logits,verification_cache=cached_infer(model,token,verification_cache)
            max_error=max(max_error,(logits[:,-1]-model(reference)[:,-1]).abs().max().item())
        after_cached=process.memory_info().rss
    report={'threads':1,'batch_size':1,'warm_128_token_forward_ms':{'p50':statistics.median(timings),'p95':percentile(timings,.95)},
            'warm_20_token_greedy_generation_from_64_tokens_ms':{'p50':statistics.median(gen),'p95':percentile(gen,.95)},
            'warm_20_token_cached_greedy_generation_from_64_tokens_ms':{'p50':statistics.median(cached_timings),'p95':percentile(cached_timings,.95)},
            'cached_and_uncached_greedy_tokens_equal':True,
            'cached_vs_full_max_logit_absolute_error':max_error,
            'rss_after_import_before_model_mib':before/(1024**2),
            'warm_total_process_rss_mib':warm/(1024**2),
            'warm_rss_increase_after_torch_import_mib':(warm-before)/(1024**2),
            'rss_after_cached_benchmark_mib':after_cached/(1024**2),
            'limits':['Local CPU with other workloads; not Hetzner, load, cold-start, or provider measurements.',
                      'RSS delta excludes Python/torch import and can include allocator effects.',
                      'Both generation timings include prefill and exclude tokenization and Discord.',
                      'One implementation recomputes context; the other reuses a KV cache and appends tensors each step.']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
