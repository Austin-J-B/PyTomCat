"""Produce private, synthetic-prompt samples from the local CCC research LM.

Generation can reproduce private training material. Outputs are forced into
the ignored research cache; this tool never sends messages or prints samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from feeding_domain_model import CLS, MASK, PAD, SEP
from ccc_emoji_tokenizer import load_tokenizer
from pretrain_ccc_causal import CausalConfig, CausalLM
from ccc_causal_cached import infer as cached_infer

ROOT=Path(__file__).resolve().parents[1]
PROMPTS=[
    'hello everyone',
    'does anyone know who is feeding tonight?',
    'i saw a very sleepy cat today',
    'what should we name a silly orange cat?',
    'i will feed the station later',
    'tell me a short cat joke',
]


@torch.inference_mode()
def generate(model,tokenizer,prompt,device,max_new_tokens=80,temperature=.8,top_k=40,use_cache=True):
    # Prior-message content followed by its boundary, matching training format.
    prefix=[CLS]+tokenizer.encode(prompt)+[SEP,SEP]
    generated=[]
    cache=None
    for _ in range(max_new_tokens):
        if use_cache and cache is not None and len(prefix)<=model.cfg.max_length:
            ids=torch.tensor([[prefix[-1]]],device=device)
            values,cache=cached_infer(model,ids,cache)
        else:
            ids=torch.tensor([prefix[-model.cfg.max_length:]],device=device)
            if use_cache:values,cache=cached_infer(model,ids)
            else:values=model(ids)
        logits=values[0,-1]/temperature
        logits[[PAD,CLS,MASK]]=-torch.inf
        k=min(top_k,logits.numel())
        values,indices=logits.topk(k)
        token=indices[torch.multinomial(values.softmax(-1),1)].item()
        if token==SEP:
            return generated,True
        generated.append(token);prefix.append(token)
    return generated,False


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--tokenizer',type=Path,default=ROOT/'cache/feeding_language/ccc_pretrain/tokenizer.json')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    ap.add_argument('--no-kv-cache',action='store_true',help='Recompute the entire window at every token')
    ap.add_argument('--top-k',type=int,default=40,help='Set to 1 for greedy decoding')
    ap.add_argument('--temperature',type=float,default=.8)
    ap.add_argument('--samples-per-prompt',type=int,default=2)
    args=ap.parse_args()
    private_root=(ROOT/'cache/feeding_language').resolve()
    if not args.output.resolve().is_relative_to(private_root):
        ap.error('Output must stay under ignored cache/feeding_language')
    if args.top_k<1 or args.temperature<=0 or args.samples_per_prompt<1:
        ap.error('Sampling parameters must be positive')
    torch.set_num_threads(2);torch.manual_seed(113)
    tokenizer=load_tokenizer(args.tokenizer)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if tokenizer.vocab_size!=checkpoint['config']['vocab_size']:
        raise ValueError('Tokenizer vocabulary size differs from checkpoint')
    expected=checkpoint.get('tokenizer_sha256')
    if expected is not None and expected!=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest():
        raise ValueError('Tokenizer does not match checkpoint provenance')
    model=CausalLM(CausalConfig(**checkpoint['config'])).to(args.device).eval()
    model.load_state_dict(checkpoint['state_dict'])
    rows=[]
    for prompt in PROMPTS:
        for _ in range(args.samples_per_prompt):
            tokens,stopped=generate(model,tokenizer,prompt,args.device,temperature=args.temperature,
                                    top_k=args.top_k,use_cache=not args.no_kv_cache)
            rows.append({'prompt':prompt,'response':tokenizer.decode(tokens),'generated_tokens':len(tokens),'ended':stopped})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf8')
    print(json.dumps({'samples':len(rows),'ended':sum(r['ended'] for r in rows),
                      'mean_generated_tokens':sum(r['generated_tokens'] for r in rows)/len(rows),
                      'output':'private local research cache'}))


if __name__=='__main__':main()
