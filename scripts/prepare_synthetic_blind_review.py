"""Generate blinded local outputs for independent synthetic-dialogue review.

Generated text can contain memorized private content. Never print it; keep both
the blind review file and candidate key in ignored research cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from ccc_emoji_tokenizer import load_tokenizer
from pretrain_ccc_causal import CausalConfig,CausalLM,comparison_text
from pretrain_feeding_encoder import load
from sample_ccc_causal import generate

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--holdout',type=Path,required=True)
    ap.add_argument('--training-pairs',type=Path,required=True)
    ap.add_argument('--checkpoints',nargs='+',type=Path,required=True)
    ap.add_argument('--tokenizer',type=Path,default=ROOT/'cache/feeding_language/ccc_pretrain/tokenizer.json')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=ap.parse_args()
    if not args.output.resolve().is_relative_to((ROOT/'cache/feeding_language').resolve()):
        ap.error('Generated outputs must stay under ignored research cache')
    train=load(args.training_pairs);holdout=load(args.holdout)
    if not holdout or len({comparison_text(r['prompt']) for r in holdout})!=len(holdout):
        raise ValueError('Holdout prompts must be nonempty and unique')
    if {comparison_text(r['prompt']) for r in train}&{comparison_text(r['prompt']) for r in holdout}:
        raise ValueError('Holdout prompt overlaps synthetic training')
    if len(args.checkpoints)>26 or not args.checkpoints:raise ValueError('Expected 1 to 26 candidate checkpoints')
    torch.set_num_threads(2)
    tokenizer=load_tokenizer(args.tokenizer)
    digest=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    models=[]
    for path in args.checkpoints:
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        if checkpoint.get('tokenizer_sha256',digest)!=digest:raise ValueError('Tokenizer mismatch')
        if checkpoint['config']['vocab_size']!=tokenizer.vocab_size:raise ValueError('Vocabulary mismatch')
        model=CausalLM(CausalConfig(**checkpoint['config'])).to(args.device).eval()
        model.load_state_dict(checkpoint['state_dict'])
        models.append(model)
    shuffle=random.Random(9543)
    blind=[];key=[]
    for index,row in enumerate(holdout):
        generated=[]
        for model in models:
            torch.manual_seed(3200+index)
            tokens,ended=generate(model,tokenizer,row['prompt'],args.device,max_new_tokens=80,temperature=.8,top_k=40)
            generated.append({'response':tokenizer.decode(tokens),'ended':ended})
        ordering=list(range(len(models)));shuffle.shuffle(ordering)
        choices={chr(65+i):generated[j] for i,j in enumerate(ordering)}
        blind.append({'index':index,'prompt':row['prompt'],'category':row['category'],'rubric':row['rubric'],'choices':choices})
        key.append({'index':index,'models':{chr(65+i):args.checkpoints[j].parent.name for i,j in enumerate(ordering)}})
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'blind.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in blind),encoding='utf8')
    (args.output/'key.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in key),encoding='utf8')
    print(json.dumps({'holdout_prompts':len(holdout),'candidates':len(models),'outputs':len(holdout)*len(models),
                      'exact_prompt_overlap':0,'all_generated_content':'local ignored research cache'}))


if __name__=='__main__':main()
