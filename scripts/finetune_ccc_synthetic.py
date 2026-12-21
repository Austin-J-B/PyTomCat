"""Research-only supervised dialogue pilot, optionally mixed with CCC text.

The invented training prompts never include model holdout prompts. No Discord
messages are sent anywhere. This pilot does not add bot capabilities.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from ccc_emoji_tokenizer import load_tokenizer
from feeding_domain_model import SEP
from pretrain_ccc_causal import CausalConfig,CausalLM,batch,comparison_text,evaluate,make_examples
from pretrain_feeding_encoder import load

ROOT=Path(__file__).resolve().parents[1]


def check_dataset_hold(path):
    if (path.parent/'RESEARCH_HOLD.txt').exists():
        raise ValueError('Dataset is on a research hold; do not use it for model training')


def synthetic_examples(rows,tokenizer,max_length=128):
    out=[];seen=set();excluded=0
    for row in rows:
        prompt,response=row.get('prompt'),row.get('response')
        if not isinstance(prompt,str) or not prompt.strip() or not isinstance(response,str) or not response.strip():
            raise ValueError('Synthetic pairs require nonempty prompt and response strings')
        normalized=comparison_text(prompt)
        if normalized in seen:raise ValueError('Duplicate synthetic training prompt')
        seen.add(normalized)
        context=tokenizer.encode(prompt)+[SEP]
        target=tokenizer.encode(response)+[SEP]
        if len(context)+len(target)+2>max_length:
            excluded+=1;continue
        out.append({'context':context,'target':target,'has_context':True})
    if not out:raise ValueError('No synthetic examples fit the input window')
    return out,excluded


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--synthetic',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--corpus',type=Path,default=ROOT/'cache/feeding_language/ccc_corpus')
    ap.add_argument('--tokenizer',type=Path,default=ROOT/'cache/feeding_language/ccc_pretrain/tokenizer.json')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--synthetic-fraction',type=float,required=True)
    ap.add_argument('--steps',type=int,default=200)
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=ap.parse_args()
    if not 0<args.synthetic_fraction<=1 or args.steps<1 or args.batch_size<1:ap.error('Invalid fraction, steps or batch size')
    if not args.output.resolve().is_relative_to((ROOT/'cache/feeding_language').resolve()):ap.error('Research weights must stay in cache')
    check_dataset_hold(args.synthetic)
    torch.set_num_threads(2);torch.manual_seed(423);rng=random.Random(423)
    tokenizer=load_tokenizer(args.tokenizer)
    tokenizer_hash=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    provenance=json.loads((args.checkpoint.parent/'report.json').read_text(encoding='utf8'))
    if tokenizer_hash!=provenance['tokenizer_sha256']:raise ValueError('Tokenizer differs from pretraining')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if checkpoint['step']!=provenance['best_step']:raise ValueError('Checkpoint and provenance disagree')
    model=CausalLM(CausalConfig(**checkpoint['config'])).to(args.device)
    model.load_state_dict(checkpoint['state_dict'])
    synthetic,excluded=synthetic_examples(load(args.synthetic),tokenizer,model.cfg.max_length)
    train_rows=load(args.corpus/'train.jsonl');val_rows=load(args.corpus/'validation.jsonl')
    train_text={comparison_text(r['text']) for r in train_rows}
    val_rows=[r for r in val_rows if comparison_text(r['text']) not in train_text]
    train,_=make_examples(train_rows,tokenizer,model.cfg.max_length)
    val,_=make_examples(val_rows,tokenizer,model.cfg.max_length)
    val=[x for x in val if x['has_context']]
    val=random.Random(771).sample(val,min(512,len(val)))
    before=evaluate(model,val,args.device,True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=8e-5,weight_decay=.01)
    clock=time.perf_counter();trace=[]
    for step in range(1,args.steps+1):
        model.train()
        examples=[rng.choice(synthetic) if rng.random()<args.synthetic_fraction else rng.choice(train) for _ in range(args.batch_size)]
        ids,labels=batch(examples,args.device)
        optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(ids).flatten(0,1),labels.flatten(),ignore_index=-100)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite fine-tuning loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        if step%50==0 or step==args.steps:
            trace.append({'step':step,'train_batch_loss':loss.item(),'seconds':time.perf_counter()-clock})
            print(json.dumps(trace[-1]),flush=True)
    after=evaluate(model,val,args.device,True)
    args.output.mkdir(parents=True,exist_ok=True)
    torch.save({'config':asdict(model.cfg),'step':args.steps,'tokenizer_sha256':tokenizer_hash,
                'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()}},args.output/'model.pt')
    report={'purpose':'Small synthetic supervised conversational research pilot, no bot actions',
            'parameters':sum(p.numel() for p in model.parameters()),'starting_pretraining_step':checkpoint['step'],
            'steps':args.steps,'batch_size':args.batch_size,'seed':423,'synthetic_fraction_by_example':args.synthetic_fraction,
            'synthetic_pairs':len(synthetic),'excluded_long_pairs':excluded,'ccc_training_examples':len(train),
            'validation_before':before,'validation_after':after,'tokenizer_sha256':tokenizer_hash,'trace':trace,
            'limits':['Synthetic examples are model-authored, fictional, and not CCC gold.',
                      'Validation has been repeatedly inspected; it is not a blind test.',
                      'A fixed final checkpoint and tiny, skewed synthetic set may overfit.',
                      'One seed; no production, accuracy, safety, or privacy guarantee.']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'before':before,'after':after,'synthetic_pairs':len(synthetic),'excluded_long_pairs':excluded}),flush=True)


if __name__=='__main__':main()
