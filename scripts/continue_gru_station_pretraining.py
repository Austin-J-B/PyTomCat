"""Matched raw/marked CCC pretraining continuation from the same GRU checkpoint.

This is unlabelled masked-token training. Alias matches select/mark context;
they do not assert that anyone fed a station and never become action labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import torch
from torch.nn import functional as F

from feeding_domain_model import CLS, SEP, DomainBPE
from pretrain_feeding_encoder import chunks, corrupt, evaluate, load, tensor_batch
from pretrain_feeding_gru import RecurrentMLM

ROOT=Path(__file__).resolve().parents[1]
# Conservative explicit names: used only to construct unlabelled context markers.
ALIASES=[
    ('Microwave',r'microwave|mikey|mike|micro|michael'),
    ('Lot 50',r'lot\s*50|l50'),
    ('West Hall',r'west\s+hall'),
    ('Maintenance',r'maintenance|maint'),
    ('Snickers',r'snickers|snicks'),
    ('The Greens',r'the\s+greens|greens|grinks'),
    ('HOP',r'hops?|heights\s+on\s+pecan'),
    ('Business',r'business|coba'),
    ('Fine Arts',r'fine\s+arts'),
    ('Arbor Oaks',r'arbor\s+oaks')]
PATTERN=re.compile(r'(?<!\w)('+'|'.join('(?P<S'+str(i)+'>'+p+')' for i,(_,p) in enumerate(ALIASES))+r')(?!\w)',re.I)


def mark_stations(text):
    found=list(PATTERN.finditer(text))
    if not found:return None
    def label(match):
        return next(ALIASES[i][0] for i in range(len(ALIASES)) if match.group('S'+str(i)) is not None)
    target=label(found[0])
    return PATTERN.sub(lambda m:'[target]' if label(m)==target else '[other]',text)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['raw','marked'],required=True)
    parser.add_argument('--steps',type=int,default=1500)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--corpus',type=Path,default=ROOT/'cache/feeding_language/ccc_corpus')
    parser.add_argument('--tokenizer',type=Path,default=ROOT/'cache/feeding_language/ccc_pretrain/tokenizer.json')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'cache/feeding_language/gru_997k_pretrain/encoder.pt')
    args=parser.parse_args()
    if args.steps<1:parser.error('steps must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(314);torch.set_num_threads(2)
    chooser=random.Random(314);masks=torch.Generator().manual_seed(159)
    tokenizer=DomainBPE.load(args.tokenizer)
    rows=load(args.corpus/'train.jsonl')
    validation=random.Random(771).sample(load(args.corpus/'validation.jsonl'),1024)
    assert not {r['text_sha256'] for r in rows}&{r['text_sha256'] for r in validation}
    broad=chunks(rows,tokenizer,128);val=chunks(validation,tokenizer,128)
    targeted=[]
    for row in rows:
        if row.get('channel')!='feeding-team':continue
        marked=mark_stations(row['text'])
        if marked is None:continue
        raw_tokens=[CLS]+tokenizer.encode(row['text'])+[SEP]
        marked_tokens=[CLS]+tokenizer.encode(marked)+[SEP]
        if max(len(raw_tokens),len(marked_tokens))<=128:targeted.append((raw_tokens,marked_tokens))
    if not targeted:raise ValueError('No train-only feeding messages with explicit aliases found')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if checkpoint['width']!=192 or checkpoint['gru_hidden']!=153 or checkpoint['vocab_size']!=tokenizer.vocab_size:
        raise ValueError('Checkpoint architecture/tokenizer dimensions differ')
    source_report=json.loads((args.checkpoint.parent/'report.json').read_text())
    tokenizer_hash=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    if source_report['tokenizer_sha256']!=tokenizer_hash:raise ValueError('Tokenizer mismatch')
    train_hash=hashlib.sha256((args.corpus/'train.jsonl').read_bytes()).hexdigest()
    if source_report['train_file_sha256']!=train_hash:raise ValueError('Continuation corpus differs from source pretraining corpus')
    model=RecurrentMLM(tokenizer.vocab_size,gru_hidden=153)
    model.load_state_dict(checkpoint['state_dict']);model.to('cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    initial=evaluate(model,val,torch.device('cuda'));trace=[];clock=time.perf_counter();special_draws=0
    print(json.dumps({'mode':args.mode,'targetable_train_messages':len(targeted),'initial_validation':initial}),flush=True)
    for step in range(1,args.steps+1):
        model.train();sequences=[]
        for _ in range(32):
            if chooser.random()<.3:
                raw,marked=chooser.choice(targeted);sequences.append(marked if args.mode=='marked' else raw);special_draws+=1
            else:sequences.append(chooser.choice(broad))
        ids=tensor_batch(sequences,'cpu');noisy,labels=corrupt(ids,tokenizer.vocab_size,masks)
        noisy,labels=noisy.to('cuda'),labels.to('cuda')
        lr=3e-4*min(step/40,1)*(.1+.9*.5*(1+math.cos(math.pi*step/args.steps)))
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model.mlm(noisy).flatten(0,1),labels.flatten())
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite continuation loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        if step%500==0 or step==args.steps:
            v=evaluate(model,val,torch.device('cuda'));item={'continuation_step':step,'validation':v,'seconds':time.perf_counter()-clock}
            trace.append(item);print(json.dumps(item),flush=True)
    # Final step is preselected for both arms, avoiding evaluation-dependent selection.
    selected_step=(checkpoint.get('training_step') or 0)+args.steps
    torch.save(model.checkpoint(selected_step),args.output/'encoder_final.pt')
    report={'mode':args.mode,'purpose':'Compare raw versus station-marked unlabelled continuation; no supervised or action labels',
            'training_step':selected_step,'continuation_steps':args.steps,'source_training_step':checkpoint.get('training_step'),
            'source_checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            'tokenizer_sha256':tokenizer_hash,'train_file_sha256':train_hash,
            'seed':314,'batch_size':32,'targetable_train_messages':len(targeted),'targetable_draw_fraction':.3,
            'special_draws':special_draws,'initial_validation':initial,'trace':trace,'test_loaded':False,
            'selection':'Final step preselected for both arms',
            'limits':['Exact alias matching is imperfect and supplies no ground-truth feeding labels.',
                      'The control and marked arms sample the same source messages but tokenization and mask draws can differ.',
                      'Both continuations restart the optimizer; only one pretraining seed is tested.',
                      'Validation loss uses unmarked text and is not downstream task accuracy.']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
