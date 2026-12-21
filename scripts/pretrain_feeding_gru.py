"""Recurrent CCC masked-token pretraining; no supervised labels or bot writes.

Embedding/GRU initialization matches the random classifier. The auxiliary MLM
decoder is discarded when transferring to the station classifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from feeding_architecture_models import Classifier
from feeding_domain_model import PAD, Config, DomainBPE
from pretrain_feeding_encoder import chunks, corrupt, evaluate, load, tensor_batch, unigram_baseline

ROOT = Path(__file__).resolve().parents[1]


class RecurrentMLM(nn.Module):
    def __init__(self, vocab_size=1024, width=192, gru_hidden=96):
        super().__init__()
        backbone = Classifier("bigru", Config(vocab_size=vocab_size,width=width),gru_hidden=gru_hidden,pooling="target")
        self.embedding, self.rnn = backbone.embedding, backbone.rnn
        self.decoder = nn.Linear(2*gru_hidden,vocab_size)
        self.cfg = SimpleNamespace(vocab_size=vocab_size)
        self.width, self.gru_hidden = width, gru_hidden

    def mlm(self, ids):
        valid = ids.ne(PAD)
        x = self.embedding(ids)
        packed = pack_padded_sequence(x,valid.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        x,_ = self.rnn(packed)
        x,_ = pad_packed_sequence(x,batch_first=True,total_length=ids.shape[1])
        return self.decoder(x)

    def checkpoint(self, step=None):
        return {"width":self.width,"gru_hidden":self.gru_hidden,"vocab_size":self.cfg.vocab_size,
                "training_step":step,
                "state_dict":{k:v.detach().cpu().clone() for k,v in self.state_dict().items()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus",type=Path,default=ROOT/'cache/feeding_language/ccc_corpus')
    parser.add_argument("--tokenizer",type=Path,default=ROOT/'cache/feeding_language/ccc_pretrain/tokenizer.json')
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--gru-hidden",type=int,default=96)
    parser.add_argument("--steps",type=int,default=3000)
    parser.add_argument("--milestone",type=int,default=3000,help="Save this matched-compute checkpoint in a longer run")
    args=parser.parse_args()
    if args.steps<1 or args.gru_hidden<1:parser.error('Steps and hidden width must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);torch.set_num_threads(2)
    rng=random.Random(42);gen=torch.Generator().manual_seed(123)
    tokenizer=DomainBPE.load(args.tokenizer)
    train_rows=load(args.corpus/'train.jsonl');validation_rows=load(args.corpus/'validation.jsonl')
    validation_rows=random.Random(771).sample(validation_rows,min(1024,len(validation_rows)))
    assert not {r['text_sha256'] for r in train_rows}&{r['text_sha256'] for r in validation_rows}
    train=chunks(train_rows,tokenizer,128);val=chunks(validation_rows,tokenizer,128)
    model=RecurrentMLM(tokenizer.vocab_size,gru_hidden=args.gru_hidden).to('cuda')
    device=torch.device('cuda')
    initial=evaluate(model,val,device)
    print(json.dumps({'stage':'initial','gru_hidden':args.gru_hidden,'validation':initial}),flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    best=float('inf');best_step=None;trace=[];clock=time.perf_counter()
    for step in range(1,args.steps+1):
        model.train()
        ids=tensor_batch(rng.choices(train,k=32),'cpu')
        noisy,labels=corrupt(ids,tokenizer.vocab_size,gen)
        noisy,labels=noisy.to(device),labels.to(device)
        # A fixed 3000-step schedule for the first block makes 3000-step prefixes
        # match across model sizes and run durations. Later blocks restart it.
        phase=(step-1)%3000+1
        lr=3e-4*min(phase/40,1)*(.1+.9*.5*(1+math.cos(math.pi*phase/3000)))
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        logits=model.mlm(noisy)
        loss=F.cross_entropy(logits.flatten(0,1),labels.flatten())
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite recurrent MLM loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        if step%250==0 or step==args.steps:
            validation=evaluate(model,val,device)
            item={'step':step,'train_batch_loss':loss.item(),'validation':validation,'seconds':time.perf_counter()-clock}
            trace.append(item);print(json.dumps(item),flush=True)
            if validation['masked_token_cross_entropy']<best:
                best=validation['masked_token_cross_entropy']
                best_step=step
                torch.save(model.checkpoint(step),args.output/'encoder.pt')
            if step==args.milestone:
                torch.save(model.checkpoint(step),args.output/f'encoder_step{step}.pt')
                selected=torch.load(args.output/'encoder.pt',map_location='cpu',weights_only=True)
                torch.save(selected,args.output/f'encoder_best_step{step}.pt')
    report={'purpose':'Recurrent domain MLM pilot, not action parsing accuracy','gru_hidden':args.gru_hidden,
            'width':192,'layers':2,'bidirectional':True,'vocab_size':tokenizer.vocab_size,
            'pretraining_parameters_including_discarded_decoder':sum(p.numel() for p in model.parameters()),
            'initial_validation':initial,'trace':trace,'seed':42,'batch_size':32,'steps':args.steps,
            'best_step':best_step,
            'train_unique_messages':len(train_rows),'validation_messages':len(validation_rows),'test_loaded':False,
            'train_file_sha256':hashlib.sha256((args.corpus/'train.jsonl').read_bytes()).hexdigest(),
            'tokenizer_sha256':hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
            'unigram_validation':unigram_baseline(train,val,tokenizer.vocab_size),
            'checkpoint_bytes':(args.output/'encoder.pt').stat().st_size,
            'limits':['The auxiliary MLM decoder is not copied into the deployed classifier.',
                      'One pretraining seed; repeated validation selection is not blind testing.',
                      'Longer runs repeat the same data and restart the schedule after 3000 steps.',
                      'Masked-token loss is not evidence of feeding accuracy.']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
