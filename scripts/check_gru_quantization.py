"""Compare float and dynamically quantized research GRUs on fixed diagnostics.

No bot integration or action writes. This evaluates a single checkpoint and
threshold, so it is not a comprehensive quantization acceptance test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from compare_feeding_architectures import metrics, predict
from feeding_architecture_models import Classifier
from feeding_domain_model import CLS, SEP, Config, DomainBPE
from feeding_semantic_families import build_cases

ROOT = Path(__file__).resolve().parents[1]


def prepare(rows, tokenizer):
    marker=tokenizer.encode('[target]')
    for row in rows:
        row['tokens']=[CLS]+tokenizer.encode(row['text'])+[SEP]
        if len(row['tokens'])>128:raise ValueError('Input exceeds trained context')
        row['target_mask']=[False]*len(row['tokens'])
        for pos in range(len(row['tokens'])-len(marker)+1):
            if row['tokens'][pos:pos+len(marker)]==marker:
                row['target_mask'][pos:pos+len(marker)]=[True]*len(marker)
        if 'target_present' in row:
            assert any(row['target_mask'])==row['target_present']
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=Classifier(saved['kind'],Config(**saved['config']),pooling=saved.get('pooling','mean'),gru_hidden=saved.get('gru_hidden'))
    model.load_state_dict(saved['state_dict']);model.eval()
    quantized=torch.ao.quantization.quantize_dynamic(model,{torch.nn.GRU,torch.nn.Linear},dtype=torch.qint8)
    tokenizer=DomainBPE.load(ROOT/'cache/feeding_language/ccc_pretrain/tokenizer.json')
    families=prepare(build_cases()['test'],tokenizer)
    panel=prepare([json.loads(s) for s in (ROOT/'cache/feeding_language/june_station_panel.jsonl').read_text(encoding='utf-8').splitlines()],tokenizer)
    results={}
    for label,rows in [('authored_test',families),('june_draft_panel',panel)]:
        fp=predict(model,rows,torch.device('cpu'));qp=predict(quantized,rows,torch.device('cpu'))
        changes=[abs(a-b) for a,b in zip(fp,qp)]
        results[label]={'float_metrics':metrics(rows,fp),'int8_metrics':metrics(rows,qp),
                        'decisions_changed_at_0.5':sum((a>=.5)!=(b>=.5) for a,b in zip(fp,qp)),
                        'mean_absolute_probability_change':sum(changes)/len(changes),'maximum_absolute_probability_change':max(changes)}
    report={'purpose':'Paired float/int8 numerical diagnostic; does not validate a deployment threshold',
            'checkpoint':args.checkpoint.name,'gru_hidden':saved.get('gru_hidden'),'results':results,
            'limits':['One model and one threshold; examples are not all independent.',
                      'June labels are first-pass drafts and oracle station spans are supplied.',
                      'Floating-point embeddings, int8 recurrent and linear weights; no photo/date evaluation.']}
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
