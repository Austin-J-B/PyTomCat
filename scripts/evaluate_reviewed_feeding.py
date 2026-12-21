"""Evaluate research classifiers on a local, source-validated draft panel.

Agent labels are not human-adjudicated gold. Entity spans are oracle inputs;
dates, edits, photo interpretation, and actual checklist writes are excluded.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import torch

from compare_feeding_architectures import metrics,predict
from feeding_architecture_models import Classifier
from feeding_domain_model import CLS,SEP,Config,DomainBPE,clean
from feeding_semantic_families import build_cases

ROOT=Path(__file__).resolve().parents[1]


def normalized(text):return re.sub(r'\s+',' ',clean(text)).strip()


def prepare(rows,tokenizer):
    marker=tokenizer.encode('[target]');ready=[];abstained=[]
    for row in rows:
        tokens=[CLS]+tokenizer.encode(row['text'])+[SEP]
        if len(tokens)>128:
            abstained.append(row);continue
        target_mask=[False]*len(tokens)
        for start in range(len(tokens)-len(marker)+1):
            if tokens[start:start+len(marker)]==marker:target_mask[start:start+len(marker)]=[True]*len(marker)
        if not any(target_mask):raise ValueError('No target marker in an evaluated example')
        ready.append({**row,'tokens':tokens,'target_mask':target_mask})
    return ready,abstained


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--runs',nargs='+',type=Path,required=True)
    parser.add_argument('--train-panel',type=Path,nargs='*',default=[])
    parser.add_argument('--threshold',type=float,default=.5)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not 0<=args.threshold<=1:parser.error('Threshold must be between zero and one')
    torch.set_num_threads(1)
    tokenizer=DomainBPE.load(ROOT/'cache/feeding_language/ccc_pretrain/tokenizer.json')
    rows=[json.loads(s) for s in args.panel.read_text(encoding='utf-8').splitlines()]
    ready,abstained=prepare(rows,tokenizer)
    if not ready:raise ValueError('No panel examples fit the trained input length')
    seen={normalized(r['text']) for r in build_cases()['train']}
    for path in args.train_panel:
        seen.update(normalized(json.loads(line)['text']) for line in path.read_text(encoding='utf-8').splitlines())
    results=[]
    for run in args.runs:
        experiment=json.loads((run/'report.json').read_text())
        for item in experiment['results']:
            path=run/f"{item['kind']}_{item['seed']}.pt"
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            model=Classifier(checkpoint['kind'],Config(**checkpoint['config']),pooling=checkpoint.get('pooling','mean'),gru_hidden=checkpoint.get('gru_hidden'))
            model.load_state_dict(checkpoint['state_dict'])
            probabilities=predict(model,ready,torch.device('cpu'))
            novel=[(r,p) for r,p in zip(ready,probabilities) if normalized(r['text']) not in seen]
            per_selection={}
            for selection in sorted({r.get('selection','unspecified') for r in ready}):
                subset=[(r,p) for r,p in zip(ready,probabilities) if r.get('selection','unspecified')==selection]
                per_selection[selection]=metrics([r for r,p in subset],[p for r,p in subset],args.threshold)
            errors=[{'message_id':r['message_id'],'station':r['station'],'expected':r['completed'],'p':p}
                    for r,p in zip(ready,probabilities) if (p>=args.threshold)!=r['completed']]
            results.append({'run':run.name,'kind':item['kind'],'seed':item['seed'],
                            'gru_hidden':checkpoint.get('gru_hidden'),'metrics':metrics(ready,probabilities,args.threshold),
                            'novel_marked_text_metrics':metrics([r for r,p in novel],[p for r,p in novel],args.threshold) if novel else None,
                            'by_selection':per_selection,'errors':errors})
    report={'panel':args.panel.name,'total_decisions':len(rows),'covered_decisions':len(ready),
            'abstained_over_128':len(abstained),'abstained_positive':sum(x['completed'] for x in abstained),
            'unique_messages':len({r['message_id'] for r in rows}),
            'selection_counts':dict(Counter(r.get('selection','unspecified') for r in rows)),
            'review_status':'Agent-reviewed drafts; semantic correctness not independently adjudicated',
            'limits':['Oracle station spans; no entity extraction, dates, photo content, edits, or state writes.',
                      'Text-novelty filtering removes only exact normalized matches; paraphrases may overlap.',
                      'Enriched samples and filtered decisions do not estimate full-channel false-positive rates.',
                      'Model threshold was fixed in advance; no probability calibration is implied.'],
            'results':results}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
    for item in results:
        print(json.dumps({k:v for k,v in item.items() if k not in ('errors','by_selection')}))


if __name__=='__main__':main()
