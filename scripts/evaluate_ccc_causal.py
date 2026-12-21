"""Compare frozen CCC causal LMs on the separate July-August corpus split.

Reports aggregate next-token losses only. Context is weak channel/day adjacency,
not verified dialogue. No network or bot state access.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import random
import re
from zoneinfo import ZoneInfo

import torch

from ccc_emoji_tokenizer import EmojiBPE, load_tokenizer
from pretrain_ccc_causal import CausalConfig, CausalLM, comparison_text, evaluate, make_examples, unigram_baseline
from pretrain_feeding_encoder import load

ROOT=Path(__file__).resolve().parents[1]


def scrub_recent(text, preserve_custom=False):
    text=re.sub(r'<@!?[0-9]+>','[PERSON]',text)
    if preserve_custom:
        text=re.sub(r'<a?:[^:>]+:([0-9]+)>',lambda m:'[CUSTOM_EMOJI_'+m[1]+']',text)
    else:
        text=re.sub(r'<a?:[^:>]+:[0-9]+>','[EMOJI]',text)
    text=re.sub(r'https?://\S+','[URL]',text)
    return re.sub(r'\b[^\s@]+@[^\s@]+\.[^\s@]+\b','[EMAIL]',text)


def recent_rows(events, earlier, preserve_custom=False):
    """Build conservative recent sequences without treating neighbors as replies."""
    ordered=[]
    for event in events:
        if event.get('channel')!='feeding-team' or not event.get('ts'):continue
        timestamp=datetime.fromisoformat(event['ts'].replace('Z','+00:00'))
        if timestamp.tzinfo is None:raise ValueError('Recent export timestamp lacks timezone')
        ordered.append((timestamp,event))
    ordered.sort(key=lambda pair:pair[0])
    rows=[];history=[];removed=0
    for timestamp,event in ordered:
        day=timestamp.astimezone(ZoneInfo('America/Chicago')).date().isoformat()
        # Keep only consecutive close-in-time messages in the same Central day.
        if history and (timestamp-history[-1][0]>timedelta(minutes=30) or history[-1][1]!=day):history=[]
        mid=str(event['id'])
        text=scrub_recent(event.get('content') or '',preserve_custom)
        if not event.get('author_bot') and text.strip():
            if comparison_text(text) in earlier:removed+=1
            else:rows.append({'id':mid,'split':'recent','channel':'feeding-team','day':day,
                              'text':text,'context_ids':[old[2] for old in history[-3:]]})
        # Bots, empty messages, and excluded duplicates still break a context
        # chain: their IDs will not exist among the eligible rows.
        history.append((timestamp,day,mid))
    return rows,{'source_events':len(events),'feeding_events_with_timestamps':len(ordered),
                 'removed_exact_earlier_period_text':removed,'eligible_human_nonempty_messages':len(rows),
                 'context_policy':'same channel and Central day, consecutive gaps at most 30 minutes; not verified replies'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs',nargs='+',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--corpus',type=Path,default=ROOT/'cache/feeding_language/ccc_corpus')
    ap.add_argument('--tokenizer',type=Path,default=ROOT/'cache/feeding_language/ccc_pretrain/tokenizer.json')
    ap.add_argument('--limit',type=int,default=1024)
    ap.add_argument('--recent-events',type=Path,help='Optional separate bounded feeding-channel export')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=ap.parse_args()
    if args.limit<1:ap.error('Limit must be positive')
    torch.set_num_threads(2)
    tokenizer=load_tokenizer(args.tokenizer)
    train=load(args.corpus/'train.jsonl');validation=load(args.corpus/'validation.jsonl');test=load(args.corpus/'test.jsonl')
    train_hash={comparison_text(r['text']) for r in train}
    earlier=train_hash|{comparison_text(r['text']) for r in validation}
    before=len(test)
    test=[r for r in test if comparison_text(r['text']) not in earlier]
    examples,excluded=make_examples(test,tokenizer)
    contextual=[e for e in examples if e['has_context']]
    selected=random.Random(773).sample(contextual,min(args.limit,len(contextual)))
    if not selected:raise ValueError('No held-out contextual targets')
    recent_selected=[];recent_info=None
    if args.recent_events:
        recent, recent_info=recent_rows(load(args.recent_events),earlier|{comparison_text(r['text']) for r in test},isinstance(tokenizer,EmojiBPE))
        recent_examples,recent_excluded=make_examples(recent,tokenizer)
        recent_contextual=[e for e in recent_examples if e['has_context']]
        recent_selected=random.Random(774).sample(recent_contextual,min(args.limit,len(recent_contextual)))
        recent_info.update({'target_exclusions':recent_excluded,'eligible_contextual_examples':len(recent_contextual),
                            'selected_examples':len(recent_selected),'sample_seed':774})
    results=[]
    for run in args.runs:
        provenance=json.loads((run/'report.json').read_text(encoding='utf8'))
        if provenance['tokenizer_sha256']!=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest():
            raise ValueError('Model and evaluator tokenizer do not match')
        ckpt=torch.load(run/'model.pt',map_location='cpu',weights_only=True)
        if ckpt['step']!=provenance['best_step']:raise ValueError('Checkpoint does not match validation selection')
        model=CausalLM(CausalConfig(**ckpt['config'])).to(args.device).eval()
        model.load_state_dict(ckpt['state_dict'])
        months=sorted({e['day'][:7] for e in selected})
        result={'run':run.name,'checkpoint_step':ckpt['step'],
                'with_nearby_context':evaluate(model,selected,args.device,True),
                'same_targets_without_context':evaluate(model,selected,args.device,False),
                'by_month':{month:evaluate(model,[e for e in selected if e['day'].startswith(month)],args.device,True) for month in months},
                'by_month_without_context':{month:evaluate(model,[e for e in selected if e['day'].startswith(month)],args.device,False) for month in months}}
        if recent_selected:
            result['recent_feeding']={'with_nearby_context':evaluate(model,recent_selected,args.device,True),
                                      'same_targets_without_context':evaluate(model,recent_selected,args.device,False),
                                      'by_month':{month:evaluate(model,[e for e in recent_selected if e['day'].startswith(month)],args.device,True)
                                                  for month in sorted({e['day'][:7] for e in recent_selected})},
                                      'by_month_without_context':{month:evaluate(model,[e for e in recent_selected if e['day'].startswith(month)],args.device,False)
                                                  for month in sorted({e['day'][:7] for e in recent_selected})}}
        results.append(result)
    train_examples,_=make_examples(train,tokenizer)
    report={'purpose':'Frozen exploratory CCC next-token models on distinct July-August targets, not task or dialogue accuracy',
            'test_original_messages':before,'test_after_exact_normalized_filter':len(test),
            'removed_train_or_validation_normalized_overlap':before-len(test),'target_exclusions':excluded,
            'eligible_contextual_examples':len(contextual),'selected_examples':len(selected),'sample_seed':773,
            'unigram_baseline':unigram_baseline(train_examples,selected,tokenizer.vocab_size),'results':results,
            'recent_feeding_export':recent_info,
            'recent_unigram_baseline':unigram_baseline(train_examples,recent_selected,tokenizer.vocab_size) if recent_selected else None,
            'limits':['Historical neighbors lack elapsed-time evidence; neither sample establishes reply structure.',
                      'Exact filtering does not prevent semantic or near-duplicate overlap.',
                      'Sample includes only text with available nearby context and targets fitting the 128-token window.',
                      'Recent feeding-only export has different coverage and context filters than historical CCC data.',
                      'One seed per run; no quality, factuality, safety, memorization, or production measurement.']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
