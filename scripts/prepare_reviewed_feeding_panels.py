"""Validate local, agent-reviewed station labels against their source messages.

Outputs remain in ignored cache. A valid span is not verification that the
semantic label is correct; these records still require independent adjudication.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def position_for_marked(original,marked,span):
    if not isinstance(original,str) or not isinstance(marked,str) or marked.count('[target]')!=1:
        return None
    if isinstance(span,dict) and set(span)=={'start','end'}:
        span=[span['start'],span['end']]
    if isinstance(span,list) and len(span)==2 and all(type(i) is int for i in span):
        start,end=span
        if 0<=start<end<=len(original) and marked==original[:start]+'[target]'+original[end:]:return [start,end]
        return None
    if isinstance(span,str) and span:
        positions=[];start=0
        while True:
            at=original.find(span,start)
            if at<0:break
            if marked==original[:at]+'[target]'+original[at+len(span):]:positions.append([at,at+len(span)])
            start=at+1
        return positions[0] if len(positions)==1 else None
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',type=Path,nargs='+',required=True)
    parser.add_argument('--source',choices=['ccc','recent'],required=True)
    parser.add_argument('--split',choices=['train','validation','recent_test'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if (args.source=='recent')!=(args.split=='recent_test'):parser.error('Source and split do not agree')
    source_path=ROOT/('cache/feeding_language/ccc_corpus/messages.jsonl' if args.source=='ccc' else 'cache/feeding_language/recent_history/events.jsonl')
    labels=[]
    for path in args.labels:
        labels.extend(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip())
    ids={str(x.get('message_id','')) for x in labels}
    sources={}
    with source_path.open(encoding='utf-8') as handle:
        for line in handle:
            row=json.loads(line)
            if str(row.get('id')) in ids:sources[str(row['id'])]=row
    clean=[];rejected=[];seen={}
    for lab in labels:
        mid=str(lab.get('message_id',''));src=sources.get(mid)
        station=lab.get('station') or lab.get('canonical_station')
        marked=lab.get('text') or lab.get('source_text_marked')
        reason=None
        if not src:reason='source_missing'
        elif args.source=='ccc' and (src.get('split')!=args.split or src.get('channel')!='feeding-team'):reason='source_scope_mismatch'
        elif args.source=='recent' and (src.get('author_bot') or src.get('channel')!='feeding-team'):reason='source_scope_mismatch'
        elif lab.get('split')!=args.split or lab.get('review_status')!='luna_agent_draft':reason='review_scope_mismatch'
        elif lab.get('human_adjudication_required') is not True or type(lab.get('completed')) is not bool:reason='label_schema'
        elif not isinstance(station,str) or not station.strip():reason='station_missing'
        if reason:
            rejected.append({'message_id':mid,'reason':reason});continue
        original=src.get('text','') if args.source=='ccc' else src.get('content','')
        span=position_for_marked(original,marked,lab.get('target_span'))
        if span is None:
            rejected.append({'message_id':mid,'reason':'target_span_mismatch'});continue
        key=(mid,span[0],span[1]);previous=seen.get(key)
        if previous is not None:
            if previous!=lab['completed']:raise ValueError('Conflicting labels for the same message and target span')
            rejected.append({'message_id':mid,'reason':'duplicate_decision'});continue
        seen[key]=lab['completed']
        clean.append({'message_id':mid,'split':args.split,'text':marked,'source_text':original,
                      'station':station,'target_span':span,'completed':lab['completed'],'target_present':True,
                      'attachments':src.get('attachments'),'timestamp':src.get('ts'),
                      'image_attachment_count':src.get('image_attachment_count') if args.source=='recent' else None,
                      'pretrain_eligible':src.get('pretrain_eligible') if args.source=='ccc' else None,
                      'duplicate_of':src.get('duplicate_of') if args.source=='ccc' else None,
                      'selection':lab.get('selection',lab.get('sampling','unspecified')),
                      'review_status':'luna_agent_draft','human_adjudication_required':True})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in clean),encoding='utf-8')
    report={'source':args.source,'split':args.split,'input_decisions':len(labels),'accepted_decisions':len(clean),
            'accepted_messages':len({r['message_id'] for r in clean}),'positive':sum(r['completed'] for r in clean),
            'negative':sum(not r['completed'] for r in clean),'rejected':dict(Counter(x['reason'] for x in rejected)),
            'review_status':'Agent drafts, not human-adjudicated gold',
            'limits':['Source/span validation does not independently verify semantic labels.',
                      'No dates, photo content, or context-only decisions are established.']}
    args.output.with_suffix('.summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    args.output.with_suffix('.rejections.json').write_text(json.dumps(rejected,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
