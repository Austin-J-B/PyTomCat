"""Bounded GET-only retrieval of captions for selected cat-photo messages.

Uses existing bot access without connecting a bot, sending messages, marking
read state, or changing production. Credentials are never printed. Raw text
stays in ignored research cache; only photo-related messages are requested.
"""
from __future__ import annotations

import argparse
from collections import defaultdict,Counter
import csv
import json
import os
from pathlib import Path
import re
import time

from dotenv import dotenv_values
import requests


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-messages',type=int,default=1400)
    args=parser.parse_args()
    if not 1<=args.max_messages<=1500:raise SystemExit('Bounded export must request at most 1500 photo messages')
    plan=json.loads(args.plan.read_text());snapshot=Path(plan['snapshot_directory'])
    with(snapshot/'TomCatBot Pics.csv').open(encoding='utf-8-sig',newline='')as stream:rows=list(csv.DictReader(stream))
    requested={int(x['serial'])for x in plan['photos']}
    messages=defaultdict(list)
    for row in rows:
        sn=int(re.sub(r'\D','',row.get('Serial Number',''))or'0')
        channel=str(row.get('Channel',''));mid=str(row.get('Message ID',''))
        if sn in requested and channel.isdigit()and mid.isdigit():messages[(channel,mid)].append(sn)
    if len(messages)>args.max_messages:raise SystemExit('Plan exceeds message bound; choose a narrower plan')
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/'captions.json'
    records=json.loads(path.read_text())if path.exists()else{}
    env={**dotenv_values(Path(__file__).resolve().parents[1]/'.env'),**os.environ}
    token=env.get('DISCORD_TOKEN','')
    if not token:raise SystemExit('Existing read credential is unavailable')
    session=requests.Session();session.headers.update({'Authorization':'Bot '+token,'User-Agent':'PyTomCatLocationResearch/1.0'})
    counts=Counter();started=time.monotonic()
    for (channel,mid),serials in sorted(messages.items()):
        if mid in records:continue
        for attempt in range(4):
            response=session.get(f'https://discord.com/api/v10/channels/{channel}/messages/{mid}',timeout=20)
            if response.status_code==429:
                delay=float(response.json().get('retry_after',1))
                if delay>30:raise SystemExit('Read export paused by rate limit; cached progress preserved')
                time.sleep(max(delay,.1));continue
            break
        if response.status_code in [401,403]:raise SystemExit(f'Read access returned HTTP {response.status_code}; stopped')
        row={'serials':sorted(set(serials)),'read_status':response.status_code}
        if response.status_code==200:
            data=response.json();text=str(data.get('content',''))
            text=re.sub(r'<@!?\d+>','[PERSON]',text);text=re.sub(r'<@&\d+>','[ROLE]',text)
            text=re.sub(r'https?://\S+','[URL]',text)
            row.update(caption=text,timestamp=data.get('timestamp'),edited_timestamp=data.get('edited_timestamp'),
                       attachments=len(data.get('attachments',[])),reply_to_id=(data.get('message_reference')or{}).get('message_id'))
        elif response.status_code!=404:raise SystemExit(f'Read export returned HTTP {response.status_code}; cached progress preserved')
        records[mid]=row;counts[str(response.status_code)]+=1
        path.write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf-8')
        if len(records)%50==0:print(f'Cached {len(records)}/{len(messages)} selected photo captions ({time.monotonic()-started:.0f}s)',flush=True)
        remaining=int(response.headers.get('X-RateLimit-Remaining','2'))
        delay=float(response.headers.get('X-RateLimit-Reset-After','0'))if remaining<=1 else .04
        time.sleep(min(max(delay,.04),15))
    summary=dict(selected_photo_messages=len(messages),cached_messages=len(records),new_status_counts=dict(counts),
                 nonempty_captions=sum(bool(x.get('caption','').strip())for x in records.values()),
                 limits='Only selected photo messages were read. Captions require evidence review; they are not automatic location labels.')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
