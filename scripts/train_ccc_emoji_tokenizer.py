"""Train a private, train-only byte-BPE plus atomic custom-emoji tokenizer."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from ccc_emoji_tokenizer import CUSTOM, EmojiBPE
from pretrain_ccc_causal import privacy_normalize
from pretrain_feeding_encoder import load

ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--base-vocab-size',type=int,default=1024)
    args=ap.parse_args()
    if not args.output.resolve().is_relative_to((ROOT/'cache/feeding_language').resolve()):
        ap.error('Emoji identity table must remain under ignored research cache')
    inventory=json.loads((args.corpus/'inventory.json').read_text(encoding='utf8'))
    if inventory.get('custom_emoji_mode')!='identity':raise ValueError('Corpus does not preserve custom emoji identities')
    train=load(args.corpus/'train.jsonl')
    if any(r.get('split')!='train' for r in train):raise ValueError('Tokenizer source contains a non-training split')
    tokenizer=EmojiBPE.train((privacy_normalize(r['text']) for r in train),base_vocab_size=args.base_vocab_size)
    args.output.mkdir(parents=True,exist_ok=True)
    tokenizer.save(args.output/'tokenizer.json')
    split_stats={}
    for split in ['train','validation','test']:
        rows=train if split=='train' else load(args.corpus/f'{split}.jsonl')
        counts=Counter()
        unique=set()
        for row in rows:
            matches=[m.group(1) for m in CUSTOM.finditer(row['text'])]
            if matches:counts['messages_with_custom_emoji']+=1
            counts['emoji_occurrences']+=len(matches)
            counts['unknown_occurrences']+=sum(x not in tokenizer.by_id for x in matches)
            unique.update(matches)
        split_stats[split]={**counts,'messages':len(rows),'distinct_custom_emoji_ids':len(unique),
                            'distinct_unseen_ids':len(unique-set(tokenizer.by_id))}
    report={'method':'One token per training-observed custom emoji ID plus explicit unknown; ordinary text uses separate byte-BPE.',
            'ordinary_vocabulary_size':tokenizer.base.vocab_size,'custom_emoji_tokens':len(tokenizer.custom_ids),
            'unknown_tokens':1,'total_vocabulary_size':tokenizer.vocab_size,'split_stats':split_stats,
            'limits':['Emoji identity tokens and tokenizer were fitted on train only.',
                      'Unknown-emoji token is not intentionally exercised during this tokenizer training.',
                      'Unicode emoji remain on byte-BPE, not yet grapheme-atomic.',
                      'A real Discord sender must validate emoji availability, permissions, and rendering separately.',
                      'No model trained or evaluated with this tokenizer by this script.']}
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
