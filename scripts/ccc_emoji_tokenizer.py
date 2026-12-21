"""Research tokenizer with atomic identities for Discord custom emoji.

Custom identities are discovered only from training text. The special-token
table and reconstructed corpus remain in ignored local research storage.
Unicode emoji remain on the ordinary byte-BPE path in this prototype.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

from feeding_domain_model import BASE_VOCAB, DomainBPE

CUSTOM=re.compile(r'\[CUSTOM_EMOJI_([0-9]+|UNKNOWN)\]',re.IGNORECASE)
UNKNOWN='[custom_emoji_unknown]'


class EmojiBPE:
    def __init__(self,base,custom_ids):
        self.base=base
        custom_ids=tuple(custom_ids)
        if any(not isinstance(x,str) or not x.isascii() or not x.isdecimal() for x in custom_ids):
            raise ValueError('Custom emoji identities must be decimal strings')
        self.custom_ids=tuple(sorted(set(custom_ids),key=lambda x:(len(x),x)))
        self.unknown_id=base.vocab_size
        self.by_id={x:self.unknown_id+1+i for i,x in enumerate(self.custom_ids)}
        self.by_token={v:k for k,v in self.by_id.items()}

    @property
    def vocab_size(self):return self.base.vocab_size+1+len(self.custom_ids)

    @classmethod
    def train(cls,texts,base_vocab_size=1024):
        texts=list(texts)
        custom_ids={m.group(1) for t in texts for m in CUSTOM.finditer(t) if m.group(1).isdecimal()}
        if base_vocab_size<BASE_VOCAB:
            raise ValueError('Ordinary vocabulary must support byte fallback')
        # Do not spend ordinary BPE merges on numeric custom-emoji IDs.
        base=DomainBPE.train([CUSTOM.sub(' ',t) for t in texts],vocab_size=base_vocab_size)
        return cls(base,custom_ids)

    def encode(self,text):
        tokens=[];start=0
        for match in CUSTOM.finditer(text):
            tokens.extend(self.base.encode(text[start:match.start()]))
            tokens.append(self.by_id.get(match.group(1),self.unknown_id))
            start=match.end()
        tokens.extend(self.base.encode(text[start:]))
        return tokens

    def decode(self,tokens):
        pieces=[];ordinary=[]
        def flush():
            if ordinary:
                pieces.append(self.base.decode(ordinary));ordinary.clear()
        for token in tokens:
            if token==self.unknown_id or token in self.by_token:
                flush()
                pieces.append(UNKNOWN if token==self.unknown_id else '[custom_emoji_'+self.by_token[token]+']')
            else:ordinary.append(token)
        flush()
        return ''.join(pieces)

    def save(self,path:Path):
        path.write_text(json.dumps({'kind':'ccc_custom_emoji_bpe_v1','normalization':'NFKC, casefold, curly apostrophe fold',
                                    'merges':self.base.merges,'custom_ids':self.custom_ids})+'\n',encoding='utf8')

    @classmethod
    def load(cls,path:Path):
        obj=json.loads(path.read_text(encoding='utf8'))
        if obj.get('kind')!='ccc_custom_emoji_bpe_v1':raise ValueError('Not a custom emoji tokenizer')
        return cls(DomainBPE(obj['merges']),obj['custom_ids'])


def load_tokenizer(path:Path):
    obj=json.loads(path.read_text(encoding='utf8'))
    kind=obj.get('kind')
    if kind=='ccc_custom_emoji_bpe_v1':return EmojiBPE(DomainBPE(obj['merges']),obj['custom_ids'])
    if kind is not None:raise ValueError('Unknown tokenizer format')
    return DomainBPE(obj['merges'])
