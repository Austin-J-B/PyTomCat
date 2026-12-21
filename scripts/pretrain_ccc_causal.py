"""Local-only next-token CCC research pilot; no Discord access or bot writes.

Train on chronological, deduplicated split files. Context uses only preceding
same-day/channel records present in the same split, not confirmed replies.
Checkpoints and generated content must remain in ignored local cache.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import torch
from torch import nn
from torch.nn import functional as F

from feeding_domain_model import CLS, PAD, SEP, clean
from ccc_emoji_tokenizer import EmojiBPE,load_tokenizer
from pretrain_feeding_encoder import load, tensor_batch

ROOT = Path(__file__).resolve().parents[1]


def privacy_normalize(text):
    # The original corpus replaced mentions with stable pseudonyms; generation
    # does not need the pseudonym and should not learn cross-message identity.
    return re.sub(r'\[PERSON_[0-9a-f]+\]', '[PERSON]', text, flags=re.I)


def comparison_text(text):
    return ' '.join(clean(privacy_normalize(text)).split())


def make_examples(rows, tokenizer, length=128, context_messages=3):
    """Use only contiguous available predecessors; never import other splits."""
    by_id = {row['id']: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate message identifiers in split')
    examples, excluded = [], Counter()
    for row in rows:
        target = tokenizer.encode(privacy_normalize(row['text']))
        if not target:
            excluded['empty'] += 1
            continue
        # Keep every target token and its end marker, plus CLS and boundary.
        if len(target) + 3 > length:
            excluded['long_target'] += 1
            continue
        prior = []
        for mid in reversed(row.get('context_ids', [])[-context_messages:]):
            previous = by_id.get(mid)
            if (previous is None or previous['split'] != row['split'] or
                    previous['channel'] != row['channel'] or previous['day'] != row['day']):
                break
            prior.append(tokenizer.encode(privacy_normalize(previous['text'])))
        prior.reverse()
        budget = length - len(target) - 3
        context = []
        for tokens in prior:
            if tokens:
                context.extend(tokens + [SEP])
        # Left truncation leaves the most recent context; target is never cut.
        context = context[-budget:] if budget else []
        examples.append({'context': context, 'target': target + [SEP], 'day':row['day'], 'channel':row['channel'],
                         'has_custom_emoji_target':isinstance(tokenizer,EmojiBPE) and any(t in tokenizer.by_token for t in target),
                         'has_context': bool(context)})
    return examples, dict(excluded)


def sequence(example, use_context=True):
    context = example['context'] if use_context else []
    prefix = [CLS] + context + [SEP]
    tokens = prefix + example['target']
    # Output at position i predicts tokens[i+1]; score the target only.
    labels = [-100] * (len(prefix)-1) + example['target']
    return tokens[:-1], labels


def batch(examples, device, use_context=True):
    pairs = [sequence(example, use_context) for example in examples]
    ids = tensor_batch([p[0] for p in pairs], device)
    labels = torch.full(ids.shape, -100, dtype=torch.long, device=device)
    for i, (_, target) in enumerate(pairs):
        labels[i, :len(target)] = torch.tensor(target, device=device)
    return ids, labels


@dataclass
class CausalConfig:
    vocab_size: int = 1024
    width: int = 192
    heads: int = 4
    layers: int = 3
    feedforward: int = 512
    max_length: int = 128
    dropout: float = 0.1
    variant: str = 'classic'
    # Looped (recurrent-depth) research option, 2026-11-24: the block stack runs `loops` times with shared weights.
    # loop_max > 0: each training batch draws 1..loop_max loops (test-time loop count can then be changed).
    loops: int = 1
    loop_max: int = 0
    # Nerman options, 2026-11-25 (defaults keep every older checkpoint loading and running unchanged).
    # kv_heads > 0 and < heads: grouped-query attention, groups of heads share one key/value head (smaller KV cache).
    # split_qkv: separate query, key and value matrices, so Muon orthogonalizes each on its own (GQA implies it).
    # qk_norm: RMSNorm on each head's queries and keys before RoPE, so attention scores can't blow up in deep bf16 runs.
    kv_heads: int = 0
    split_qkv: bool = False
    qk_norm: bool = False
    # Nerman architecture, 2026-11-26 (all off by default, so older checkpoints load and run unchanged).
    # logit_softcap > 0: output scores pass through cap * tanh(score / cap) (Gemma 2, modded-nanoGPT).
    # value_residual: every later block mixes the first block's attention values into its own with two learned
    #   weights (ResFormer, Zhou et al. 2024).
    # unet_skips: block i's output is added, with a learned weight, to the input of block layers-1-i for the
    #   first half of the stack (modded-nanoGPT).
    # head_gate: a sigmoid gate per head on the attention output, computed from the block's normed input
    #   (gated attention, Qiu et al. 2025).
    logit_softcap: float = 0.
    value_residual: bool = False
    unet_skips: bool = False
    head_gate: bool = False
    # Outlier-safe pretraining (Park et al. 2025), so the model quantizes well:
    # single_scale_norm: every block norm and the final norm has one learned gain instead of one per channel
    #   (per-channel gains grow outlier channels). QK-norm keeps its per-channel gains (attention isn't quantized).
    # embed_proj: a learned width x width matrix right after the token embedding and another right before the
    #   output scores, both starting orthogonal, so outlier channels in the (AdamW-trained) table don't flow into
    #   the residual stream.
    single_scale_norm: bool = False
    embed_proj: bool = False


NERMAN_ARCH = ('logit_softcap', 'value_residual', 'unet_skips', 'head_gate', 'single_scale_norm', 'embed_proj')


def uses_nerman_arch(cfg):
    return any(getattr(cfg, name, False) for name in NERMAN_ARCH)


def require_plain(model, tool):
    """For tools with their own copy of the block loop: refuse models built with the 2026-11-26 options, which
    that copy would run wrong. CausalLM.walk and CausalLM.head handle them."""
    if uses_nerman_arch(model.cfg):
        raise SystemExit(f'{tool} does not support logit_softcap/value_residual/unet_skips/head_gate models yet; '
                         'port it to CausalLM.walk and CausalLM.head')


class RMSNorm(nn.Module):
    def __init__(self,width,eps=1e-6,single_scale=False):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(1 if single_scale else width))
        self.eps=eps

    def forward(self,x):
        scale=torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.eps).to(x.dtype)
        return x*scale*self.weight


def rotary_factors(length,width,device):
    if width%2:raise ValueError('RoPE head width must be even')
    inverse=torch.exp(-math.log(10000.)*torch.arange(0,width,2,device=device,dtype=torch.float32)/width)
    angles=torch.arange(length,device=device,dtype=torch.float32)[:,None]*inverse[None,:]
    return angles.cos(),angles.sin()


def rotary(x,factors=None):
    """Interleaved RoPE on [batch, heads, sequence, head_width]."""
    width=x.shape[-1]
    if width%2:raise ValueError('RoPE head width must be even')
    cosine,sine=factors if factors is not None else rotary_factors(x.shape[-2],width,x.device)
    cosine,sine=cosine.to(x.dtype),sine.to(x.dtype)
    pairs=x.reshape(*x.shape[:-1],width//2,2)
    first,second=pairs.unbind(-1)
    return torch.stack((first*cosine-second*sine,first*sine+second*cosine),dim=-1).flatten(-2)


class CausalBlock(nn.Module):
    def __init__(self, cfg, index=0):
        super().__init__()
        self.heads = cfg.heads
        self.modern=cfg.variant=='modern'
        single=getattr(cfg,'single_scale_norm',False)
        self.norm1 = RMSNorm(cfg.width,single_scale=single) if self.modern else nn.LayerNorm(cfg.width)
        self.norm2 = RMSNorm(cfg.width,single_scale=single) if self.modern else nn.LayerNorm(cfg.width)
        self.kv_heads = getattr(cfg,'kv_heads',0) or cfg.heads
        if cfg.heads % self.kv_heads:raise ValueError('heads must be a multiple of kv_heads')
        head = cfg.width // cfg.heads
        self.split = getattr(cfg,'split_qkv',False) or self.kv_heads != cfg.heads
        if self.split:
            self.q = nn.Linear(cfg.width, cfg.width,bias=not self.modern)
            self.k = nn.Linear(cfg.width, self.kv_heads*head,bias=not self.modern)
            self.v = nn.Linear(cfg.width, self.kv_heads*head,bias=not self.modern)
        else:
            self.qkv = nn.Linear(cfg.width, 3*cfg.width,bias=not self.modern)
        self.qk_norm = getattr(cfg,'qk_norm',False)
        if self.qk_norm:
            self.q_norm, self.k_norm = RMSNorm(head), RMSNorm(head)
        self.proj = nn.Linear(cfg.width, cfg.width,bias=not self.modern)
        if self.modern:
            gated_width=max(8,round((cfg.feedforward*2/3)/8)*8)
            self.gate=nn.Linear(cfg.width,gated_width,bias=False)
            self.up=nn.Linear(cfg.width,gated_width,bias=False)
            self.down=nn.Linear(gated_width,cfg.width,bias=False)
        else:
            self.up, self.down = nn.Linear(cfg.width, cfg.feedforward), nn.Linear(cfg.feedforward, cfg.width)
        self.dropout = nn.Dropout(cfg.dropout)
        self.head_gate = nn.Linear(cfg.width, cfg.heads, bias=False) if getattr(cfg,'head_gate',False) else None
        # [own values, first block's values]; the first block has nothing to mix in.
        self.v_mix = (nn.Parameter(torch.tensor([.5,.5])) if getattr(cfg,'value_residual',False) and index > 0
                      else None)

    def project(self, h):
        """Queries [b, heads, n, head_width] and keys, values [b, kv_heads, n, head_width] for the normed input h,
        with QK-norm applied (RoPE is not). Every attention path (training, KV-cache sampling, probes) uses this."""
        b, n, w = h.shape
        hd = w // self.heads
        if self.split:
            q = self.q(h).view(b,n,self.heads,hd)
            k, v = self.k(h).view(b,n,self.kv_heads,hd), self.v(h).view(b,n,self.kv_heads,hd)
        else:
            q, k, v = self.qkv(h).view(b,n,3,self.heads,hd).unbind(2)
        if self.qk_norm:q,k=self.q_norm(q),self.k_norm(k)
        return q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)

    def expand_kv(self, t):
        """[b, kv_heads, n, hd] -> [b, heads, n, hd]: key/value head j serves query heads j*g .. j*g+g-1."""
        return t if self.kv_heads == self.heads else t.repeat_interleave(self.heads // self.kv_heads, dim=1)

    def mix_values(self, v, first_v):
        """Value residual: this block's values [b, kv_heads, n, hd] mixed with the first block's."""
        if self.v_mix is None or first_v is None:return v
        return self.v_mix[0]*v+self.v_mix[1]*first_v

    def attend_out(self, a, h):
        """Attention output a [b, heads, n, hd] -> the update added to the stream (head gate, then projection).
        h is the block's normed input."""
        if self.head_gate is not None:a=a*torch.sigmoid(self.head_gate(h)).transpose(1,2)[...,None]
        b,_,n,_=a.shape
        return self.proj(a.transpose(1,2).reshape(b,n,-1))

    def feed_forward(self, x):
        hidden=self.norm2(x)
        if self.modern:hidden=F.silu(self.gate(hidden))*self.up(hidden)
        else:hidden=F.gelu(self.up(hidden))
        return self.down(hidden)

    def step(self, x, attend, first_v=None):
        """One block, with the attention itself left to attend(q, k, v) -> a [b, heads, n, hd]. attend gets the
        projected, QK-normed queries and keys (no RoPE yet) and the mixed values. Returns (x, this block's own
        values), so the caller can pass the first block's values on as first_v."""
        h=self.norm1(x)
        q, k, v = self.project(h)
        a = attend(q, k, self.mix_values(v, first_v))
        x = x + self.dropout(self.attend_out(a, h))
        return x + self.dropout(self.feed_forward(x)), v

    def causal_attention(self, q, k, v, factors=None, mask=None):
        if self.modern:q,k=rotary(q,factors),rotary(k,factors)
        k, v = self.expand_kv(k), self.expand_kv(v)
        # Right padding follows every real token and cannot be attended to by
        # real positions under the causal mask; padding loss is ignored.
        drop=self.dropout.p if self.training else 0.0
        if mask is None:
            return F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=drop)
        # packed pieces: mask is [batch, 1, n, n] bool, True = may attend
        return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=False,dropout_p=drop)

    def forward(self, x, factors=None, mask=None, first_v=None):
        return self.step(x, lambda q, k, v: self.causal_attention(q, k, v, factors, mask), first_v)[0]


class CausalLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.width % cfg.heads:
            raise ValueError('Width must divide evenly into attention heads')
        if cfg.variant not in {'classic','modern'}:raise ValueError('Unknown decoder variant')
        if cfg.variant=='modern' and (cfg.width//cfg.heads)%2:raise ValueError('RoPE requires an even head width')
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab_size,cfg.width,padding_idx=PAD)
        self.position = nn.Embedding(cfg.max_length,cfg.width) if cfg.variant=='classic' else None
        if cfg.variant=='modern':
            cosine,sine=rotary_factors(cfg.max_length,cfg.width//cfg.heads,'cpu')
            self.register_buffer('rope_cosine',cosine,persistent=False)
            self.register_buffer('rope_sine',sine,persistent=False)
        if uses_nerman_arch(cfg) and (getattr(cfg,'loops',1)>1 or getattr(cfg,'loop_max',0)>0):
            raise ValueError('the 2026-11-26 options (NERMAN_ARCH) do not support looped models')
        if uses_nerman_arch(cfg) and cfg.variant!='modern':raise ValueError('the 2026-11-26 options need variant modern')
        self.blocks = nn.ModuleList(CausalBlock(cfg, i) for i in range(cfg.layers))
        self.norm = (RMSNorm(cfg.width,single_scale=getattr(cfg,'single_scale_norm',False))
                     if cfg.variant=='modern' else nn.LayerNorm(cfg.width))
        self.bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        self.skip_weights = nn.Parameter(torch.ones(cfg.layers//2)) if getattr(cfg,'unet_skips',False) else None
        proj=getattr(cfg,'embed_proj',False)
        self.embed_in = nn.Linear(cfg.width,cfg.width,bias=False) if proj else None
        self.embed_out = nn.Linear(cfg.width,cfg.width,bias=False) if proj else None
        self.apply(self._init)
        if proj:
            with torch.no_grad():
                nn.init.orthogonal_(self.embed_in.weight)
                nn.init.orthogonal_(self.embed_out.weight)
        with torch.no_grad():
            self.token.weight[PAD].zero_()

    @staticmethod
    def _init(module):
        if isinstance(module,(nn.Linear,nn.Embedding)):
            nn.init.normal_(module.weight,mean=0.,std=.02)
            if isinstance(module,nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def scale_residual_init(self, std=.02):
        """Depth-scaled start (GPT-2), for new models only: each block's two layers that add into the residual
        stream (attention output `proj`, feed-forward `down`) start at std / sqrt(2 x depth), so the stream's size
        at the first step doesn't grow with the number of layers. Depth counts loops (shared blocks run again).
        Returns the std used."""
        depth=self.cfg.layers*max(1,getattr(self.cfg,'loops',1),getattr(self.cfg,'loop_max',0))
        scaled=std/math.sqrt(2*depth)
        with torch.no_grad():
            for block in self.blocks:
                for layer in (block.proj,block.down):
                    nn.init.normal_(layer.weight,mean=0.,std=scaled)
        return scaled

    def prepare(self, ids, segments=None):
        """(embedded x, rotary factors, attention mask) for ids. segments [batch, n] (optional): equal ids are one
        piece, pieces attend only to themselves and positions restart at 0 at each piece; -1 is padding. The
        mask is None without segments, so the plain causal path is unchanged."""
        if ids.shape[1] > self.cfg.max_length:
            raise ValueError('Context too long')
        n = ids.shape[1]
        x = self.embed(ids)
        if segments is None:
            positions, mask = torch.arange(n,device=ids.device)[None], None
            factors=(self.rope_cosine[:n],self.rope_sine[:n]) if self.cfg.variant=='modern' else None
        else:
            idx = torch.arange(n,device=ids.device).expand(ids.shape[0],n)
            starts = torch.ones_like(segments,dtype=torch.bool)
            starts[:,1:] = segments[:,1:]!=segments[:,:-1]
            # Each run starts where its first index sits; cummax carries that index forward along the run.
            positions = idx-torch.cummax(torch.where(starts,idx,torch.zeros_like(idx)),dim=1).values
            causal = torch.ones(n,n,dtype=torch.bool,device=ids.device).tril()
            mask = ((segments[:,:,None]==segments[:,None,:])&causal)[:,None]
            factors=(self.rope_cosine[positions][:,None],self.rope_sine[positions][:,None]) if self.cfg.variant=='modern' else None
        if self.position is not None:x=x+self.position(positions)
        return x, factors, mask

    def forward(self, ids, segments=None):
        x, factors, mask = self.prepare(ids, segments)
        x = self.run_blocks(x,factors,mask)
        return self.head(x)

    def output_weight(self):
        return self.token.weight

    def embed(self, ids):
        """Token embeddings (then the embedding projection when set). Positions are added by the caller."""
        x=self.token(ids)
        return x if self.embed_in is None else self.embed_in(x)

    def head(self, x):
        """Final norm, output projection when set, output scores, and the logit soft-cap when set."""
        h=self.norm(x)
        if self.embed_out is not None:h=self.embed_out(h)
        logits=F.linear(h,self.output_weight(),self.bias)
        cap=getattr(self.cfg,'logit_softcap',0.)
        return cap*torch.tanh(logits/cap) if cap else logits

    def walk(self, x, attend, each=None):
        """Run the block stack with the attention left to attend(layer, block, q, k, v) -> a (CausalBlock.step),
        applying the value residual and U-net skips. each(layer, x), when given, sees every block's output.
        Every attention path (training, KV-cache sampling, probes) should go through this."""
        stack=list(self.blocks)*self.loop_count()
        skips, first_v = [], None
        half=len(stack)//2 if self.skip_weights is not None else 0
        keep_v=getattr(self.cfg,'value_residual',False)
        for layer, block in enumerate(stack):
            if half and layer>=len(stack)-half:
                x=x+self.skip_weights[layer-(len(stack)-half)]*skips.pop()
            x, v = block.step(x, lambda q, k, v, layer=layer, block=block: attend(layer, block, q, k, v), first_v)
            if keep_v and first_v is None:first_v=v
            if layer<half:skips.append(x)
            if each is not None:each(layer, x)
        return x

    def loop_count(self):
        """Loops for this forward pass: random 1..loop_max in training (if set), else eval_loops or cfg.loops."""
        loop_max=getattr(self.cfg,'loop_max',0)
        if self.training and loop_max>0:
            return int(torch.randint(1,loop_max+1,(1,)))
        return getattr(self,'eval_loops',None) or getattr(self.cfg,'loops',1)

    def run_blocks(self, x, factors, mask=None):
        if not uses_nerman_arch(self.cfg):
            for _ in range(self.loop_count()):
                for block in self.blocks:
                    x = block(x,factors) if mask is None else block(x,factors,mask)
            return x
        return self.walk(x, lambda layer, block, q, k, v: block.causal_attention(q, k, v, factors, mask))


@torch.inference_mode()
def evaluate(model, data, device, use_context=True):
    model.eval()
    total_loss, count = 0., 0
    for start in range(0,len(data),32):
        ids, labels = batch(data[start:start+32],device,use_context)
        logits = model(ids)
        total_loss += F.cross_entropy(logits.flatten(0,1),labels.flatten(),ignore_index=-100,reduction='sum').item()
        count += labels.ne(-100).sum().item()
    return {'next_token_cross_entropy_nats': total_loss/count, 'scored_tokens':count,'examples':len(data)}


def unigram_baseline(train, validation, vocab_size):
    counts = torch.ones(vocab_size,dtype=torch.float64)
    frequencies = Counter(token for x in train for token in x['target'])
    for token, count in frequencies.items():
        counts[token] += count
    logprob = (counts/counts.sum()).log()
    tokens = [t for x in validation for t in x['target']]
    return {'next_token_cross_entropy_nats':-logprob[tokens].mean().item(),'scored_tokens':len(tokens),
            'method':'add-one smoothed target-token frequencies fitted on train only'}


def mask_custom_emoji(example,tokenizer,probability,rng):
    """Train an unknown-emoji fallback without changing the source example."""
    def mask(tokens):
        return [tokenizer.unknown_id if token in tokenizer.by_token and rng.random()<probability else token for token in tokens]
    return {**example,'context':mask(example['context']),'target':mask(example['target'])}


@torch.inference_mode()
def emoji_validation(model,data,tokenizer,device):
    """Aggregate emoji-token loss without exposing private emoji identities."""
    model.eval()
    sums={'known':0.,'unknown':0.};counts={'known':0,'unknown':0}
    for start in range(0,len(data),32):
        ids,labels=batch(data[start:start+32],device)
        loss=F.cross_entropy(model(ids).flatten(0,1),labels.flatten(),ignore_index=-100,reduction='none').view_as(labels)
        for name,mask in [('known',labels.gt(tokenizer.unknown_id)),('unknown',labels.eq(tokenizer.unknown_id))]:
            sums[name]+=loss[mask].sum().item();counts[name]+=mask.sum().item()
    return {name:{'tokens':counts[name],'cross_entropy_nats':sums[name]/counts[name] if counts[name] else None}
            for name in counts}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus',type=Path,default=ROOT/'cache/feeding_language/ccc_corpus')
    ap.add_argument('--tokenizer',type=Path,default=ROOT/'cache/feeding_language/ccc_pretrain/tokenizer.json')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2000)
    ap.add_argument('--validation-limit',type=int,default=512)
    ap.add_argument('--batch-size',type=int,default=24)
    ap.add_argument('--width',type=int,default=192)
    ap.add_argument('--heads',type=int,default=4)
    ap.add_argument('--layers',type=int,default=3)
    ap.add_argument('--feedforward',type=int,default=512)
    ap.add_argument('--variant',choices=['classic','modern'],default='classic')
    ap.add_argument('--training-context',choices=['nearby','none'],default='nearby',
                    help='Ablation: omit prior messages during training and checkpoint selection')
    ap.add_argument('--emoji-fraction',type=float,default=0.,help='Fraction of draws prioritized from messages with custom emoji')
    ap.add_argument('--emoji-unknown-dropout',type=float,default=0.,help='Probability of replacing an observed custom emoji token with unknown during training')
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=ap.parse_args()
    if min(args.steps,args.validation_limit,args.batch_size,args.width,args.heads,args.layers,args.feedforward)<1:
        ap.error('Training and architecture dimensions must be positive')
    if args.width%args.heads:ap.error('Width must divide evenly into attention heads')
    if args.variant=='modern' and (args.width//args.heads)%2:ap.error('RoPE needs an even head width')
    if not 0<=args.emoji_fraction<=.5 or not 0<=args.emoji_unknown_dropout<=.5:ap.error('Emoji fractions must be in [0, 0.5]')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);torch.set_num_threads(2)
    rng=random.Random(42);device=torch.device(args.device)
    tokenizer=load_tokenizer(args.tokenizer)
    if (args.emoji_fraction or args.emoji_unknown_dropout) and not isinstance(tokenizer,EmojiBPE):
        ap.error('Emoji sampling requires an emoji-aware tokenizer')
    tokenizer_hash=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    train_rows=load(args.corpus/'train.jsonl');val_rows=load(args.corpus/'validation.jsonl')
    if {r['text_sha256'] for r in train_rows}&{r['text_sha256'] for r in val_rows}:
        raise ValueError('Train and validation texts overlap')
    # Replacing stable pseudonyms can create new cross-split exact matches.
    train_texts={comparison_text(r['text']) for r in train_rows}
    val_count_before_filter=len(val_rows)
    val_rows=[r for r in val_rows if comparison_text(r['text']) not in train_texts]
    train,train_excluded=make_examples(train_rows,tokenizer)
    validation,val_excluded=make_examples(val_rows,tokenizer)
    train_emoji=[x for x in train if x['has_custom_emoji_target']]
    if args.emoji_fraction and not train_emoji:raise ValueError('No custom-emoji training targets')
    emoji_val=[x for x in validation if isinstance(tokenizer,EmojiBPE) and
               any(t>=tokenizer.unknown_id for t in x['target'] if t!=SEP)]
    contextual=[x for x in validation if x['has_context']]
    validation=random.Random(771).sample(contextual,min(args.validation_limit,len(contextual)))
    if not train or not validation:raise ValueError('No usable train or contextual validation examples')
    cfg=CausalConfig(vocab_size=tokenizer.vocab_size,width=args.width,heads=args.heads,
                     layers=args.layers,feedforward=args.feedforward,variant=args.variant)
    model=CausalLM(cfg).to(device)
    use_training_context=args.training_context=='nearby'
    initial=evaluate(model,validation,device,use_training_context)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    trace=[];best=float('inf');best_step=0;start=time.perf_counter()
    print(json.dumps({'stage':'initial','validation':initial,'parameters':sum(p.numel() for p in model.parameters()),
                      'train_examples':len(train),'validation_examples':len(validation)}),flush=True)
    for step in range(1,args.steps+1):
        model.train()
        if args.emoji_fraction:
            examples=[rng.choice(train_emoji) if rng.random()<args.emoji_fraction else rng.choice(train) for _ in range(args.batch_size)]
        else:examples=rng.choices(train,k=args.batch_size)
        if args.emoji_unknown_dropout:
            examples=[mask_custom_emoji(x,tokenizer,args.emoji_unknown_dropout,rng) for x in examples]
        ids,labels=batch(examples,device,use_training_context)
        lr=3e-4*min(step/40,1)*(.1+.9*.5*(1+math.cos(math.pi*step/args.steps)))
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(ids).flatten(0,1),labels.flatten(),ignore_index=-100)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
        if step%250==0 or step==args.steps:
            val=evaluate(model,validation,device,use_training_context)
            item={'step':step,'train_batch_loss':loss.item(),'validation':val,'seconds':time.perf_counter()-start}
            trace.append(item);print(json.dumps(item),flush=True)
            if val['next_token_cross_entropy_nats']<best:
                best=val['next_token_cross_entropy_nats'];best_step=step
                torch.save({'config':asdict(cfg),'step':step,'tokenizer_sha256':tokenizer_hash,
                            'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()}},args.output/'model.pt')
    checkpoint=torch.load(args.output/'model.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['state_dict']);model.to(device)
    with_context=evaluate(model,validation,device,True)
    without_context=evaluate(model,validation,device,False)
    report={'purpose':'Small random-initialized CCC causal LM feasibility, not action parsing or dialogue quality',
            'config':asdict(cfg),'parameters':sum(p.numel() for p in model.parameters()),'seed':42,'steps':args.steps,
            'training_context':args.training_context,
            'batch_size':args.batch_size,'best_step':best_step,'initial_validation':initial,'trace':trace,
            'emoji_fraction_by_draw':args.emoji_fraction,'emoji_unknown_dropout':args.emoji_unknown_dropout,
            'emoji_prioritized_training_examples':len(train_emoji),
            'emoji_validation':emoji_validation(model,emoji_val,tokenizer,device) if emoji_val else None,
            'best_validation_with_context':with_context,'same_targets_without_context':without_context,
            'unigram_baseline':unigram_baseline(train,validation,tokenizer.vocab_size),
            'train_messages':len(train_rows),'train_examples':len(train),'train_with_context':sum(x['has_context'] for x in train),
            'train_excluded':train_excluded,'validation_messages':len(val_rows),'validation_eligible':len(validation),
            'validation_removed_privacy_normalized_train_overlap':val_count_before_filter-len(val_rows),
            'validation_excluded':val_excluded,'validation_sample_seed':771,'test_loaded':False,
            'tokenizer_sha256':tokenizer_hash,
            'limits':['Same-day channel neighbors are not confirmed replies and elapsed times are unknown.',
                      'Exact text deduplication does not exclude near-duplicates.',
                      'Validation repeatedly selects checkpoints; no untouched test evaluation.',
                      'Loss and context ablation do not establish conversational or joke quality.',
                      'One pretraining seed; no matched-compute no-context model.',
                      'Corpus scrubbing is partial; weights may memorize private text.']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':main()
