"""Local incremental inference for the research causal model; no bot wiring."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from feeding_domain_model import PAD
from pretrain_ccc_causal import require_plain, rotary


@torch.inference_mode()
def infer(model, ids, cache=None):
    """Return logits for unpadded IDs and layer KV tensors.

    Prefill accepts a full prompt with no cache. A cached call accepts exactly
    one new token, whose position is after all cached tokens. This explicit
    restriction avoids treating a multi-token uncached suffix as bidirectional.
    """
    require_plain(model, 'ccc_causal_cached')
    if model.training:raise ValueError('Cached inference requires eval mode')
    if ids.ndim!=2 or ids.shape[0]!=1 or not ids.shape[1] or ids.eq(PAD).any():
        raise ValueError('Expected one nonempty, unpadded sequence')
    if cache is not None and (ids.shape[1]!=1 or len(cache)!=len(model.blocks)):
        raise ValueError('Cached calls require one token and one cache per layer')
    past=0 if cache is None else cache[0][0].shape[-2]
    if past+ids.shape[1]>model.cfg.max_length:raise ValueError('Context exceeds model limit')
    x=model.token(ids)
    if model.position is not None:
        pos=torch.arange(past,past+ids.shape[1],device=ids.device)
        x=x+model.position(pos)[None]
    factors=(model.rope_cosine[past:past+ids.shape[1]],model.rope_sine[past:past+ids.shape[1]]) if model.cfg.variant=='modern' else None
    updated=[]
    for index,block in enumerate(model.blocks):
        b,n,w=x.shape
        q,k,v=block.project(block.norm1(x))
        if block.modern:q,k=rotary(q,factors),rotary(k,factors)
        if cache is not None:
            old_k,old_v=cache[index]
            k=torch.cat((old_k,k),dim=2);v=torch.cat((old_v,v),dim=2)
        # All cached keys precede this one-token query; prefill itself is causal.
        attention=F.scaled_dot_product_attention(q,block.expand_kv(k),block.expand_kv(v),is_causal=cache is None)
        x=x+block.proj(attention.transpose(1,2).reshape(b,n,w))
        hidden=block.norm2(x)
        if block.modern:hidden=F.silu(block.gate(hidden))*block.up(hidden)
        else:hidden=F.gelu(block.up(hidden))
        x=x+block.down(hidden)
        updated.append((k,v))
    return F.linear(model.norm(x),model.token.weight,model.bias),updated
