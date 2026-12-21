"""Muon for the transformer blocks' weight matrices, AdamW for everything else (embeddings, norm gains).

Muon (Keller Jordan, 2024) keeps a Nesterov momentum per matrix and replaces it with its nearest orthogonal
matrix (5 Newton-Schulz steps in bf16) before the update, so every direction in the matrix moves by a similar
amount. The update is rescaled by 0.2 * sqrt(max(rows, cols)) (Moonshot, "Muon is Scalable for LLM Training",
2025) so its size matches AdamW's and the AdamW learning rate and weight decay carry over unchanged.

All groups take the trainer's per-step learning rate through group["lr"], as with plain AdamW.
"""
import math

import torch


@torch.no_grad()
def orthogonalize(g, steps=5):
    """Nearest semi-orthogonal matrix to g, or to each matrix in a stack [n, rows, cols] (quintic Newton-Schulz;
    coefficients from Jordan's Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return (x.mT if tall else x).to(g.dtype)


class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, groups, lr, weight_decay, momentum=0.95, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(groups, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, betas=betas, eps=eps,
                                      muon=False))

    @torch.no_grad()
    def step(self):
        # Same-shape matrices are orthogonalized as one stack, and the per-weight arithmetic uses torch._foreach_*
        # (one GPU call per list instead of one per weight). The per-matrix loop made Muon 2.2x slower per update
        # than AdamW at batch 32 on the A100, mostly from launching ~1,500 small GPU operations. Same math.
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            if group["muon"]:
                by_shape = {}
                for p in params:
                    by_shape.setdefault(tuple(p.shape), []).append(p)
                for shape, ps in by_shape.items():
                    for p in ps:
                        if not self.state[p]:
                            self.state[p]["momentum"] = torch.zeros_like(p)
                    grads = [p.grad for p in ps]
                    bufs = [self.state[p]["momentum"] for p in ps]
                    torch._foreach_mul_(bufs, group["momentum"])
                    torch._foreach_add_(bufs, grads)
                    nesterov = torch._foreach_add(grads, bufs, alpha=group["momentum"])
                    updates = list(orthogonalize(torch.stack(nesterov)).unbind(0))
                    torch._foreach_mul_(ps, 1 - lr * wd)
                    torch._foreach_add_(ps, updates, alpha=-lr * 0.2 * math.sqrt(max(shape)))
                continue
            lr = lr * group.get("lr_scale", 1.0)
            for p in params:
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"], state["v"] = torch.zeros_like(p), torch.zeros_like(p)
                state["step"] += 1
            b1, b2 = group["betas"]
            grads = [p.grad for p in params]
            ms = [self.state[p]["m"] for p in params]
            vs = [self.state[p]["v"] for p in params]
            torch._foreach_lerp_(ms, grads, 1 - b1)
            torch._foreach_mul_(vs, b2)
            torch._foreach_addcmul_(vs, grads, grads, value=1 - b2)
            for step in {self.state[p]["step"] for p in params}:  # one value unless weights joined mid-run
                same = [i for i, p in enumerate(params) if self.state[p]["step"] == step]
                bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
                denom = torch._foreach_sqrt([vs[i] for i in same])
                torch._foreach_div_(denom, math.sqrt(bc2))
                torch._foreach_add_(denom, group["eps"])
                ps = [params[i] for i in same]
                torch._foreach_mul_(ps, 1 - lr * wd)
                torch._foreach_addcdiv_(ps, [ms[i] for i in same], denom, value=-lr / bc1)


# The 2026-11-26 architecture's small gates and mixing weights (head gate, value-residual mix, U-net skip weights,
# single-scale norm gains): AdamW without weight decay, which would pull them toward zero. The head gate is a 2-D
# block matrix but only heads x width, so it skips Muon too. Any one-number parameter counts as one of these.
GATE_PARAMS = ("head_gate.", "v_mix", "skip_weights")
# Width x width matrices outside the blocks that Muon should also handle (the outlier-safe embedding projections).
MUON_EXTRA = ("embed_in.", "embed_out.")


def build(model, trainable, lr, weight_decay, adam_lr_scale=1.0):
    """Muon for 2-D parameters inside the blocks; AdamW for embeddings and 1-D parameters. adam_lr_scale: the AdamW
    group runs at this multiple of the trainer's learning rate (the trainer sets one rate for every group)."""
    keep = {id(p) for p in trainable}
    muon, adam, gates = [], [], []
    for name, p in model.named_parameters():
        if id(p) not in keep:
            continue
        if any(part in name for part in GATE_PARAMS) or p.numel() == 1:
            gates.append(p)
        else:
            hidden = ".blocks." in f".{name}" or name.startswith(MUON_EXTRA)
            (muon if p.ndim == 2 and hidden else adam).append(p)
    if not muon:
        raise SystemExit("--optimizer muon: no block weight matrices found")
    groups = [{"params": muon, "muon": True}, {"params": adam, "muon": False, "lr_scale": adam_lr_scale},
              {"params": gates, "muon": False, "lr_scale": adam_lr_scale, "weight_decay": 0.0}]
    return MuonAdamW([g for g in groups if g["params"]], lr=lr, weight_decay=weight_decay), len(muon), len(adam) + len(gates)
