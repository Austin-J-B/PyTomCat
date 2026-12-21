"""Experimental combined next-token and real-reply training objective.

This is a staged research helper, not enabled by the active trainer. It gives
extra weight to member-written text of explicit Discord replies when the
recipient has an earlier message in the same sampled window. Ordinary next
token training remains active for every non-ignored target.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def reply_target_positions(row: list[int], token_ids: dict[str, int]) -> set[int]:
    """Return row indices of eligible reply-text tokens, excluding markers.

    An explicit ``<re> <sN>`` records the replied-to speaker, not a particular
    source message. Requiring a previous message from that slot avoids giving
    the extra weight to replies with no visible recipient; it cannot guarantee
    that the particular replied-to message is in the window.
    """
    slots = {token_ids[f"<s{i}>"] for i in range(1, 9)}
    re_id, eom = token_ids["<re>"], token_ids["<eom>"]
    attachment_ids = {token_ids[name] for name in ("<photo>", "<img>") if name in token_ids}
    quote_open, quote_close = token_ids.get("<quote>"), token_ids.get("<quote_end>")
    seen: set[int] = set()
    weighted: set[int] = set()
    i = 0
    while i < len(row):
        if row[i] not in slots or (i and row[i - 1] == re_id):
            i += 1
            continue
        speaker = row[i]
        has_reply = i + 2 < len(row) and row[i + 1] == re_id and row[i + 2] in slots
        eligible = has_reply and row[i + 2] in seen
        seen.add(speaker)
        start = i + (3 if has_reply else 1)
        if quote_open is not None and quote_close is not None and start < len(row) and row[start] == quote_open:
            # The quoted parent is context; the reply's own text starts after <quote_end>.
            closing = next((j for j in range(start + 1, len(row)) if row[j] == quote_close), None)
            start = closing + 1 if closing is not None else len(row)
        end = start
        while end < len(row) and row[end] != eom and row[end] not in attachment_ids:
            if row[end] in slots and (end == 0 or row[end - 1] != re_id):
                break
            end += 1
        if eligible:
            weighted.update(range(start, end))
        # Skip an attachment suffix through the end of this message.
        if end < len(row) and row[end] in attachment_ids:
            while end < len(row) and row[end] != eom:
                end += 1
        i = end + 1 if end < len(row) and row[end] == eom else end
    return weighted


def combined_loss(logits: torch.Tensor, targets: torch.Tensor,
                  reply_mask: torch.Tensor, reply_weight: float = 1.0) -> torch.Tensor:
    """Weighted mean CE for one model; weight 1 is standard next-token CE.

    ``targets`` and ``reply_mask`` have shape [batch, sequence]; the latter
    corresponds to shifted targets, not raw input positions. Ignored targets
    (-100) and padding never contribute, even if their mask is accidentally set.
    """
    if not math.isfinite(reply_weight) or reply_weight < 1:
        raise ValueError("reply_weight must be finite and at least 1")
    if logits.shape[:-1] != targets.shape or reply_mask.shape != targets.shape:
        raise ValueError("incompatible logits, targets or reply mask shapes")
    valid = targets.ne(-100)
    if not bool(valid.any()):
        raise ValueError("no non-ignored targets")
    losses = F.cross_entropy(logits.flatten(0, 1), targets.flatten(),
                             ignore_index=-100, reduction="none").view_as(targets)
    weights = valid.to(losses.dtype) * (1 + (reply_weight - 1) * reply_mask.to(losses.dtype))
    return (losses * weights).sum() / weights.sum()
