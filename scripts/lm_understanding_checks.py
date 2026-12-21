"""Supplement first-reply reviews with preference and message-fit diagnostics."""
from collections import Counter
import random
import re

import torch

import lm_dpo as dpo
import lm_reply_judge as reply_judge
import lm_sample


def reply_lengths(texts):
    """Describe output length without treating any particular length as desirable."""
    words = [re.findall(r"\b[\w']+\b", text.casefold()) for text in texts]
    binary = {"yes", "yeah", "yep", "yup", "no", "nah", "nope"}
    return {
        "responses": len(words),
        "empty": sum(not row for row in words),
        "one_word": sum(len(row) == 1 for row in words),
        "yes_no_only": sum(len(row) == 1 and row[0] in binary for row in words),
        "word_counts": dict(sorted(Counter(min(len(row), 10) for row in words).items())),
        "word_count_cap": 10,
    }


def swapped_prompts(prompts, seed):
    """Select another held-out message, preferring the same channel and answer type."""
    rng = random.Random(seed)
    swaps = []
    for item in prompts:
        choices = [other for other in prompts
                   if other["id"].rsplit(":", 1)[0] != item["id"].rsplit(":", 1)[0]
                   and other["context"][other["parent"]]["text"].casefold().strip()
                   != item["context"][item["parent"]]["text"].casefold().strip()]
        if not choices:
            raise ValueError("Message-fit evaluation requires distinct messages from different sessions")
        ranked = sorted(choices, key=lambda other: (
            other["channel"] != item["channel"],
            other["answer_type"] != item["answer_type"],
        ))
        best = (ranked[0]["channel"] != item["channel"],
                ranked[0]["answer_type"] != item["answer_type"])
        pool = [other for other in ranked if (other["channel"] != item["channel"],
                                               other["answer_type"] != item["answer_type"]) == best]
        other = rng.choice(pool)
        # Keep the original channel, date and reply slots. Only the message changes.
        swapped = {**item, "context": other["context"], "parent": other["parent"]}
        swaps.append((swapped, other["id"], other["channel"] == item["channel"],
                      other["answer_type"] == item["answer_type"]))
    return swaps


@torch.inference_mode()
def score_rows(model, tokenizer, rows, device, batch_size=8):
    totals, means = [], []
    for start in range(0, len(rows), batch_size):
        ids, mask, _ = dpo.batch_tensors(rows[start:start + batch_size], tokenizer.id["<pad>"], device)
        token_scores = dpo.token_logps(model, ids)
        counts = mask.sum(dim=1)
        if (counts == 0).any():
            raise ValueError("A reply has no scored tokens")
        sums = (token_scores * mask).sum(dim=1)
        totals.extend(sums.tolist())
        means.extend((sums / counts).tolist())
    return totals, means


def win_count(left, right):
    return {"wins": sum(a > b for a, b in zip(left, right, strict=True)),
            "ties": sum(a == b for a, b in zip(left, right, strict=True)),
            "total": len(left)}


def evaluate(path, tokenizer, prompts, human_pairs, device, seed):
    model, step = lm_sample.load_model(path, tokenizer, device)
    limit = model.cfg.max_length
    pairs = [dpo.rows_for_pair(tokenizer, row["prompt"], row["chosen"], row["rejected"], limit)
             for row in human_pairs]
    chosen, rejected = zip(*pairs)
    totals, means = score_rows(model, tokenizer, list(chosen) + list(rejected), device)
    n = len(pairs)
    human = {"summed_log_probability": win_count(totals[:n], totals[n:]),
             "mean_token_log_probability": win_count(means[:n], means[n:])}

    swaps = swapped_prompts(prompts, seed)
    actual_rows, swapped_rows = [], []
    for item, (other, _, _, _) in zip(prompts, swaps, strict=True):
        reply = reply_judge.reply_tokens(tokenizer, item, item["real"])
        actual, _ = dpo.rows_for_pair(tokenizer, item, reply, reply, limit)
        alternate, _ = dpo.rows_for_pair(tokenizer, other, reply, reply, limit)
        actual_rows.append(actual)
        swapped_rows.append(alternate)
    true_totals, _ = score_rows(model, tokenizer, actual_rows, device)
    swapped_totals, _ = score_rows(model, tokenizer, swapped_rows, device)
    fit = win_count(true_totals, swapped_totals)
    fit.update({"same_channel_swaps": sum(same_channel for _, _, same_channel, _ in swaps),
                "same_answer_type_swaps": sum(same_type for _, _, _, same_type in swaps),
                "method": "Same real reply scored after its own message and one other held-out message. "
                          "A swapped message may also be plausible, so this is a noisy diagnostic."})
    return {"step": step, "human_preferences": human, "message_fit": fit}
