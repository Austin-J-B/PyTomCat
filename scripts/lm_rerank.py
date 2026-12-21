"""Pick the reply that depends most on the conversation.

The model often writes a fine sentence that ignores what was said. Here it
writes several candidate replies, and each is scored twice: after the real
conversation, and after no conversation at all. A reply that is much more
likely because of the conversation is kept; a reply that would fit anywhere
loses. No training and no extra parameters. Local research only.

    python scripts/lm_rerank.py --model cache/tomcat_lm/trials/exact_fullwindow_learning_curve \
        --tokenizer cache/tomcat_lm/exact_replies_v1/tokenizer.json --prompt "has anyone seen eraser today"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import lm_sample
import lm_train as lm
from lm_tokenizer import Tokenizer


@torch.inference_mode()
def log_prob(model, tokenizer, prefix, reply, device):
    """Summed log-probability (nats) of the reply tokens after the prefix tokens."""
    ids = [tokenizer.id[t] for t in prefix + reply]
    logits = model(torch.tensor([ids[:-1]], dtype=torch.long, device=device))[0, len(prefix) - 1:].float()
    target = torch.tensor(ids[len(prefix):], device=device)
    return float(torch.log_softmax(logits, dim=-1).gather(1, target[:, None]).sum())


def bot_speaker(prefix):
    """The reply's speaker token: before a `<re> <sP>` opener, or the last token."""
    if len(prefix) >= 3 and prefix[-2] == "<re>" and lm_sample.is_speaker(prefix[-3]):
        return prefix[-3]
    if lm_sample.is_speaker(prefix[-1]):
        return prefix[-1]
    raise ValueError("The prompt must end with the reply's speaker")


def no_context_prefix(prefix):
    """Same header and speaker, with every earlier message taken away."""
    first = next(i for i, t in enumerate(prefix) if lm_sample.is_speaker(t))
    return prefix[:first] + [bot_speaker(prefix)]


def rerank(model, tokenizer, prefix, device, candidates=8, max_tokens=48, temperature=0.8,
           top_p=0.95, weight=1.0, seed=0):
    """Candidates best first. weight 1 = pure gain from the conversation, 0 = plain likelihood."""
    generator, banned = torch.Generator().manual_seed(seed), lm_sample.banned_ids(tokenizer)
    bare, speaker, seen, rows = no_context_prefix(prefix), bot_speaker(prefix), set(), []
    for n in range(candidates):
        reply = lm_sample.generate(model, tokenizer, prefix, device, 1, max_tokens, temperature,
                                   top_p, banned, generator)
        if len(reply) < 2 or reply[-1] != "<eom>" or tuple(reply) in seen:
            continue  # unfinished, empty or a repeat
        seen.add(tuple(reply))
        with_ctx = log_prob(model, tokenizer, prefix, reply, device) / len(reply)
        without = log_prob(model, tokenizer, bare, reply, device) / len(reply)
        rows.append({"order": n + 1, "tokens": reply,
                     "text": " / ".join(lm_sample.render(tokenizer, [speaker] + reply)),
                     "with_ctx": with_ctx, "without": without, "lift": with_ctx - without,
                     "score": with_ctx - weight * without})
    return sorted(rows, key=lambda r: -r["score"])


def chat_prefix(model, tokenizer, session):
    """The prompt the chat page would build for a reply to the last message."""
    speaker = next((i for i in range(1, 9) if i not in {m["s"] for m in session["msgs"]}), 2)
    if getattr(model, "reply_format", None):
        from lm_exact_replies import chat_prefix as exact_prefix
        return exact_prefix(tokenizer, session, speaker, model.cfg.max_length,
                            model.reply_format["response_reserve"])
    return tokenizer.session_tokens(session, tags=True)[:-1] + [f"<s{speaker}>"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--channel", default="general")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--prompt", action="append", default=[], help='earlier message; "2: text" sets the speaker slot')
    ap.add_argument("--prompts-file", type=Path, help='JSON list of {"channel": ..., "msgs": [{"s": 1, "text": ...}]}')
    ap.add_argument("--output", type=Path, help="new JSON file under cache/tomcat_lm")
    ap.add_argument("--candidates", type=int, default=8)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.output and (not args.output.resolve().is_relative_to(lm.PRIVATE.resolve()) or args.output.exists()):
        ap.error("output must be a new file under cache/tomcat_lm")
    sessions = json.loads(args.prompts_file.read_text(encoding="utf-8")) if args.prompts_file else []
    if args.prompt:
        msgs = []
        for prompt in args.prompt:
            head, sep, rest = prompt.partition(":")
            numbered = sep and head.strip().isdigit() and 1 <= int(head) <= 8
            msgs.append({"s": int(head) if numbered else 1, "text": (rest if numbered else prompt).strip()})
        sessions.append({"channel": args.channel, "msgs": msgs})
    if not sessions:
        ap.error("give --prompt or --prompts-file")
    tokenizer, device = Tokenizer.load(args.tokenizer), torch.device(args.device)
    model, step = lm_sample.load_model(args.model, tokenizer, device)
    results = []
    for session in sessions:
        session = {"year": args.year, "channel": args.channel, **session}
        prefix = chat_prefix(model, tokenizer, session)
        rows = rerank(model, tokenizer, prefix, device, args.candidates, args.max_tokens,
                      args.temperature, args.top_p, args.weight, args.seed)
        print(f"\n#{session['channel']}")
        for m in session["msgs"]:
            print(f"  > s{m['s']}: {m['text']}")
        for r in rows:
            mark = "  <- plain sampling's first" if r["order"] == min(x["order"] for x in rows) else ""
            print(f"  {r['lift']:+.2f}  {r['text']}{mark}")
        results.append({"session": session, "candidates": [{k: v for k, v in r.items() if k != "tokens"}
                                                           for r in rows]})
    if args.output:
        args.output.write_text(json.dumps({"step": step, "weight": args.weight, "seed": args.seed,
                                           "results": results}, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")


if __name__ == "__main__":
    main()
