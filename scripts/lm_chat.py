"""Chat with a TomCat LM checkpoint in the terminal (local research only; nothing is sent anywhere).

You are member s1; the model answers as member s2 and keeps the whole conversation as
context (the oldest messages drop off past its 256-token window). Generation uses
lm_sample.generate, so "@" tokens are banned and messages that could ping or that are bot
commands are resampled, as everywhere else.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_chat.py
    (default model: cache/tomcat_lm/prototype_v1)

Commands while chatting:
    /alts N        show N alternative replies each turn (default 1)
    /temp X        sampling temperature (default 0.8)
    /cats a,b      tell the model which cats the chat is about (cats tag); /cats to clear
    /channel NAME  channel tag (default general)
    /reset         start a new conversation
    /quit          leave
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "cache" / "tomcat_lm" / "prototype_v1"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=DEFAULT / "model.pt")
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT / "tokenizer_6000.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tokenizer = Tokenizer.load(args.tokenizer)
    device = torch.device(args.device)
    model, step = lm_sample.load_model(args.model, tokenizer, device)
    banned = lm_sample.banned_ids(tokenizer)
    generator = torch.Generator().manual_seed(args.seed)
    msgs, cats, channel, temp, alts = [], [], "general", 0.8, 1
    print(f"TomCat LM chat: {args.model} (step {step}) on {device}. Type a message; /quit to leave.\n")

    while True:
        try:
            text = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text.startswith("/"):
            cmd, _, rest = text.partition(" ")
            rest = rest.strip()
            if cmd == "/quit":
                return
            if cmd == "/reset":
                msgs = []
                print("(new conversation)\n")
            elif cmd == "/alts" and rest.isdigit():
                alts = max(1, min(8, int(rest)))
            elif cmd == "/temp":
                try:
                    temp = max(0.05, float(rest))
                except ValueError:
                    print("(usage: /temp 0.8)")
            elif cmd == "/cats":
                cats = [c.strip().lower() for c in rest.split(",") if c.strip()]
                unknown = [c for c in cats if c not in tokenizer.protected]
                print(f"(cats: {cats or 'none'}" + (f"; not single tokens: {unknown}" if unknown else "") + ")")
            elif cmd == "/channel" and rest:
                channel = rest
                if f"<#{channel}>" not in tokenizer.id:
                    print("(channel not in the vocabulary; the catch-all channel tag is used)")
            else:
                print(__doc__.split("Commands while chatting:")[1])
            continue

        msgs.append({"s": 1, "text": text})
        session = {"year": 2026, "channel": channel, "msgs": msgs}
        prefix = tokenizer.session_tokens(session, tags=True, known_cats=cats or None)[:-1] + ["<s2>"]
        replies = []
        for _ in range(alts):
            new = lm_sample.generate(model, tokenizer, prefix, device, 1, 80, temp, 0.9, banned, generator)
            lines = lm_sample.render(tokenizer, ["<s2>"] + new)
            body = lines[0].split(": ", 1)[1] if lines and ": " in lines[0] else ""
            replies.append(body.replace("  [cut off]", ""))
        for k, r in enumerate(replies):
            print(f"tomcat{'' if alts == 1 else f' ({k + 1})'}: {r}")
        print()
        msgs.append({"s": 2, "text": replies[0]})  # the first reply stays in the conversation


if __name__ == "__main__":
    main()
