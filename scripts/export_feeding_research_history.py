"""Bounded, read-only export of feeding-team history using existing bot access.

Only GET requests are issued. No messages, reactions, presence, or state updates.
Credentials are read in-process and never printed. Raw data stays in ignored
cache, separately from training splits. The default bound is 1,000 messages.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from dotenv import dotenv_values
import requests

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=ROOT / "cache/feeding_language/recent_history")
    args = parser.parse_args()
    if not 1 <= args.limit <= 5000:
        parser.error("Use a bounded limit from 1 through 5000")
    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    token = env.get("DISCORD_TOKEN", "")
    channel = str(env.get("CH_FEEDING_TEAM", ""))
    if not token or not channel.isdigit():
        raise SystemExit("Existing bot token/channel configuration unavailable; no requests made.")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bot {token}", "User-Agent": "PyTomCatResearch/1.0"})

    def get(path, params=None):
        for attempt in range(4):
            response = session.get("https://discord.com/api/v10" + path, params=params, timeout=25)
            if response.status_code == 429:
                delay = float(response.json().get("retry_after", 1))
                if delay > 10 or attempt == 3:
                    raise SystemExit("Read-only export rate-limited; stopped without changing Discord state.")
                time.sleep(max(delay, .1))
                continue
            if response.status_code != 200:
                raise SystemExit(f"Read-only Discord request returned HTTP {response.status_code}; stopped.")
            return response.json()
        raise RuntimeError("Unreachable retry state")

    metadata = get(f"/channels/{channel}")
    if metadata.get("name") != "feeding-team":
        raise SystemExit("Configured channel name is not feeding-team; stopped before history retrieval.")
    messages, before = [], None
    while len(messages) < args.limit:
        params = {"limit": min(100, args.limit - len(messages))}
        if before:
            params["before"] = before
        page = get(f"/channels/{channel}/messages", params)
        if not page:
            break
        messages.extend(page)
        before = page[-1]["id"]
    messages.reverse()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for message in messages:
        author = message.get("author") or {}
        reference = message.get("message_reference") or {}
        rows.append({"event":"message", "source":"discord_readonly_history", "id":message["id"],
                     "channel":"feeding-team", "channel_id":channel,
                     "author_id":author.get("id"), "author_bot":bool(author.get("bot")),
                     "content":message.get("content", ""), "ts":message.get("timestamp"),
                     "edited_timestamp":message.get("edited_timestamp"), "reply_to_id":reference.get("message_id"),
                     "attachments":len(message.get("attachments") or []),
                     "image_attachment_count":sum(str(a.get("content_type", "")).startswith("image/") for a in message.get("attachments") or []),
                     "message_type":message.get("type"), "embeds_count":len(message.get("embeds") or [])})
    (args.output / "events.jsonl").write_text("".join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding="utf-8")
    human = [row for row in rows if not row["author_bot"]]
    report={"source":"Bounded live feeding-team GET-only export; kept outside existing train/validation/test splits",
            "messages":len(rows),"human_messages":len(human),"bot_messages":len(rows)-len(human),
            "first_timestamp":rows[0]["ts"] if rows else None,"last_timestamp":rows[-1]["ts"] if rows else None,
            "human_messages_with_reply":sum(bool(row["reply_to_id"]) for row in human),
            "human_messages_with_images":sum(row["image_attachment_count"]>0 for row in human),
            "human_words":sum(len(row["content"].split()) for row in human),
            "limits":"Current content includes edits; deleted messages are unavailable. Metadata does not establish when a photo was taken. No images downloaded or labels assigned."}
    (args.output / "summary.json").write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
