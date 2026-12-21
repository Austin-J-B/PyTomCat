"""Read-only export of every readable channel's message history, for the
from-scratch TomCat language model.

Only GET requests are issued: no messages, reactions, presence or state
changes. The bot token is read in-process and never printed. Output stays in
ignored local cache, apart from the existing training and evaluation splits.

Message text is stored exactly as Discord returns it, so custom emoji keep
their `<:name:id>` markup and Unicode emoji keep their full sequences.
Reactions are kept too, since they show how each emoji is used.

    .venv/Scripts/python.exe scripts/export_ccc_history.py
    .venv/Scripts/python.exe scripts/export_ccc_history.py --after 2026-09-01

Re-running skips channels that already finished.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path

import requests
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
API = "https://discord.com/api/v10"
DISCORD_EPOCH_MS = 1420070400000
TEXT_TYPES = {0, 5, 2, 13}   # text, announcement, and the text chat inside voice/stage channels
THREAD_PARENTS = {0, 5, 15}  # those plus forum


def snowflake(date: str) -> str:
    ms = int(dt.datetime.fromisoformat(date).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    return str((ms - DISCORD_EPOCH_MS) << 22)


class Reader:
    def __init__(self, token: str):
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bot {token}",
                                     "User-Agent": "DiscordBot (research-export, 1.0)"})
        self.requests = 0

    def get(self, path: str, params: dict | None = None, allow: tuple[int, ...] = ()):
        for _ in range(8):
            resp = self.session.get(API + path, params=params, timeout=30)
            self.requests += 1
            if resp.status_code == 429:
                time.sleep(min(float(resp.json().get("retry_after", 1)) + 0.1, 60))
                continue
            if resp.status_code in allow:
                return None
            if resp.status_code >= 500:
                time.sleep(2)
                continue
            if resp.status_code != 200:
                raise SystemExit(f"GET {path.split('?')[0]} returned HTTP {resp.status_code}; stopped.")
            remaining = resp.headers.get("X-RateLimit-Remaining")
            if remaining == "0":
                time.sleep(float(resp.headers.get("X-RateLimit-Reset-After", 1)))
            return resp.json()
        raise SystemExit("Too many retries; stopped without changing Discord state.")


def row(msg: dict, channel: str, parent: str | None) -> dict:
    author = msg.get("author") or {}
    ref = msg.get("message_reference") or {}
    return {
        "id": msg["id"],
        "channel": channel,
        "thread_of": parent,
        "channel_id": msg.get("channel_id"),
        "author_id": author.get("id"),
        "author_bot": bool(author.get("bot")),
        "content": msg.get("content", ""),
        "ts": msg.get("timestamp"),
        "edited_ts": msg.get("edited_timestamp"),
        "reply_to_id": ref.get("message_id"),
        "type": msg.get("type"),
        "attachments": len(msg.get("attachments") or []),
        "stickers": [s.get("name") for s in msg.get("sticker_items") or []],
        "reactions": [{"name": (r.get("emoji") or {}).get("name"),
                       "id": (r.get("emoji") or {}).get("id"),
                       "count": r.get("count")} for r in msg.get("reactions") or []],
    }


def export_channel(reader: Reader, cid: str, name: str, parent: str | None,
                   out: Path, after: str | None) -> dict | None:
    path = out / "channels" / f"{name}__{cid}.jsonl"
    done = path.with_suffix(".done.json")
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    count, first, last, before = 0, None, None, None
    with path.open("w", encoding="utf-8") as fh:
        while True:
            params = {"limit": 100}
            if before:
                params["before"] = before
            page = reader.get(f"/channels/{cid}/messages", params, allow=(403, 404))
            if page is None:
                fh.close()
                path.unlink(missing_ok=True)
                return None
            if after:
                page = [m for m in page if int(m["id"]) > int(after)]
            if not page:
                break
            for msg in page:
                fh.write(json.dumps(row(msg, name, parent), ensure_ascii=False) + "\n")
            count += len(page)
            last = last or page[0]["timestamp"]
            first = page[-1]["timestamp"]
            before = page[-1]["id"]
            if len(page) < 100:
                break
    info = {"channel": name, "thread_of": parent, "messages": count, "first": first, "last": last}
    done.write_text(json.dumps(info), encoding="utf-8")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=ROOT / "cache/tomcat_lm/discord_export")
    ap.add_argument("--after", help="Only messages on or after this date (YYYY-MM-DD). Default: all history.")
    args = ap.parse_args()

    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    token, guild = env.get("DISCORD_TOKEN", ""), str(env.get("TARGET_GUILD_ID", ""))
    if not token or not guild.isdigit():
        raise SystemExit("Bot token or guild id unavailable; no requests made.")
    after = snowflake(args.after) if args.after else None
    reader = Reader(token)
    args.output.mkdir(parents=True, exist_ok=True)

    emojis = reader.get(f"/guilds/{guild}/emojis") or []
    (args.output / "emojis.json").write_text(json.dumps(
        [{"id": e["id"], "name": e["name"], "animated": bool(e.get("animated"))} for e in emojis],
        indent=1), encoding="utf-8")

    channels = reader.get(f"/guilds/{guild}/channels")
    names = {c["id"]: c["name"] for c in channels}
    targets: list[tuple[str, str, str | None]] = [
        (c["id"], c["name"], None) for c in channels if c["type"] in TEXT_TYPES]
    for thread in (reader.get(f"/guilds/{guild}/threads/active") or {}).get("threads", []):
        targets.append((thread["id"], thread["name"], names.get(thread.get("parent_id"))))
    for c in channels:
        if c["type"] not in THREAD_PARENTS:
            continue
        before = None
        while True:
            params = {"limit": 100, **({"before": before} if before else {})}
            page = reader.get(f"/channels/{c['id']}/threads/archived/public", params, allow=(403, 404))
            if not page or not page.get("threads"):
                break
            for thread in page["threads"]:
                targets.append((thread["id"], thread["name"], c["name"]))
            if not page.get("has_more"):
                break
            before = page["threads"][-1]["thread_metadata"]["archive_timestamp"]

    results, skipped = [], []
    for cid, name, parent in targets:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)[:60]
        info = export_channel(reader, cid, safe, parent, args.output, after)
        if info is None:
            skipped.append(name)
        else:
            results.append(info)
            print(f"{info['messages']:>8}  {parent + ' > ' if parent else ''}{name}", flush=True)

    with_msgs = [r for r in results if r["messages"]]
    summary = {
        "source": "GET-only Discord history export; current content only (edits applied, deletions absent)",
        "after": args.after,
        "channels_and_threads": len(results),
        "unreadable": skipped,
        "messages": sum(r["messages"] for r in results),
        "first": min((r["first"] for r in with_msgs), default=None),
        "last": max((r["last"] for r in with_msgs), default=None),
        "custom_emoji_defined": len(emojis),
        "requests": reader.requests,
        "per_channel": sorted(results, key=lambda r: -r["messages"]),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_channel"}, indent=1))


if __name__ == "__main__":
    main()
