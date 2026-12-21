"""Cut the CCC message corpus into "scenes": runs of same-channel, same-day
messages around a cat mention. Scenes are the unit handed to the lore-mining
and densifying agents for the from-scratch TomCat language model.

Research only. Reads and writes ignored local cache; nothing here touches the bot.

    python scripts/lm_build_scenes.py --out cache/tomcat_lm/scenes.jsonl
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import re
from pathlib import Path

CORPUS = Path("cache/feeding_language/ccc_corpus_emoji/messages.jsonl")
PROFILES = Path("cache/catabase/profiles.json")

# Cat names that are also everyday words. They only count as a mention when
# another, unambiguous cat is named in the same window; the agent decides the rest.
AMBIGUOUS = {
    "stop", "ty", "chance", "angel", "ginger", "princess", "butter", "pepper",
    "boots", "eden", "charles", "honda", "rubber", "pencil", "eggs", "radar",
    "simba", "noir", "tang", "alaska", "marley", "snowball", "faye",
}


def load_roster() -> dict[str, dict]:
    profiles = json.loads(PROFILES.read_text(encoding="utf-8"))["profiles"]
    roster = {}
    for prof in profiles.values():
        name = re.sub(r"^\d+\.\s*", "", prof["actual_name"]).strip()
        if name:
            roster[name] = prof
    return roster


EXPORT = Path("cache/tomcat_lm/discord_export/channels")
# Left out of training text: bot/mod records. (AJ chose to include executive-board, 2026-11-16.)
EXCLUDED_CHANNELS = {"logging"}
CENTRAL = dt.timezone(dt.timedelta(hours=-6))


def tidy(text: str) -> str:
    """Make raw Discord text readable without changing the member's words."""
    text = re.sub(r"<a?:(\w+):\d+>", r":\1:", text)      # custom emoji -> :name:
    text = re.sub(r"<@[!&]?\d+>", "@user", text)             # user / role mentions
    text = re.sub(r"<#\d+>", "#channel", text)
    return re.sub(r"https?://\S+", "[URL]", text)


def export_groups() -> dict[tuple[str, str], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for path in sorted(EXPORT.glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            m = json.loads(line)
            channel = m.get("thread_of") or m["channel"]
            if m["author_bot"] or channel in EXCLUDED_CHANNELS or m["channel"] in EXCLUDED_CHANNELS:
                continue
            text = tidy(m.get("content") or "").strip()
            if not text:
                continue
            day = dt.datetime.fromisoformat(m["ts"]).astimezone(CENTRAL).date().isoformat()
            groups[(m["channel"], day)].append(
                {"id": int(m["id"]), "actor": m["author_id"], "text": text, "split": "export"})
    for rows in groups.values():
        rows.sort(key=lambda r: r["id"])
    return groups


def corpus_groups() -> dict[tuple[str, str], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    with CORPUS.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if (row.get("text") or "").strip():
                groups[(row["channel"], row["day"])].append(row)
    return groups


def build(context: int, max_len: int, source: str = "corpus") -> list[dict]:
    roster = load_roster()
    strong = [n for n in roster if n.lower() not in AMBIGUOUS and len(n) >= 4]
    weak = [n for n in roster if n.lower() in AMBIGUOUS]
    strong_re = re.compile(r"\b(" + "|".join(map(re.escape, strong)) + r")\b", re.I)
    weak_re = re.compile(r"\b(" + "|".join(map(re.escape, weak)) + r")\b", re.I)

    groups = export_groups() if source == "export" else corpus_groups()

    scenes = []
    for (channel, day), rows in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        hits = [i for i, r in enumerate(rows) if strong_re.search(r["text"])]
        if not hits:
            continue
        spans: list[list[int]] = []
        for i in hits:
            lo, hi = max(0, i - context), min(len(rows), i + context + 1)
            if spans and lo <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], hi)
            else:
                spans.append([lo, hi])
        for lo, hi in spans:
            for start in range(lo, hi, max_len):
                chunk = rows[start:min(hi, start + max_len)]
                text = "\n".join(r["text"] for r in chunk)
                cats = sorted({m.group(1).lower() for m in strong_re.finditer(text)}
                              | {m.group(1).lower() for m in weak_re.finditer(text)})
                if not strong_re.search(text):
                    continue
                speakers: dict[str, str] = {}
                msgs = []
                for n, r in enumerate(chunk, 1):
                    who = speakers.setdefault(r["actor"], f"u{len(speakers) + 1}")
                    msgs.append({"n": n, "who": who, "text": r["text"]})
                scenes.append({
                    "scene_id": f"{day}_{channel}_{start}",
                    "day": day,
                    "channel": channel,
                    "split": chunk[0]["split"],
                    "cats": cats,
                    "messages": msgs,
                })
    return scenes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("cache/tomcat_lm/scenes.jsonl"))
    ap.add_argument("--source", choices=["corpus", "export"], default="corpus")
    ap.add_argument("--batch-dir", type=Path, help="also write batch_NNNN.txt files of --batch-size scenes")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--context", type=int, default=6)
    ap.add_argument("--max-len", type=int, default=50)
    args = ap.parse_args()

    scenes = build(args.context, args.max_len, args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for s in scenes:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    if args.batch_dir:
        args.batch_dir.mkdir(parents=True, exist_ok=True)
        for n, start in enumerate(range(0, len(scenes), args.batch_size)):
            lines = []
            for s in scenes[start:start + args.batch_size]:
                lines.append(f"=== scene_id: {s['scene_id']}")
                lines.append(f"channel: {s['channel']}")
                lines.append(f"cats that may be mentioned: {', '.join(s['cats'])}")
                lines += [f"{m['n']} {m['who']} " + m["text"].replace("\n", " / ") for m in s["messages"]]
                lines.append("")
            (args.batch_dir / f"batch_{n:04d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    n_msgs = sum(len(s["messages"]) for s in scenes)
    words = sum(len(m["text"].split()) for s in scenes for m in s["messages"])
    by_cat = collections.Counter(c for s in scenes for c in s["cats"])
    print(f"{len(scenes)} scenes, {n_msgs} messages, {words} words")
    print("splits:", dict(collections.Counter(s["split"] for s in scenes)))
    print("top cats:", by_cat.most_common(25))


if __name__ == "__main__":
    main()
