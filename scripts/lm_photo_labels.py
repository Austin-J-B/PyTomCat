"""Tie the human-labeled cat photos to the Discord messages they were posted in.

The photo sheet (cache/sheets/photo_metadata_rows.json) has one row per photo:
serial number, CDN link and the cats boxed in it by a labeler. The export only
kept attachment counts, so photos are matched to messages by channel and by
attachment ID, which Discord issues moments before the message that carries it.

Writes cache/tomcat_lm/photo_labels.json:
  "by_message": {message_id: {"cats": [...], "serials": [...]}}
  "by_cat":     {cat: [serial, ...]}   (pool for "send a photo of <cat>")

    python scripts/lm_photo_labels.py
"""
from __future__ import annotations

import bisect
import collections
import json
import re
from pathlib import Path

SHEET = Path("cache/sheets/photo_metadata_rows.json")
EXPORT = Path("cache/tomcat_lm/discord_export/channels")
PICTURES = Path("cache/PicsOfCats/Pictures")
OUT = Path("cache/tomcat_lm/photo_labels.json")
NOT_CATS = {"rejected", "unknown", ""}
MAX_GAP_MS = 15000


def main() -> None:
    raw = json.loads(SHEET.read_text(encoding="utf-8"))["rows"]
    head = raw[0]
    rows = [dict(zip(head, r + [""] * (len(head) - len(r)))) for r in raw[1:]]

    by_channel: dict[str, list[int]] = collections.defaultdict(list)
    for path in EXPORT.glob("*.jsonl"):
        for line in path.open(encoding="utf-8"):
            m = json.loads(line)
            if m["attachments"]:
                by_channel[m["channel_id"]].append(int(m["id"]))
    for ids in by_channel.values():
        ids.sort()

    by_message: dict[str, dict] = {}
    by_cat: dict[str, list[str]] = collections.defaultdict(list)
    labeled = matched = 0
    for r in rows:
        cats = [c.strip().lower() for c in re.split(r"[,;|]+", r["Box Cat IDs"]) if c.strip().lower() not in NOT_CATS]
        cats = list(dict.fromkeys(cats))
        if not cats:
            continue
        labeled += 1
        serial = r["Serial Number"].strip()
        if serial and any((PICTURES / f"{serial}{ext}").exists() for ext in (".jpg", ".png", ".jpeg", ".webp")):
            for c in cats:
                by_cat[c].append(serial)
        link = re.search(r"attachments/(\d+)/(\d+)/", r["Picture Link"])
        ids = by_channel.get(link.group(1)) if link else None
        if not ids:
            continue
        aid = int(link.group(2))
        i = bisect.bisect_left(ids, aid)
        if i < len(ids) and (ids[i] - aid) >> 22 < MAX_GAP_MS:
            entry = by_message.setdefault(str(ids[i]), {"cats": [], "serials": []})
            entry["cats"] = list(dict.fromkeys(entry["cats"] + cats))
            entry["serials"].append(serial)
            matched += 1

    OUT.write_text(json.dumps({"by_message": by_message, "by_cat": by_cat}, ensure_ascii=False), encoding="utf-8")
    print(f"labeled photos: {labeled}  matched to a message: {matched}  messages: {len(by_message)}")
    print(f"cats with a photo on disk: {len(by_cat)}  with 5 or more: {sum(len(v) >= 5 for v in by_cat.values())}")


if __name__ == "__main__":
    main()
