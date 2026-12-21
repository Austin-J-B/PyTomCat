"""Build local-only feeding research splits and an unlabelled review queue.

No bot imports, network requests, automatic semantic labels, or runtime writes.
Content and pseudonym key stay in ignored cache/feeding_language/. Only the
aggregate inventory may be copied into tracked research documentation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CCC_CHANNELS = {
    "feeding-team", "yapper-committee", "purrley-pawsitive-pussy-pals",
    "purrley-pawsitive-pussy-pals-productions", "purrley-pawsitive-poopie-pals-productions",
    "pictures-of-the-cats", "itty-bitty-kitty-commitee", "pet-pictures",
    "tnr-team", "report-new-cats", "fostering-team", "bot-spam",
    "thomas-cat-sandbox", "tomcat-justtext", "events", "events-team",
    "questions-and-suggestions", "public-relations-committee", "announcements",
}


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_for(day: str, train_before="2026-02-01", validation_before="2026-03-01") -> str:
    if day < train_before:
        return "train"
    return "validation" if day < validation_before else "test"


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def numbered_lines(path: Path):
    with path.open(encoding="utf-8", errors="replace") as handle:
        yield from enumerate(handle, 1)


def build(log_dir: Path, out: Path, scope="feeding", train_before="2026-02-01", validation_before="2026-03-01", custom_emoji_mode="generic") -> dict:
    if custom_emoji_mode not in {"generic", "identity"}:
        raise ValueError("Unknown custom emoji mode")
    out.mkdir(parents=True, exist_ok=True)
    key_path = out / "pseudonym.key"
    if not key_path.exists():
        key_path.write_bytes(secrets.token_bytes(32))
    key = key_path.read_bytes()

    def actor(value) -> str:
        return hmac.new(key, str(value).encode("utf-8"), hashlib.sha256).hexdigest()[:16]

    def scrub(text: str) -> str:
        text = re.sub(r"<@!?([0-9]+)>", lambda m: "[PERSON_" + actor(m[1]) + "]", text)
        if custom_emoji_mode == "identity":
            text = re.sub(r"<a?:[^:>]+:([0-9]+)>", lambda m: "[CUSTOM_EMOJI_" + m[1] + "]", text)
        else:
            text = re.sub(r"<a?:[^:>]+:[0-9]+>", "[EMOJI]", text)
        text = re.sub(r"https?://\S+", "[URL]", text)
        return re.sub(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b", "[EMAIL]", text)

    counts = Counter()
    keys = Counter()
    months = Counter()
    channels = Counter()
    rows = []
    histories = defaultdict(list)
    seen = {}
    lengths = []
    for path in sorted(log_dir.rglob("*.ndjson")):
        for line_no, line in numbered_lines(path):
            try:
                event = json.loads(line)
            except ValueError:
                counts["malformed_json_lines"] += 1
                continue
            if not isinstance(event, dict) or event.get("event") != "message":
                continue
            counts["all_channel_message_events"] += 1
            channel = re.sub(r"\s*\([0-9]+\)\s*$", "", str(event.get("channel", ""))).lstrip("#").casefold()
            channel_root = channel.split("/", 1)[0]
            if (scope == "feeding" and channel_root != "feeding-team") or (scope == "ccc" and channel_root not in CCC_CHANNELS):
                counts["messages_outside_selected_channels"] += 1
                continue
            day = path.stem
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
                raise ValueError(f"Cannot infer a day from {path}")
            source = f"{path.relative_to(log_dir).as_posix()}:{line_no}"
            raw = str(event.get("content", ""))
            if scope == "ccc" and ("```" in raw or re.search(r"\b(?:auth\s+(?:code|url)|access_token|refresh_token|authorization:)\b", raw, re.I)):
                counts["code_or_auth_messages_excluded"] += 1
                continue
            text = scrub(raw)
            norm = normalized(text)
            sha = digest(norm)
            split = split_for(day, train_before, validation_before)
            keys.update(event.keys())
            months[day[:7]] += 1
            counts["selected_messages"] += 1
            counts["feeding_messages"] += channel_root == "feeding-team"
            channels[channel_root] += 1
            counts["raw_whitespace_words"] += len(raw.split())
            counts["raw_utf8_bytes"] += len(raw.encode("utf-8"))
            counts["with_precise_timestamp"] += bool(event.get("ts"))
            counts["with_discord_message_id"] += bool(event.get("message_id") or event.get("id"))
            counts["with_reply_id"] += bool(event.get("reply_to_id") or event.get("reply_id"))
            counts["with_attachment_field"] += "attachments" in event
            counts["with_attachments"] += bool(event.get("attachments"))
            lengths.append(len(raw.encode("utf-8")))
            first = seen.get(sha)
            context_key = (day, channel)
            row = {
                "id": digest(source)[:20], "source": source, "day": day,
                "split": split, "channel": channel_root, "actor": actor(event.get("author_id") or event.get("author", "unknown")),
                "timestamp": event.get("ts"), "time_precision": "timestamp" if event.get("ts") else "day_only",
                "discord_id_available": bool(event.get("message_id") or event.get("id")),
                "reply_id_available": bool(event.get("reply_to_id") or event.get("reply_id")),
                "text": text, "attachments": event.get("attachments"),
                "context_ids": histories[context_key][-3:],
                "context_timing_known": False,
                "text_sha256": sha, "duplicate_of": first[0] if first else None,
                "pretrain_eligible": bool(norm) and first is None,
                "annotation": None,
            }
            if first:
                counts["normalized_duplicates"] += 1
                if first[1] != split:
                    counts["duplicates_crossing_time_splits"] += 1
            else:
                seen[sha] = (row["id"], split)
            histories[context_key].append(row["id"])
            rows.append(row)

    write_rows(out / "messages.jsonl", rows)
    split_inventory = {}
    for split in ("train", "validation", "test"):
        kept = [r for r in rows if r["split"] == split and r["pretrain_eligible"]]
        write_rows(out / f"{split}.jsonl", kept)
        split_inventory[split] = {"unique_nonempty_messages": len(kept),
                                 "scrubbed_whitespace_words": sum(len(r["text"].split()) for r in kept),
                                 "scrubbed_utf8_bytes": sum(len(r["text"].encode("utf-8")) for r in kept),
                                 "first_day": min((r["day"] for r in kept), default=None),
                                 "last_day": max((r["day"] for r in kept), default=None)}
    candidates = sorted((r for r in rows if r["pretrain_eligible"] and r["channel"] == "feeding-team"), key=lambda r: digest("review-v1" + r["id"]))
    uniform = candidates[:180]
    hard = re.compile(r"\b(will|later|not|haven.t|hasn.t|isn.t|finished|done|yesterday|already|forgot|maybe|filled)\b|\?", re.I)
    chosen = {r["id"]: {**r, "sampling": "uniform"} for r in uniform}
    enriched = [r for r in candidates if r["id"] not in chosen and hard.search(r["text"])]
    for r in enriched[:120]:
        chosen[r["id"]] = {**r, "sampling": "linguistic_enrichment"}
    write_rows(out / "review_queue.jsonl", list(chosen.values()))
    inventory = {
        "provenance": "Historical local machine logs; no live Discord export. No semantic labels assigned.",
        "scope": scope, "train_before": train_before, "validation_before": validation_before,
        "custom_emoji_mode":custom_emoji_mode,
        "channel_counts": dict(channels),
        "counts": dict(counts), "unique_normalized_texts_including_empty": len(seen),
        "month_counts": dict(months), "message_field_counts": dict(keys),
        "byte_length_median": sorted(lengths)[len(lengths)//2] if lengths else None,
        "byte_length_p95": sorted(lengths)[int(.95 * len(lengths))] if lengths else None,
        "splits": split_inventory,
        "review_queue": {"uniform": len(uniform), "enriched": min(120, len(enriched)), "labels": 0},
        "limits": ["Day-only records have ordering but no safe elapsed-time or reply inference.",
                   "IDs can refer to Discord users or old display labels; identity continuity is not assured.",
                   "Exact deduplication is enforced; paraphrase/near-duplicate grouping still requires review.",
                   "Redaction is partial, not anonymization. Personal text stays in ignored local cache.",
                   "Context IDs preserve same-channel/day order, not proof that messages are related.",
                   "Chronological cutoffs were chosen before pretraining; test text is never used to fit tokenizer or model."]
    }
    (out / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    return inventory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "logs/machine")
    parser.add_argument("--output", type=Path, default=ROOT / "cache/feeding_language/corpus")
    parser.add_argument("--scope", choices=["feeding", "ccc"], default="feeding")
    parser.add_argument("--train-before", default="2026-02-01")
    parser.add_argument("--validation-before", default="2026-03-01")
    parser.add_argument("--custom-emoji-mode", choices=["generic", "identity"], default="generic")
    args = parser.parse_args()
    print(json.dumps(build(args.logs, args.output, args.scope, args.train_before, args.validation_before, args.custom_emoji_mode), indent=2))
