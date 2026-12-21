"""Turn the Catabase (CatDatabase sheet export) into per-cat, per-field text lines.

Reads a local CSV export of the CatDatabase worksheet and writes one record per
cat per free-text field that a member actually wrote:

    {"cat": "Microwave", "field": "behavior", "text": "..."}

Text is kept exactly as written; the only change is whitespace tidying (runs of
whitespace become one space, ends stripped). Anything that looks like a URL, an
email, a phone number, a Discord id or mention, a street address or a ZIP code is
removed from the text. Dates, times, ids, yes/no columns and the "Last seen by"
member name are structured or personal, so they are never written out.

Free-text fields: location, physical_description, behavior, nicknames, comments.

Also writes summary.json with counts only (never text): cats, records, words,
records and words per field, redaction counts, and how many Catabase cats also
appear in cat_quiz_large.jsonl.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_build_catabase_text.py \
        --source "cache/location_context/production_20261116/cache/catabase/Catabase - CatDatabase.csv"

Outputs go to cache/tomcat_lm/catabase/ (git-ignored, private). Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "cache" / "location_context" / "production_20261116" / "cache" / "catabase" / "Catabase - CatDatabase.csv"
DEFAULT_QUIZ = ROOT / "cache" / "tomcat_lm" / "corpus_v2" / "cat_quiz_large.jsonl"
DEFAULT_OUT = ROOT / "cache" / "tomcat_lm" / "catabase"

# CSV header (exact, as in the sheet) -> field name used in the output.
FREE_TEXT_HEADERS = {
    "Location": "location",
    "Physical Description": "physical_description",
    "Behavior": "behavior",
    "Common nicknames": "nicknames",
    "Comments": "comments",
}
NAME_COLUMN = 0  # first column holds "N. Name", the sheet's own numbering

# Order matters: longer or more specific patterns first.
REDACTIONS = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("url", re.compile(r"(?:https?://|www\.|discord\.gg/)\S+|\b[\w-]+\.(?:com|org|net|gg|io|edu)(?:/\S*)?\b", re.I)),
    ("discord_mention", re.compile(r"<[@#][!&]?\d+>")),
    ("phone", re.compile(r"(?:\+?1[\s.-]?)?\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")),
    ("long_id", re.compile(r"\b\d{15,21}\b")),
    ("street_address", re.compile(
        r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?[A-Za-z][A-Za-z.]*(?:\s+[A-Za-z][A-Za-z.]*)?\s+"
        r"(?:St|Street|Ave|Avenue|Rd|Road|Dr|Drive|Blvd|Boulevard|Way|Ln|Lane|Ct|Court|Pl|Place|Pkwy|Hwy)\b\.?",
        re.I)),
    ("zip_code", re.compile(r"\b\d{5}(?:-\d{4})?\b")),
]


def tidy(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def redact(text: str, counts: dict[str, int]) -> str:
    """Remove URLs, contact details, ids and addresses; count each kind of removal."""
    for label, pattern in REDACTIONS:
        text, n = pattern.subn("", text)
        if n:
            counts[label] = counts.get(label, 0) + n
    return tidy(text)


def cat_name(raw: str) -> str:
    """'67. Microwave' -> 'Microwave'."""
    return re.sub(r"^\s*\d+\.\s*", "", raw).strip()


def read_source(path: Path) -> tuple[list[dict], int]:
    """Return (cat rows as {'cat': name, field: raw text}), and the count of blank-named rows skipped."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return [], 0
    header = rows[0]
    cols = {}
    for header_name, field in FREE_TEXT_HEADERS.items():
        if header_name not in header:
            raise SystemExit(f"Missing expected column {header_name!r} in source")
        cols[field] = header.index(header_name)
    cats, skipped = [], 0
    for row in rows[1:]:
        raw_name = row[NAME_COLUMN] if len(row) > NAME_COLUMN else ""
        name = cat_name(raw_name)
        if not name:
            if any(c.strip() for c in row):
                skipped += 1
            continue
        entry = {"cat": name}
        for field, idx in cols.items():
            entry[field] = row[idx] if idx < len(row) else ""
        cats.append(entry)
    return cats, skipped


def build(cats: list[dict], quiz_cats: set[str]) -> tuple[list[dict], dict]:
    records: list[dict] = []
    redactions: dict[str, int] = {}
    per_field = {f: {"records": 0, "words": 0} for f in FREE_TEXT_HEADERS.values()}
    dropped_empty = 0
    cats_with_text: set[str] = set()
    for entry in cats:
        for field in per_field:
            text = redact(entry.get(field, ""), redactions)
            if not re.search(r"\w", text):
                if entry.get(field, "").strip():
                    dropped_empty += 1
                continue
            records.append({"cat": entry["cat"], "field": field, "text": text})
            per_field[field]["records"] += 1
            per_field[field]["words"] += len(text.split())
            cats_with_text.add(entry["cat"])
    total_words = sum(v["words"] for v in per_field.values())
    overlap = {c["cat"].lower() for c in cats} & quiz_cats
    summary = {
        "cats": len(cats),
        "cats_with_free_text": len(cats_with_text),
        "records": len(records),
        "words": total_words,
        "per_field": per_field,
        "redactions": dict(sorted(redactions.items())),
        "records_dropped_empty_after_redaction": dropped_empty,
        "cats_in_cat_quiz_large": len(overlap),
        "quiz_cats_total": len(quiz_cats),
    }
    return records, summary


def read_quiz_cats(path: Path) -> set[str]:
    cats: set[str] = set()
    if not path.exists():
        return cats
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cats.add(str(json.loads(line).get("cat", "")).strip().lower())
    cats.discard("")
    return cats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="CatDatabase CSV export")
    ap.add_argument("--quiz", type=Path, default=DEFAULT_QUIZ, help="cat_quiz_large.jsonl, for the overlap count")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="must be under cache/tomcat_lm")
    args = ap.parse_args(argv)

    out_dir = (ROOT / args.out_dir).resolve() if not args.out_dir.is_absolute() else args.out_dir.resolve()
    private_root = (ROOT / "cache" / "tomcat_lm").resolve()
    if private_root not in [out_dir, *out_dir.parents]:
        raise SystemExit("--out-dir must be under cache/tomcat_lm")

    source = args.source if args.source.is_absolute() else ROOT / args.source
    cats, skipped = read_source(source)
    records, summary = build(cats, read_quiz_cats(args.quiz if args.quiz.is_absolute() else ROOT / args.quiz))
    summary["blank_named_rows_with_content_skipped"] = skipped

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "catabase_lines.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (out_dir / "summary.json").open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
