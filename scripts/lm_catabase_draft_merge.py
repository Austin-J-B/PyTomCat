"""Merge the drafted Catabase rows into one CSV laid out like the Catabase.

Reads cache/tomcat_lm/catabase_draft/out/batch_*.json (written by a drafting
model from the current Catabase plus chat-derived notes) and the read-only
Catabase copy. Dates, TNR status and last-seen come straight from the
Catabase copy and are never taken from the draft. Later batches override
earlier ones for the same cat. Local file only; nothing is uploaded.

    python scripts/lm_catabase_draft_merge.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

BASE = Path("cache/tomcat_lm")
DRAFT = BASE / "catabase_draft"
TEXT = ["location", "physical_description", "behavior", "sex", "nicknames", "comments"]


def main() -> None:
    profiles = json.load(open(BASE / "catabase_profiles.json", encoding="utf-8"))["profiles"]
    drafts: dict[str, dict] = {}
    for path in sorted((DRAFT / "out").glob("batch_*.json")):
        for row in json.load(open(path, encoding="utf-8")):
            drafts[row["key"]] = row
    # A second pass may have shortened the review notes; those win when present.
    for path in sorted((DRAFT / "notes").glob("batch_*.json")):
        for row in json.load(open(path, encoding="utf-8")):
            if row["key"] in drafts:
                drafts[row["key"]]["review_note"] = row["review_note"]
    missing = [k for k in profiles if k not in drafts]
    extra = [k for k in drafts if k not in profiles]
    out = DRAFT / "catabase_draft.csv"
    flagged = changed = 0
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Name", "Location", "Physical Description", "Behavior", "Birthday estimate", "TNR'd", "TNR date",
                    "Sex", "Nicknames", "Comments", "Last seen", "Confirmed to not return",
                    "REVIEW NOTE", "Columns changed", "Current location", "Current description",
                    "Current behavior", "Current nicknames", "Current comments"])
        for key, p in profiles.items():
            d = drafts.get(key) or {}
            get = lambda f: " ".join(str(d.get(f, p.get(f) or "") or "").split())
            sex = get("sex")
            if sex not in ("Male", "Female"):
                sex = p.get("sex") or ""
            note = get("review_note") if d else "NOT DRAFTED: row is the current Catabase text"
            cols = d.get("changed") or []
            flagged += bool(note)
            changed += bool(cols)
            w.writerow([p.get("actual_name") or key, get("location"), get("physical_description"), get("behavior"),
                        p.get("birthday_estimate") or "", p.get("tnrd") or "", p.get("tnr_date") or "", sex,
                        get("nicknames"), get("comments"), p.get("last_seen_date") or "",
                        p.get("confirmed_not_returning") or "", note, ", ".join(cols),
                        p.get("location") or "", p.get("physical_description") or "", p.get("behavior") or "",
                        p.get("nicknames") or "", p.get("comments") or ""])
    print(f"{len(profiles)} rows -> {out}")
    print(f"rows with changes: {changed}; rows with a review note: {flagged}")
    print(f"not drafted: {missing}; drafted but not in Catabase: {extra}")


if __name__ == "__main__":
    main()
