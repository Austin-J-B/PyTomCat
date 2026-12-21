"""Use dated TNR records to target a blind visual ear-tip review.

Record-derived labels are weak expectations, never assertions that a clipped
ear is visible. Photos before a known procedure must not receive post-TNR
labels. Date ranges and missing dates are handled explicitly.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np

from embedding_trait_poc import _NAME_PREFIX, _sha256


def tnr_date_bounds(value):
    """Return possible procedure-date bounds, or None for an unknown date."""
    text = str(value).strip()
    if not text:
        return None
    before = text.startswith("<") or bool(re.match(r"by\b", text, re.I))
    cleaned = re.sub(r"^(?:<|by\s*)", "", text, flags=re.I).strip()
    if re.fullmatch(r"\d{4}", cleaned):
        year = int(cleaned)
        try:
            return (None if before else date(year, 1, 1), date(year, 12, 31))
        except ValueError:
            return None
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(cleaned, fmt).date()
            return (None if before else parsed, parsed)
        except ValueError:
            pass
    return None


def expected_at_photo(status, procedure_date, timestamp, timezone_name="America/Chicago"):
    """Return label and explanation. Same-day procedure timing is unknown."""
    status = str(status).strip().casefold()
    if status == "no":
        return 0, "current record says No; weak expectation only, not an intact-ear observation"
    if status != "yes":
        return None, "no usable TNR status"
    try:
        instant = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        if instant.tzinfo is None:
            return None, "photo timestamp lacks timezone"
        photo_date = instant.astimezone(ZoneInfo(timezone_name)).date()
    except ValueError:
        return None, "photo timestamp unavailable"
    bounds = tnr_date_bounds(procedure_date)
    if bounds is None:
        return None, "record says Yes but procedure date is missing or unparseable"
    lower, upper = bounds
    if photo_date >= upper + timedelta(days=1):
        return 1, "photo follows latest possible recorded procedure date"
    if lower is not None and photo_date < lower:
        return 0, "photo predates earliest possible recorded procedure date"
    return None, "photo falls within procedure-date uncertainty"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--negative-controls", type=int, default=32)
    parser.add_argument("--record-timezone", default="America/Chicago")
    args = parser.parse_args()
    if args.negative_controls < 0:
        parser.error("negative-controls must be nonnegative")
    ZoneInfo(args.record_timezone)
    with args.descriptions.open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.reader(stream))
    header = data.pop(0)
    status_col, date_col = header.index("TNR'd?"), header.index("TNR date")
    profiles = {_NAME_PREFIX.sub("", row[0]).strip().casefold(): row
                for row in data if row and row[0].strip()}
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    candidates, controls = [], []
    for row in manifest:
        profile = profiles.get(row["cat"].casefold())
        if profile is None or len(profile) <= max(status_col, date_col):
            continue
        status, procedure_date = profile[status_col], profile[date_col]
        if status.strip().casefold() not in ("yes", "no"):
            continue
        expected, reason = expected_at_photo(status, procedure_date, row["timestamp"], args.record_timezone)
        enriched = {**row, "recorded_tnr_status": status, "recorded_tnr_date": procedure_date,
                    "expected_tip_at_photo": expected, "record_label_reason": reason}
        (candidates if status.strip().casefold() == "yes" else controls).append(enriched)
    rng = np.random.default_rng(20261022)
    if len(controls) > args.negative_controls:
        controls = [controls[int(i)] for i in rng.choice(len(controls), args.negative_controls, replace=False)]
    selected = sorted(candidates+controls, key=lambda row: row["review_id"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"tnr_review_manifest.json").write_text(json.dumps({
        "metadata": {"description_sha256": _sha256(args.descriptions),
                     "source_manifest_sha256": _sha256(args.manifest),
                     "policy": "TNR records select inspection candidates; visible ear labels remain independent",
                     "procedure_date_timezone": args.record_timezone,
                     "record_yes_cats": len(candidates), "record_no_controls": len(controls)},
        "records": selected}, indent=2), encoding="utf-8")
    for batch in range(3):
        ids = [row["review_id"] for row in selected[batch::3]]
        (args.output_dir/f"blind_ids_{batch+1}.json").write_text(json.dumps(ids))
    print(json.dumps({"selected": len(selected), "record_yes": len(candidates),
                      "record_no": len(controls),
                      "dated_post_tnr": sum(row['expected_tip_at_photo'] == 1 for row in candidates),
                      "pre_tnr": sum(row['expected_tip_at_photo'] == 0 for row in candidates)}))


if __name__ == "__main__":
    main()
