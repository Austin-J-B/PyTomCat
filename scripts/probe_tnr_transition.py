"""Explore same-cat embedding changes around dated TNR events.

Matches each eligible TNR cat with a distinct non-TNR control photographed
around the same date. Subtracting pre/post prototypes removes static identity
differences, but changes in season, camera, age, or view remain confounders.
This is an exploratory temporal association, not an ear-tip detector.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np

from embedding_trait_poc import _NAME_PREFIX, _auc, _bootstrap_intervals, _load_gallery, _loo_cav_scores, _sha256, _unit
from prepare_tnr_trait_review import tnr_date_bounds
from probe_visual_annotations import nested_ridge_scores


def run(args):
    with args.descriptions.open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.reader(stream))
    header = table.pop(0)
    columns = [header.index(n) for n in ("TNR'd?", "TNR date", "Location")]
    profiles = {_NAME_PREFIX.sub("", row[0]).strip().casefold():
                {name:row[index] for name,index in zip(("status", "date", "location"), columns)}
                for row in table if row and row[0].strip() and len(row)>max(columns)}
    dates = {}
    with args.photo_metadata.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            serial = re.search(r"sn?(\d+)", row.get("Serial Number", ""), re.I)
            try:
                timestamp = datetime.fromisoformat(row["Timestamp"].replace("Z", "+00:00"))
                if timestamp.tzinfo is None:
                    continue
            except (ValueError, KeyError):
                continue
            if serial:
                dates[int(serial[1])] = timestamp.astimezone(ZoneInfo(args.record_timezone)).date()
    embeddings, _, names, _ = _load_gallery(args.gallery)
    embeddings = embeddings.astype(np.float64)
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    with np.load(args.gallery, allow_pickle=True) as data:
        records = json.loads(str(data["meta"].item()))["records"]
    by_cat, used = {}, set()
    for i, (name, record) in enumerate(zip(names, records)):
        serial, crop = record.get("serial"), record.get("crop")
        key = (serial, crop, name.casefold())
        if serial not in dates or key in used:
            continue
        used.add(key)
        by_cat.setdefault(name.casefold(), []).append((i, dates[serial]))

    def around(name, event):
        before, after = [], []
        for index, when in by_cat.get(name, []):
            offset = (when-event).days
            if -args.window_days <= offset < 0:
                before.append(index)
            elif 0 < offset <= args.window_days:
                after.append(index)
        if min(len(before), len(after)) < args.min_photos:
            return None
        pre = _unit(embeddings[before].mean(axis=0))
        post = _unit(embeddings[after].mean(axis=0))
        return {"before_indices": before, "after_indices": after,
                "n_before": len(before), "n_after": len(after),
                "pre_post_cosine": float(pre@post), "difference": post-pre}

    treated, excluded = [], []
    for name, profile in profiles.items():
        if profile["status"].strip().casefold() != "yes":
            continue
        bounds = tnr_date_bounds(profile["date"])
        if bounds is None or bounds[0] != bounds[1]:
            excluded.append({"cat": name, "reason": "not an exact procedure date"})
            continue
        pair = around(name, bounds[0])
        if pair is None:
            excluded.append({"cat": name, "reason": "insufficient pre/post photos in window"})
            continue
        treated.append({"cat": name, "event_date": bounds[0], "location": profile["location"], **pair})
    controls = [n for n,p in profiles.items() if p["status"].strip().casefold() == "no"]
    matched, used_controls = [], set()
    # Deterministic, date-only selection: no embedding scores select controls.
    for target in sorted(treated, key=lambda r:(r["event_date"], r["cat"])):
        candidates = []
        for name in controls:
            if name in used_controls:
                continue
            pair = around(name, target["event_date"])
            if pair is not None:
                same_site = bool(target["location"]) and profiles[name]["location"] == target["location"]
                candidates.append((not same_site, -min(pair["n_before"],pair["n_after"]), name, pair))
        if not candidates:
            continue
        _, _, name, pair = min(candidates, key=lambda r:r[:3])
        used_controls.add(name)
        matched.append((target, {"cat": name, "event_date": target["event_date"],
                                 "location": profiles[name]["location"], **pair}))
    result = {"metadata": {"gallery_sha256": _sha256(args.gallery), "descriptions_sha256": _sha256(args.descriptions),
                            "photo_metadata_sha256": _sha256(args.photo_metadata), "window_days": args.window_days,
                            "procedure_date_timezone": args.record_timezone,
                            "min_photos_per_side": args.min_photos, "matching": "unique controls, same date, prefer same recorded colony",
                            "same_day_photos": "excluded", "target": "TNR-associated temporal change; not verified ear anatomy"},
              "eligible_tnr_cats": len(treated), "matched_pairs": len(matched), "exclusions": excluded}
    summary = []
    for target, control in matched:
        for label, row in ((1, target), (0, control)):
            summary.append({k:(v.isoformat() if k == "event_date" else v) for k,v in row.items() if k != "difference"} | {"tnr_event": label})
    result["matched_cats"] = summary
    if len(matched) >= 4:
        x = np.stack([r["difference"] for pair in matched for r in pair])
        y = np.tile([1, 0], len(matched))
        # Keep all matched pairs from a procedure calendar date out together.
        cav, ridge = np.empty(len(y)), np.empty(len(y))
        from embedding_trait_poc import _final_cav
        from probe_visual_annotations import fit_ridge_direction
        event_dates = [pair[0]["event_date"] for pair in matched]
        for event_date in sorted(set(event_dates)):
            test = np.repeat([when == event_date for when in event_dates], 2)
            direction, threshold, scale = _final_cav(x[~test], y[~test])
            cav[test] = (x[test]@direction-threshold)/scale
            # Hyperparameter selection is training-only LOO; exact event pair is still held out.
            direction, threshold, scale, _ = fit_ridge_direction(x[~test], y[~test])
            ridge[test] = (x[test]@direction-threshold)/scale
        result["evaluation"] = {"split": "leave procedure calendar date out", "held_out_dates": len(set(event_dates)), "cav_auc": _auc(y,cav),
                                "ridge_auc": _auc(y,ridge),
                                "cav_treated_higher_than_matched_control_fraction": float(np.mean(cav[::2]>cav[1::2])),
                                "ridge_treated_higher_than_matched_control_fraction": float(np.mean(ridge[::2]>ridge[1::2]))}
    else:
        result["evaluation"] = {"status": "fewer than four matched pairs; no probe fitted"}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"transition.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Same-cat pre/post TNR comparison", "",
             f"Window: ±{args.window_days} days; at least {args.min_photos} photos on each side; same-day photos excluded. "
             f"Eligible TNR cats: {len(treated)}; matched distinct controls: {len(matched)}.", "",
             "Each control uses the same calendar date as its matched TNR cat. A shared recorded colony is preferred. "
             "Subtracting pre/post prototypes reduces static identity differences, but season, camera, pose and age can still change. "
             "Controls have a current No record, not a verified lifetime history.", "",
             "| Cat | TNR event / control | Date | Before / after crops | Pre/post cosine |",
             "|---|---|---|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['cat']} | {'TNR' if row['tnr_event'] else 'control'} | {row['event_date']} | {row['n_before']} / {row['n_after']} | {row['pre_post_cosine']:.3f} |")
    lines.extend(["", "Evaluation: `"+json.dumps(result["evaluation"])+"`", "",
                  "This experiment must not be interpreted as an ear-tip detection accuracy or causal effect of surgery. "
                  "Its small matched sample is exploratory. All pairs sharing a procedure date are held out together, and each cat appears once.", ""])
    (args.output_dir/"transition.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"eligible": len(treated), "matched": len(matched), "evaluation": result["evaluation"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gallery", "descriptions", "photo-metadata", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--window-days", type=int, default=90)
    parser.add_argument("--min-photos", type=int, default=3)
    parser.add_argument("--record-timezone", default="America/Chicago")
    args = parser.parse_args()
    if args.window_days < 1 or args.min_photos < 1:
        parser.error("Require positive window and photo count")
    ZoneInfo(args.record_timezone)
    run(args)
