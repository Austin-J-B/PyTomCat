"""Stage machine logs from active files and a backup without restoring runtime state.

Only date-named machine ndjson members are read; tar paths are never extracted.
Prefer the longer version when one file is a byte prefix of the other. The
production backup supersedes a local file containing no message events. Abort
on divergent versions that both contain messages. Local-mirror backups are not
additional conversations and are excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def collect(active: Path, archive_path: Path, out: Path):
    selected = {}
    overlap, extended, nonmessage_overrides = 0, 0, 0

    def has_messages(data):
        for line in data.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("event") == "message":
                return True
        return False

    def accept(day, data, source):
        nonlocal overlap, extended, nonmessage_overrides
        if day in selected:
            overlap += 1
            prior, prior_source = selected[day]
            if data == prior:
                return
            if data.startswith(prior):
                extended += 1
            elif prior.startswith(data):
                return
            elif not has_messages(prior) and "/prod/machine/" in source:
                nonmessage_overrides += 1
            else:
                raise ValueError(f"Divergent log versions for {day}: {prior_source} and {source}")
        selected[day] = (data, source)

    for path in sorted(active.rglob("*.ndjson")):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.stem):
            accept(path.stem, path.read_bytes(), "active/" + path.relative_to(active).as_posix())
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or "/prod/machine/" not in "/" + member.name.replace("\\", "/"):
                continue
            match = re.search(r"(\d{4}-\d{2}-\d{2})\.ndjson$", member.name)
            if match:
                accept(match[1], archive.extractfile(member).read(), "archive/" + member.name)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"days": len(selected), "first_day": min(selected), "last_day": max(selected),
                "overlapping_files_checked": overlap, "archive_prefix_extensions": extended,
                "nonmessage_local_files_superseded": nonmessage_overrides,
                "files": []}
    for day, (data, source) in sorted(selected.items()):
        path = out / day[:7] / (day + ".ndjson")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        manifest["files"].append({"day": day, "source": source, "bytes": len(data),
                                  "sha256": hashlib.sha256(data).hexdigest()})
    (out / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in manifest.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, default=ROOT / "logs/machine")
    parser.add_argument("--archive", type=Path, default=ROOT / "backups/logs-archive-full-20260831.tgz")
    parser.add_argument("--output", type=Path, default=ROOT / "cache/feeding_language/merged_logs")
    args = parser.parse_args()
    collect(args.active, args.archive, args.output)
