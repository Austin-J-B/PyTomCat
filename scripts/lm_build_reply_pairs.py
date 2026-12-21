"""Index exact in-session Discord replies without writing new training text.

Input is the private provenance corpus made with lm_build_corpus.py's
--provenance-output option. The index stores message references and offsets;
the original privacy-filtered member text stays in that corpus. It is an
experimental data artifact, not a change to the active training corpus.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

PRIVATE = Path("cache/tomcat_lm").resolve()
SPLITS = ("train", "val", "quiz", "test")


def reply_references(session: dict) -> tuple[list[dict], int]:
    """Return exact links whose target is an earlier message in this session."""
    split = session["split"]
    if split not in SPLITS:
        raise ValueError("Unknown data split")
    seen: dict[str, int] = {}
    records, missing = [], 0
    for i, message in enumerate(session["msgs"]):
        source_id = str(message["source_id"])
        if source_id in seen:
            raise ValueError("Duplicate source ID within a session")
        target = message.get("reply_to_id")
        if target:
            target = str(target)
            if target in seen:
                j = seen[target]
                records.append({"session_id": session["id"], "split": split,
                                "reply_index": i, "target_index": j,
                                "reply_source_id": source_id, "target_source_id": target,
                                "intervening_messages": i - j - 1})
            else:
                missing += 1
        seen[source_id] = i
    return records, missing


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=PRIVATE / "corpus_with_reply_ids" / "sessions.jsonl")
    ap.add_argument("--output", type=Path, default=PRIVATE / "reply_pairs_v1")
    args = ap.parse_args()
    source, out = args.source.resolve(strict=True), args.output.resolve()
    if not source.is_relative_to(PRIVATE) or not out.is_relative_to(PRIVATE) or out == PRIVATE or out.exists():
        ap.error("source and new output directory must be inside cache/tomcat_lm")
    out.mkdir(parents=True)
    handles = {split: (out / f"{split}.jsonl").open("w", encoding="utf-8") for split in SPLITS}
    counts = {split: collections.Counter() for split in SPLITS}
    try:
        with source.open(encoding="utf-8") as fh:
            for line in fh:
                session = json.loads(line)
                refs, missing = reply_references(session)
                split = session["split"]
                counts[split]["sessions"] += 1
                counts[split]["outside_or_missing"] += missing
                counts[split]["exact_in_session_replies"] += len(refs)
                counts[split]["immediately_previous"] += sum(r["intervening_messages"] == 0 for r in refs)
                for item in refs:
                    handles[split].write(json.dumps(item, ensure_ascii=False) + "\n")
    finally:
        for fh in handles.values():
            fh.close()
    report = {"source": str(source), "source_sha256": sha256(source), "counts": counts,
              "note": "References only; split and member text come from the provenance corpus. "
                      "Links outside a session are excluded, and must not be imported across splits."}
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({split: dict(values) for split, values in counts.items()}))


if __name__ == "__main__":
    main()
