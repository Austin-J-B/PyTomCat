"""Tests for lm_build_catabase_text.py on tiny fake data (no GPU, no real member text)."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import lm_build_catabase_text as cb

HEADER = ["", "Helper", "Last seen date", "Location", "Physical Description", "Birthday estimate",
          "Behavior", "TNR'd?", "Common nicknames", "Comments", "Last seen by"]


def write_csv(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)


def row(name: str, **kw: str) -> list[str]:
    r = [""] * len(HEADER)
    r[0] = name
    r[1] = name.split(".")[0]
    fields = {"Location": 3, "Physical Description": 4, "Birthday estimate": 5, "Behavior": 6,
              "TNR'd?": 7, "Common nicknames": 8, "Comments": 9, "Last seen by": 10}
    for k, v in kw.items():
        r[fields[k]] = v
    return r


class CatabaseTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_cat_name_strips_sheet_number(self) -> None:
        self.assertEqual(cb.cat_name("67. Microwave"), "Microwave")
        self.assertEqual(cb.cat_name("  12.  Airbus A320 Neo "), "Airbus A320 Neo")
        self.assertEqual(cb.cat_name("Plain"), "Plain")

    def test_tidy_collapses_whitespace(self) -> None:
        self.assertEqual(cb.tidy("  a \n\t b  "), "a b")

    def test_redact_removes_contact_and_ids(self) -> None:
        counts: dict[str, int] = {}
        text = ("Loves laps see https://example.com/x and www.foo.org, mail a.b@school.edu "
                "or call 555-123-4567. Ping <@123456789012345678> at 42 Maple Street. Zip 12345 ok.")
        out = cb.redact(text, counts)
        for gone in ("example.com", "foo.org", "a.b@school.edu", "555-123-4567", "<@", "Maple", "12345"):
            self.assertNotIn(gone, out)
        self.assertIn("Loves laps see", out)
        self.assertIn("ok.", out)
        self.assertGreaterEqual(counts["url"], 2)
        self.assertEqual(counts["email"], 1)
        self.assertEqual(counts["phone"], 1)
        self.assertEqual(counts["discord_mention"], 1)
        self.assertEqual(counts["street_address"], 1)

    def test_free_text_only_and_structured_fields_excluded(self) -> None:
        src = self.dir / "sheet.csv"
        write_csv(src, [row("1. Microwave", **{"Location": "Chem Building", "Behavior": "Bold and loud",
                                               "Birthday estimate": "2019-04-18", "Last seen by": "SomeMember",
                                               "TNR'd?": "Yes"})])
        cats, skipped = cb.read_source(src)
        records, summary = cb.build(cats, set())
        fields = {r["field"] for r in records}
        self.assertEqual(fields, {"location", "behavior"})
        self.assertEqual(summary["records"], 2)
        self.assertEqual(summary["words"], 5)  # "Chem Building" (2) + "Bold and loud" (3)
        self.assertNotIn("SomeMember", json.dumps(records))
        self.assertNotIn("2019", json.dumps(records))

    def test_empty_and_fully_redacted_fields_are_dropped(self) -> None:
        src = self.dir / "sheet.csv"
        write_csv(src, [row("2. Twix", **{"Comments": "  ", "Behavior": "http://spam.example"}),
                        row("3. Bagel", **{"Physical Description": "Fat orange tabby."})])
        cats, _ = cb.read_source(src)
        records, summary = cb.build(cats, set())
        self.assertEqual([(r["cat"], r["field"]) for r in records],
                         [("Bagel", "physical_description")])
        self.assertEqual(summary["records_dropped_empty_after_redaction"], 1)
        self.assertEqual(summary["cats"], 2)
        self.assertEqual(summary["cats_with_free_text"], 1)

    def test_quiz_overlap_counts_cats_not_records(self) -> None:
        src = self.dir / "sheet.csv"
        write_csv(src, [row("1. Microwave", **{"Behavior": "Calm."}),
                        row("2. Twix", **{"Behavior": "Shy."}),
                        row("3. Ariel", **{"Behavior": "Fast."})])
        cats, _ = cb.read_source(src)
        _, summary = cb.build(cats, {"microwave", "ariel", "not-in-sheet"})
        self.assertEqual(summary["cats_in_cat_quiz_large"], 2)
        self.assertEqual(summary["quiz_cats_total"], 3)

    def test_main_writes_lines_and_summary_under_private_dir(self) -> None:
        src = self.dir / "sheet.csv"
        write_csv(src, [row("1. Microwave", **{"Behavior": "Calm, likes boxes.",
                                               "Comments": "Seen near 10 Oak Ave."})])
        quiz = self.dir / "quiz.jsonl"
        quiz.write_text(json.dumps({"cat": "microwave"}) + "\n", encoding="utf-8")
        out = cb.ROOT / "cache" / "tomcat_lm" / "catabase" / "_unit_test_tmp"
        try:
            rc = cb.main(["--source", str(src), "--quiz", str(quiz), "--out-dir", str(out.relative_to(cb.ROOT))])
            self.assertEqual(rc, 0)
            lines = [json.loads(x) for x in (out / "catabase_lines.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(lines, [{"cat": "Microwave", "field": "behavior", "text": "Calm, likes boxes."},
                                     {"cat": "Microwave", "field": "comments", "text": "Seen near"}])
            summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summ["cats_in_cat_quiz_large"], 1)
            self.assertEqual(summ["records"], 2)
        finally:
            for p in out.glob("*"):
                p.unlink()
            if out.exists():
                out.rmdir()

    def test_refuses_output_outside_private_dir(self) -> None:
        src = self.dir / "sheet.csv"
        write_csv(src, [row("1. Microwave", **{"Behavior": "Calm."})])
        with self.assertRaises(SystemExit):
            cb.main(["--source", str(src), "--out-dir", str(self.dir / "elsewhere")])


if __name__ == "__main__":
    unittest.main()
