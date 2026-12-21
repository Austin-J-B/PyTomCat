"""Tests for lm_politics_filter. No network, no ML, no real corpora."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lm_politics_filter as lpf  # noqa: E402


def chat(sid: str, *texts: str, split: str = "train") -> dict:
    return {
        "id": sid,
        "split": split,
        "channel": "public",
        "year": 2025,
        "day": "2025-01-01",
        "cats": [],
        "msgs": [{"s": i + 1, "text": t} for i, t in enumerate(texts)],
    }


def doc(sid: str, text: str) -> dict:
    paras = [p for p in text.split("\n\n") if p.strip()]
    return {
        "id": sid,
        "split": "train",
        "channel": "public",
        "year": 2025,
        "day": "2025-01-01",
        "cats": [],
        "msgs": [{"s": 1, "text": p} for p in paras],
    }


def line(row: dict) -> bytes:
    return (json.dumps(row) + "\n").encode("utf-8")


def run_cli(argv: list[str]) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = lpf.main(argv)
    assert rc == 0
    return buf.getvalue()


class ChatScoringTests(unittest.TestCase):
    def test_drops_clear_political_chat(self):
        v = lpf.score_session(chat("public_1", "trump won the election and the democrats are mad"))
        self.assertTrue(v.drop)
        self.assertGreaterEqual(v.strong_hits, 3)

    def test_keeps_everyday_talk(self):
        everyday = [
            "my birthday party was fun",
            "vote in the poll",
            "club president meeting",
            "play your trump card",
            "the campaign mission is hard",
            "the government shutdown of my brain",
            "which side is left/right on the map?",
            "i woke up late again",
            "pay the bill by friday",
            "primary key is the id column",
            "a pence is a british coin",
        ]
        for text in everyday:
            with self.subTest(text=text):
                self.assertFalse(lpf.score_session(chat("public_x", text)).drop)

    def test_weak_terms_alone_never_drop(self):
        texts = ["party party party party party party party party party party"] * 3
        self.assertFalse(lpf.score_session(chat("public_w", *texts)).drop)

    def test_one_strong_hit_plus_weak_terms_threshold(self):
        # One strong hit scores 1; four weak hits add 4 * 0.25 = 1, reaching 2.
        v = lpf.score_session(chat("public_y", "the senate", "vote policy law bill"))
        self.assertTrue(v.drop)
        v = lpf.score_session(chat("public_z", "the senate", "vote policy"))
        self.assertFalse(v.drop)

    def test_single_message_with_two_strong_hits_drops(self):
        v = lpf.score_session(chat("public_m", "biden and putin", "ok"))
        self.assertTrue(v.drop)

    def test_trump_name_and_card(self):
        self.assertFalse(lpf.score_session(chat("public_t", "trump said so")).drop)
        self.assertEqual(lpf.analyze_text("play your trump card")[0].get("trump"), None)
        self.assertEqual(lpf.analyze_text("trump won")[0].get("trump"), 1)

    def test_bush_needs_first_name(self):
        self.assertEqual(lpf.analyze_text("the bush in the yard")[0], {})
        self.assertEqual(lpf.analyze_text("george bush was")[0].get("george bush"), 1)

    def test_woke_up_is_not_politics(self):
        self.assertEqual(lpf.analyze_text("i woke up")[0], {})
        self.assertIn("woke", lpf.analyze_text("woke culture is bad")[0])


class DocScoringTests(unittest.TestCase):
    def _long_text(self, words: int, extra: str = "") -> str:
        base = ("The village sat beside a quiet river and the farmers grew barley, "
                "oats and small green beans. Children walked to school past the mill. ")
        out = []
        n = 0
        while n < words:
            out.append(base)
            n += len(base.split())
        text = " ".join(out)
        return text + extra

    def test_long_history_doc_with_one_election_is_kept(self):
        text = self._long_text(900, " In 1832 the town held one election for its clerk. ")
        v = lpf.score_session(doc("stage0_hist_1", text))
        self.assertFalse(v.drop)
        self.assertEqual(v.strong_hits, 1)

    def test_dense_senate_doc_is_dropped(self):
        filler = self._long_text(300)
        extra = (" The senate voted, the congress debated, and the election "
                 "returned a senator to the capital. ") * 4
        v = lpf.score_session(doc("stage0_news_1", filler + extra))
        self.assertTrue(v.drop)
        self.assertGreaterEqual(len(v.distinct_terms), 3)

    def test_four_distinct_terms_drop_even_in_long_doc(self):
        text = self._long_text(900, " Congress, the senate, an election, and a ballot. ")
        v = lpf.score_session(doc("stage0_hist_2", text))
        self.assertTrue(v.drop)

    def test_short_doc_not_judged_by_density(self):
        v = lpf.score_session(doc("stage0_short", "A short note about an election."))
        self.assertFalse(v.drop)

    def test_stage0_id_uses_document_rule(self):
        # Chat rule would drop this (2 strong in one message); the doc rule keeps it.
        text = self._long_text(900, " Biden and Putin met. ")
        self.assertFalse(lpf.score_session(doc("stage0_x", text)).drop)
        self.assertTrue(lpf.score_session(chat("public_x", "biden and putin met")).drop)


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, name: str, blobs: list[bytes]) -> str:
        path = os.path.join(self.dir, name)
        with open(path, "wb") as fh:
            fh.write(b"".join(blobs))
        return path

    def test_raw_kept_lines_are_byte_identical(self):
        keep_raw = b'{"id":"public_a","split":"train","msgs":[{"s":1,"text":"my birthday party"}]}\n'
        drop_row = chat("public_b", "trump and the democrats and the election", split="train")
        keep_unicode = ('{"id": "public_c", "split": "train", "msgs": '
                        '[{"s": 1, "text": "café time ☃"}]}\n').encode("utf-8")
        inp = self._write("in.jsonl", [keep_raw, line(drop_row), keep_unicode])
        out = os.path.join(self.dir, "out.jsonl")
        run_cli([inp, out])
        with open(out, "rb") as fh:
            self.assertEqual(fh.read(), keep_raw + keep_unicode)

    def test_val_split_is_never_dropped_but_counted(self):
        political = chat("public_v", "trump and the democrats and the election", split="val")
        inp = self._write("in.jsonl", [line(political)])
        out = os.path.join(self.dir, "out.jsonl")
        report_path = os.path.join(self.dir, "r.json")
        run_cli([inp, out, "--report", report_path])
        with open(out, "rb") as fh:
            self.assertEqual(fh.read(), line(political))
        with open(report_path, encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertEqual(report["per_split"]["val"]["would_drop_untouched"], 1)
        self.assertEqual(report["per_split"]["val"].get("dropped", 0), 0)
        self.assertEqual(report["train_rows_dropped"], 0)

    def test_report_counts(self):
        rows = [
            chat("public_1", "trump and the democrats and the election"),   # drop
            chat("public_2", "my birthday party was fun"),                  # keep
            chat("public_3", "biden and putin"),                            # drop
            chat("public_4", "play your trump card"),                       # keep
            chat("public_5", "the senate"),                                 # keep (score 1)
            chat("public_6", "vote", split="test"),                         # keep (untouched)
        ]
        inp = self._write("in.jsonl", [line(r) for r in rows])
        out = os.path.join(self.dir, "out.jsonl")
        report_path = os.path.join(self.dir, "r.json")
        run_cli([inp, out, "--report", report_path])
        with open(report_path, encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertEqual(report["rows_read"], 6)
        self.assertEqual(report["rows_written"], 4)
        self.assertEqual(report["train_rows_read"], 5)
        self.assertEqual(report["train_rows_dropped"], 2)
        self.assertAlmostEqual(report["train_dropped_share"], 0.4)
        self.assertEqual(report["per_split"]["train"]["kept"], 3)
        self.assertEqual(report["per_split"]["test"]["kept"], 1)
        terms = {t["term"]: t["flagged_sessions"] for t in report["top_strong_terms"]}
        self.assertEqual(terms["trump"], 1)
        self.assertEqual(terms["democrat"], 1)
        self.assertIn("thresholds", report)
        self.assertEqual(len(report["top_strong_terms"]) <= 30, True)

    def test_dry_run_writes_no_output(self):
        inp = self._write("in.jsonl", [line(chat("public_1", "trump and the democrats and the election"))])
        out = os.path.join(self.dir, "out.jsonl")
        run_cli([inp, out, "--dry-run"])
        self.assertFalse(os.path.exists(out))

    def test_limit_and_skip(self):
        rows = [chat("public_%d" % i, "the senate") for i in range(5)]
        inp = self._write("in.jsonl", [line(r) for r in rows])
        report_path = os.path.join(self.dir, "r.json")
        run_cli([inp, "--dry-run", "--skip", "1", "--limit", "2", "--report", report_path])
        with open(report_path, encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertEqual(report["rows_read"], 2)

    def test_examples_refused_for_private_paths(self):
        for name in ("style", "corpus_v2", "discord_export"):
            sub = os.path.join(self.dir, name)
            os.makedirs(sub)
            inp = os.path.join(sub, "sessions.jsonl")
            with open(inp, "wb") as fh:
                fh.write(line(chat("public_1", "trump and the democrats")))
            with self.subTest(path=name), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    lpf.main([inp, "--dry-run", "--examples", "3"])
                self.assertEqual(cm.exception.code, 2)

    def test_examples_print_for_public_path(self):
        inp = self._write("public_in.jsonl", [line(chat("public_1", "trump and the democrats"))])
        out_text = run_cli([inp, "--dry-run", "--examples", "2"])
        self.assertIn("[DROP]", out_text)
        self.assertIn("public_1", out_text)

    def test_seek_fraction_resyncs_to_line_start(self):
        rows = [chat("public_%d" % i, "the senate") for i in range(50)]
        inp = self._write("in.jsonl", [line(r) for r in rows])
        report_path = os.path.join(self.dir, "r.json")
        run_cli([inp, "--dry-run", "--seek-fraction", "0.5", "--report", report_path])
        with open(report_path, encoding="utf-8") as fh:
            report = json.load(fh)
        self.assertGreater(report["rows_read"], 0)
        self.assertLess(report["rows_read"], 50)


if __name__ == "__main__":
    unittest.main()
