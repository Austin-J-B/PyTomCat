"""Verify exact source-ID reply links without copying member text."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_build_reply_pairs import reply_references  # noqa: E402


class ReplyReferenceTests(unittest.TestCase):
    def test_targets_exact_prior_message_even_with_intervening_turns(self):
        session = {"id": "channel_first", "split": "val", "msgs": [
            {"source_id": "1", "s": 1, "text": "one"},
            {"source_id": "2", "s": 1, "text": "two"},
            {"source_id": "3", "s": 2, "text": "three", "reply_to_id": "1"}]}
        records, missing = reply_references(session)
        self.assertEqual(missing, 0)
        self.assertEqual(records[0]["target_index"], 0)
        self.assertEqual(records[0]["reply_index"], 2)
        self.assertEqual(records[0]["intervening_messages"], 1)
        self.assertEqual(records[0]["split"], "val")
        self.assertNotIn("text", records[0])

    def test_outside_or_future_target_is_not_imported(self):
        session = {"id": "x", "split": "train", "msgs": [
            {"source_id": "1", "reply_to_id": "2"},
            {"source_id": "2", "reply_to_id": "other-session"}]}
        records, missing = reply_references(session)
        self.assertEqual(records, [])
        self.assertEqual(missing, 2)

    def test_duplicate_source_id_is_rejected(self):
        with self.assertRaises(ValueError):
            reply_references({"id": "x", "split": "train", "msgs": [{"source_id": "1"}, {"source_id": "1"}]})


if __name__ == "__main__":
    unittest.main()
