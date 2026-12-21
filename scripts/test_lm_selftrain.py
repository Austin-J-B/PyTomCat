import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import lm_selftrain as st


ITEM = {"id": "abc:4", "channel": "general", "year": 2025, "parent": 1, "speaker": 2, "re": 1,
        "real": "yes please", "context": [{"s": 2, "text": "hi all"}, {"s": 1, "text": "should I grab one?"}]}
CANDS = [{"text": "sure"}, {"text": "no"}, {"text": "maybe later"}]


class OptionOrderTest(unittest.TestCase):
    def test_order_is_a_permutation_with_the_real_reply(self):
        order = st.options_for(ITEM, CANDS, 1)
        self.assertEqual(sorted(order), [-1, 0, 1, 2])
        self.assertEqual(order, st.options_for(ITEM, CANDS, 1))  # stable, so cached prompts are reused

    def test_passes_see_different_orders(self):
        orders = {tuple(st.options_for(ITEM, CANDS, seed)) for seed in range(1, 8)}
        self.assertGreater(len(orders), 1)

    def test_prompt_lists_options_in_that_order(self):
        order = st.options_for(ITEM, CANDS, 2)
        prompt = st.grade_prompt(ITEM, CANDS, order)
        listed = [line.split(". ", 1)[1] for line in prompt.splitlines() if line[:1].isdigit()]
        self.assertEqual(listed, ["yes please" if k < 0 else CANDS[k]["text"] for k in order])
        self.assertIn("<-- MESSAGE BEING REPLIED TO", prompt)

    def test_photo_parent(self):
        self.assertFalse(st.photo_parent(ITEM))
        photo = {**ITEM, "context": [ITEM["context"][0], {**ITEM["context"][1], "photo": "a cat"}]}
        self.assertTrue(st.photo_parent(photo))


class HeldoutRoundTest(unittest.TestCase):
    def test_heldout_report_cannot_export_training_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            (out / "prompt_manifest.json").write_text(json.dumps({"split": "val"}), encoding="utf-8")
            with patch.object(st, "round_dir", return_value=out):
                with self.assertRaises(SystemExit):
                    st.report(SimpleNamespace(round="heldout"))
            self.assertFalse((out / "train.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
