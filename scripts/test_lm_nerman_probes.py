"""Checks for scripts/lm_nerman_probes.py: item lists, the 2x2 contrast, and the probe functions on a tiny model."""
import math
import random
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_nerman_probes as probes
import lm_train
import pretrain_ccc_causal as pilot

WORD_CAT_NAMES = {item[0] for item in probes.WORD_CAT_ITEMS}


def _finite_numbers(obj):
    """Yield every int/float leaf in a nested dict/list (None is skipped)."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _finite_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _finite_numbers(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield obj


class ItemListTest(unittest.TestCase):
    def test_original_word_cat_items_kept(self):
        self.assertEqual(len(probes.WORD_CAT_ITEMS), 18)
        self.assertEqual(probes.WORD_CAT_ITEMS[0][0], "microwave")

    def test_hard_word_cat_items_count_and_names(self):
        self.assertGreaterEqual(len(probes.WORD_CAT_HARD_ITEMS), 24)
        for word, ctx_cat, ctx_obj, cont_cat, cont_obj in probes.WORD_CAT_HARD_ITEMS:
            self.assertIn(word, WORD_CAT_NAMES, f"cat name not in original list: {word}")
            self.assertIn(word, ctx_cat.lower(), "cat context should mention the cat name")
            self.assertEqual(ctx_cat, ctx_cat.lower(), "hard cat contexts are lowercase chat")
            self.assertEqual(ctx_obj, ctx_obj.lower(), "hard object contexts are lowercase chat")
            self.assertNotEqual(cont_cat, cont_obj)

    def test_extended_typo_items_count_and_shape(self):
        self.assertGreaterEqual(len(probes.TYPO_ITEMS_EXTENDED), 40)
        for clean, typo, good, bad in probes.TYPO_ITEMS_EXTENDED:
            self.assertNotEqual(clean, typo)
            self.assertNotEqual(good, bad)

    def test_repeat_items_count(self):
        self.assertGreaterEqual(len(probes.REPEAT_ITEMS), 30)
        for turns in probes.REPEAT_ITEMS:
            self.assertTrue(turns)
            for speaker, text in turns:
                self.assertIn(speaker, (1, 2))
                self.assertTrue(text)

    def test_contrast_is_antisymmetric_when_replies_swap(self):
        rng = random.Random(0)
        for _ in range(200):
            cc, co, oo, oc = (rng.uniform(-30, 0) for _ in range(4))
            # Swapping the cat reply and object reply in both contexts negates the score exactly.
            self.assertAlmostEqual(probes.contrast_2x2(cc, co, oo, oc),
                                   -probes.contrast_2x2(co, cc, oc, oo), places=12)

    def test_contrast_is_zero_when_all_logps_equal(self):
        self.assertEqual(probes.contrast_2x2(-3.0, -3.0, -3.0, -3.0), 0.0)


@unittest.skipUnless(probes.DEFAULT_TOKENIZER.exists(), "tokenizer_6000.json not present")
class ProbeRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = probes.Tokenizer.load(probes.DEFAULT_TOKENIZER)
        cls.head = probes.server_header(cls.tok)
        cls.device = torch.device("cpu")
        torch.manual_seed(0)
        cfg = pilot.CausalConfig(vocab_size=len(cls.tok.vocab), width=32, heads=4, layers=1, feedforward=64,
                                 max_length=512, dropout=0.0, variant="modern")
        cls.model = lm_train.build_model(cfg, cls.tok.id["<pad>"]).eval()

    def test_word_cats_runs_on_old_and_hard_items(self):
        old = probes.eval_word_cats(self.model, self.tok, self.head, self.device)
        hard = probes.eval_word_cats(self.model, self.tok, self.head, self.device, probes.WORD_CAT_HARD_ITEMS)
        self.assertEqual(old["items"], len(probes.WORD_CAT_ITEMS))
        self.assertEqual(hard["items"], len(probes.WORD_CAT_HARD_ITEMS))
        for v in _finite_numbers({"old": old, "hard": hard}):
            self.assertTrue(math.isfinite(v))

    def test_typos_run_on_old_and_extended_items(self):
        old = probes.eval_typos(self.model, self.tok, self.head, self.device)
        ext = probes.eval_typos(self.model, self.tok, self.head, self.device, probes.TYPO_ITEMS_EXTENDED)
        self.assertEqual(ext["items"], len(probes.TYPO_ITEMS_EXTENDED))
        self.assertIsNotNone(ext["margin_retention"])
        for v in _finite_numbers({"old": old, "ext": ext}):
            self.assertTrue(math.isfinite(v))

    def test_repeat_mass_is_zero_without_content_words(self):
        # Candidates are content words (3+ letters, not stopwords or laughs) already used in the message, so a
        # message with none of them has no counted positions. A message with content words always has candidates.
        no_content = [[(1, "ok u up lol, ok?")]]
        r = probes.eval_repeat_mass(self.model, self.tok, self.head, self.device, no_content)
        self.assertEqual(r["positions"], 0)
        self.assertEqual(r["mean_repeat_mass"], 0.0)
        with_content = [[(1, "bringing sandwiches tomorrow, anyone want chips")]]
        r2 = probes.eval_repeat_mass(self.model, self.tok, self.head, self.device, with_content)
        self.assertGreater(r2["positions"], 0)

    def test_repeat_mass_counts_repeats_and_stays_in_unit_interval(self):
        repeat = [[(1, "pizza night at the dorm was great, we should order pizza again")]]
        r = probes.eval_repeat_mass(self.model, self.tok, self.head, self.device, repeat)
        self.assertGreater(r["positions"], 0)
        self.assertGreaterEqual(r["mean_repeat_mass"], 0.0)
        self.assertLessEqual(r["mean_repeat_mass"], 1.0)

    def test_repeat_mass_runs_on_all_items(self):
        r = probes.eval_repeat_mass(self.model, self.tok, self.head, self.device)
        self.assertEqual(r["prompts"], len(probes.REPEAT_ITEMS))
        self.assertTrue(math.isfinite(r["mean_repeat_mass"]))
        self.assertGreater(r["positions"], 0)


if __name__ == "__main__":
    unittest.main()
