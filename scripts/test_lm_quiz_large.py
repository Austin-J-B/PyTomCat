"""Checks for the large cat quiz builder and the quiz evaluation (CPU only, tiny fake data)."""
import collections
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_build_cat_quiz_large as large
import lm_eval_quiz as evalq
import lm_train as lm
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = ROOT / "cache" / "tomcat_lm" / "corpus_v2" / "tokenizer_6000.json"
KNOWN = ["pepper", "boots", "mango", "tiger", "olive"]
FREQ = collections.Counter({"pepper": 40, "boots": 35, "mango": 30, "tiger": 25, "olive": 20})


def row(text, cat="pepper", cats=("pepper",), kind="behavior"):
    return {"text": text, "cats": list(cats), "kind": kind, "day": "2024-05-06",
            "scene_id": "2024-05-06_chan_0", "split": "val"}


class FakeLM(torch.nn.Module):
    """Stands in for the trained model: any deterministic next-token model works for the equivalence check."""

    def __init__(self, vocab, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.cfg = SimpleNamespace(max_length=32)
        self.emb = torch.nn.Embedding(vocab, 8)
        self.head = torch.nn.Linear(8, vocab)

    def forward(self, x):
        return self.head(self.emb(x))


class BuilderTests(unittest.TestCase):
    def test_item_has_old_format_and_split(self):
        rng = random.Random(0)
        item, why = large.make_item(row("pepper knocked the mug off the table again today"), KNOWN, FREQ, rng)
        self.assertIsNone(why)
        self.assertEqual(set(item), {"cat", "kind", "day", "scene_id", "true", "foils", "foil_cats", "split"})
        self.assertEqual(item["cat"], "pepper")
        self.assertEqual(item["split"], "val")
        self.assertEqual(len(item["foils"]), 3)
        self.assertEqual(len(set(item["foil_cats"])), 3)
        self.assertNotIn("pepper", item["foil_cats"])
        for foil, name in zip(item["foils"], item["foil_cats"]):
            self.assertIn(name, foil)
            self.assertNotIn("pepper", foil.casefold())

    def test_foils_keep_case(self):
        rng = random.Random(1)
        item, _ = large.make_item(row("Pepper is the boss of this whole house honestly"), KNOWN, FREQ, rng)
        for foil, name in zip(item["foils"], item["foil_cats"]):
            self.assertTrue(foil.startswith(name.capitalize()))

    def test_rejections(self):
        rng = random.Random(0)
        cases = {
            "kind not quizzed or under 4 words": row("pepper is a good cat today", kind="event"),
            "known cat names other than one": row("pepper and mango both sat on the couch today"),
            "mining label does not identify the cat": row("pepper sat on the couch in the sun today", cats=("boots",)),
            "cat named more than twice": row("pepper pepper pepper sat on the couch in the sun"),
        }
        for reason, r in cases.items():
            item, why = large.make_item(r, KNOWN, FREQ, rng)
            self.assertIsNone(item, reason)
            self.assertEqual(why, reason)

    def test_match_case(self):
        self.assertEqual(large.match_case("PEPPER", "mango"), "MANGO")
        self.assertEqual(large.match_case("Pepper", "mango"), "Mango")
        self.assertEqual(large.match_case("pepper", "mango"), "mango")


class EvalTests(unittest.TestCase):
    def test_item_interval_contains_mean_and_is_tight_for_constant(self):
        lo, hi = evalq.interval(np.ones(50), ["a"] * 25 + ["b"] * 25, "item")
        self.assertEqual((lo, hi), (1.0, 1.0))
        vals = np.array([1.0] * 30 + [0.0] * 30)
        lo, hi = evalq.interval(vals, ["a"] * 30 + ["b"] * 30, "item")
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_cat_interval_is_wider_when_items_correlate(self):
        # Each cat is all right or all wrong: the whole-cat interval must be much wider.
        groups = [f"c{i // 10}" for i in range(100)]
        vals = np.array([1.0 if (i // 10) % 2 == 0 else 0.0 for i in range(100)])
        item_lo, item_hi = evalq.interval(vals, groups, "item")
        cat_lo, cat_hi = evalq.interval(vals, groups, "cat")
        self.assertGreater(cat_hi - cat_lo, item_hi - item_lo)

    def test_verdicts(self):
        self.assertEqual(evalq.verdict([0.01, 0.2], "x", "y"), ("A better", "x"))
        self.assertEqual(evalq.verdict([-0.2, -0.01], "x", "y"), ("B better", "y"))
        self.assertEqual(evalq.verdict([-0.01, 0.2], "x", "y"), ("cannot tell", None))

    def test_compare_counts_only_right(self):
        a = {"credit": np.array([1.0, 1.0, 0.0, 0.5]), "strict": np.array([True, True, False, False])}
        b = {"credit": np.array([1.0, 0.0, 1.0, 0.5]), "strict": np.array([True, False, True, False])}
        out = evalq.compare("A", a, "B", b, ["x", "x", "y", "y"])
        self.assertEqual(out["only_A_right"], 1)
        self.assertEqual(out["only_B_right"], 1)
        self.assertAlmostEqual(out["accuracy_A_minus_B"], 0.0)
        self.assertEqual(out["verdict"], "cannot tell")

    def test_checkpoint_names(self):
        self.assertEqual(evalq.checkpoint_name(Path("a/c05_w320_l6/model_best.pt")), "c05_w320_l6")


@unittest.skipUnless(TOKENIZER_PATH.exists(), "corpus_v2 tokenizer not built")
class ScoringTests(unittest.TestCase):
    def test_item_scores_match_score_quiz(self):
        tok = Tokenizer.load(TOKENIZER_PATH)
        model = FakeLM(len(tok.vocab)).eval()
        items = [
            {"cat": "a", "kind": "bit", "day": "2024-01-01", "scene_id": "s1",
             "true": "the cat sat on the mat and looked at me", "foils": ["the cat sat on the mat and looked at you",
                                                                         "the dog sat on the mat and looked at me",
                                                                         "a bird flew past the window very fast today ok"],
             "foil_cats": ["x", "y", "z"]},
            {"cat": "b", "kind": "looks", "day": "2023-06-06", "scene_id": "s2",
             "true": "short one", "foils": ["short two", "short three", "short four"], "foil_cats": ["x", "y", "z"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.jsonl"
            path.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
            expected = lm.score_quiz(model, tok, path, torch.device("cpu"), model.cfg.max_length, 0)
        credit = []
        for item in items:
            scores = evalq.item_scores(model, tok, item, torch.device("cpu"), model.cfg.max_length)
            best = max(scores)
            winners = [i for i, v in enumerate(scores) if abs(v - best) < 1e-8]
            credit.append(1 / len(winners) if 0 in winners else 0.0)
        self.assertAlmostEqual(float(np.mean(credit)), expected["accuracy"], places=9)


if __name__ == "__main__":
    unittest.main()
