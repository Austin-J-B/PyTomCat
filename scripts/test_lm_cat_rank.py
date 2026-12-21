"""Checks for the cat-rank evaluation (CPU only, tiny fake data, no real corpus or checkpoint)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_eval_cat_rank as rank
import lm_eval_quiz as evalq


class FakeTok:
    """Character-level stand-in with the special tokens the scorer uses."""

    def __init__(self):
        specials = ["<pad>", "<bos>", "<unk>", "<eom>", "<s1>", "<y2024>", "<y2023>"]
        chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ '.")
        self.vocab = specials + chars
        self.id = {t: i for i, t in enumerate(self.vocab)}

    def encode(self, text):
        return [self.id.get(c, self.id["<unk>"]) for c in text]


class CausalFake(torch.nn.Module):
    """Causal: the logits at position t depend only on tokens 0..t (running mean of embeddings)."""

    def __init__(self, vocab, length=32, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.cfg = SimpleNamespace(max_length=length)
        self.emb = torch.nn.Embedding(vocab, 8)
        self.head = torch.nn.Linear(8, vocab)

    def forward(self, x):
        e = self.emb(x)
        counts = torch.arange(1, x.shape[1] + 1, dtype=e.dtype).view(1, -1, 1)
        return self.head(torch.cumsum(e, dim=1) / counts)


ROSTER = ["mango", "olive", "pepper", "tiger"]
ITEM = {"cat": "pepper", "day": "2024-05-06", "split": "val",
        "true": "Pepper knocked the mug off the table, pepper's fault again"}


class SwapTests(unittest.TestCase):
    def test_case_and_possessive_follow_the_match(self):
        self.assertEqual(rank.swap_name("Pepper's bowl is empty", "pepper", "mango"), "Mango's bowl is empty")
        self.assertEqual(rank.swap_name("PEPPER ate", "pepper", "mango"), "MANGO ate")
        self.assertEqual(rank.swap_name("so pepper ate", "pepper", "mango"), "so mango ate")

    def test_whole_words_only(self):
        self.assertEqual(rank.swap_name("peppermint tea and pepper", "pepper", "olive"), "peppermint tea and olive")

    def test_candidates_cover_roster_and_keep_true_line(self):
        cands = rank.candidate_lines(ITEM, ROSTER)
        self.assertEqual([n for n, _ in cands], ROSTER)
        self.assertEqual(dict(cands)["pepper"], ITEM["true"])
        for name, text in cands:
            if name != "pepper":
                self.assertIn(name.capitalize(), text)
                self.assertNotIn("pepper", text.casefold())

    def test_carrier_uses_first_mention_case(self):
        self.assertEqual(rank.carrier(ITEM, "mango"), "Mango")
        self.assertEqual(rank.carrier({**ITEM, "true": "PEPPER sat"}, "olive"), "OLIVE")

    def test_roster_missing_cat_is_an_error(self):
        with self.assertRaises(ValueError):
            rank.candidate_lines(ITEM, ["mango", "olive"])


class RankTests(unittest.TestCase):
    def test_top_scoring_true_cat(self):
        t = rank.rank_terms([5.0, 3.0, 1.0], 0)
        self.assertEqual((t["rr"], t["top1"], t["top5"], t["rank"], t["candidates"]), (1.0, 1.0, 1.0, 1, 3))

    def test_last_place_true_cat(self):
        t = rank.rank_terms([5.0, 3.0, 1.0], 2)
        self.assertAlmostEqual(t["rr"], 1 / 3)
        self.assertEqual((t["top1"], t["top5"], t["rank"]), (0.0, 1.0, 3))

    def test_exact_tie_uses_expected_rank(self):
        t = rank.rank_terms([2.0, 2.0, 1.0], 0)
        self.assertAlmostEqual(t["rr"], 0.75)  # ranks 1 or 2 with equal chance
        self.assertAlmostEqual(t["top1"], 0.5)
        self.assertEqual(t["top5"], 1.0)
        self.assertAlmostEqual(t["rank"], 1.5)
        self.assertTrue(t["tie"])


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.tok = FakeTok()
        self.model = CausalFake(len(self.tok.vocab), length=32)

    def test_batched_scores_match_quiz_scorer(self):
        # Long texts force several context windows; short ones fit in one.
        item = {"true": "pepper " * 9 + "knocked the mug", "foils": ["mango is sleeping on the sofa all day long now", "tiger"],
                "day": "2024-05-06"}
        texts = [item["true"], *item["foils"]]
        expected = evalq.item_scores(self.model, self.tok, item, torch.device("cpu"), self.model.cfg.max_length)
        got = rank.batch_scores(self.model, self.tok, texts, "2024", torch.device("cpu"), batch=2)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-4)

    def test_batch_size_does_not_change_scores(self):
        texts = ["olive is loud", "mango naps", "tiger", "pepper ate the whole bowl of food today"]
        a = rank.batch_scores(self.model, self.tok, texts, "2023", torch.device("cpu"), batch=1)
        b = rank.batch_scores(self.model, self.tok, texts, "2023", torch.device("cpu"), batch=64)
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-4)

    def test_score_item_corrects_by_carrier(self):
        cache = {}
        raw, corrected, true_idx = rank.score_item(self.model, self.tok, ITEM, ROSTER, torch.device("cpu"), cache)
        self.assertEqual(true_idx, ROSTER.index("pepper"))
        carriers = [rank.carrier(ITEM, n) for n in ROSTER]
        for r, c, car in zip(raw, corrected, carriers):
            self.assertAlmostEqual(c, r - cache[("2024", car)], places=5)


class IntervalTests(unittest.TestCase):
    def test_cat_bootstrap_is_deterministic_and_brackets_point(self):
        groups = ["a"] * 10 + ["b"] * 10 + ["c"] * 5
        values = np.r_[np.ones(10), np.zeros(10), np.full(5, 0.5)]
        index = rank.CatIndex(groups)
        first = rank.estimate(values, index, rank.pooled)
        again = rank.estimate(values, index, rank.pooled)
        self.assertEqual(first, again)
        lo, hi = first["interval_95_cats"]
        self.assertLessEqual(lo, first["value"])
        self.assertGreaterEqual(hi, first["value"])
        self.assertAlmostEqual(first["value"], (10 + 0 + 2.5) / 25)

    def test_macro_weights_cats_equally(self):
        groups = ["a"] * 2 + ["b"] * 8
        values = np.array([1.0, 1.0] + [0.0] * 8)
        index = rank.CatIndex(groups)
        self.assertAlmostEqual(rank.estimate(values, index, rank.macro)["value"], 0.5)
        self.assertAlmostEqual(rank.estimate(values, index, rank.pooled)["value"], 0.2)

    def test_verdict(self):
        self.assertEqual(rank.verdict([0.1, 0.2], "x", "y"), ("A better", "x"))
        self.assertEqual(rank.verdict([-0.2, -0.1], "x", "y"), ("B better", "y"))
        self.assertEqual(rank.verdict([-0.1, 0.1], "x", "y"), ("cannot tell", None))


class EndToEndTests(unittest.TestCase):
    def test_evaluate_on_fake_corpus_returns_plain_numbers(self):
        tok = FakeTok()
        model = CausalFake(len(tok.vocab), length=32)
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            train = []
            for cat in ROSTER:
                train += [{"cats": [cat], "text": f"{cat} line {i}"} for i in range(20)]
            with (corpus / "cat_lines_train.jsonl").open("w", encoding="utf-8") as fh:
                for r in train:
                    fh.write(json.dumps(r) + "\n")
            items = [
                {"cat": "pepper", "true": "Pepper sat on the warm laptop again today", "foils": [],
                 "day": "2024-05-06", "split": "quiz"},
                {"cat": "tiger", "true": "tiger chased the laser pointer all over", "foils": [],
                 "day": "2023-01-02", "split": "val"},
                {"cat": "mango", "true": "Mango napped in the sunny window for hours", "foils": [],
                 "day": "2024-02-10", "split": "quiz"},
            ]
            with (corpus / "cat_quiz_large.jsonl").open("w", encoding="utf-8") as fh:
                for it in items:
                    fh.write(json.dumps(it) + "\n")
            out = rank.evaluate(model, tok, corpus, torch.device("cpu"), limit=0, seed=rank.SEED)
            json.dumps(out)  # serializable
            self.assertEqual(out["items"], 3)
            self.assertEqual(out["roster_size"], len(ROSTER))
            self.assertEqual(out["raw_candidates_mean"]["value"], len(ROSTER))
            for mode in ("raw", "corrected"):
                self.assertGreaterEqual(out[f"{mode}_mrr"]["value"], 1 / len(ROSTER))
                self.assertLessEqual(out[f"{mode}_mrr"]["value"], 1.0)
                self.assertEqual(len(out[f"{mode}_mrr"]["interval_95_cats"]), 2)

    def test_output_must_be_under_private_dir(self):
        with self.assertRaises(SystemExit):
            rank.check_output(Path(tempfile.gettempdir()) / "x.json")
        rank.check_output(rank.PRIVATE / "analysis" / "x.json")


if __name__ == "__main__":
    unittest.main()
