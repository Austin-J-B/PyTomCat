"""Checks for held-out photo marker and cat identity evaluation."""
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_photo_eval as photo


class TinyTokenizer:
    def __init__(self):
        self.protected = {"eraser", "eggs", "coatl", "twix", "toast", "the freaker"}
        self.vocab = ["<pad>", "<bos>", "<eos>", "<y2025>", "<#chat>", "<s1>", "<s2>", "<re>",
                      "<eom>", "<img>", "<photo>", "<unk>", "hello", "next"]
        self.vocab += [photo.SP + c for c in sorted(self.protected)]
        self.id = {t: i for i, t in enumerate(self.vocab)}

    def _bpe(self, word):
        return [word] if word in self.id else ["<unk>"]

    def encode(self, text):
        return [self.id[text]] if text else []

    def session_tokens(self, row, tags=True):
        out = ["<bos>", "<y2025>"]
        if tags:
            out.append("<#chat>")
        return out + ["<eos>"]


class UniformModel(torch.nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x[0].tolist())
        return torch.zeros((*x.shape, self.vocab))


class PhotoEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tok = TinyTokenizer()
        self.row = {"id": "9_123", "split": "val", "channel": "chat", "year": 2025,
                    "day": "2025-01-01", "cats": ["toast"],
                    "msgs": [{"s": 1, "text": "hello", "photo": ["eraser", "eggs"]},
                             {"s": 2, "re": 1, "text": "next", "img": True},
                             {"s": 1, "text": "hello"}]}

    def test_photo_marker_follows_text_and_no_future_cat_is_in_prefix(self):
        events = list(photo.events(self.row, self.tok, 100))
        self.assertEqual([e["is_photo"] for e in events], [True, False])
        first, later = events
        self.assertEqual(first["history"][-1], self.tok.id["hello"])
        self.assertNotIn(self.tok.id["<photo>"], first["history"])
        self.assertNotIn(self.tok.id[photo.SP + "toast"], first["history"])
        self.assertIn(self.tok.id["<photo>"], later["history"])
        self.assertIn(self.tok.id[photo.SP + "eraser"], later["history"])
        self.assertIn(self.tok.id["<img>"], later["history"])
        self.assertLess(later["history"].index(self.tok.id["hello"]), later["history"].index(self.tok.id["<photo>"]))

    def test_foils_are_seen_in_train_and_never_in_true_multicat_set(self):
        frequencies = {"eraser": 10, "eggs": 11, "toast": 12, "twix": 9, "coatl": 8, "the freaker": 5}
        foils = photo.choose_foils("eraser", {"eraser", "eggs"}, frequencies, 3, random.Random(1))
        self.assertEqual(len(set(foils)), 3)
        self.assertTrue(set(foils).issubset(set(frequencies) - {"eraser", "eggs"}))
        self.assertFalse(photo.choose_foils("eraser", {"eraser", "eggs", "twix", "coatl"}, frequencies, 3, random.Random(1)))

    def test_uniform_logits_give_chance_and_reweighted_brier(self):
        events = list(photo.events(self.row, self.tok, 100))
        model = UniformModel(len(self.tok.vocab))
        samples = {True: [events[0]], False: [events[1]]}
        frequencies = {c: 10 for c in self.tok.protected}
        result = photo.evaluate(model, self.tok, samples, {True: 1, False: 3}, frequencies, 100)
        self.assertEqual(result["cat_identity_given_photo"]["items"], 2)
        self.assertEqual(result["cat_identity_given_photo"]["accuracy"], 0.25)
        self.assertEqual(result["cat_identity_given_photo"]["macro_cat_accuracy"], 0.25)
        p = 1 / len(self.tok.vocab)
        expected = 0.25 * (p - 1) ** 2 + 0.75 * p ** 2
        self.assertAlmostEqual(result["marker"]["brier"], expected, places=6)
        self.assertAlmostEqual(result["marker"]["photo_prevalence"], 0.25)
        # Calls: no-attachment marker, photo marker, then the two cat rankings.
        self.assertEqual(len(model.inputs), 4)
        self.assertEqual(model.inputs[1][-1], self.tok.id["hello"])
        # First cat is conditioned on marker, second on the first true cat.
        self.assertEqual(model.inputs[2][-1], self.tok.id["<photo>"])
        self.assertEqual(model.inputs[3][-1], self.tok.id[photo.SP + "eraser"])

    def test_sampling_excludes_unknown_images_and_uses_train_frequencies_only(self):
        train = {**self.row, "split": "train", "msgs": [{"s": 1, "text": "hello", "photo": ["eraser"]}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in (train, self.row)) + "\n", encoding="utf8")
            counts = photo.train_photo_frequencies(path, self.tok)
            samples, totals, unknown = photo.sample_events(path, self.tok, "val", 100, 10, 7)
        self.assertEqual(dict(counts), {"eraser": 1})
        self.assertEqual((totals[True], totals[False], unknown), (1, 1, 1))
        self.assertEqual((len(samples[True]), len(samples[False])), (1, 1))

    def test_unknown_cat_and_insufficient_foils_do_not_fake_accuracy(self):
        row = {**self.row, "msgs": [{"s": 1, "text": "hello", "photo": ["unknown"]}]}
        event = next(photo.events(row, self.tok, 100))
        model = UniformModel(len(self.tok.vocab))
        result = photo.evaluate(model, self.tok, {True: [event], False: []}, {True: 1, False: 0}, {}, 100)
        self.assertIsNone(result["marker"]["brier"])
        self.assertEqual(result["cat_identity_given_photo"]["unsupported_cat_labels"], 1)
        self.assertIsNone(result["cat_identity_given_photo"]["accuracy"])


if __name__ == "__main__":
    unittest.main()
