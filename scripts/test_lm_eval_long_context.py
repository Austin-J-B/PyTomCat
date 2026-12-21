"""Checks for scoring the same targets under different context limits."""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_eval_long_context import score  # noqa: E402


class UniformModel:
    def __init__(self, vocab):
        self.vocab = vocab
        self.inputs = []

    def __call__(self, ids):
        self.inputs.append(ids.tolist()[0])
        return torch.zeros((1, ids.shape[1], self.vocab))


class LongContextTests(unittest.TestCase):
    def test_same_targets_scored_once_with_requested_context(self):
        model = UniformModel(5)
        header, earlier, prefix = [4, 4, 4], [[1] * 9 + [0] for _ in range(40)], [3]
        targets = [2, 3, 4]
        short = score(model, (header, earlier, prefix), targets, 256)
        long = score(model, (header, earlier, prefix), targets, 512)
        self.assertAlmostEqual(short, 3 * math.log(5), places=6)
        self.assertAlmostEqual(long, short, places=6)
        # 256: header + the last 25 whole messages + prefix + 2 target inputs; 512: all 40 messages fit
        self.assertEqual(len(model.inputs[0]), 3 + 250 + 1 + 2)
        self.assertEqual(len(model.inputs[1]), 3 + 400 + 1 + 2)
        for ids in model.inputs:
            self.assertEqual(ids[:4], header + [1])  # the header, then the start of a whole message
            self.assertEqual(ids[-2:], targets[:-1])


if __name__ == "__main__":
    unittest.main()
