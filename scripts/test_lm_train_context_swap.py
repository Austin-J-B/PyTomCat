"""Pair-hinge maths and same-channel swap choice for the context-swap trial."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_exact_replies import ReplyReference
from lm_eval_context_swap import choose_swaps, same_channel_fallbacks
from lm_train_context_swap import swap_hinge


def ref(session):
    return ReplyReference(session, 0, 1, f"s{session}", "p", "r")


class SwapHingeTests(unittest.TestCase):
    def test_pair_already_beyond_margin_has_no_loss(self):
        losses = torch.tensor([[1.0, 1.0, 9.0], [9.0, 3.0, 3.0]])
        targets = torch.tensor([[5, 6, -100], [-100, 7, 8]])
        loss, gap = swap_hinge(losses, targets, [(0, 0, 2, 1)], margin=0.5)
        self.assertEqual(float(loss), 0.0)
        self.assertAlmostEqual(gap, 2.0)

    def test_zero_gap_pair_costs_exactly_the_margin(self):
        losses = torch.tensor([[1.0, 1.0, 9.0], [9.0, 1.0, 1.0]])
        targets = torch.tensor([[5, 6, -100], [-100, 7, 8]])
        loss, gap = swap_hinge(losses, targets, [(0, 0, 2, 1)], margin=0.5)
        self.assertAlmostEqual(float(loss), 0.5)
        self.assertAlmostEqual(gap, 0.0)

    def test_loss_is_the_mean_over_pairs(self):
        losses = torch.tensor([[1.0, 1.0, 9.0], [1.0, 1.0, 9.0],
                               [9.0, 3.0, 3.0], [9.0, 1.0, 1.0]])
        targets = torch.tensor([[5, 6, -100], [5, 6, -100], [-100, 7, 8], [-100, 7, 8]])
        pairs = [(0, 0, 2, 2), (1, 0, 2, 3)]
        loss, gap = swap_hinge(losses, targets, pairs, margin=0.5)
        self.assertAlmostEqual(float(loss), 0.25)
        self.assertAlmostEqual(gap, 1.0)

    def test_gradient_pushes_swapped_row_up_and_true_row_down(self):
        losses = torch.tensor([[1.0, 1.0, 9.0], [9.0, 1.0, 1.0]], requires_grad=True)
        targets = torch.tensor([[5, 6, -100], [-100, 7, 8]])
        loss, _ = swap_hinge(losses, targets, [(0, 0, 2, 1)], margin=0.5)
        loss.backward()
        self.assertLess(float(losses.grad[1, 1]), 0.0)
        self.assertGreater(float(losses.grad[0, 0]), 0.0)
        self.assertEqual(float(losses.grad[0, 2]), 0.0)

    def test_no_pairs_gives_zero(self):
        losses = torch.zeros(1, 3)
        loss, gap = swap_hinge(losses, torch.zeros(1, 3, dtype=torch.long), [], margin=0.5)
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(gap, 0.0)


class SameChannelChoiceTests(unittest.TestCase):
    def setUp(self):
        # Channel A has conversations 0 and 1; channel B has 2, 3 and 4.
        self.refs = [ref(s) for s in (0, 1, 2, 3, 4)]
        self.channel = {0: "A", 1: "A", 2: "B", 3: "B", 4: "B"}
        self.channel_of = lambda r: self.channel[r.session]

    def test_swaps_stay_in_channel_when_it_has_enough_conversations(self):
        for seed in range(20):
            chosen = choose_swaps(self.refs, 2, seed, self.channel_of)
            for i in (2, 3, 4):
                allowed = {2, 3, 4} - {self.refs[i].session}
                self.assertTrue(all(self.refs[j].session in allowed for j in chosen[i]))
                self.assertTrue(all(self.refs[j].session != self.refs[i].session for j in chosen[i]))

    def test_channel_with_too_few_conversations_falls_back_to_any_other(self):
        chosen = choose_swaps(self.refs, 2, 0, self.channel_of)
        # Reply 0 has only one same-channel alternative (session 1), so the pool widens.
        self.assertEqual(len(chosen[0]), 2)
        self.assertNotIn(0, chosen[0])
        self.assertEqual(same_channel_fallbacks(self.refs, 2, self.channel_of), 2)


if __name__ == "__main__":
    unittest.main()
