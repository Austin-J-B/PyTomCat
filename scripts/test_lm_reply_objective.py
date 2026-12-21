"""Focused tests for the staged combined conversation/reply objective."""
import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lm_reply_objective import combined_loss, reply_target_positions  # noqa: E402


class ReplyObjectiveTests(unittest.TestCase):
    def setUp(self):
        names = ["<bos>", "<re>", "<eom>", "<photo>", "<img>"]
        names += [f"<s{i}>" for i in range(1, 9)] + ["hello", "there", "cat"]
        self.t = {name: i for i, name in enumerate(names)}

    def ids(self, names):
        return [self.t[name] for name in names]

    def test_weights_real_reply_text_but_not_markers_or_photo(self):
        row = self.ids(["<bos>", "<s1>", "hello", "<eom>", "<s2>", "<re>", "<s1>",
                        "hello", "there", "<photo>", "cat", "<eom>"])
        self.assertEqual(reply_target_positions(row, self.t), {7, 8})

    def test_reply_without_visible_recipient_gets_no_extra_weight(self):
        row = self.ids(["<bos>", "<s2>", "<re>", "<s1>", "hello", "<eom>"])
        self.assertEqual(reply_target_positions(row, self.t), set())

    def test_separate_messages_and_reply_targets_preserve_relationship(self):
        row = self.ids(["<bos>", "<s6>", "hello", "<eom>", "<s3>", "<re>", "<s6>",
                        "there", "<eom>", "<s1>", "<re>", "<s3>", "hello", "<eom>"])
        self.assertEqual(reply_target_positions(row, self.t), {7, 12})

    def test_one_is_standard_loss_and_ignored_tokens_stay_ignored(self):
        torch.manual_seed(3)
        logits = torch.randn(2, 3, 4, requires_grad=True)
        targets = torch.tensor([[0, 1, -100], [2, 3, 1]])
        mask = torch.tensor([[False, True, True], [True, False, False]])
        baseline = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
        self.assertTrue(torch.allclose(combined_loss(logits, targets, mask, 1), baseline))
        individual = F.cross_entropy(logits.flatten(0, 1), targets.flatten(),
                                     ignore_index=-100, reduction="none").view_as(targets)
        expected = (individual * torch.tensor([[1., 2., 0.], [2., 1., 1.]])).sum() / 7
        loss = combined_loss(logits, targets, mask, 2)
        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertEqual(logits.grad[0, 2].abs().sum().item(), 0)

    def test_bad_weight_is_rejected(self):
        logits, targets = torch.zeros(1, 1, 2), torch.zeros(1, 1, dtype=torch.long)
        with self.assertRaises(ValueError):
            combined_loss(logits, targets, torch.zeros_like(targets, dtype=torch.bool), 0.5)


if __name__ == "__main__":
    unittest.main()
