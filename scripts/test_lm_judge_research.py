"""Focused checks for experimental preference and fit signals."""
import unittest
import sqlite3
import tempfile
from pathlib import Path
from contextlib import closing
from unittest import mock

import torch

from lm_judge_committee_check import pair_report
import lm_judge_context_human as context
import lm_ab_review as review
from lm_judge_context_human import label_loss
from lm_reply_fit_signal import ReplyFitSignal


class ResearchJudgeTests(unittest.TestCase):
    def test_both_label_raises_both_scores(self):
        a = torch.tensor([0.], requires_grad=True)
        b = torch.tensor([0.], requires_grad=True)
        label_loss(a, b, torch.tensor([2])).backward()
        self.assertLess(a.grad.item(), 0.)
        self.assertLess(b.grad.item(), 0.)

    def test_preference_label_is_relative(self):
        labels = torch.tensor([0])
        one = label_loss(torch.tensor([1.]), torch.tensor([0.]), labels)
        shifted = label_loss(torch.tensor([6.]), torch.tensor([5.]), labels)
        self.assertTrue(torch.allclose(one, shifted))

    def test_committee_abstains_on_disagreement(self):
        # Pair 0 agrees and is correct; pair 1 disagrees and must not count.
        result = pair_report([(0, 1), (2, 3)], [2., 0., 2., 0.], [1., 0., 0., 1.])
        self.assertEqual((result["pairs"], result["agreement"], result["agreed_correct"]), (2, 1, 1))

    def test_fit_signal_allows_empty_batch(self):
        self.assertEqual(ReplyFitSignal.__new__(ReplyFitSignal).score([]), [])

    def test_reserved_benchmark_never_enters_judge_training_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            private=Path(tmp); directory=private/"ab_review"; directory.mkdir()
            reviewer=review.Review(directory)
            with closing(reviewer._connect()) as db, db:
                for pid in ("train", "benchmark"):
                    db.execute("INSERT INTO cards (prompt,message,a,b,a_features,b_features,choice) VALUES (?,?,?,?,?,?,?)",
                               (pid,"where is the cat?","a","b","[0,0,0]","[1,1,1]","b"))
            def source(pid, reserved):
                return ({"id":pid,"benchmark_holdout":reserved,"parent":0,
                         "context":[{"text":"where is the cat?"}]},{"a":["a"],"b":["b"]},"round")
            sources={"train":[source("train",False)],"benchmark":[source("benchmark",True)]}
            with mock.patch.object(context.corpus,"PRIVATE",private), mock.patch.object(context.human,"ab_sources",return_value=sources):
                rows,missing=context.get_rows()
            self.assertEqual([row["prompt"] for row in rows],["train"])
            self.assertEqual(missing,{})


if __name__ == "__main__":
    unittest.main()
