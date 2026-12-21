"""Checks for the context-swap test and the chat-time reranker (no private data)."""
import math
import unittest
from unittest import mock

import torch

import lm_eval_context_swap as swap
import lm_rerank


class Fixed(torch.nn.Module):
    """Always predicts token (position + 1) % 5 with probability ~1."""

    def forward(self, x):
        logits = torch.full((1, x.shape[1], 5), -50.0)
        for i in range(x.shape[1]):
            logits[0, i, (i + 1) % 5] = 50.0
        return logits


class Tok:
    vocab = ["a", "b", "c", "d", "e"]
    id = {t: i for i, t in enumerate(vocab)}


class ContextSwapTest(unittest.TestCase):
    def test_nll_scores_only_the_target(self):
        # prefix occupies positions 0-1, so targets sit at positions 2 and 3
        self.assertAlmostEqual(swap.nll(Fixed(), [0, 0], [2, 3], "cpu"), 0.0, places=4)
        self.assertGreater(swap.nll(Fixed(), [0, 0], [2, 2], "cpu"), 50)

    def test_summary(self):
        events = [{"targets": 2, "true": 2.0, "swap": [4.0, 2.0], "parent_removed": 3.0, "no_context": 6.0},
                  {"targets": 8, "true": 8.0, "swap": [6.0, 14.0], "parent_removed": 8.0, "no_context": 8.0}]
        out = swap.summarise(events, resamples=50)
        self.assertAlmostEqual(out["swap_lift"]["nats_per_token"], (3 + 10 - 10) / 10)
        self.assertAlmostEqual(out["parent_lift"]["nats_per_token"], 0.1)
        self.assertAlmostEqual(out["nats_per_token"]["no_context"], 1.4)
        self.assertAlmostEqual(out["swap_win_rate"], (1 + 0.5 + 0 + 1) / 4)  # one tie, one loss
        self.assertAlmostEqual(out["event_win_rate"], 1.0)
        self.assertEqual({k: v["events"] for k, v in out["by_reply_length"].items()}, {"1-4": 1, "5-12": 1})

    def test_swaps_come_from_other_conversations(self):
        refs = [mock.Mock(session=s) for s in (0, 0, 1, 2)]
        for ref, picks in zip(refs, swap.choose_swaps(refs, 2, 0)):
            self.assertTrue(all(refs[i].session != ref.session for i in picks))


class RerankTest(unittest.TestCase):
    def test_log_prob(self):
        self.assertAlmostEqual(lm_rerank.log_prob(Fixed(), Tok, ["a", "a"], ["c", "d"], "cpu"), 0.0, places=4)
        self.assertLess(lm_rerank.log_prob(Fixed(), Tok, ["a", "a"], ["c", "c"], "cpu"), -50)

    def test_no_context_prefix(self):
        head = ["<bos>", "<y2026>", "<#general>"]
        chat = head + ["<s1>", "hi", "<eom>"]
        self.assertEqual(lm_rerank.no_context_prefix(chat + ["<s2>", "<re>", "<s1>"]), head + ["<s2>"])
        self.assertEqual(lm_rerank.no_context_prefix(chat + ["<s3>"]), head + ["<s3>"])

    def test_generic_reply_loses(self):
        prefix = ["<bos>", "<s1>", "hi", "<eom>", "<s2>", "<re>", "<s1>"]
        replies = iter([["lol", "<eom>"], ["lol", "<eom>"], ["hi", "back", "<eom>"], ["cut", "off"]])
        scores = {("lol", True): -2.0, ("lol", False): -2.0, ("hi", True): -3.0, ("hi", False): -9.0}

        def fake(model, tokenizer, given, reply, device):
            return scores[(reply[0], len(given) == len(prefix))]

        with mock.patch.object(lm_rerank.lm_sample, "generate", lambda *a: next(replies)), \
                mock.patch.object(lm_rerank.lm_sample, "banned_ids", lambda t: []), \
                mock.patch.object(lm_rerank.lm_sample, "render", lambda t, tokens: [" ".join(tokens)]), \
                mock.patch.object(lm_rerank, "log_prob", fake):
            rows = lm_rerank.rerank(None, None, prefix, "cpu", candidates=4)
        self.assertEqual([r["tokens"][0] for r in rows], ["hi", "lol"])  # repeat and cut-off dropped
        self.assertTrue(math.isclose(rows[0]["lift"], 2.0) and math.isclose(rows[1]["lift"], 0.0))


if __name__ == "__main__":
    unittest.main()
