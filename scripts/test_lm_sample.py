"""Checks for the research sampler's message and reply constraints."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample  # noqa: E402


class TinyTokenizer:
    vocab = ["<pad>", "<bos>", "<eos>", "<eom>", "<re>", "<s1>",
             "<s2>", "<s6>", "ok", "tomcat", "＠"]
    id = {token: i for i, token in enumerate(vocab)}

    def decode(self, tokens):
        return "".join(tokens)


class FakeModel:
    cfg = SimpleNamespace(max_length=64)

    def __init__(self, preferences):
        self.preferences = preferences

    def __call__(self, ids):
        logits = torch.full((1, ids.shape[1], len(TinyTokenizer.vocab)), -100.0)
        last = TinyTokenizer.vocab[ids[0, -1].item()]
        for score, token in enumerate(reversed(self.preferences[last]), start=1):
            logits[0, -1, TinyTokenizer.id[token]] = float(score * 20)
        return logits


class SampleTests(unittest.TestCase):
    def test_reply_target_marker_is_context_only_and_cannot_be_generated(self):
        class MarkerTokenizer:
            vocab = ["<reply_target>", "ok", "@user"]
            id = {token: i for i, token in enumerate(vocab)}
        self.assertEqual(lm_sample.banned_ids(MarkerTokenizer()), [0, 2])

    def sample(self, prefix, preferences, max_tokens=10):
        return lm_sample.generate(FakeModel(preferences), TinyTokenizer(), prefix,
                                  torch.device("cpu"), 1, max_tokens, 1.0, 0.9,
                                  [], torch.Generator().manual_seed(1))

    def test_reply_cannot_target_own_speaker(self):
        got = self.sample(["<bos>", "<s2>", "ok", "<eom>", "<s6>", "<re>"],
                          {"<re>": ["<s6>", "<s2>"], "<s2>": ["ok"], "ok": ["<eom>"]})
        self.assertEqual(got, ["<s2>", "ok", "<eom>"])

    def test_reply_cannot_target_absent_speaker(self):
        got = self.sample(["<bos>", "<s1>", "ok", "<eom>", "<s2>", "<re>"],
                          {"<re>": ["<s6>", "<s1>"], "<s1>": ["ok"], "ok": ["<eom>"]})
        self.assertEqual(got, ["<s1>", "ok", "<eom>"])

    def test_reply_marker_requires_an_earlier_other_speaker(self):
        got = self.sample(["<bos>", "<s1>"],
                          {"<s1>": ["<re>", "ok"], "ok": ["<eom>"]})
        self.assertEqual(got, ["ok", "<eom>"])

    def test_reply_marker_cannot_appear_after_text(self):
        got = self.sample(["<bos>", "<s1>"],
                          {"<s1>": ["ok"], "ok": ["<re>", "<eom>"]})
        self.assertEqual(got, ["ok", "<eom>"])

    def test_retry_limit_does_not_return_command(self):
        got = self.sample(["<bos>", "<s1>"],
                          {"<s1>": ["tomcat"], "tomcat": ["<eom>"]})
        self.assertEqual(got, [])

    def test_unsafe_truncated_message_is_not_returned(self):
        got = self.sample(["<bos>", "<s1>"], {"<s1>": ["tomcat"]}, max_tokens=1)
        self.assertEqual(got, [])

    def test_unsafe_mention_is_not_returned_after_retry_limit(self):
        got = self.sample(["<bos>", "<s1>"],
                          {"<s1>": ["＠"], "＠": ["<eom>"]})
        self.assertEqual(got, [])


if __name__ == "__main__":
    unittest.main()
