"""Unit tests for lm_eval_swap_plain. Fake tokenizer, fake data and a uniform fake model; no GPU, no corpus."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

import lm_eval_context_curve as curve
import lm_eval_swap_plain as plain

WORDS = ["hello", "there", "friend", "cat", "tomcat", "show", "boots", "again"]
SPECIAL = (["<pad>", "<bos>", "<eos>", "<eom>", "<re>", "<photo>", "<img>", "<unk>", "<y2026>",
            "<#general>", "<#other>"] + [f"<s{i}>" for i in range(1, 9)])


class FakeTokenizer:
    """Just enough of lm_tokenizer.Tokenizer for the functions under test."""

    def __init__(self):
        self.vocab = SPECIAL + WORDS
        self.id = {t: i for i, t in enumerate(self.vocab)}

    def session_tokens(self, session, tags=True, known_cats=None):
        out = ["<bos>", f"<y{session['year']}>"]
        if tags:
            channel = f"<#{session['channel']}>"
            out.append(channel if channel in self.id else "<#other>")
        for m in session["msgs"]:
            out.append(f"<s{m['s']}>")
            if m.get("re"):
                out += ["<re>", f"<s{m['re']}>"]
            out += m["text"].split()
            out.append("<eom>")
        return out + ["<eos>"]

    def decode(self, toks):
        return " ".join(t for t in toks if not t.startswith("<"))


class UniformModel(torch.nn.Module):
    """Every next token is equally likely, so every condition scores the same."""

    def __init__(self, vocab_size, context):
        super().__init__()
        self.cfg = SimpleNamespace(max_length=context)
        self.vocab_size = vocab_size

    def forward(self, ids):
        return torch.zeros(ids.shape[0], ids.shape[1], self.vocab_size)


def row(texts, year=2026, channel="general"):
    return {"year": year, "channel": channel,
            "msgs": [{"s": (i % 3) + 1, "text": t} for i, t in enumerate(texts)]}


FIVE = ["hello there", "hello friend", "cat again", "tomcat show boots", "friend there"]


class PrefixTests(unittest.TestCase):
    def test_fitted_matches_context_curve_build_prefix(self):
        header = [1, 2, 3]
        bodies = [[10, 11], [20, 21, 22], [30], [40, 41, 42, 43]]
        for cap in range(0, 12):
            flat = [t for m in plain.fitted(bodies, cap) for t in m]
            self.assertEqual(header + flat, curve.build_prefix(header, bodies, cap))

    def test_conversation_is_header_then_messages_then_speaker(self):
        header, bodies, speaker = [1, 2, 3], [[10, 11], [20]], 7
        ids, chosen = plain.conversation(header, bodies, 100, speaker)
        self.assertEqual(ids, [1, 2, 3, 10, 11, 20, 7])
        self.assertEqual(chosen, bodies)

    def test_conversation_respects_budget(self):
        ids, chosen = plain.conversation([1], [[10, 11], [20, 21, 22]], 3, 7)
        self.assertEqual(ids, [1, 20, 21, 22, 7])
        self.assertEqual(chosen, [[20, 21, 22]])


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.tok = FakeTokenizer()
        self.slots = [self.tok.id[f"<s{i}>"] for i in range(1, 9)]

    def test_targets_need_three_earlier_messages_and_skip_bot_commands(self):
        # index 3 is a bot command ("tomcat show boots"), so it is masked; index 4 is eligible
        _, _, eligible = plain.plan_session(row(FIVE), self.tok, self.slots, 256)
        self.assertEqual(eligible, [4])

    def test_short_session_has_no_targets(self):
        _, _, eligible = plain.plan_session(row(FIVE[:3]), self.tok, self.slots, 256)
        self.assertEqual(eligible, [])

    def test_target_must_fit_the_context(self):
        _, _, eligible = plain.plan_session(row(FIVE), self.tok, self.slots, 3)
        self.assertEqual(eligible, [])

    def test_target_tokens_are_after_speaker_and_end_with_eom(self):
        header, msgs, _ = plain.plan_session(row(FIVE), self.tok, self.slots, 256)
        t = plain.build_target(0, header, msgs, 4, 256)
        self.assertEqual(t.speaker, self.tok.id["<s2>"])
        self.assertEqual(t.tokens[-1], self.tok.id["<eom>"])
        self.assertEqual(len(t.prior), 4)
        self.assertEqual(t.header, [self.tok.id[x] for x in ("<bos>", "<y2026>", "<#general>")])


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.tok = FakeTokenizer()
        self.slots = [self.tok.id[f"<s{i}>"] for i in range(1, 9)]
        self.targets = []
        for n in range(6):
            texts = [FIVE[(n + k) % len(FIVE)] for k in range(5)]
            header, msgs, eligible = plain.plan_session(row(texts), self.tok, self.slots, 256)
            self.targets.append(plain.build_target(n, header, msgs, eligible[0], 256))

    def test_uniform_model_gives_no_lift_and_chance_win_rate(self):
        model = UniformModel(len(self.tok.vocab), 256)
        arrays = plain.score(model, self.targets, self.tok, torch.device("cpu"), 1771)
        for key in ("swap_mean", "none", "parent"):
            np.testing.assert_allclose(arrays[key], arrays["true"], rtol=0, atol=1e-6)
        report = plain.summarise(arrays, 1771)
        self.assertAlmostEqual(report["lift"]["swap"]["nats_per_token"], 0.0, places=6)
        self.assertAlmostEqual(report["pairwise_win_rate"]["point"], 0.5)
        self.assertEqual(report["targets"], 6)
        self.assertEqual(sum(b["targets"] for b in report["by_target_length"].values()), 6)

    def test_speaker_slot_diagnostics_are_rates(self):
        model = UniformModel(len(self.tok.vocab), 256)
        arrays = plain.score(model, self.targets, self.tok, torch.device("cpu"), 1771)
        overlap = plain.summarise(arrays, 1771)["speaker_slot_overlap"]
        for value in overlap.values():
            self.assertTrue(0.0 <= value <= 1.0)


class SummaryTests(unittest.TestCase):
    def arrays(self):
        return {"tokens": np.array([2.0, 2.0, 10.0]), "true": np.array([1.0, 1.0, 3.0]),
                "swap_mean": np.array([2.0, 3.0, 5.0]), "none": np.array([1.0, 2.0, 3.0]),
                "parent": np.array([1.0, 1.0, 4.0]), "wins": np.array([1.0, 0.5, 0.0]),
                "own_slot_seen": np.array([1.0, 0.0, 1.0]), "swap_slot_seen": np.array([0.5, 0.0, 0.25])}

    def test_lifts_win_rate_and_buckets_by_hand(self):
        report = plain.summarise(self.arrays(), 1771)
        self.assertAlmostEqual(report["lift"]["swap"]["nats_per_token"], 5 / 14)
        self.assertAlmostEqual(report["lift"]["no_context"]["nats_per_token"], 1 / 14)
        self.assertAlmostEqual(report["lift"]["previous_removed"]["nats_per_token"], 1 / 14)
        self.assertAlmostEqual(report["pairwise_win_rate"]["point"], 0.5)
        self.assertEqual(set(report["by_target_length"]), {"1-4", "5-12"})
        self.assertEqual(report["by_target_length"]["1-4"]["targets"], 2)
        lo, hi = report["lift"]["swap"]["interval_95"]
        self.assertLessEqual(lo, hi)

    def test_verdict_uses_the_interval(self):
        self.assertEqual(plain.verdict([0.1, 0.2], "A", "B"), "A uses the conversation more")
        self.assertEqual(plain.verdict([-0.2, -0.1], "A", "B"), "B uses the conversation more")
        self.assertEqual(plain.verdict([-0.1, 0.1], "A", "B"), "cannot tell")

    def test_compare_detects_a_consistent_difference(self):
        n = 20
        a = {"tokens": np.full(n, 5.0), "true": np.ones(n), "swap_mean": np.full(n, 2.0)}
        b = {"tokens": np.full(n, 5.0), "true": np.ones(n), "swap_mean": np.ones(n)}
        result = plain.compare("A", a, "B", b, 1771)
        self.assertAlmostEqual(result["swap_lift_A_minus_B_nats_per_token"], 1 / 5)
        self.assertEqual(result["verdict"], "A uses the conversation more")
        same = plain.compare("A", b, "B", b, 1771)
        self.assertEqual(same["verdict"], "cannot tell")


class SwapChoiceTests(unittest.TestCase):
    def test_donors_come_from_other_sessions(self):
        import lm_eval_context_swap as swap

        targets = [plain.Target(s, 4, [1], 2, [3], [[2, 3]]) for s in (0, 0, 1, 1, 2, 2, 3, 4, 5)]
        picks = swap.choose_swaps(targets, 4, 1771)
        for t, donors in zip(targets, picks):
            self.assertEqual(len(donors), 4)
            self.assertTrue(all(targets[d].session != t.session for d in donors))


if __name__ == "__main__":
    unittest.main()
