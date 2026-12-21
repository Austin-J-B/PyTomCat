"""Stage-2 loss terms: self-repeat unlikelihood and the flip margin (lm_stage2_losses.py)."""
import random
import unittest

import torch

import lm_stage2_losses as s2

SP = s2.SP


class FakeTok:
    def __init__(self, words, cats=("eraser", "microwave", "butter")):
        fixed = ["<pad>", "<bos>", "<eos>", "<eom>", "<re>", "<cap>"] + [f"<s{i}>" for i in range(1, 9)]
        emo = [":)", ":(", "(:", "):", "😊", "😢", "😭"]
        cat_tokens = [f for c in cats for f in (c, SP + c)]
        self.vocab = fixed + emo + cat_tokens + words
        self.id = {t: i for i, t in enumerate(self.vocab)}
        self.atomic = set(fixed + emo)
        self.protected = set(cats)


WORDS = [SP + w for w in ("soda", "flavored", "yes", "no", "like", "hate", "the", "cat", "lololol", "meow", "hungry",
                          "is", "fed", "she")] + ["soda", "yes", "no", "lmaooo", "meow"]


def ids(tok, tokens):
    return [tok.id[t] for t in tokens]


def reference_candidates(vocab, row, length):
    """The first (per-token loop) version of repeat_candidates, without its cap: a set of ids per position."""
    inside = s2.message_open(vocab, row)
    out, seen = [], []
    for t in range(length):
        tok = row[t]
        if not inside[t]:
            seen = []
            out.append(set())
            continue
        if tok in vocab.slots and (t == 0 or row[t - 1] != vocab.re):
            seen = []
        if tok == vocab.eom:
            seen = []
            out.append(set())
            continue
        c = vocab.canon[tok]
        if c >= 0 and c not in seen:
            seen.append(c)
        if not seen or not inside[t + 1]:
            out.append(set())
            continue
        target = vocab.canon[row[t + 1]]
        out.append({i for c2 in seen if c2 != target for i in vocab.forms[c2]})
    return out


class RepeatTest(unittest.TestCase):
    def setUp(self):
        self.tok = FakeTok(WORDS)
        self.v = s2.Stage2Vocab(self.tok)

    def test_exempt_words(self):
        for t in [SP + "the", SP + "lololol", SP + "meow", "lmaooo", SP + "yes", SP + "is", SP + "eraser", ":)", "😭"]:
            self.assertEqual(self.v.canon[self.tok.id[t]], -1, t)
        self.assertEqual(self.v.canon[self.tok.id["soda"]], self.v.canon[self.tok.id[SP + "soda"]])
        self.assertGreaterEqual(self.v.canon[self.tok.id[SP + "soda"]], 0)

    def test_candidates_within_message_only(self):
        row = ids(self.tok, ["<bos>", "<s1>", "soda", SP + "flavored", SP + "soda", "<eom>",
                             "<s2>", SP + "soda", SP + "hungry", "<eom>"])
        cand = s2.repeat_candidates(self.v, [row], len(row) - 1)
        soda = {self.tok.id["soda"], self.tok.id[SP + "soda"]}
        flavored = self.tok.id[SP + "flavored"]
        # predicting the second "soda" (input position 3): "flavored" is a negative, soda is not (it is the target)
        at3 = set(cand[0, 3].tolist()) - {-1}
        self.assertEqual(at3, {flavored})
        # after the second soda (position 4, predicting <eom>): both soda forms and flavored
        self.assertEqual(set(cand[0, 4].tolist()) - {-1}, soda | {flavored})
        # the next message starts fresh: predicting "hungry" after "soda" sees only soda (not the first message)
        self.assertEqual(set(cand[0, 7].tolist()) - {-1}, soda)
        # headers and the gap between messages have none
        self.assertEqual(set(cand[0, 0].tolist()), {-1})
        self.assertEqual(set(cand[0, 5].tolist()), {-1})

    def test_re_slot_does_not_open_a_message(self):
        row = ids(self.tok, ["<bos>", "<s1>", SP + "soda", "<eom>", "<s2>", "<re>", "<s1>", SP + "hungry",
                             SP + "soda", "<eom>"])
        cand = s2.repeat_candidates(self.v, [row], len(row) - 1)
        self.assertEqual(set(cand[0, 7].tolist()) - {-1}, {self.tok.id[SP + "hungry"]})

    def test_vectorized_matches_reference_loop(self):
        """The numpy search against the original per-token loop (kept here as the reference) on random
        conversations with headers, <re>, packed <bos> pieces and repeats."""
        words = [self.tok.id[w] for w in WORDS] + [self.tok.id[c] for c in (":)", "😭", SP + "eraser")]
        slots = [self.tok.id[f"<s{i}>"] for i in range(1, 4)]
        rng = random.Random(4)
        for trial in range(60):
            row = [self.tok.id["<bos>"]]
            while len(row) < 60:
                roll = rng.random()
                if roll < 0.05:
                    row.append(self.tok.id["<bos>"])
                row.append(rng.choice(slots))
                if roll > 0.8:
                    row += [self.tok.id["<re>"], rng.choice(slots)]
                row += [rng.choice(words[:6]) if rng.random() < 0.5 else rng.choice(words) for _ in range(rng.randrange(0, 7))]
                if rng.random() < 0.9:
                    row.append(self.tok.id["<eom>"])
            length = len(row) - 1 - rng.randrange(0, 3)
            got = s2.repeat_candidates(self.v, [row], length, k=64)
            want = reference_candidates(self.v, row, length)
            for t in range(length):
                self.assertEqual(set(got[0, t].tolist()) - {-1}, want[t], (trial, t))
                listed = [i for i in got[0, t].tolist() if i >= 0]
                self.assertEqual(len(listed), len(set(listed)))  # each word once

    def test_unlikelihood_value_and_gradient(self):
        logits = torch.randn(1, 4, len(self.tok.vocab), requires_grad=True)
        lse = torch.logsumexp(logits, -1)
        cand = torch.full((1, 4, 3), -1)
        cand[0, 1, 0], cand[0, 2, :2] = 7, torch.tensor([8, 9])
        targets = torch.tensor([[1, 2, 3, -100]])
        loss = s2.unlikelihood(logits, lse, cand, targets)
        p = torch.softmax(logits, -1)[0]
        want = (-torch.log1p(-p[1, 7]) - torch.log1p(-p[2, 8]) - torch.log1p(-p[2, 9])) / 2
        torch.testing.assert_close(loss, want)
        loss.backward()
        self.assertGreater(logits.grad[0, 1, 7].item(), 0)  # pushes the repeated word down

    def test_no_candidates_is_zero(self):
        logits = torch.randn(1, 3, 10)
        z = s2.unlikelihood(logits, torch.logsumexp(logits, -1), torch.full((1, 3, 2), -1), torch.zeros(1, 3).long())
        self.assertEqual(z.item(), 0.0)


class FlipTest(unittest.TestCase):
    def setUp(self):
        self.tok = FakeTok(WORDS)
        self.v = s2.Stage2Vocab(self.tok)

    def conv(self, reply):
        return ids(self.tok, ["<bos>", "<s1>", SP + "eraser", SP + "is", SP + "hungry", "<eom>",
                              "<s3>", SP + "cat", "<eom>"] + reply)

    def test_last_reply_span(self):
        row = self.conv(["<s2>", "<re>", "<s1>", "yes", SP + "she", SP + "is", SP + "fed", ":)", "<eom>"])
        start, end = s2.last_reply(self.v, row)
        self.assertEqual(self.tok.vocab[row[start]], "<s2>")
        self.assertEqual(end, len(row) - 1)
        self.assertIsNone(s2.last_reply(self.v, ids(self.tok, ["<bos>", "<s1>", "yes", "<eom>"])))

    def test_flip_kinds(self):
        row = self.conv(["<s2>", "<re>", "<s1>", "yes", SP + "eraser", SP + "is", SP + "fed", ":)", "<eom>"])
        start, end = s2.last_reply(self.v, row)
        kinds = {k for _, _, k in s2.flip_options(self.v, row, start, end)}
        self.assertEqual(kinds, {"polarity", "emoticon", "cat", "addressee"})
        seen = set()
        for seed in range(40):
            flipped, span, kind = s2.make_flip(self.v, row, random.Random(seed))
            changed = [j for j, (a, b) in enumerate(zip(row, flipped)) if a != b]
            self.assertEqual(len(changed), 1)
            self.assertTrue(span[0] <= changed[0] <= span[1])
            new = self.tok.vocab[flipped[changed[0]]]
            if kind == "polarity":
                self.assertEqual(new, "no")
            if kind == "emoticon":
                self.assertEqual(new, ":(")
            if kind == "cat":
                self.assertIn(new, {SP + "microwave", SP + "butter"})
            if kind == "addressee":
                self.assertEqual(new, "<s3>")
            seen.add(kind)
        self.assertEqual(seen, kinds)

    def test_cat_not_named_before_is_not_flipped(self):
        row = self.conv(["<s2>", SP + "butter", SP + "is", SP + "fed", "<eom>"])
        start, end = s2.last_reply(self.v, row)
        self.assertNotIn("cat", {k for _, _, k in s2.flip_options(self.v, row, start, end)})

    def test_crying_emoji_never_flips(self):
        row = self.conv(["<s2>", "😭", "<eom>"])
        start, end = s2.last_reply(self.v, row)
        self.assertEqual(s2.flip_options(self.v, row, start, end), [])

    def test_span_logprob_and_margin(self):
        row = self.conv(["<s2>", "yes", "<eom>"])
        n = len(row) - 1
        logits = torch.randn(1, n, len(self.tok.vocab), requires_grad=True)
        lse = torch.logsumexp(logits, -1)
        start, end = s2.last_reply(self.v, row)
        lp = s2.span_logprob(logits, lse, [row], [(start, end)])
        logp = torch.log_softmax(logits, -1)[0]
        want = sum(logp[t - 1, row[t]] for t in range(start, end + 1))
        torch.testing.assert_close(lp[0], want)
        loss = s2.flip_margin(lp, lp - 5.0, gap=1.0)
        torch.testing.assert_close(loss, torch.nn.functional.softplus(torch.tensor(-4.0)))

    def test_span_logprob_row_index_and_local_normalizer(self):
        row = self.conv(["<s2>", "yes", "<eom>"])
        n = len(row) - 1
        logits = torch.randn(3, n, len(self.tok.vocab))
        span = s2.last_reply(self.v, row)
        full = s2.span_logprob(logits, torch.logsumexp(logits, -1), [row], [span], index=[2])
        local = s2.span_logprob(logits, None, [row], [span], index=[2])
        torch.testing.assert_close(full, local)
        torch.testing.assert_close(local, s2.span_logprob(logits[2:], None, [row], [span]))

    def test_choose_flips_keep_filter(self):
        good = self.conv(["<s2>", "yes", "<eom>"])
        found, _ = s2.choose_flips(self.v, [good, good], {}, 2, random.Random(0), keep=lambda i, span: i == 1)
        self.assertEqual({f[0] for f in found}, {1})
        self.assertEqual(s2.choose_flips(self.v, [good], {}, 2, random.Random(0), keep=lambda i, span: False),
                         ([], []))

    def test_choose_flips_fixed_count(self):
        good = self.conv(["<s2>", "yes", "<eom>"])
        bad = ids(self.tok, ["<bos>", "<s1>", SP + "soda", "<eom>"])
        found, weights = s2.choose_flips(self.v, [bad, good, bad], {}, 3, random.Random(0))
        self.assertEqual(len(found), 3)
        self.assertEqual(weights, [1.0, 0.0, 0.0])
        self.assertTrue(all(f[0] == 1 for f in found))
        self.assertEqual(s2.choose_flips(self.v, [bad], {}, 2, random.Random(0)), ([], []))

    def test_choose_flips_uses_last_piece(self):
        good = self.conv(["<s2>", "yes", "<eom>"])
        piece2 = ids(self.tok, ["<bos>", "<s1>", SP + "soda", "<eom>"])
        found, _ = s2.choose_flips(self.v, [good + piece2], {0: [len(good), len(piece2)]}, 1, random.Random(0))
        self.assertEqual(found, [])  # the last piece has no reply with context


if __name__ == "__main__":
    unittest.main()
