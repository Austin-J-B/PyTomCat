"""Checks for the training-only augmentations in lm_train (all off by default)."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_train as lm
from lm_tokenizer import BYTE, SP, Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = ROOT / "cache" / "tomcat_lm" / "corpus_v2" / "tokenizer_4000.json"
SENTENCES = [
    "i think the cats are being weird today lol",
    "Tomcat show me boots",
    "LMAO Eraser is so fat bro :wheeze: \U0001F62D\U0001F62D",
    "don’t stop the presses, we’re fine",
    "Stop chewing the cable again you little monster",
    "the vet said the kitten is growing fast and eating well",
]


def load_tokenizer():
    if not TOKENIZER_PATH.exists():
        raise unittest.SkipTest("v2 4k tokenizer not built")
    return Tokenizer.load(TOKENIZER_PATH)


class SubwordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer()
        cls.table = lm.subword_split_table(cls.tok)

    def test_table_parts_concatenate_to_the_token(self):
        vocab = self.tok.vocab
        self.assertGreater(len(self.table), 1000)
        for tid, (left, right) in self.table.items():
            self.assertEqual(vocab[left] + vocab[right], vocab[tid])

    def test_protected_special_and_byte_tokens_are_never_split(self):
        vocab = self.tok.vocab
        protected_ids = {self.tok.id[n] for n in self.tok.protected if n in self.tok.id}
        protected_ids |= {self.tok.id[SP + n] for n in self.tok.protected if SP + n in self.tok.id}
        self.assertFalse(protected_ids & set(self.table))
        self.assertFalse({self.tok.id[t] for t in self.tok.atomic} & set(self.table))
        for tid in self.table:
            token = vocab[tid]
            self.assertIsNone(BYTE.fullmatch(token))
            self.assertFalse(token.startswith("<") or token.startswith("@") or token.startswith("#"))

    def test_split_share_is_reported_for_4k(self):
        share = len(self.table) / len(self.tok.vocab)
        self.assertGreater(share, 0.3)
        print(f"\n  4k tokenizer: {len(self.table)} of {len(self.tok.vocab)} vocabulary tokens splittable")

    def test_p_zero_returns_identical_list(self):
        ids = self.tok.encode(SENTENCES[0])
        self.assertEqual(lm.subword_dropout(ids, self.table, 0.0, random.Random(1)), ids)

    def test_augmented_ids_decode_to_the_same_text(self):
        rng = random.Random(7)
        for rate in (0.3, 1.0):
            for sentence in SENTENCES:
                ids = self.tok.encode(sentence)
                want = self.tok.decode(ids)
                for _ in range(20):
                    aug = lm.subword_dropout(ids, self.table, rate, rng)
                    self.assertEqual(self.tok.decode(aug), want, (rate, sentence))
            # Random invented sentences (mixed case, apostrophes, emoji, cat names), encoded by the
            # tokenizer, so the decoder's case-marker state is exercised on real encoder output.
            letters = "abcdefghijklmnopqrstuvwxyz"
            for _ in range(200):
                words = []
                for _ in range(rng.randrange(1, 12)):
                    word = "".join(rng.choice(letters) for _ in range(rng.randrange(1, 10)))
                    roll = rng.random()
                    if roll < 0.2:
                        word = word.capitalize()
                    elif roll < 0.3:
                        word = word.upper()
                    elif roll < 0.35:
                        word = word + "’" + "".join(rng.choice(letters) for _ in range(2))
                    words.append(word)
                if rng.random() < 0.2:
                    words.append(rng.choice(sorted(self.tok.protected)))
                text = " ".join(words) + rng.choice(["", " :wheeze:", " \U0001F62D", "!"])
                ids = self.tok.encode(text)
                aug = lm.subword_dropout(ids, self.table, rate, rng)
                self.assertEqual(self.tok.decode(aug), self.tok.decode(ids), text)

    def test_rate_one_splits_and_names_stay_whole(self):
        name = next(iter(self.tok.protected))
        ids = self.tok.encode(f"hello {name} ok the kittens are fine")
        aug = lm.subword_dropout(ids, self.table, 1.0, random.Random(3))
        self.assertGreater(len(aug), len(ids))
        for t in self.tok.tokens(f"hello {name} ok"):
            if t in self.tok.protected or t == SP + name:
                self.assertIn(self.tok.id[t], aug)
        for special in ("<eom>", "<s1>", "<bos>", "<url>", "@user", "<photo>"):
            if special in self.tok.id:
                sid = self.tok.id[special]
                before = ids.count(sid)
                self.assertEqual(aug.count(sid), before)


class MessageAndNoiseTests(unittest.TestCase):
    def test_message_dropout_keeps_at_least_one_and_header(self):
        rng = random.Random(0)
        messages = [[10, 11], [12], [13, 14, 15]]
        for rate in (0.0, 0.5, 0.99):
            for _ in range(50):
                kept = lm.drop_messages(messages, rate, rng)
                self.assertGreaterEqual(len(kept), 1)
                self.assertTrue(all(m in messages for m in kept))
        self.assertEqual(lm.drop_messages(messages, 0.0, rng), messages)

    def test_message_dropout_removes_about_the_rate(self):
        rng = random.Random(5)
        messages = list(range(40))
        kept = sum(len(lm.drop_messages(messages, 0.25, rng)) for _ in range(500))
        self.assertAlmostEqual(kept / (500 * 40), 0.75, delta=0.03)

    def test_body_parts_concatenate_to_body(self):
        tokens = np.arange(1, 30, dtype=np.uint16)
        msg_end = np.array([3, 7, 12, 20, 29], dtype=np.int64)
        sess_msg = np.array([0, 3, 5], dtype=np.int64)
        cache = lm.TokenCache(tokens, msg_end, sess_msg, {"years": [], "channels": [], "days": [], "mentions": {}})
        for session in (0, 1):
            count = cache.message_count(session)
            for start in range(count):
                for stop in range(start + 1, start + 4):
                    parts = cache.body_parts(session, start, stop)
                    self.assertEqual([t for p in parts for t in p], cache.body(session, start, stop))

    def test_input_noise_leaves_targets_position_zero_and_padding(self):
        pad, vocab = 0, 50
        torch.manual_seed(0)
        x = torch.randint(1, vocab, (16, 80))
        x[:, 60:] = pad
        x[:, 0] = 7
        y = torch.randint(1, vocab, (16, 80))
        y_before, x_before = y.clone(), x.clone()
        ordinary = torch.arange(20, 50)
        gen = torch.Generator().manual_seed(9)
        torch_state = torch.get_rng_state()
        out = lm.corrupt_inputs(x, pad, ordinary, 0.1, gen)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
        self.assertTrue(torch.equal(y, y_before))
        self.assertTrue(torch.equal(out[:, 0], x_before[:, 0]))
        self.assertTrue(torch.equal(out[:, 60:], x_before[:, 60:]))
        eligible = torch.zeros_like(x, dtype=torch.bool)
        eligible[:, 1:60] = True
        changed = (out != x_before) & eligible
        self.assertAlmostEqual(changed.sum().item() / eligible.sum().item(), 0.1, delta=0.02)
        self.assertTrue(torch.all(out[changed] >= 20))

    def test_input_noise_zero_is_identity(self):
        x = torch.randint(1, 50, (4, 20))
        before = x.clone()
        gen = torch.Generator().manual_seed(1)
        self.assertTrue(torch.equal(lm.corrupt_inputs(x, 0, torch.arange(20, 50), 0.0, gen), before))


class SamplerAugmentTests(unittest.TestCase):
    def test_dense_augmentation_is_applied_before_the_length_cut(self):
        tok = load_tokenizer()
        table = lm.subword_split_table(tok)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lines.jsonl"
            rows = [{"channel": "chat", "day": "2025-01-01", "text": "the kittens are chewing the cable again"}]
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            augment = lambda ids: lm.subword_dropout(ids, table, 1.0, random.Random(2))
            plain = lm.DenseSampler(path, tok, 12, set(), random.Random(0))
            split = lm.DenseSampler(path, tok, 12, set(), random.Random(0), augment=augment)
            a, b = next(plain), next(split)
            self.assertEqual(len(a), 13)
            self.assertEqual(len(b), 13)
            self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
