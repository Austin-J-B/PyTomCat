"""Checks for the memorisation evaluation (CPU only, tiny fake data and a fake model)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_eval_memorisation as mem
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = ROOT / "cache" / "tomcat_lm" / "corpus_v2" / "tokenizer_6000.json"


class FakeModel(torch.nn.Module):
    """Random logits over the vocabulary; enough for lm_sample.generate."""

    def __init__(self, vocab_size, max_length=64):
        super().__init__()
        self.cfg = SimpleNamespace(max_length=max_length)
        self.vocab_size = vocab_size

    def forward(self, ids):
        generator = torch.Generator().manual_seed(int(ids.sum().item()) % 1000)
        return torch.randn(ids.shape[0], ids.shape[1], self.vocab_size, generator=generator)


def build_reference_from(train_texts):
    """Reference dict built the way load_reference does, from plain strings."""
    vocab, ids, norm = {}, [], set()
    for t in train_texts:
        text = mem.normalise(t)
        norm.add(text)
        for w in text.split():
            ids.append(vocab.setdefault(w, len(vocab)))
        ids.append(mem.SEP)
    return {"train_norm": norm, "vocab": vocab, "train_ids": np.array(ids, dtype=np.int64),
            "conversations": [], "train_messages": len(norm), "eligible": 0}


class LongestRunTests(unittest.TestCase):
    TRAIN = ["the quick brown fox jumps over the lazy dog today", "a b c d e f g h"]

    def setUp(self):
        self.ref = build_reference_from(self.TRAIN)

    def runs(self, texts):
        words = [mem.normalise(t).split() for t in texts]
        return mem.longest_runs([[self.ref["vocab"].get(w, mem.UNSEEN) for w in ws] for ws in words],
                                self.ref["train_ids"])

    def test_normalise_collapses_case_and_space(self):
        self.assertEqual(mem.normalise("  Hello   WORLD\n now "), "hello world now")

    def test_exact_run_counts_whole_span(self):
        self.assertEqual(self.runs(["the quick brown fox jumps"]).tolist(), [5])

    def test_longest_run_inside_longer_text(self):
        # "lazy dog today" is the longest train run; "zzz" breaks the rest.
        self.assertEqual(self.runs(["zzz lazy dog today yyy"]).tolist(), [3])

    def test_no_match_gives_zero(self):
        self.assertEqual(self.runs(["nothing like it here at all"]).tolist(), [0])

    def test_runs_do_not_cross_message_boundary(self):
        # "dog today" ends one train message and "a b" starts the next; "today a" is not a train run.
        self.assertEqual(self.runs(["today a"]).tolist(), [1])

    def test_runs_do_not_cross_query_texts(self):
        # Two texts, neither containing a train bigram across the join.
        self.assertEqual(self.runs(["fox", "jumps over"]).tolist(), [1, 2])

    def test_per_text_owner_is_correct(self):
        self.assertEqual(self.runs(["e f g h", "xyz", "b c d e f g h"]).tolist(), [4, 0, 7])

    def test_summarise_counts_and_exact_copy(self):
        texts = ["the quick brown fox jumps over the lazy dog today", "short", "", "a b c d e f g h"]
        s = mem.summarise(texts, self.ref)
        self.assertEqual(s["messages"], 4)
        self.assertAlmostEqual(s["empty_share"], 0.25)
        self.assertAlmostEqual(s["at_least_6_words_share"], 0.5)
        self.assertAlmostEqual(s["ge6_exact_train_message_share"], 1.0)
        self.assertAlmostEqual(s["ge6_contains_train_8gram_share"], 1.0)
        self.assertAlmostEqual(s["at_sign_share"], 0.0)

    def test_summarise_flags_at_sign_and_mentions(self):
        s = mem.summarise(["hi @user there", "fine"], self.ref)
        self.assertAlmostEqual(s["at_sign_share"], 0.5)
        self.assertAlmostEqual(s["unsendable_share"], 0.5)


class MessageTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.load(TOKENIZER_PATH)

    def test_strips_speaker_and_stops_at_end(self):
        tokens = ["<s2>", *self.tok.tokens("hello there"), "<eom>", "<s1>"]
        self.assertEqual(mem.message_text(self.tok, tokens), "hello there")

    def test_skips_reply_marker_and_target(self):
        tokens = ["<s3>", "<re>", "<s1>", *self.tok.tokens("sure thing"), "<eom>"]
        self.assertEqual(mem.message_text(self.tok, tokens), "sure thing")

    def test_attachment_cuts_text(self):
        tokens = ["<s2>", *self.tok.tokens("look"), "<img>", *self.tok.tokens("ignored"), "<eom>"]
        self.assertEqual(mem.message_text(self.tok, tokens), "look")

    def test_empty_message(self):
        self.assertEqual(mem.message_text(self.tok, ["<eom>"]), "")


class EvaluateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tokenizer.load(TOKENIZER_PATH)
        cls.tmp = tempfile.TemporaryDirectory()
        corpus = Path(cls.tmp.name)
        rows = []
        for i in range(6):
            rows.append({"id": f"1_{i}", "split": "train", "channel": "general", "year": 2026, "day": "2026-01-01",
                         "cats": [], "msgs": [{"s": 1, "text": f"tiny train line number {i} from the chat"},
                                              {"s": 2, "text": "okay sounds good to me"}]})
        for i in range(4):
            rows.append({"id": f"2_{i}", "split": "val", "channel": "general", "year": 2026, "day": "2026-02-01",
                         "cats": [], "msgs": [{"s": 1, "text": "is anyone up for lunch"},
                                              {"s": 2, "text": "yes count me in"},
                                              {"s": 1, "text": "great see you there"}]})
        with (corpus / "sessions.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        cls.corpus = corpus

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_evaluate_returns_plain_numbers_and_is_repeatable(self):
        model = FakeModel(len(self.tok.vocab))
        first = mem.evaluate(model, self.tok, self.corpus, torch.device("cpu"), 3, mem.SEED)
        second = mem.evaluate(model, self.tok, self.corpus, torch.device("cpu"), 3, mem.SEED)
        self.assertEqual(first, second)
        self.assertEqual(first["conversations"], 3)
        self.assertEqual(first["generation"]["messages"], 3)
        self.assertEqual(first["human_next_message"]["messages"], 3)
        for block in (first["generation"], first["human_next_message"]):
            for value in block.values():
                self.assertIsInstance(value, (int, float, type(None)))

    def test_limit_larger_than_pool_uses_all(self):
        reference = mem.load_reference(self.corpus, self.tok, 100, mem.SEED)
        self.assertEqual(len(reference["conversations"]), 4)
        self.assertEqual(reference["eligible"], 4)
        self.assertEqual(reference["train_messages"], 12)

    def test_prompt_is_first_half_and_drops_eos(self):
        reference = mem.load_reference(self.corpus, self.tok, 1, mem.SEED)
        prefix = reference["conversations"][0]["prefix"]
        self.assertEqual(prefix[0], "<bos>")
        self.assertNotEqual(prefix[-1], "<eos>")
        self.assertEqual(prefix[-1], "<eom>")
        self.assertEqual(prefix.count("<eom>"), 1)  # three messages, cut at 1

    def test_banned_tokens_never_generated(self):
        model = FakeModel(len(self.tok.vocab))
        reference = mem.load_reference(self.corpus, self.tok, 3, mem.SEED)
        texts = mem.generate_texts(model, self.tok, reference, torch.device("cpu"), mem.SEED)
        self.assertEqual(len(texts), 3)
        for t in texts:
            self.assertNotIn("@", t)


if __name__ == "__main__":
    unittest.main()
