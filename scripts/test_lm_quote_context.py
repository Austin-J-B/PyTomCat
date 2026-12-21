"""Tests for quoted reply text: tokenisation, context-only masking, sampling and reply targets.

Tiny fake vocabularies only (no corpus, no checkpoints). Words are spelled as letter
tokens, so the fake vocabulary needs no merges.
"""
import string
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample  # noqa: E402
import lm_train as lm  # noqa: E402
from lm_reply_objective import reply_target_positions  # noqa: E402
from lm_tokenizer import FIXED, QUOTE_TOKENS, SLOTS, SP, YEARS, Tokenizer  # noqa: E402

LETTERS = list(string.ascii_lowercase)


def fake_data(quotes):
    """A minimal tokenizer file: every fixed marker, year, one channel, letters and their
    space-marked forms. Quote markers, when present, are appended last, as built tokenizers do."""
    vocab = FIXED + SLOTS + YEARS + ["<#general>"] + LETTERS + [SP + c for c in LETTERS]
    atomic = FIXED + SLOTS + YEARS + ["<#general>"]
    if quotes:
        vocab += list(QUOTE_TOKENS)
        atomic += list(QUOTE_TOKENS)
    return {"vocab": vocab, "merges": [], "atomic": atomic, "protected": [],
            "chars": LETTERS, "custom_emoji": []}


def fake_tokenizer(quotes=True):
    return Tokenizer(fake_data(quotes))


def session(messages):
    return {"year": 2026, "channel": "general", "msgs": messages}


def letters(word):
    """A word as the letter tokens the fake vocabulary has."""
    return list(word)


class TokenizerQuoteTests(unittest.TestCase):
    def test_quote_markers_are_appended_so_existing_ids_do_not_move(self):
        without, with_quotes = fake_data(False)["vocab"], fake_data(True)["vocab"]
        self.assertEqual(with_quotes[:len(without)], without)
        self.assertEqual(with_quotes[len(without):], list(QUOTE_TOKENS))
        tok = fake_tokenizer(True)
        self.assertEqual([tok.id["<quote>"], tok.id["<quote_end>"]], [len(without), len(without) + 1])

    def test_one_quote_marker_without_the_other_is_rejected(self):
        data = fake_data(False)
        data["vocab"] = data["vocab"] + ["<quote>"]
        data["atomic"] = data["atomic"] + ["<quote>"]
        with self.assertRaises(ValueError):
            Tokenizer(data)

    def test_quote_markers_must_be_atomic(self):
        data = fake_data(True)
        data["atomic"] = [t for t in data["atomic"] if t != "<quote>"]
        with self.assertRaises(ValueError):
            Tokenizer(data)

    def test_quoted_reply_emits_quote_after_reply_marker_and_before_text(self):
        tok = fake_tokenizer(True)
        msgs = [{"s": 1, "text": "hi there"},
                {"s": 2, "re": 1, "text": "ab cd", "quote": "hi there"}]
        tokens = tok.session_tokens(session(msgs), tags=False)
        i = tokens.index("<re>")
        self.assertEqual(tokens[i - 1:i + 2], ["<s2>", "<re>", "<s1>"])
        self.assertEqual(tokens[i + 2:], ["<quote>", *tok.tokens("hi there"), "<quote_end>",
                                          *tok.tokens("ab cd"), "<eom>", "<eos>"])

    def test_quote_without_reply_marker_follows_the_speaker_slot(self):
        tok = fake_tokenizer(True)
        msgs = [{"s": 1, "text": "hi", "quote": "ab"}]
        tokens = tok.session_tokens(session(msgs), tags=False)
        self.assertEqual(tokens[2:5], ["<s1>", "<quote>", "a"])

    def test_without_markers_the_quote_field_is_ignored(self):
        old = fake_tokenizer(False)
        msgs = [{"s": 1, "text": "hi there"}, {"s": 2, "re": 1, "text": "ab cd", "quote": "hi there"}]
        plain = [{k: v for k, v in m.items() if k != "quote"} for m in msgs]
        self.assertEqual(old.session_tokens(session(msgs), tags=False),
                         old.session_tokens(session(plain), tags=False))
        self.assertNotIn("<quote>", old.session_tokens(session(msgs), tags=False))

    def test_empty_quote_is_not_emitted(self):
        tok = fake_tokenizer(True)
        msgs = [{"s": 1, "text": "ab"}, {"s": 2, "re": 1, "text": "cd", "quote": ""}]
        self.assertNotIn("<quote>", tok.session_tokens(session(msgs), tags=False))


class QuoteMaskTests(unittest.TestCase):
    def setUp(self):
        self.tok = fake_tokenizer(True)
        self.t = self.tok.id
        self.slots = [self.t["<s1>"], self.t["<s2>"]]

    def ids(self, *parts):
        out = []
        for part in parts:
            out += [part] if part in self.t else letters(part)
        return [self.t[n] for n in out]

    def test_quote_positions_cover_marker_to_marker(self):
        ids = self.ids("<bos>", "<s1>", "<quote>", "a", "b", "<quote_end>", "c", "<eom>", "<eos>")
        self.assertEqual(lm.quote_positions(ids, self.tok), {2, 3, 4, 5})

    def test_window_starting_inside_a_quote_masks_its_opening_part(self):
        ids = self.ids("a", "b", "<quote_end>", "<s2>", "c", "<eom>")
        self.assertEqual(lm.quote_positions(ids, self.tok), {0, 1, 2})

    def test_window_ending_inside_a_quote_masks_to_the_end(self):
        ids = self.ids("<bos>", "<s1>", "<quote>", "a", "b")
        self.assertEqual(lm.quote_positions(ids, self.tok), {2, 3, 4})

    def test_tokenizer_without_markers_has_no_quote_positions(self):
        self.assertEqual(lm.quote_positions([1, 2, 3], fake_tokenizer(False)), set())

    def test_quoted_text_is_never_a_target_without_mask_non_chat(self):
        # Positions: 0 bos, 1 <s2>, 2 <re>, 3 <s1>, 4 <quote>, 5 a, 6 b, 7 <quote_end>, 8 c, 9 <eom>, 10 <eos>
        ids = self.ids("<bos>", "<s2>", "<re>", "<s1>", "<quote>", "a", "b", "<quote_end>", "c", "<eom>", "<eos>")
        ignore = lm.training_ignore([ids], self.tok, self.slots, mask_non_chat=False)
        self.assertEqual(ignore, [{4, 5, 6, 7}])
        x, y = lm.make_batch([ids], self.t["<eos>"], torch.device("cpu"), ignore)
        targets = y[0].tolist()
        # The target at position p is ids[p]: quote tokens and <quote_end> are not scored.
        for p in (4, 5, 6, 7):
            self.assertEqual(targets[p - 1], -100)
        self.assertEqual(targets[7], self.t["c"])  # the first text token after the quote is scored
        self.assertEqual(targets[1], self.t["<re>"])  # the reply marker stays a target

    def test_quote_text_does_not_trigger_bot_command_masking(self):
        # The quoted text reads as a bot command; the member's own text does not.
        # Positions: 0 bos, 1 <s2>, 2 <re>, 3 <s1>, 4 <quote>, 5-10 tomcat, 11 <quote_end>, 12-16 hello, 17 <eom>
        ids = self.ids("<bos>", "<s2>", "<re>", "<s1>", "<quote>", "tomcat", "<quote_end>", "hello", "<eom>", "<eos>")
        self.assertEqual(lm.non_chat_positions(ids, self.tok, self.slots), set(range(4, 12)))

    def test_own_bot_command_after_a_quote_is_still_masked(self):
        # Positions: 0 bos, 1 <s2>, 2 <re>, 3 <s1>, 4 <quote>, 5-9 hello, 10 <quote_end>, 11-16 tomcat, 17 <eom>
        ids = self.ids("<bos>", "<s2>", "<re>", "<s1>", "<quote>", "hello", "<quote_end>", "tomcat", "<eom>", "<eos>")
        self.assertEqual(lm.non_chat_positions(ids, self.tok, self.slots), set(range(2, 18)))

    def test_placeholder_check_ignores_quoted_placeholders(self):
        # The quote is a bare <url>, but the member's own text is words: not placeholder-only.
        # Positions: 0 bos, 1 <s2>, 2 <quote>, 3 <url>, 4 <quote_end>, 5-9 hello, 10 <eom>
        ids = self.ids("<bos>", "<s2>", "<quote>", "<url>", "<quote_end>", "hello", "<eom>", "<eos>")
        self.assertEqual(lm.non_chat_positions(ids, self.tok, self.slots, placeholders=True), {2, 3, 4})

    def test_placeholder_only_text_after_a_quote_is_masked_with_placeholders(self):
        # Positions: 0 bos, 1 <s2>, 2 <quote>, 3-7 hello, 8 <quote_end>, 9 <url>, 10 <eom>
        ids = self.ids("<bos>", "<s2>", "<quote>", "hello", "<quote_end>", "<url>", "<eom>", "<eos>")
        self.assertEqual(lm.non_chat_positions(ids, self.tok, self.slots, placeholders=True), set(range(2, 11)))

    def test_no_masking_and_no_quotes_keeps_the_original_batches(self):
        plain = fake_tokenizer(False)
        ids = [plain.id[n] for n in ["<bos>", "<s1>", "a", "<eom>", "<eos>"]]
        self.assertIsNone(lm.training_ignore([ids], plain, [plain.id["<s1>"]], mask_non_chat=False))

    def test_evaluation_scores_only_unmasked_positions(self):
        class Table(torch.nn.Module):
            """Logits are a table indexed by the input token, so the loss is easy to check."""
            def __init__(self, vocab):
                super().__init__()
                torch.manual_seed(0)
                self.table = torch.nn.Parameter(torch.randn(vocab, vocab))

            def forward(self, x):
                return self.table[x]

        # Positions: 0 bos, 1 <s1>, 2 <quote>, 3 a, 4 <quote_end>, 5 b, 6 <eom>, 7 <eos>
        ids = self.ids("<bos>", "<s1>", "<quote>", "a", "<quote_end>", "b", "<eom>", "<eos>")
        rows = [ids]
        model = Table(len(self.tok.vocab))
        ignore = lm.training_ignore(rows, self.tok, self.slots, mask_non_chat=False)
        masked, unmasked = lm.evaluate_masked(model, rows, self.t["<eos>"], torch.device("cpu"), 4, ignore)
        self.assertEqual(masked["tokens"], 4)
        self.assertEqual(unmasked["tokens"], 7)
        losses = F.cross_entropy(model(torch.tensor([ids[:-1]]))[0], torch.tensor(ids[1:]), reduction="none")
        scored = [p - 1 for p in range(1, len(ids)) if p not in {2, 3, 4}]
        self.assertAlmostEqual(masked["nats_per_token"], float(losses[scored].mean()), places=5)
        self.assertAlmostEqual(unmasked["nats_per_token"], float(losses.mean()), places=5)


class ReplyTargetQuoteTests(unittest.TestCase):
    def test_reply_text_starts_after_quote_end(self):
        t = fake_tokenizer(True).id
        names = ["<bos>", "<s1>", "a", "<eom>", "<s2>", "<re>", "<s1>", "<quote>", "b", "<quote_end>", "c", "<eom>"]
        self.assertEqual(reply_target_positions([t[n] for n in names], t), {10})

    def test_unclosed_quote_gives_no_reply_target(self):
        t = fake_tokenizer(True).id
        names = ["<bos>", "<s1>", "a", "<eom>", "<s2>", "<re>", "<s1>", "<quote>", "b"]
        self.assertEqual(reply_target_positions([t[n] for n in names], t), set())


class SampleQuoteTests(unittest.TestCase):
    class QuoteTokenizer:
        vocab = ["<pad>", "<bos>", "<eos>", "<eom>", "<re>", "<s1>", "<s2>", "<quote>", "<quote_end>",
                 "ok", "tomcat", "@user"]
        id = {token: i for i, token in enumerate(vocab)}

        def decode(self, tokens):
            return " ".join(tokens)

    class Model:
        cfg = SimpleNamespace(max_length=64)

        def __init__(self, preferences):
            self.preferences = preferences

        def __call__(self, ids):
            vocab = SampleQuoteTests.QuoteTokenizer.vocab
            logits = torch.full((1, ids.shape[1], len(vocab)), -100.0)
            last = vocab[ids[0, -1].item()]
            for score, token in enumerate(reversed(self.preferences.get(last, [])), start=1):
                logits[0, -1, vocab.index(token)] = float(score * 20)
            return logits

    def sample(self, prefix, preferences, max_tokens=10):
        tok = self.QuoteTokenizer()
        return lm_sample.generate(self.Model(preferences), tok, prefix, torch.device("cpu"), 1,
                                  max_tokens, 1.0, 0.9, lm_sample.banned_ids(tok),
                                  torch.Generator().manual_seed(1))

    def test_quote_markers_are_never_generated(self):
        tok = self.QuoteTokenizer()
        banned = set(lm_sample.banned_ids(tok))
        self.assertIn(tok.id["<quote>"], banned)
        self.assertIn(tok.id["<quote_end>"], banned)

    def test_prompt_with_quote_keeps_reply_layout_valid(self):
        # s2 replies to s1 quoting "ok", then writes "ok". The model prefers to open a
        # quote, reply again or open a speaker slot; only the message end is allowed here.
        prefix = ["<bos>", "<s1>", "ok", "<eom>", "<s2>", "<re>", "<s1>", "<quote>", "ok", "<quote_end>", "ok"]
        got = self.sample(prefix, {"ok": ["<quote>", "<re>", "<s1>", "<eom>"]})
        self.assertEqual(got, ["<eom>"])

    def test_after_a_quoted_reply_only_a_speaker_slot_can_follow(self):
        prefix = ["<bos>", "<s2>", "<re>", "<s1>", "<quote>", "ok", "<quote_end>", "ok", "<eom>"]
        got = self.sample(prefix, {"<eom>": ["ok", "<s2>"], "<s2>": ["ok"], "ok": ["<eom>"]})
        self.assertEqual(got, ["<s2>", "ok", "<eom>"])

    def test_render_shows_quote_as_context_not_message_text(self):
        class Plain:
            def decode(self, tokens):
                return "".join(tokens)
        tokens = ["<s2>", "<re>", "<s1>", "<quote>", "h", "i", "<quote_end>", "o", "k", "<eom>"]
        self.assertEqual(lm_sample.render(Plain(), tokens), ["s2 (to s1) [quoting: hi]: ok"])


if __name__ == "__main__":
    unittest.main()
