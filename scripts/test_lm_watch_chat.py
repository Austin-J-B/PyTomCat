"""Checks for the local dashboard's conversational request handling."""
import sys
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_watch  # noqa: E402


class FakeTokenizer:
    protected = {"eraser"}
    id = {}  # lm_sample.chat_banned_ids looks up <img> here

    def __init__(self):
        self.sessions = []

    def session_tokens(self, session, tags=True):
        self.sessions.append(session)
        return ["<bos>", "<eos>"]

    def decode(self, tokens):
        return "".join(tokens)


class ChatTests(unittest.TestCase):
    def test_new_checkpoint_resolves_private_derived_tokenizer_by_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "trials/new/model.pt"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"checkpoint")
            tokenizer_path = root / "derived/tokenizer.json"
            tokenizer_path.parent.mkdir()
            tokenizer_path.write_bytes(b"tokenizer")
            tok = SimpleNamespace(vocab=["a", "b"])
            metadata = {"config": {"vocab_size": 2}, "tokenizer_path": str(tokenizer_path),
                        "input_sha256": {"tokenizer": hashlib.sha256(b"tokenizer").hexdigest()}}
            with mock.patch.object(lm_watch, "checkpoints", return_value={"new": path}), \
                 mock.patch.object(lm_watch, "TRIALS", root / "trials"), \
                 mock.patch.object(lm_watch, "TOKENIZERS", root / "corpus"), \
                 mock.patch.object(lm_watch, "CHAT_MODEL", {"key": None}), \
                 mock.patch.object(lm_watch.torch, "load", return_value=metadata), \
                 mock.patch.object(lm_watch.Tokenizer, "load", return_value=tok), \
                 mock.patch.object(lm_watch.lm_sample, "load_model", return_value=("model", 4)):
                self.assertEqual(lm_watch.chat_model("new"), ("new", "model", tok, 4))

    def test_new_checkpoint_chat_uses_exact_target_prefix(self):
        tok = FakeTokenizer()
        model = SimpleNamespace(reply_format={"response_reserve": 128}, cfg=SimpleNamespace(max_length=512))
        with mock.patch.object(lm_watch, "chat_model", return_value=("new", model, tok, 4)), \
             mock.patch("lm_exact_replies.chat_prefix", return_value=["target-prefix"]) as prefix, \
             mock.patch.object(lm_watch.lm_sample, "generate", return_value=["hello", "<eom>"]) as generate, \
             mock.patch.object(lm_watch.lm_sample, "banned_ids", return_value=[]):
            result = lm_watch.chat_reply({"run": "new", "messages": [{"role": "user", "text": "hi"}]})
        self.assertEqual(result["message"], {"role": "assistant", "text": "hello"})
        self.assertEqual(prefix.call_args.args[2:], (2, 512, 128))
        self.assertEqual(generate.call_args.args[2], ["target-prefix"])

    def test_chat_preserves_turns_and_photo_context(self):
        tok = FakeTokenizer()
        msgs = [{"role": "user", "text": "hi"},
                {"role": "assistant", "text": "hey", "photo": ["eraser"]},
                {"role": "user", "text": "who is that"}]
        with mock.patch.object(lm_watch, "chat_model", return_value=("ctx512", object(), tok, 42)), \
             mock.patch.object(lm_watch.lm_sample, "generate", return_value=["hello", "<photo>", "▁eraser", "<eom>"]), \
             mock.patch.object(lm_watch.lm_sample, "banned_ids", return_value=[]):
            result = lm_watch.chat_reply({"run": "ctx512", "messages": msgs})
        self.assertEqual(result["message"], {"role": "assistant", "text": "hello", "photo": ["eraser"]})
        self.assertEqual(result["reply"], "hello [photo of eraser]")
        self.assertEqual(tok.sessions[0]["msgs"], [{"s": 1, "text": "hi"},
                         {"s": 2, "text": "hey", "photo": ["eraser"]},
                         {"s": 1, "text": "who is that"}])

    def test_rejects_invalid_input_before_loading_model(self):
        for messages in ([], [{"role": "assistant", "text": "hi"}],
                         [{"role": "user", "text": "x" * 2001}],
                         [{"role": "user", "text": ""}]):
            with self.subTest(messages=messages), mock.patch.object(lm_watch, "chat_model") as load:
                with self.assertRaises(ValueError):
                    lm_watch.chat_reply({"messages": messages})
                load.assert_not_called()

    def test_unknown_cat_photo_is_rejected(self):
        tok = FakeTokenizer()
        with mock.patch.object(lm_watch, "chat_model", return_value=("ctx512", object(), tok, 42)):
            with self.assertRaises(ValueError):
                lm_watch.chat_reply({"messages": [{"role": "assistant", "text": "", "photo": ["unknown"]},
                                                   {"role": "user", "text": "hi"}]})

    def test_best_of_reply_picks_highest_conversation_gain_and_skips_copies(self):
        import torch
        import lm_rerank

        tok = FakeTokenizer()
        model = torch.nn.Linear(1, 1)
        prefix = ["<bos>", "<s1>", "hi", "<eom>", "<s2>"]
        cands = [["hi", "<eom>"], ["yo", "<eom>"], None, ["sup", "<eom>"], ["yo", "<eom>"]]
        # log p with the chat, then without it, for each scored candidate in order: yo, sup
        scores = iter([-2.0, -6.0, -1.0, -2.0])
        with mock.patch.object(lm_watch.lm_sample, "generate_replies", return_value=cands), \
             mock.patch.object(lm_watch.lm_sample, "banned_ids", return_value=[]), \
             mock.patch.object(lm_rerank, "log_prob", side_effect=lambda *a: next(scores)):
            best = lm_watch.best_of_reply(model, tok, prefix, {"hi"}, None)
        self.assertEqual(best, ["yo", "<eom>"])  # gain 2.0 per token beats sup's 0.5; "hi" copies the chat

    def test_no_chat_message_may_be_copied_even_a_short_one(self):
        messages = [{"role": "user", "text": "Meow"}, {"role": "assistant", "text": "meow meow"},
                    {"role": "user", "text": "meow meow meow"},
                    {"role": "user", "text": "did you see the cat by the library"},
                    {"role": "assistant", "text": "Yes"}]
        self.assertEqual(lm_watch.copy_blocked_texts(messages),
                         {"meow", "meow meow", "meow meow meow", "did you see the cat by the library", "yes"})
        self.assertEqual(lm_watch.copy_key("Ok, describe one."), lm_watch.copy_key("ok describe  one"))

    def test_best_of_reply_penalizes_repeating_the_bots_own_words(self):
        import torch
        import lm_rerank

        tok = FakeTokenizer()
        model = torch.nn.Linear(1, 1)
        prefix = ["<bos>", "<s1>", "what", "<eom>", "<s2>"]
        cands = [["or ", "the ", "bellay", "<eom>"], ["a ", "taco", "<eom>"]]
        # bellay gain 1.0 per token but every content word was already said; taco gain 0.5 per token, all new
        scores = iter([-1.0, -5.0, -2.0, -3.5])
        with mock.patch.object(lm_watch.lm_sample, "generate_replies", return_value=cands), \
             mock.patch.object(lm_watch.lm_sample, "banned_ids", return_value=[]), \
             mock.patch.object(lm_rerank, "log_prob", side_effect=lambda *a: next(scores)):
            best = lm_watch.best_of_reply(model, tok, prefix, {"what"}, None, ["The Bellay"])
        self.assertEqual(best, ["a ", "taco", "<eom>"])
        self.assertEqual(lm_watch.repeat_share("or the bellay", {"bellay"}), 1.0)
        self.assertEqual(lm_watch.repeat_share("yes", {"bellay"}), 0.0)

    def test_best_of_reply_candidate_count_and_echo_penalty(self):
        import torch
        import lm_rerank

        tok = FakeTokenizer()
        model = torch.nn.Linear(1, 1)
        prefix = ["<bos>", "<s1>", "kitten", "<eom>", "<s2>"]
        cands = [["new ", "kitten", "<eom>"], ["a ", "taco", "<eom>"]]
        # "new kitten" gain 1.0 per token, half its content words copied from the chat; taco 0.5, nothing copied
        for penalty, want in ((0.0, cands[0]), (2.0, cands[1])):
            scores = iter([-1.0, -4.0, -2.0, -3.5])
            with mock.patch.object(lm_watch.lm_sample, "generate_replies", return_value=cands) as gen, \
                 mock.patch.object(lm_watch.lm_sample, "banned_ids", return_value=[]), \
                 mock.patch.object(lm_rerank, "log_prob", side_effect=lambda *a: next(scores)):
                best = lm_watch.best_of_reply(model, tok, prefix, {"kitten"}, None, (), 4, penalty, ["the kitten"])
            self.assertEqual(best, want)
            self.assertEqual(gen.call_args.args[3], 4)

    def test_best_of_reply_length_bonus_favors_longer_replies(self):
        import torch
        import lm_rerank

        tok = FakeTokenizer()
        model = torch.nn.Linear(1, 1)
        prefix = ["<bos>", "<s1>", "major", "<eom>", "<s2>"]
        cands = [["bio", "<eom>"], ["i ", "do ", "biology ", "and ", "chem", "<eom>"]]
        # "bio" gain 1.0 per token; the five-word reply 0.5 per token, + 0.5 x ln 5 = 1.30 with the bonus
        for bonus, want in ((0.0, cands[0]), (0.5, cands[1])):
            scores = iter([-1.0, -3.0, -1.0, -4.0])
            with mock.patch.object(lm_watch.lm_sample, "generate_replies", return_value=cands), \
                 mock.patch.object(lm_watch.lm_sample, "banned_ids", return_value=[]), \
                 mock.patch.object(lm_rerank, "log_prob", side_effect=lambda *a: next(scores)):
                best = lm_watch.best_of_reply(model, tok, prefix, {"major"}, None, (), 4, 0.0, (), bonus)
            self.assertEqual(best, want)

    def test_meow_bonus_only_answers_cat_sounds(self):
        import torch
        import lm_rerank

        self.assertTrue(all(map(lm_watch.is_meow, ["meow", "Meoww!", "mrrp", "nya nya", "purr"])))
        self.assertFalse(any(map(lm_watch.is_meow, ["Mr.", "hello meow", "meowing", ""])))
        tok = FakeTokenizer()
        model = torch.nn.Linear(1, 1)
        prefix = ["<bos>", "<s1>", "meow", "<eom>", "<s2>"]
        cands = [["nice ", "cat", "<eom>"], ["mrrp", "<eom>"], ["meow", "<eom>"]]
        # "nice cat" gain 1.0 per token, "mrrp" 0.5; the exact copy "meow" is dropped before scoring
        for meow_to, want in (("hello", cands[0]), ("meow", cands[1])):
            scores = iter([-1.0, -4.0, -1.0, -2.0])
            with mock.patch.object(lm_watch.lm_sample, "generate_replies", return_value=cands), \
                 mock.patch.object(lm_watch.lm_sample, "banned_ids", return_value=[]), \
                 mock.patch.object(lm_rerank, "log_prob", side_effect=lambda *a: next(scores)):
                best = lm_watch.best_of_reply(model, tok, prefix, {"meow"}, None, (), 4, meow_to=meow_to)
            self.assertEqual(best, want)

    def test_best_of_reply_judge_replaces_gain(self):
        import torch
        import lm_rerank

        tok = FakeTokenizer()
        model = torch.nn.Linear(1, 1)
        prefix = ["<bos>", "<s1>", "hi", "<eom>", "<s2>"]
        cands = [["yo", "<eom>"], ["<re>", "<s1>", "hey ", "there", "<eom>"]]
        seen = []

        def judge(replies):
            seen.extend(replies)
            return [0.5, 2.0]

        with mock.patch.object(lm_watch.lm_sample, "generate_replies", return_value=cands), \
             mock.patch.object(lm_watch.lm_sample, "banned_ids", return_value=[]), \
             mock.patch.object(lm_rerank, "log_prob") as log_prob:
            best = lm_watch.best_of_reply(model, tok, prefix, {"hi"}, None, (), 4, 0.0, (), 0.0, judge)
        self.assertEqual(best, cands[1])
        self.assertEqual(seen, [["yo", "<eom>"], ["hey ", "there", "<eom>"]])  # reply marker dropped for the judge
        log_prob.assert_not_called()


if __name__ == "__main__":
    unittest.main()
