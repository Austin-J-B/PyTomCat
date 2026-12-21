"""Targeted checks for local trial comparisons and photo context."""
import json
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_train as lm
import lm_sweep


class ReplyMixtureLossTests(unittest.TestCase):
    def test_reply_share_is_independent_of_the_number_of_targets(self):
        logits = torch.tensor([[[3.0, 0.0], [3.0, 0.0], [3.0, 0.0]],
                               [[0.0, 3.0], [0.0, 3.0], [0.0, 3.0]]], requires_grad=True)
        targets = torch.tensor([[0, 0, 0], [0, -100, -100]])
        loss, reply_count, ordinary_count = lm.reply_mixture_loss(logits, targets, [1], 0.25)
        ordinary = torch.nn.functional.cross_entropy(logits[0], targets[0])
        reply = torch.nn.functional.cross_entropy(logits[1, :1], targets[1, :1])
        self.assertTrue(torch.allclose(loss, ordinary * 0.75 + reply * 0.25))
        self.assertEqual((reply_count, ordinary_count), (1, 3))
        loss.backward()
        self.assertTrue(torch.all(logits.grad[1, 1:] == 0))

    def test_single_group_batch_uses_available_targets(self):
        logits = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], requires_grad=True)
        targets = torch.tensor([[0, -100]])
        loss, reply_count, ordinary_count = lm.reply_mixture_loss(logits, targets, [0], 0.25)
        self.assertEqual((reply_count, ordinary_count), (1, 0))
        self.assertTrue(torch.allclose(loss, torch.nn.functional.cross_entropy(logits[:, 0], targets[:, 0])))


class SweepArgumentsTests(unittest.TestCase):
    def test_both_selftrain_files_reach_trainer_from_sweep(self):
        expected = [Path("round1.jsonl"), Path("round1b.jsonl")]
        argv = lm_sweep.flags_for({"selftrain": [str(path) for path in expected]})
        parsed = {}
        original = lm.argparse.ArgumentParser.parse_args

        class ParsedArguments(Exception):
            pass

        def parse_and_stop(parser, *args, **kwargs):
            parsed.update(vars(original(parser, *args, **kwargs)))
            raise ParsedArguments

        with patch.object(lm.argparse.ArgumentParser, "parse_args", new=parse_and_stop):
            with patch.object(sys, "argv", ["lm_train.py", "--tokenizer", "unused.json", "--output", "unused", *argv]):
                with self.assertRaises(ParsedArguments):
                    lm.main()
        self.assertEqual(parsed["selftrain"], expected)


class TinyTokenizer:
    def __init__(self):
        self.vocab = ["<bos>", "<y2025>", "<#chat>", "<cats>", "<s1>", "<s2>", "<re>",
                      "<photo>", " eraser", "hello", "next", "<eom>", "<eos>"]
        self.id = {t: i for i, t in enumerate(self.vocab)}

    def session_tokens(self, row, tags=True, known_cats=None):
        out = ["<bos>", "<y2025>"]
        if tags:
            out.append("<#chat>")
            if row.get("cats") or known_cats:
                out.extend(["<cats>", " eraser"])
        for msg in row["msgs"]:
            out.append(f"<s{msg['s']}>")
            if msg.get("re"):
                out.extend(["<re>", f"<s{msg['re']}>"])
            if msg["text"]:
                out.append(msg["text"])
            if msg.get("photo"):
                out.extend(["<photo>", " eraser"])
            out.append("<eom>")
        return out + ["<eos>"]

    def tokens(self, text):
        return [text] if text else []

    def decode(self, tokens):
        return "".join(tokens)


class PhotoAwareModel(torch.nn.Module):
    def __init__(self, tok):
        super().__init__()
        self.tok = tok
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x[0].tolist())
        out = torch.zeros((*x.shape, len(self.tok.vocab)))
        if self.tok.id["<photo>"] in x[0]:
            out[:, :, self.tok.id["next"]] = 5
        return out


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.tok = TinyTokenizer()
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "sessions.jsonl"
        self.row = {"id": "9_123", "split": "val", "channel": "chat", "year": 2025,
                    "day": "2025-01-01", "cats": ["eraser"],
                    "msgs": [{"s": 1, "text": "hello", "photo": ["eraser"]},
                             {"s": 2, "re": 1, "text": "next"}]}
        self.path.write_text(json.dumps(self.row) + "\n", encoding="utf-8")
        self.index = {"val": [(123, 0)]}

    def tearDown(self):
        self.tmp.cleanup()

    def _write_train_sessions(self):
        rows = [{"id": f"9_{100 + n}", "split": "train", "channel": "chat", "year": 2025,
                 "day": f"2025-01-{n + 1:02d}", "cats": [],
                 "msgs": [{"s": 1, "text": "hello"}, {"s": 2, "text": "next"}] * (n + 1)}
                for n in range(6)]
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return lm.index_sessions(self.path)[0]

    def test_sampled_order_reaches_late_sessions_and_resumes_from_saved_state(self):
        index = self._write_train_sessions()
        stats = {"session_visits": 0}
        rng, tag_rng = random.Random(5), random.Random(6)
        sampler = lm.SessionSampler(self.path, index, self.tok, 8, rng, tag_rng, 0.2, stats=stats)
        for _ in range(40):
            window = next(sampler)
            self.assertLessEqual(len(window), 9)
            self.assertEqual(window[0], self.tok.id["<bos>"])
        self.assertEqual((stats["first_day"], stats["last_day"]), ("2025-01-01", "2025-01-06"))
        saved = rng.getstate(), tag_rng.getstate()
        expected = [next(sampler) for _ in range(20)]
        rng2, tag_rng2 = random.Random(0), random.Random(0)
        rng2.setstate(saved[0])
        tag_rng2.setstate(saved[1])
        resumed = lm.SessionSampler(self.path, index, self.tok, 8, rng2, tag_rng2, 0.2)
        self.assertEqual([next(resumed) for _ in range(20)], expected)

    def test_sampled_window_ends_session_only_at_its_real_end(self):
        index = self._write_train_sessions()
        sampler = lm.SessionSampler(self.path, index, self.tok, 64, random.Random(1), random.Random(2))
        eos = self.tok.id["<eos>"]
        seen_end = seen_cut = False
        for _ in range(60):
            window = next(sampler)
            self.assertNotIn(eos, window[:-1])
            seen_end |= window[-1] == eos
        short = lm.SessionSampler(self.path, index, self.tok, 3, random.Random(1), random.Random(2))
        for _ in range(60):
            seen_cut |= next(short)[-1] != eos
        self.assertTrue(seen_end and seen_cut)

    def test_cat_tag_uses_only_messages_before_the_window(self):
        row = {"cats": ["eraser", "the freaker", "toast"],
               "msgs": [{"s": 1, "text": "Eraser was out"}, {"s": 2, "text": "", "photo": ["the freaker"]},
                        {"s": 1, "text": "erasers are useful"}, {"s": 2, "text": "toast came by"}]}
        self.assertEqual(lm.cats_before(row, 0), [])
        self.assertEqual(lm.cats_before(row, 1), ["eraser"])
        self.assertEqual(lm.cats_before(row, 3), ["eraser", "the freaker"])
        self.assertEqual(lm.cats_before(row, 4, limit=1), ["toast"])
        cats = self.tok.id["<cats>"]
        session = {**self.row, "cats": ["eraser"]}
        self.assertNotIn(cats, lm.ids_for_session(self.tok, session, True))
        self.assertIn(cats, lm.ids_for_session(self.tok, session, True, ["eraser"]))
        self.assertNotIn(cats, lm.ids_for_session(self.tok, session, False, ["eraser"]))

    def test_learning_rate_defaults_preserve_constant_baseline(self):
        for step in (1, 10, 1000):
            self.assertEqual(lm.learning_rate_for_step(0.001, step), 0.001)

    def test_learning_rate_warmup_and_cosine_decay(self):
        rate = lambda step: lm.learning_rate_for_step(1.0, step, 2, "cosine", 6, 0.1)
        self.assertEqual(rate(1), 0.5)
        self.assertEqual(rate(2), 1.0)
        self.assertGreater(rate(3), rate(4))
        self.assertGreater(rate(4), rate(5))
        self.assertAlmostEqual(rate(6), 0.1)
        self.assertAlmostEqual(rate(100), 0.1)
        self.assertEqual(lm.learning_rate_for_step(1.0, 4, 2), 1.0)

    def test_stalled_gain_compares_best_now_with_best_a_window_ago(self):
        history = [[10, 3.0], [20, 2.5], [30, 2.6], [40, 2.495]]
        self.assertIsNone(lm.stalled_gain(history[:1], 10, 20))
        self.assertAlmostEqual(lm.stalled_gain(history, 40, 20), 0.005)
        self.assertAlmostEqual(lm.stalled_gain(history, 40, 30), 0.505)

    def test_cooldown_falls_in_a_straight_line_and_never_raises_the_rate(self):
        rate = lambda scheduled, step: lm.cooldown_learning_rate(scheduled, 1.0, 0.1, 100, 200, step)
        self.assertAlmostEqual(rate(5.0, 100), 1.0)
        self.assertAlmostEqual(rate(5.0, 150), 0.55)
        self.assertAlmostEqual(rate(5.0, 200), 0.1)
        self.assertAlmostEqual(rate(5.0, 300), 0.1)
        self.assertAlmostEqual(rate(0.3, 150), 0.3)

    def test_learning_rate_rejects_invalid_cosine_length(self):
        with self.assertRaises(ValueError):
            lm.learning_rate_for_step(1.0, 1, 2, "cosine", 2)

    def test_untied_output_is_separate_counted_and_reconstructable(self):
        cfg = lm.pilot.CausalConfig(vocab_size=13, width=16, heads=2, layers=1,
                                    feedforward=32, max_length=8, dropout=0, variant="modern")
        tied = lm.build_model(cfg, 0)
        untied = lm.build_model(cfg, 0, untied_output=True)
        extra = sum(p.numel() for p in untied.parameters()) - sum(p.numel() for p in tied.parameters())
        self.assertEqual(extra, cfg.vocab_size * cfg.width)
        self.assertNotEqual(untied.token.weight.data_ptr(), untied.output.weight.data_ptr())

        untied.load_state_dict(tied.state_dict(), strict=False)
        with torch.no_grad():
            untied.output.weight.copy_(tied.token.weight)
        tied.eval()
        untied.eval()
        ids = torch.tensor([[1, 2, 3]])
        torch.testing.assert_close(tied(ids), untied(ids))

        torch.nn.functional.cross_entropy(untied(ids).reshape(-1, cfg.vocab_size),
                                          torch.tensor([2, 3, 4])).backward()
        self.assertGreater(untied.token.weight.grad.abs().sum().item(), 0)
        self.assertGreater(untied.output.weight.grad.abs().sum().item(), 0)
        path = Path(self.tmp.name) / "checkpoint.pt"
        torch.save({"config": lm.asdict(cfg), "pad_id": 0, "output_embeddings": "untied",
                    "state_dict": untied.state_dict()}, path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        restored = lm.build_model(lm.pilot.CausalConfig(**saved["config"]), saved["pad_id"],
                                  untied_output=saved["output_embeddings"] == "untied")
        restored.load_state_dict(saved["state_dict"])
        restored.eval()
        torch.testing.assert_close(untied(ids), restored(ids))

    def test_spread_validation_is_ordered_unique_and_reproducible(self):
        entries = [(n, n) for n in range(100)]
        selected = lm.validation_index({"val": entries}, 5, "spread")["val"]
        self.assertEqual([i for i, _ in selected], [0, 24, 49, 74, 99])
        self.assertEqual(lm.validation_index({"val": entries}, 1, "spread")["val"], [(50, 50)])

    def _long_session(self, count):
        return {**self.row, "cats": [], "msgs": [{"s": 1 + n % 2, "text": ("hello", "next")[n % 3 % 2]}
                                                 for n in range(count)]}

    def test_message_windows_start_with_header_and_score_every_message_once(self):
        session = self._long_session(9)
        header = [self.tok.id[t] for t in ("<bos>", "<y2025>", "<#chat>")]
        full = lm.ids_for_session(self.tok, session, True)
        rows = list(lm.message_windows(self.tok, session, 10))
        self.assertGreater(len(rows), 1)
        bodies = []
        for row in rows:
            self.assertEqual(row[:3], header)
            self.assertLessEqual(len(row), 11)
            self.assertIn(row[3], {self.tok.id["<s1>"], self.tok.id["<s2>"]})  # starts at a message
            bodies.extend(row[3:])
        # Every message appears once, in order, and the session's end mark is kept.
        self.assertEqual(bodies, full[3:])
        fixed = list(lm.windows(full, 10))
        self.assertNotEqual(fixed[1][:3], header)  # the old cut: later windows have no header

    def test_message_windows_cut_a_message_longer_than_a_window_and_move_on(self):
        session = {**self.row, "cats": [], "msgs": [{"s": 2, "re": 1, "text": "next"}, {"s": 1, "text": "hello"}]}
        rows = list(lm.message_windows(self.tok, session, 6))
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(rows[0]), 7)
        self.assertEqual(rows[1][3:], [self.tok.id[t] for t in ("<s1>", "hello", "<eom>", "<eos>")])

    def test_message_windows_name_only_earlier_cats(self):
        session = {**self.row, "msgs": [{"s": 1, "text": "hello", "photo": ["eraser"]},
                                        {"s": 2, "text": "next"}, {"s": 1, "text": "hello"}]}
        rows = list(lm.message_windows(self.tok, session, 7, cat_tags=True))
        self.assertNotIn(self.tok.id["<cats>"], rows[0][:4])
        self.assertTrue(any(row[3] == self.tok.id["<cats>"] for row in rows[1:]))
        plain = list(lm.message_windows(self.tok, session, 7))
        self.assertFalse(any(self.tok.id["<cats>"] in row for row in plain))

    def test_validation_stream_windowing_option(self):
        fixed = list(lm.session_stream(self.path, self.index, self.tok, "val", 64, random.Random(0)))
        self.assertEqual(fixed, list(lm.windows(lm.ids_for_session(self.tok, self.row, True), 64)))
        by_message = list(lm.session_stream(self.path, self.index, self.tok, "val", 64, random.Random(0),
                                            windowing="messages"))
        self.assertEqual(by_message, list(lm.message_windows(self.tok, self.row, 64)))

    def test_no_context_training_preserves_message_order_without_future_cat_tag(self):
        rows = list(lm.session_stream(self.path, self.index, self.tok, "val", 64,
                                      random.Random(0), use_context=False))
        self.assertEqual(len(rows), 2)
        self.assertNotIn(self.tok.id["<cats>"], rows[0])
        self.assertNotIn(self.tok.id["<cats>"], rows[1])
        self.assertIn(self.tok.id["hello"], rows[0])
        self.assertNotIn(self.tok.id["hello"], rows[1])
        self.assertIn(self.tok.id["<photo>"], rows[0])
        self.assertIn(self.tok.id["<re>"], rows[1])

    def test_photo_is_prior_context_and_ablation_scores_same_target(self):
        model = PhotoAwareModel(self.tok)
        result = lm.evaluate_text_bytes(model, self.path, self.index, self.tok, [],
                                        torch.device("cpu"), 32, 1)
        ablation = result["context_ablation"]
        self.assertEqual(ablation["messages"], 1)
        self.assertGreater(ablation["difference_bits_per_byte"], 0)
        self.assertNotIn(self.tok.id["<cats>"], model.inputs[0])
        self.assertNotIn(self.tok.id["<photo>"], model.inputs[0])
        self.assertIn(self.tok.id["<photo>"], model.inputs[1])
        self.assertNotIn(self.tok.id["<photo>"], model.inputs[2])
        self.assertEqual(model.inputs[1][-3:], model.inputs[2][-3:])

    def test_text_context_keeps_header_and_drops_whole_old_messages(self):
        header, earlier, current = [1, 2, 3], [[10, 11, 0], [20, 21, 22, 0], [30, 0]], [40, 41]
        # length 12, piece 2: 11 context tokens = header + the last two messages + the current one
        self.assertEqual(lm.text_context(header, earlier, current, 2, 12),
                         [1, 2, 3, 20, 21, 22, 0, 30, 0, 40, 41])
        # one token less: the middle message no longer fits whole, so it goes (never half a message)
        self.assertEqual(lm.text_context(header, earlier, current, 2, 11), [1, 2, 3, 30, 0, 40, 41])
        # a current message longer than the window loses its own start, but the header stays
        long = list(range(100, 110))
        self.assertEqual(lm.text_context(header, earlier, long, 2, 12), [1, 2, 3] + long[2:])

    def test_long_session_scoring_keeps_header(self):
        """Every scored piece starts with the session header, however long the session runs."""
        session = self._long_session(12)
        self.path.write_text(json.dumps(session) + "\n", encoding="utf-8")
        model = PhotoAwareModel(self.tok)
        result = lm.evaluate_text_bytes(model, self.path, self.index, self.tok, [], torch.device("cpu"), 10, 1)
        self.assertEqual(result["messages"], 12)
        header = [self.tok.id[t] for t in ("<bos>", "<y2025>", "<#chat>")]
        speakers = {self.tok.id["<s1>"], self.tok.id["<s2>"]}
        self.assertGreater(len(model.inputs), 12)  # scored passes plus the no-prior ablation passes
        for ids in model.inputs:
            self.assertEqual(ids[:3], header)
            self.assertIn(ids[3], speakers)  # then a whole message, never the tail of one
            self.assertLessEqual(len(ids), 10)
        # the whole session is far longer than the window, so old messages really were dropped
        self.assertGreater(len(lm.ids_for_session(self.tok, session, True)), 30)


class MaskTokenizer:
    """Just enough of the real tokenizer's vocabulary for non_chat_positions."""

    def __init__(self):
        self.vocab = ["<bos>", "<eos>", "<eom>", "<re>", "<s1>", "<s2>", "<url>", "@user", "#channel",
                      "▁", "<nl>", "<photo>", "hello", "tomcat", "▁hi", "▁pls"]
        self.id = {t: i for i, t in enumerate(self.vocab)}

    def decode(self, tokens):
        return "".join(t if isinstance(t, str) else self.vocab[t] for t in tokens)


class TrainerOptionTests(unittest.TestCase):
    def setUp(self):
        self.tok = MaskTokenizer()
        self.t = self.tok.id
        self.slots = [self.t["<s1>"], self.t["<s2>"]]

    def _ids(self, *names):
        return [self.t[n] for n in names]

    def test_placeholder_only_messages_are_masked_like_bot_commands(self):
        # 1: s1 hello | 2: s2 <url> sp <url> | 3: s1 <url> <photo> | 4: s2 hello <url>
        # 5: s1 tomcat hi | 6: s1 <photo> (attachment only, no text) | 7: s2 <re> s1 @user
        ids = self._ids("<bos>", "<s1>", "hello", "<eom>",
                        "<s2>", "<url>", "▁", "<url>", "<eom>",
                        "<s1>", "<url>", "<photo>", "<eom>",
                        "<s2>", "hello", "<url>", "<eom>",
                        "<s1>", "tomcat", "▁hi", "<eom>",
                        "<s1>", "<photo>", "<eom>",
                        "<s2>", "<re>", "<s1>", "@user", "<eom>", "<eos>")
        # Masked: the body after the speaker slot, through <eom>. Speaker slots stay targets.
        self.assertEqual(lm.non_chat_positions(ids, self.tok, self.slots, placeholders=True),
                         set(range(5, 9)) | set(range(10, 13)) | set(range(18, 21)) | set(range(25, 29)))
        # Without --mask-placeholders only the bot command (message 5) is masked.
        self.assertEqual(lm.non_chat_positions(ids, self.tok, self.slots, placeholders=False),
                         set(range(18, 21)))

    def test_placeholders_do_not_change_plain_mask_non_chat(self):
        ids = self._ids("<bos>", "<s1>", "<url>", "<eom>", "<s1>", "tomcat", "▁hi", "<eom>", "<eos>")
        self.assertEqual(lm.non_chat_positions(ids, self.tok, self.slots), set(range(5, 8)))
        self.assertEqual(lm.non_chat_positions(ids, self.tok, self.slots, placeholders=True),
                         set(range(2, 4)) | set(range(5, 8)))

    def test_message_mixing_text_and_placeholders_is_not_masked(self):
        ids = self._ids("<bos>", "<s2>", "hello", "<url>", "<eom>", "<eos>")
        self.assertEqual(lm.non_chat_positions(ids, self.tok, self.slots, placeholders=True), set())

    def test_masked_targets_are_ignored_by_the_loss_targets(self):
        ids = self._ids("<bos>", "<s2>", "<url>", "<eom>", "<s1>", "hello", "<eom>", "<eos>")
        skip = lm.non_chat_positions(ids, self.tok, self.slots, placeholders=True)
        x, y = lm.make_batch([ids], 0, torch.device("cpu"), [skip])
        self.assertEqual(y[0].tolist(), [self.t["<s2>"], -100, -100, self.t["<s1>"], self.t["hello"],
                                         self.t["<eom>"], self.t["<eos>"]])

    def test_packed_row_masks_each_piece_as_alone_and_never_trains_on_a_join(self):
        # "hello" before the first speaker slot stands in for a header tag (context only).
        first = self._ids("<bos>", "hello", "<s1>", "▁hi", "<eom>")
        second = self._ids("<bos>", "hello", "<s1>", "tomcat", "▁hi", "<eom>")
        row = first + second
        # first: header at 1. second (starts at 5): join 5, header 6, bot command body 8-10.
        self.assertEqual(lm.packed_ignore(row, [5, 6], self.tok, self.slots, mask_non_chat=True),
                         {1, 5, 6, 8, 9, 10})
        # Without masking options only the join is held out.
        self.assertEqual(lm.packed_ignore(row, [5, 6], self.tok, self.slots), {5})
        # One piece: exactly what an unpacked row gets.
        self.assertEqual(lm.packed_ignore(second, [6], self.tok, self.slots, mask_non_chat=True),
                         lm.training_ignore([second], self.tok, self.slots, True)[0])
        x, y = lm.make_batch([row], 0, torch.device("cpu"), [lm.packed_ignore(row, [5, 6], self.tok, self.slots)])
        self.assertEqual(y[0].tolist()[3:6], [self.t["<eom>"], -100, self.t["hello"]])

    def test_periodic_eval_subset_is_fixed_ordered_and_small(self):
        tokenizer = TinyTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.jsonl"
            rows = [{"id": f"9_{500 + n}", "split": "val", "channel": "chat", "year": 2025,
                     "day": f"2025-02-{n + 1:02d}", "cats": [],
                     "msgs": [{"s": 1, "text": "hello"}, {"s": 2, "text": "next"}]} for n in range(12)]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            index, _ = lm.index_sessions(path)
            first, count = lm.periodic_eval_rows(path, index, tokenizer, 16, 5)
            again, _ = lm.periodic_eval_rows(path, index, tokenizer, 16, 5)
            self.assertEqual(count, 5)
            self.assertEqual(first, again)
            everything, all_count = lm.periodic_eval_rows(path, index, tokenizer, 16, 100)
            self.assertEqual(all_count, 12)
            self.assertGreater(len(everything), len(first))

    def test_evaluation_leaves_training_randomness_and_weights_untouched(self):
        cfg = lm.pilot.CausalConfig(vocab_size=len(self.tok.vocab), width=16, heads=2, layers=1,
                                    feedforward=32, max_length=12, dropout=0.3, variant="modern")
        batch = [self.tok.id[t] for t in ("<bos>", "<s1>", "hello", "<eom>", "<s2>", "hello", "<eom>", "<eos>")]
        held_out = [batch[:6]]

        def run(evaluate_between):
            torch.manual_seed(7)
            model = lm.build_model(cfg, 0)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)
            for _ in range(3):
                if evaluate_between:
                    lm.evaluate(model, held_out, 0, torch.device("cpu"), 2)
                model.train()
                optimizer.zero_grad()
                x, y = lm.make_batch([batch, batch], 0, torch.device("cpu"))
                torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100).backward()
                optimizer.step()
            return model.state_dict(), torch.get_rng_state()

        plain_state, plain_rng = run(False)
        eval_state, eval_rng = run(True)
        self.assertTrue(torch.equal(plain_rng, eval_rng))
        for key in plain_state:
            self.assertTrue(torch.equal(plain_state[key], eval_state[key]), key)


if __name__ == "__main__":
    unittest.main()
