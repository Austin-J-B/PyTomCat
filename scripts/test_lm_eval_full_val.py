"""Unit checks for the whole-validation scorer, on tiny fake data (no GPU, no member text).

The statistics tests need only numpy. The decomposition and masking tests build a tiny
random model and a character tokenizer on CPU, and are skipped when torch is absent.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_eval_full_val as ev  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None


def day_rows(bits_nats, tokens, token_nats, bytes_):
    """Per-day rows in the shape score_day returns."""
    return [{"byte_nll_nats": b, "utf8_bytes": y, "token_nll_nats": t, "tokens": k}
            for b, y, t, k in zip(bits_nats, bytes_, token_nats, tokens)]


class ParseAndFilesTest(unittest.TestCase):
    def test_checkpoint_args_parse_in_order(self):
        parsed = ev.parse_checkpoint_args(["a=x/one.pt", "b=y/two.pt"])
        self.assertEqual(list(parsed), ["a", "b"])
        self.assertEqual(parsed["b"], Path("y/two.pt"))

    def test_checkpoint_args_reject_missing_path_and_duplicates(self):
        with self.assertRaises(ValueError):
            ev.parse_checkpoint_args(["nopath"])
        with self.assertRaises(ValueError):
            ev.parse_checkpoint_args(["=x.pt"])
        with self.assertRaises(ValueError):
            ev.parse_checkpoint_args(["a=x.pt", "a=y.pt"])

    def test_comparison_tokenizers_are_the_other_build_tokenizers(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in ("tokenizer_2000.json", "tokenizer_6000.json", "tokenizer_8000.json", "vocab.json"):
                (tmp / name).write_text("{}", encoding="utf-8")
            found = ev.comparison_tokenizer_paths(tmp / "tokenizer_6000.json")
            self.assertEqual([p.name for p in found], ["tokenizer_2000.json", "tokenizer_8000.json"])

    def test_mask_settings_read_from_report_beside_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            run.mkdir()
            ckpt = run / "model_best.pt"
            self.assertTrue(ev.mask_settings(ckpt)["mask_non_chat"], "no report means on")
            (run / "report.json").write_text(json.dumps({"mask_non_chat": False,
                                                         "mask_placeholders": True}), encoding="utf-8")
            stored = ev.mask_settings(ckpt)
            self.assertFalse(stored["mask_non_chat"])
            self.assertTrue(stored["mask_placeholders"])
            self.assertEqual(stored["source"], "report.json")
            (run / "report.json").write_text(json.dumps({"steps": 1}), encoding="utf-8")
            absent = ev.mask_settings(ckpt)
            self.assertTrue(absent["mask_non_chat"])
            self.assertTrue(absent["mask_placeholders"])
            self.assertIn("default on", absent["source"])


class StatisticsTest(unittest.TestCase):
    def test_draws_have_shape_range_and_fixed_seed(self):
        a = ev.day_bootstrap_draws(42, resamples=50)
        b = ev.day_bootstrap_draws(42, resamples=50)
        self.assertEqual(a.shape, (50, 42))
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(a.min() >= 0 and a.max() < 42)

    def test_identity_draws_reproduce_the_point_estimate(self):
        num, den = np.array([2.0, 3.0]), np.array([4.0, 6.0])
        draws = np.tile(np.arange(2), (10, 1))
        samples = ev.bootstrap_ratio(num, den, draws, 1.0)
        self.assertTrue(np.allclose(samples, 5.0 / 10.0))

    def test_point_and_interval_for_known_ratio(self):
        rows = day_rows(bits_nats=[1.0, 3.0], tokens=[2, 2], token_nats=[1.0, 3.0], bytes_=[1, 3])
        metrics = ev.metrics_for(rows, np.tile(np.arange(2), (20, 1)))
        self.assertAlmostEqual(metrics["nats_per_token"]["point"], 1.0)
        self.assertAlmostEqual(metrics["bits_per_byte"]["point"], 4.0 / (ev.LN2 * 4.0))

    def test_verdicts(self):
        self.assertEqual(ev.verdict(-0.3, -0.1), "A better")
        self.assertEqual(ev.verdict(0.1, 0.3), "B better")
        self.assertEqual(ev.verdict(-0.1, 0.2), "cannot tell")

    def test_identical_checkpoints_cannot_tell(self):
        rows = day_rows([1.0, 2.0, 1.5], [3, 3, 3], [1.0, 2.0, 1.5], [2, 2, 2])
        draws = ev.day_bootstrap_draws(3, resamples=200)
        m = ev.metrics_for(rows, draws)
        pair = ev.compare_pair("x", "y", m, m)
        for key in ev.METRICS:
            self.assertEqual(pair[key]["a_minus_b"], 0.0)
            self.assertEqual(pair[key]["ci95"], [0.0, 0.0])
            self.assertEqual(pair[key]["verdict"], "cannot tell")

    def test_consistently_better_checkpoint_wins_its_pair(self):
        n_days = 30
        rng = np.random.default_rng(7)
        bytes_ = rng.integers(50, 100, n_days).astype(float)
        base = bytes_ * 1.2 * ev.LN2
        worse = day_rows(base * 1.10, bytes_, base * 1.10, bytes_)
        better = day_rows(base * 0.90, bytes_, base * 0.90, bytes_)
        draws = ev.day_bootstrap_draws(n_days, resamples=500)
        pair = ev.compare_pair("better", "worse", ev.metrics_for(better, draws), ev.metrics_for(worse, draws))
        for key in ev.METRICS:
            self.assertEqual(pair[key]["verdict"], "A better")
            self.assertLess(pair[key]["ci95"][1], 0.0)


@unittest.skipUnless(HAVE_TORCH, "needs torch for the trainer's functions")
class TinyEndToEndTest(unittest.TestCase):
    """Fake tokenizer, fake sessions, random tiny model, CPU."""

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        import lm_train as lm
        cls.lm = lm
        import pretrain_ccc_causal as pilot
        cls.pilot = pilot

    class CharTokenizer:
        SPECIAL = ["<pad>", "<bos>", "<eos>", "<eom>", "<re>", "<unk>", "<y2025>", "<#chat>",
                   "<s1>", "<s2>", "<s3>"]

        def __init__(self):
            self.vocab = self.SPECIAL + list("abcdefghijklmnopqrstuvwxyz .")
            self.id = {t: i for i, t in enumerate(self.vocab)}

        def session_tokens(self, row, tags=True, known_cats=None):
            out = ["<bos>", "<y2025>"]
            if tags:
                out.append("<#chat>")
            for msg in row["msgs"]:
                out.append(f"<s{msg['s']}>")
                if msg.get("re"):
                    out.extend(["<re>", f"<s{msg['re']}>"])
                out.extend(list(msg["text"]))
                out.append("<eom>")
            return out + ["<eos>"]

        def tokens(self, text):
            return list(text)

        def decode(self, tokens):
            return "".join(tokens)

    def make_corpus(self, tmp):
        sessions = [
            ("v1", "2025-01-01", [{"s": 1, "text": "hello there"}, {"s": 2, "text": "tomcat show boots"},
                                  {"s": 1, "text": "hi"}]),
            ("v2", "2025-01-01", [{"s": 2, "text": "good morning"}]),
            ("v3", "2025-01-02", [{"s": 1, "text": "tomcat hi"}, {"s": 2, "text": "see you soon"}]),
        ]
        path = Path(tmp) / "sessions.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for n, (channel, day, msgs) in enumerate(sessions):
                row = {"id": f"{channel}_{1000 + n}", "split": "val", "channel": channel, "year": 2025,
                       "day": day, "cats": [], "msgs": msgs}
                fh.write(json.dumps(row) + "\n")
        return path

    def make_checkpoint(self, tmp, tokenizer, max_length=16):
        cfg = self.pilot.CausalConfig(vocab_size=len(tokenizer.vocab), width=8, heads=2, layers=1,
                                      feedforward=16, max_length=max_length, dropout=0.0, variant="modern")
        torch = self.torch
        torch.manual_seed(0)
        model = self.lm.build_model(cfg, tokenizer.id["<pad>"])
        run = Path(tmp) / "run"
        run.mkdir(exist_ok=True)
        path = run / "model.pt"
        torch.save({"config": asdict(cfg), "state_dict": model.state_dict(), "step": 5,
                    "output_embeddings": "tied"}, path)
        return path

    def test_daily_pieces_add_up_to_the_whole_split(self):
        tokenizer = self.CharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            sessions = self.make_corpus(tmp)
            ckpt = self.make_checkpoint(tmp, tokenizer)
            index, _ = self.lm.index_sessions(sessions)
            days = ev.validation_days(sessions, index)
            self.assertEqual([d for d, _ in days], ["2025-01-01", "2025-01-02"])
            self.assertEqual(sum(len(i["val"]) for _, i in days), 3)

            model, device, step = ev.load_model(ckpt, tokenizer, "cpu")
            self.assertEqual(step, 5)
            masks = {"mask_non_chat": False, "mask_placeholders": False}
            per_day = [ev.score_day(model, sessions, day_index, tokenizer, [], device, 16, masks, 2)
                       for _, day_index in days]

            whole = self.lm.evaluate_text_bytes(model, sessions, index, tokenizer, [], device, 16, 3)
            self.assertEqual(sum(r["utf8_bytes"] for r in per_day), whole["utf8_bytes"])
            self.assertEqual(sum(r["messages"] for r in per_day), whole["messages"])
            whole_nll = whole["bits_per_utf8_byte"] * ev.LN2 * whole["utf8_bytes"]
            self.assertAlmostEqual(sum(r["byte_nll_nats"] for r in per_day), whole_nll, places=6)

            rows = list(self.lm.session_stream(sessions, index, tokenizer, "val", 16, random_zero()))
            loss, count = ev.nll_over_windows(model, rows, tokenizer, device, 2, masks)
            self.assertEqual(sum(r["tokens"] for r in per_day), count)
            self.assertAlmostEqual(sum(r["token_nll_nats"] for r in per_day), loss, places=4)

    def test_masking_removes_bot_commands_from_the_token_count(self):
        tokenizer = self.CharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            sessions = self.make_corpus(tmp)
            ckpt = self.make_checkpoint(tmp, tokenizer)
            index, _ = self.lm.index_sessions(sessions)
            model, device, _ = ev.load_model(ckpt, tokenizer, "cpu")
            rows = list(self.lm.session_stream(sessions, index, tokenizer, "val", 16, random_zero()))
            _, off = ev.nll_over_windows(model, rows, tokenizer, device, 2,
                                         {"mask_non_chat": False, "mask_placeholders": False})
            _, on = ev.nll_over_windows(model, rows, tokenizer, device, 2,
                                        {"mask_non_chat": True, "mask_placeholders": False})
            self.assertLess(on, off)
            self.assertGreater(on, 0)


def random_zero():
    import random
    return random.Random(0)


if __name__ == "__main__":
    unittest.main()
