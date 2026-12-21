"""Tests for scripts/lm_watch_metrics.py. No GPU, no real corpus: fakes and temp dirs only."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_watch_metrics as w  # noqa: E402
import lm_eval_quiz as evalq  # noqa: E402
import lm_rerank  # noqa: E402
import lm_sample  # noqa: E402


def args(**over):
    base = dict(corpus_dir=Path("unused"), limit_quiz=0, limit_swap=5, limit_rank=5, limit_mem=5)
    base.update(over)
    return SimpleNamespace(**base)


class ReadTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.run = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_bad_lines_skipped_and_missing_file_is_empty(self):
        self.assertEqual(w.read_jsonl_dicts(self.run / "nope.jsonl"), [])
        (self.run / "metrics.jsonl").write_text(
            '{"step": 100, "metrics": {}}\n[1, 2]\n{"step": 2\n\n{"step": 200}\n', encoding="utf-8")
        rows = w.read_jsonl_dicts(self.run / "metrics.jsonl")
        self.assertEqual([r["step"] for r in rows], [100, 200])
        self.assertEqual(w.done_steps(self.run), {100, 200})


class MappingTests(unittest.TestCase):
    def test_cat_rank_keys_come_from_mode_and_summary_name(self):
        res = {f"{mode}_{k}": {"value": 0.1 * i + j, "interval_95_cats": [0, 1]}
               for i, mode in enumerate(("raw", "corrected")) for j, k in enumerate(("mrr", "top5"))}
        out = w.cat_rank_metrics(res)
        self.assertEqual(set(out), {"cat_rank_corrected_mrr", "cat_rank_corrected_top5",
                                    "cat_rank_raw_mrr", "cat_rank_raw_top5"})
        self.assertAlmostEqual(out["cat_rank_corrected_mrr"], 0.1 + 0)

    def test_swap_and_memorisation_pick_the_documented_fields(self):
        swap = {"pairwise_win_rate": {"point": 0.6}, "lift": {"swap": {"nats_per_token": 0.25}}}
        self.assertEqual(w.swap_metrics(swap), {"swap_prefers_own": 0.6, "swap_lift": 0.25})
        mem = {"generation": {"ge6_contains_train_8gram_share": 0.0, "ge6_contains_train_6gram_share": 0.12,
                              "ge6_exact_train_message_share": 0.01}}
        self.assertEqual(w.memorisation_metrics(mem),
                         {"mem_ge6_8gram": 0.0, "mem_ge6_6gram": 0.12, "mem_ge6_exact": 0.01})


class QuizTests(unittest.TestCase):
    def test_accuracy_splits_ties_and_respects_limit(self):
        with tempfile.TemporaryDirectory() as d:
            lines = [{"day": "2026-01-01", "cat": "a", "true": "t", "foils": ["f", "g", "h"]}] * 4
            (Path(d) / "cat_quiz_large.jsonl").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
            scores = iter([[2.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                           [1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
            ctx = {"model": SimpleNamespace(cfg=SimpleNamespace(max_length=8)), "tokenizer": None,
                   "device": torch.device("cpu"), "corpus_dir": d, "limit_quiz": 0}
            with mock.patch.object(evalq, "item_scores", side_effect=lambda *a, **k: next(scores)):
                out = w.quiz_accuracy(ctx)
            # correct (1), wrong (0), tie with true (0.5), wrong (0)
            self.assertEqual(out, {"quiz_accuracy": (1 + 0 + 0.5 + 0) / 4})
            ctx["limit_quiz"] = 1
            with mock.patch.object(evalq, "item_scores", return_value=[1.0, 0.0, 0.0, 0.0]):
                self.assertEqual(w.quiz_accuracy(ctx), {"quiz_accuracy": 1.0})


class EvaluateTests(unittest.TestCase):
    def test_failing_and_missing_parts_become_notes(self):
        def ok(ctx):
            return {"quiz_accuracy": 0.5, "quiz_items": 2}

        def broken(ctx):
            raise ImportError("no such evaluator")

        def missing(ctx):
            import module_that_does_not_exist  # noqa: F401

        model = SimpleNamespace()
        out = w.evaluate_checkpoint(model, None, torch.device("cpu"), args(),
                                    parts=[("quiz", ok), ("cat_rank", broken), ("swap", missing)])
        self.assertEqual(out["metrics"], {"quiz_accuracy": 0.5, "quiz_items": 2})
        self.assertIn("ImportError", out["notes"]["cat_rank"])
        self.assertIn("ModuleNotFoundError", out["notes"]["swap"])
        self.assertEqual(set(out["timings"]), {"quiz", "cat_rank", "swap"})
        self.assertEqual(out["device"], "cpu")

    def test_cuda_failure_reruns_on_cpu(self):
        calls = []

        class FakeModel:
            def to(self, dev):
                calls.append(str(dev))
                return self

        def flaky(ctx):
            if ctx["device"].type == "cuda":
                raise RuntimeError("out of memory")
            return {"quiz_accuracy": 0.25}

        out = w.evaluate_checkpoint(FakeModel(), None, torch.device("cuda"), args(), parts=[("quiz", flaky)])
        self.assertEqual(out["metrics"], {"quiz_accuracy": 0.25})
        self.assertEqual(out["device"], "cpu")
        self.assertEqual(calls, ["cpu"])
        self.assertIn("reran on cpu", out["notes"]["quiz"])


class SampleTests(unittest.TestCase):
    def test_one_reply_per_prompt_written_privately(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = Path(d) / "prompts.json"
            prompts.write_text(json.dumps([
                {"channel": "general", "msgs": [{"s": 1, "text": "x"}]},
                {"msgs": [{"s": 1, "text": "y"}]},
            ]), encoding="utf-8")
            out = Path(d) / "samples.jsonl"
            fake_reply = ["<eom>"]
            with mock.patch.object(lm_rerank, "chat_prefix", return_value=["<bos>", "<s1>"]), \
                 mock.patch.object(lm_rerank, "bot_speaker", return_value="<s2>"), \
                 mock.patch.object(lm_sample, "banned_ids", return_value=[]), \
                 mock.patch.object(lm_sample, "generate", return_value=fake_reply), \
                 mock.patch.object(lm_sample, "render", return_value=["s2: hi"]):
                n = w.write_samples(None, None, torch.device("cpu"), 500, out, prompts)
            self.assertEqual(n, 2)
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["index"] for r in rows], [0, 1])
            self.assertEqual({r["step"] for r in rows}, {500})
            self.assertEqual(rows[1]["channel"], "general")
            self.assertFalse(rows[0]["unfinished"])
            self.assertFalse(rows[0]["unsendable"])


class SnapshotAndLoopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.run = Path(self._tmp.name) / "run"
        self.run.mkdir()
        self.ckpt = self.run / "checkpoint.pt"
        self.ckpt.write_bytes(b"v1")

    def tearDown(self):
        self._tmp.cleanup()

    def test_load_retries_while_trainer_is_writing(self):
        attempts = []

        def flaky_load(path, tokenizer, device):
            attempts.append(path)
            if len(attempts) == 1:
                raise RuntimeError("truncated zip")
            return "model", 300

        with mock.patch.object(lm_sample, "load_model", side_effect=flaky_load), \
             mock.patch.object(w.time, "sleep"):
            model, step = w.load_snapshot(self.ckpt, self.run / "snap.pt", None, torch.device("cpu"))
        self.assertEqual((model, step), ("model", 300))
        self.assertEqual(len(attempts), 2)

    def test_load_gives_up_after_tries(self):
        with mock.patch.object(lm_sample, "load_model", side_effect=RuntimeError("bad")), \
             mock.patch.object(w.time, "sleep"):
            with self.assertRaises(RuntimeError):
                w.load_snapshot(self.ckpt, self.run / "snap.pt", None, torch.device("cpu"), tries=2)

    def test_new_step_scored_once_and_unchanged_or_same_step_skipped(self):
        steps = {"value": 100}
        fake_result = {"metrics": {"quiz_accuracy": 0.4}, "notes": {}, "timings": {"quiz": 0.1}, "device": "cpu"}
        state = {"seen": None, "done": w.done_steps(self.run)}
        with mock.patch.object(w, "load_snapshot", side_effect=lambda *a, **k: ("m", steps["value"])), \
             mock.patch.object(w, "evaluate_checkpoint", return_value=dict(fake_result)) as ev, \
             mock.patch.object(w, "write_samples", return_value=2):
            dev = torch.device("cpu")
            self.assertTrue(w.process_once(self.run, None, dev, args(), state))
            self.assertFalse(w.process_once(self.run, None, dev, args(), state))  # same file, no reload
            self.ckpt.write_bytes(b"v1-touched-same-step!")  # new mtime and size, same step
            self.assertFalse(w.process_once(self.run, None, dev, args(), state))
            steps["value"] = 200
            self.ckpt.write_bytes(b"v2 longer content")
            self.assertTrue(w.process_once(self.run, None, dev, args(), state))
        self.assertEqual(ev.call_count, 2)
        rows = w.read_jsonl_dicts(self.run / "metrics.jsonl")
        self.assertEqual([r["step"] for r in rows], [100, 200])
        self.assertEqual(rows[0]["metrics"], {"quiz_accuracy": 0.4})
        self.assertEqual(rows[0]["timings"], {"quiz": 0.1})
        self.assertFalse((self.run / ".watch_snapshot.pt").exists())

    def test_sample_failure_is_a_note_not_a_crash(self):
        fake = {"metrics": {"quiz_accuracy": 0.1}, "notes": {}, "timings": {}, "device": "cpu"}
        with mock.patch.object(w, "load_snapshot", return_value=("m", 7)), \
             mock.patch.object(w, "evaluate_checkpoint", return_value=fake), \
             mock.patch.object(w, "write_samples", side_effect=OSError("no prompts file")):
            self.assertTrue(w.process_once(self.run, None, torch.device("cpu"), args(), {"seen": None, "done": set()}))
        row = w.read_jsonl_dicts(self.run / "metrics.jsonl")[0]
        self.assertEqual(row["step"], 7)
        self.assertIn("OSError", row["notes"]["samples"])

    def test_no_checkpoint_means_nothing_to_do(self):
        self.ckpt.unlink()
        self.assertFalse(w.process_once(self.run, None, torch.device("cpu"), args(), {"seen": None, "done": set()}))


if __name__ == "__main__":
    unittest.main()
