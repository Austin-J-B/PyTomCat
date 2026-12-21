"""Tests for lm_sweep: command construction, skip/resume logic and summaries. No training runs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sweep as sweep


class CommandTests(unittest.TestCase):
    def test_flags_booleans_lists_and_omissions(self):
        argv = sweep.flags_for({"width": 192, "mask_non_chat": True, "bf16": False, "cat_balance": None,
                                "comparison_tokenizer": ["a.json", "b.json"], "lr_schedule": "cosine",
                                "dropout": 0.0})
        self.assertEqual(argv, ["--width", "192", "--mask-non-chat", "--comparison-tokenizer", "a.json",
                                "--comparison-tokenizer", "b.json", "--lr-schedule", "cosine", "--dropout", "0.0"])

    def test_fresh_run_command_puts_output_last(self):
        runs = [{"name": "w64", "options": {"tokenizer": "t.json", "width": 64, "mask_non_chat": True}}]
        with tempfile.TemporaryDirectory() as tmp:
            plan = sweep.plan_runs(runs, Path(tmp), python="PY")
        self.assertEqual(plan[0]["action"], "fresh")
        self.assertEqual(plan[0]["argv"][:2], ["PY", str(sweep.TRAINER)])
        self.assertEqual(plan[0]["argv"][2:], ["--tokenizer", "t.json", "--width", "64", "--mask-non-chat",
                                               "--output", str(Path(tmp) / "w64")])
        self.assertEqual(plan[0]["log"], Path(tmp) / "w64.log")

    def test_resume_and_skip_follow_existing_files(self):
        runs = [{"name": "done", "options": {}}, {"name": "half", "options": {}}, {"name": "new", "options": {}}]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "done").mkdir()
            (root / "done" / "report.json").write_text("{}", encoding="utf-8")
            (root / "half").mkdir()
            (root / "half" / "checkpoint.pt").write_bytes(b"x")
            plan = {item["name"]: item for item in sweep.plan_runs(runs, root, python="PY")}
        self.assertEqual(plan["done"]["action"], "skip")
        self.assertIsNone(plan["done"]["argv"])
        self.assertEqual(plan["half"]["action"], "resume")
        self.assertEqual(plan["half"]["argv"][-1], "--resume")
        self.assertEqual(plan["new"]["action"], "fresh")
        self.assertNotIn("--resume", plan["new"]["argv"])

    def test_config_loading_merges_common_and_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text(json.dumps({"common": {"width": 64, "steps": 5},
                                        "runs": [{"name": "a", "steps": 9}, {"name": "b", "dropout": 0.2}]}),
                            encoding="utf-8")
            common, runs = sweep.load_config(path)
            self.assertEqual(common, {"width": 64, "steps": 5})
            self.assertEqual(runs[0]["options"], {"width": 64, "steps": 9})
            self.assertEqual(runs[1]["options"], {"width": 64, "steps": 5, "dropout": 0.2})
            for bad in ({"runs": [{"name": "a"}, {"name": "a"}]},
                        {"runs": [{"name": "../x"}]},
                        {"runs": [{"name": "a", "output": "x"}]},
                        {"common": {"resume": True}, "runs": [{"name": "a"}]},
                        {"runs": []}):
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError, msg=str(bad)):
                    sweep.load_config(path)


class RunnerTests(unittest.TestCase):
    def _plan(self, root, names):
        return sweep.plan_runs([{"name": n, "options": {"width": 8}} for n in names], root, python="PY")

    def test_failure_is_recorded_and_sweep_continues(self):
        calls = []

        def fake(argv, log, append):
            calls.append((argv[-1], append))
            return 3 if "bad" in argv[-1] else 0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._plan(root, ["bad", "good"])
            results = sweep.run_plan(plan, runner=fake)
        self.assertEqual([r["status"] for r in results], ["failed", "ran"])
        self.assertIn("exit code 3", results[0]["error"])
        self.assertEqual(len(calls), 2)

    def test_resume_appends_log_and_skip_never_runs(self):
        seen = []

        def fake(argv, log, append):
            seen.append(append)
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "done").mkdir()
            (root / "done" / "report.json").write_text("{}", encoding="utf-8")
            (root / "half").mkdir()
            (root / "half" / "checkpoint.pt").write_bytes(b"x")
            results = sweep.run_plan(self._plan(root, ["done", "half"]), runner=fake)
        self.assertEqual([r["status"] for r in results], ["skipped", "resumed"])
        self.assertEqual(seen, [True])

    def test_runner_os_error_is_a_failure(self):
        def boom(argv, log, append):
            raise OSError("no such interpreter")

        with tempfile.TemporaryDirectory() as tmp:
            results = sweep.run_plan(self._plan(Path(tmp), ["x"]), runner=boom)
        self.assertEqual(results[0]["status"], "failed")
        self.assertIn("could not start", results[0]["error"])


class SummaryTests(unittest.TestCase):
    REPORT = {"parameters": 1234, "steps": 50, "training_seconds": 90.0,
              "supervised_target_tokens": 4000, "final_train_loss": 5.5,
              "best_val_loss": 6.1, "best_step": 40, "validation": {"nats_per_token": 6.3},
              "byte_validation": {"bits_per_utf8_byte": 3.2}, "quiz": {"accuracy": 0.5}}

    def test_summary_reads_report_keys_and_table_lists_every_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            (root / "a" / "report.json").write_text(json.dumps(self.REPORT), encoding="utf-8")
            plan = self._plan_names(root, ["a", "b"])
            results = [{"name": "a", "status": "ran"}, {"name": "b", "status": "failed", "error": "exit code 1"}]
            summary = sweep.build_summary(plan, results, root)
            table = sweep.format_table(summary["runs"])
        row = summary["runs"][0]
        self.assertEqual((row["parameters"], row["steps"], row["train_tokens"]), (1234, 50, 4000))
        self.assertAlmostEqual(row["minutes"], 1.5)
        self.assertEqual((row["best_val_loss"], row["best_step"], row["final_val_loss"]), (6.1, 40, 6.3))
        self.assertEqual((row["bits_per_byte"], row["quiz_accuracy"]), (3.2, 0.5))
        self.assertEqual(summary["runs"][1]["status"], "failed")
        self.assertIn("6.1000 (40)", table)
        self.assertEqual(len(table.splitlines()), 4)

    def test_older_report_without_new_keys_falls_back_to_log(self):
        old = {k: v for k, v in self.REPORT.items()
               if k not in ("supervised_target_tokens", "final_train_loss", "best_val_loss", "best_step")}
        old.update(regular_target_tokens=3000, dense_target_tokens=500)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "old").mkdir()
            (root / "old" / "report.json").write_text(json.dumps(old), encoding="utf-8")
            log = root / "old.log"
            log.write_text('{"step": 100, "train_loss": 7.25}\n', encoding="utf-8")
            row = sweep.summarise("old", root / "old", log)
        self.assertEqual(row["train_tokens"], 3500)
        self.assertEqual(row["final_train_loss"], 7.25)
        self.assertIsNone(row["best_val_loss"])

    def test_missing_report_gives_empty_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = sweep.summarise("x", Path(tmp) / "x", Path(tmp) / "x.log")
        self.assertIsNone(row["steps"])

    def _plan_names(self, root, names):
        return sweep.plan_runs([{"name": n, "options": {}} for n in names], root, python="PY")


if __name__ == "__main__":
    unittest.main()
