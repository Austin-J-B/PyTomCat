"""Tests for scripts/lm_sweep_dashboard.py. No GPU; uses temp dirs with small fake logs."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sweep_dashboard as dash  # noqa: E402


def jl(*records) -> str:
    return "\n".join(json.dumps(r) if isinstance(r, dict) else r for r in records) + "\n"


class SweepTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.sweep = Path(self._tmp.name) / "sweep"
        self.sweep.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, rel: str, text: str) -> Path:
        path = self.sweep / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


class ParseTests(SweepTestCase):
    def test_prefers_all_update_mean_and_reads_historical_batch_values(self):
        path = self.write("averaged.log", jl(
            {"step": 100, "train_loss": 5.0},
            {"step": 200, "train_loss": 6.0, "train_loss_mean": 4.5},
        ))
        self.assertEqual(dash.read_log(path)["train"], {100: 5.0, 200: 4.5})

    def test_skips_non_json_and_truncated_last_line(self):
        path = self.write("r1.log", jl(
            "UserWarning: something",
            {"stage": "model", "parameters": 1000},
            {"step": 100, "train_loss": 6.0, "learning_rate": 0.0005, "seconds": 4.7},
            "[not json",
            {"step": 500, "val_loss": 4.5, "val_tokens": 10, "train_tokens": 5, "seconds": 21.3},
            '{"step": 600, "train_loss": 4.1, "lear',   # truncated mid-write, no newline
        ))
        data = dash.read_log(path)
        self.assertEqual(data["parameters"], 1000)
        self.assertEqual(data["train"], {100: 6.0})
        self.assertEqual(data["lr"], {100: 0.0005})
        self.assertEqual(data["val"], {500: 4.5})
        self.assertEqual(data["last_step"], 500)
        self.assertAlmostEqual(data["max_seconds"], 21.3)
        self.assertIsNone(data["complete"])

    def test_empty_log_is_fine(self):
        self.write("empty.log", "")
        runs = dash.collect_runs(self.sweep)
        self.assertEqual(len(runs), 1)
        self.assertIsNone(runs[0]["best_val"])
        self.assertIsNone(runs[0]["last_step"])
        self.assertFalse(runs[0]["finished"])


class SelectionTests(SweepTestCase):
    def test_best_val_is_minimum_with_earliest_step_on_ties(self):
        self.write("a.log", jl(
            {"step": 500, "val_loss": 4.0},
            {"step": 1000, "val_loss": 3.5},
            {"step": 1500, "val_loss": 3.7},
            {"step": 2000, "val_loss": 3.5},
            {"step": 2100, "train_loss": 3.0, "seconds": 60.0},
        ))
        run = dash.collect_runs(self.sweep)[0]
        self.assertEqual(run["best_val"], 3.5)
        self.assertEqual(run["best_step"], 1000)
        self.assertEqual(run["latest_val"], 3.5)  # latest eval is step 2000
        self.assertEqual(run["last_step"], 2100)
        self.assertAlmostEqual(run["minutes"], 1.0)

    def test_run_order_follows_creation_time_then_name(self):
        for name in ("zeta", "alpha"):
            self.write(f"{name}.log", jl({"step": 100, "train_loss": 5.0}))
        names = [r["name"] for r in dash.collect_runs(self.sweep)]
        self.assertEqual(sorted(names), ["alpha", "zeta"])
        self.assertEqual(len(names), 2)


class MetricTests(SweepTestCase):
    def test_finished_run_reads_complete_line(self):
        self.write("done.log", jl(
            {"stage": "model", "parameters": 2856246},
            {"step": 4952, "val_loss": 4.0, "seconds": 211.8},
            {"stage": "complete", "steps": 4952,
             "byte_validation": {"bits_per_utf8_byte": 1.7857},
             "quiz": {"accuracy": 0.6213}},
        ))
        run = dash.collect_runs(self.sweep)[0]
        self.assertTrue(run["finished"])
        self.assertEqual(run["parameters"], 2856246)
        self.assertAlmostEqual(run["bpb"], 1.7857)
        self.assertAlmostEqual(run["quiz"], 0.6213)

    def test_summary_and_report_fallbacks(self):
        self.write("r.log", jl({"step": 100, "train_loss": 5.0}))
        (self.sweep / "summary.json").write_text(json.dumps({"runs": [
            {"name": "r", "parameters": 42, "minutes": 3.5, "bits_per_byte": 1.8, "quiz_accuracy": 0.5}]}))
        run = dash.collect_runs(self.sweep)[0]
        self.assertTrue(run["finished"])  # listed in summary
        self.assertEqual(run["parameters"], 42)
        self.assertEqual(run["minutes"], 3.5)
        self.assertEqual(run["bpb"], 1.8)

    def test_missing_summary_and_report_handled(self):
        self.write("r.log", jl({"step": 100, "train_loss": 5.0, "seconds": 6.0}))
        run = dash.collect_runs(self.sweep)[0]
        self.assertFalse(run["finished"])
        self.assertIsNone(run["bpb"])
        self.assertIsNone(run["parameters"])
        self.assertAlmostEqual(run["minutes"], 0.1)

    def test_corrupt_summary_is_ignored(self):
        self.write("r.log", jl({"step": 100, "train_loss": 5.0}))
        (self.sweep / "summary.json").write_text("{not json")
        self.assertEqual(len(dash.collect_runs(self.sweep)), 1)


class MathTests(unittest.TestCase):
    def test_smooth_full_windows_only(self):
        pts = [(100 * (i + 1), float(i + 1)) for i in range(12)]
        out = dash.smooth(pts)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0], (1000, 5.5))   # mean of 1..10
        self.assertEqual(out[-1], (1200, 7.5))  # mean of 3..12

    def test_smooth_short_series_is_empty(self):
        self.assertEqual(dash.smooth([(100, 1.0)] * 9), [])

    def test_gap_is_smoothed_train_minus_val_at_eval_steps(self):
        # Smoothed train points exist from step 1000 on (10-point window over 100-step logs).
        run = {"train": [(100 * (i + 1), 4.0) for i in range(15)],
               "val": [(500, 4.5), (1000, 4.2), (1050, 9.9)]}
        gaps = dash.gap_points(run)
        self.assertEqual([s for s, _ in gaps], [1000])  # 500 and 1050 have no smoothed train point
        self.assertAlmostEqual(gaps[0][1], -0.2)

    def test_nice_ticks_cover_range(self):
        ticks = dash.nice_ticks(3.71, 4.02, 5)
        self.assertLessEqual(ticks[0], 3.71)
        self.assertGreaterEqual(ticks[-1], 4.02)
        self.assertEqual(len(set(ticks)), len(ticks))
        self.assertGreaterEqual(len(dash.nice_ticks(5.0, 5.0)), 2)

    def test_palette_has_16_colours(self):
        self.assertEqual(len(dash.PALETTE), 16)
        self.assertEqual(len(set(dash.PALETTE)), 16)


class HtmlTests(SweepTestCase):
    def make_sweep(self, n: int) -> list[dict]:
        for i in range(n):
            steps = list(range(100, 3001, 100))
            lines = [{"step": s, "train_loss": 5.0 - 0.001 * s + 0.01 * i, "learning_rate": 1e-3,
                      "seconds": s / 10} for s in steps]
            lines += [{"step": s, "val_loss": 4.5 - 0.0005 * s + 0.02 * i, "val_tokens": 1,
                       "train_tokens": 1, "seconds": s / 10} for s in range(500, 3001, 500)]
            if i == 0:
                lines.append({"stage": "complete", "steps": 3000,
                              "byte_validation": {"bits_per_utf8_byte": 1.79},
                              "quiz": {"accuracy": 0.6}})
            self.write(f"run_{i:02d}.log", jl(*lines))
        return dash.collect_runs(self.sweep)

    def test_html_has_one_row_per_run_and_all_charts(self):
        runs = self.make_sweep(3)
        page = dash.render_html(self.sweep.name, runs, refresh=30)
        rows = [l for l in page.splitlines() if l.startswith("<tr><td>")]
        self.assertEqual(len(rows), 3)
        for r in runs:
            self.assertEqual(sum(r["name"] in row for row in rows), 1)
        self.assertEqual(page.count("<svg "), 4)
        self.assertIn('<meta http-equiv="refresh" content="30">', page)
        self.assertIn("prefers-color-scheme: dark", page)
        self.assertNotIn("<script", page)
        self.assertNotIn("http://", page.replace("http://www.w3.org/2000/svg", ""))
        self.assertIn("<b>", page)  # best values are bolded

    def test_no_refresh_tag_without_watch(self):
        runs = self.make_sweep(1)
        self.assertNotIn("http-equiv", dash.render_html("x", runs, refresh=None))

    def test_build_writes_atomically_and_leaves_no_temp_files(self):
        self.make_sweep(2)
        out = self.sweep / "dashboard.html"
        self.assertEqual(dash.build(self.sweep, out, None), 2)
        self.assertTrue(out.read_text(encoding="utf-8").startswith("<!doctype html>"))
        self.assertEqual(sorted(os.listdir(self.sweep)), sorted(["dashboard.html", "run_00.log", "run_01.log"]))

    def test_main_on_empty_sweep(self):
        out = self.sweep / "d.html"
        self.assertEqual(dash.main([str(self.sweep), "--output", str(out)]), 0)
        self.assertIn("0 runs", out.read_text(encoding="utf-8"))


class MetricDashboardTests(SweepTestCase):
    def metrics_file(self, run: str, rows: list) -> None:
        run_dir = self.sweep / run
        run_dir.mkdir(exist_ok=True)
        (run_dir / "metrics.jsonl").write_text(
            "\n".join(json.dumps(r) if isinstance(r, dict) else r for r in rows) + "\n", encoding="utf-8")

    def test_read_metrics_skips_bad_rows_and_keeps_latest(self):
        self.write("r1.log", jl({"step": 100, "train_loss": 6.0}))
        self.metrics_file("r1", [
            {"step": 200, "metrics": {"quiz_accuracy": 0.5, "swap_lift": "bad"}},
            "not json",
            {"step": 100, "metrics": {"quiz_accuracy": 0.25, "swap_lift": True}},
            {"metrics": {"quiz_accuracy": 0.9}},   # no step: skipped
        ])
        run = dash.collect_runs(self.sweep)[0]
        self.assertEqual(run["metric_points"], {"quiz_accuracy": [(100, 0.25), (200, 0.5)]})
        self.assertEqual(run["metric_latest"], {"quiz_accuracy": 0.5})

    def test_metric_keys_follow_spec_order_then_unknown_sorted(self):
        runs = [{"metric_points": {"zzz": [(1, 1.0)], "swap_lift": [(1, 1.0)], "quiz_accuracy": [(1, 1.0)]}}]
        self.assertEqual(dash.metric_keys(runs), ["quiz_accuracy", "swap_lift", "zzz"])

    def test_charts_and_columns_appear_only_with_metrics(self):
        self.write("r1.log", jl({"step": 500, "val_loss": 4.0}, {"step": 1000, "val_loss": 3.5}))
        self.write("r2.log", jl({"step": 500, "val_loss": 4.2}))
        self.metrics_file("r1", [{"step": 500, "metrics": {"quiz_accuracy": 0.3, "mem_ge6_8gram": 0.02}},
                                 {"step": 1000, "metrics": {"quiz_accuracy": 0.4, "mem_ge6_8gram": 0.01}}])
        runs = dash.collect_runs(self.sweep)
        page = dash.render_html("x", runs, refresh=None)
        self.assertIn("Quiz acc (large) by step", page)
        self.assertIn("Memorised: &gt;=6 words, 8-gram by step", page)
        self.assertNotIn("Swap lift", page)  # no run has it, so no chart or column
        self.assertIn("Quiz acc (large)</th>", page)
        self.assertIn("<b>40.0%</b>", page)  # latest value of r1 is best (higher quiz acc)
        self.assertIn("<b>1.0%</b>", page)   # lower memorisation share is best
        plain = dash.render_html("x", [dict(runs[1], metric_points={}, metric_latest={})], refresh=None)
        self.assertNotIn("by step", plain)
        self.assertNotIn("Quiz acc (large)", plain)

    def test_missing_metrics_file_is_fine(self):
        self.write("r1.log", jl({"step": 500, "val_loss": 4.0}))
        run = dash.collect_runs(self.sweep)[0]
        self.assertEqual(run["metric_points"], {})
        self.assertNotIn("by step", dash.render_html("x", [run], refresh=None))

    def test_chart_svg_min_step_controls_y_range(self):
        series = [{"name": "a", "color": "#000", "points": [(0, 100.0), (600, 0.5), (700, 0.6)]}]
        default = dash.chart_svg("c", series, "y", True, False)   # steps below LOSS_MIN_STEP ignored
        full = dash.chart_svg("c", series, "y", True, False, min_step=0)
        self.assertNotIn("100", default)
        self.assertIn("100", full)

    def test_chart_points_expose_step_and_value_for_hover(self):
        series = [{"name": "Reply validation", "color": "#123456", "points": [(0, 3.75), (500, 3.625)]}]
        svg = dash.chart_svg("reply", series, "loss", True, True, min_step=0)
        self.assertIn('class="chart-point"', svg)
        self.assertIn("Reply validation · step 500 · 3.6250", svg)
        self.assertIn('tabindex="0"', svg)


if __name__ == "__main__":
    unittest.main()
