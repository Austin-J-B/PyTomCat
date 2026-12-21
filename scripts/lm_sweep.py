"""Run a list of lm_train.py trials one after another and summarise them.

Config (JSON):
    {"common": {"tokenizer": "cache/tomcat_lm/corpus/tokenizer_4000.json", "target_tokens": 300000000},
     "runs": [{"name": "w192_l3", "width": 192, "layers": 3},
              {"name": "w256_l4", "width": 256, "layers": 4, "dropout": 0.2}]}

Each option maps to the lm_train.py flag --option-name (underscores become dashes):
true becomes a bare flag, false or null is omitted, a list repeats the flag.
Options from "common" apply to every run; a run's own options override them.
Relative paths in the config are relative to the repository root.

For each run, in order: output goes to <sweep-dir>/<name>/ and the console log
to <sweep-dir>/<name>.log. A run with report.json is skipped. A run with only
checkpoint.pt is continued with --resume. A failing run is recorded and the
sweep moves on. <sweep-dir>/summary.json and a compact table are rewritten
after every run.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
TRAINER = Path(__file__).resolve().parent / "lm_train.py"
RESERVED = {"output", "resume"}
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def load_config(path):
    """Return (common options, run list). Raises ValueError on a malformed config."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list) or not data["runs"]:
        raise ValueError('config needs a non-empty "runs" list')
    common = data.get("common", {})
    if not isinstance(common, dict):
        raise ValueError('"common" must be an object')
    runs, names = [], set()
    for run in data["runs"]:
        if not isinstance(run, dict) or not isinstance(run.get("name"), str) or not NAME.match(run["name"]):
            raise ValueError(f"every run needs a name made of letters, digits, '_', '-' or '.': {run!r}"[:200])
        if run["name"] in names:
            raise ValueError(f"duplicate run name {run['name']}")
        names.add(run["name"])
        options = {k: v for k, v in run.items() if k != "name"}
        for source in (common, options):
            clash = RESERVED.intersection(source)
            if clash:
                raise ValueError(f"{', '.join(sorted(clash))} is set by the sweep, not the config")
        runs.append({"name": run["name"], "options": {**common, **options}})
    return common, runs


def flags_for(options):
    """lm_train.py argument list for one option mapping (no output/resume)."""
    argv = []
    for key, value in options.items():
        if value is None or value is False:
            continue
        flag = "--" + str(key).replace("_", "-")
        if value is True:
            argv.append(flag)
        elif isinstance(value, list):
            for item in value:
                argv += [flag, str(item)]
        else:
            argv += [flag, str(value)]
    return argv


def plan_runs(runs, sweep_dir, python=sys.executable):
    """One entry per run with what will happen to it: fresh, resume or skip."""
    plan = []
    for run in runs:
        out = Path(sweep_dir) / run["name"]
        if (out / "report.json").exists():
            action = "skip"
            argv = None
        else:
            action = "resume" if (out / "checkpoint.pt").exists() else "fresh"
            argv = [python, str(TRAINER), *flags_for(run["options"]), "--output", str(out)]
            if action == "resume":
                argv.append("--resume")
        plan.append({"name": run["name"], "action": action, "argv": argv, "output": out,
                     "log": Path(sweep_dir) / f"{run['name']}.log"})
    return plan


def subprocess_runner(argv, log_path, append):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    with open(log_path, "a" if append else "w", encoding="utf-8") as log:
        return subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode


def last_line(path):
    try:
        lines = [line for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    except OSError:
        return ""
    return lines[-1][:200] if lines else ""


def run_plan(plan, runner=subprocess_runner, on_result=None):
    """Execute planned runs in order. Returns one result dict per run."""
    results = []
    for item in plan:
        result = {"name": item["name"], "status": "skipped"}
        if item["action"] != "skip":
            append = item["action"] == "resume"
            try:
                code = runner(item["argv"], item["log"], append)
            except OSError as exc:
                code, reason = None, f"could not start: {exc}"[:200]
            else:
                reason = f"exit code {code}; last log line: {last_line(item['log'])}"
            if code == 0:
                result["status"] = "resumed" if append else "ran"
            else:
                result["status"] = "failed"
                result["error"] = reason
        results.append(result)
        if on_result:
            on_result(results)
    return results


def summarise(name, out_dir, log_path):
    """One summary row, read from report.json (the keys lm_train.py writes)."""
    row = {"name": name, "parameters": None, "steps": None, "train_tokens": None, "minutes": None,
           "final_train_loss": None, "best_val_loss": None, "best_step": None, "final_val_loss": None,
           "bits_per_byte": None, "quiz_accuracy": None}
    report_path = Path(out_dir) / "report.json"
    if not report_path.exists():
        return row
    report = json.loads(report_path.read_text(encoding="utf-8"))
    row["parameters"] = report.get("parameters")
    row["steps"] = report.get("steps")
    row["train_tokens"] = report.get("supervised_target_tokens",
                                     (report.get("regular_target_tokens") or 0) + (report.get("dense_target_tokens") or 0))
    row["minutes"] = (report.get("training_seconds") or 0) / 60
    row["final_train_loss"] = report.get("final_train_loss")
    if row["final_train_loss"] is None and Path(log_path).exists():
        # Reports from before final_train_loss existed: the last logged train_loss.
        for line in Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines():
            if '"train_loss"' in line:
                row["final_train_loss"] = json.loads(line)["train_loss"]
    row["best_val_loss"] = report.get("best_val_loss")
    row["best_step"] = report.get("best_step")
    row["final_val_loss"] = (report.get("validation") or {}).get("nats_per_token")
    row["bits_per_byte"] = (report.get("byte_validation") or {}).get("bits_per_utf8_byte")
    row["quiz_accuracy"] = (report.get("quiz") or {}).get("accuracy")
    return row


def _fmt(value, digits=4):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def format_table(rows):
    header = ["name", "params", "steps", "train tok", "min", "train loss", "best val (step)",
              "final val", "bits/byte", "quiz acc", "status"]
    body = []
    for r in rows:
        best = "-" if r["best_val_loss"] is None else f"{r['best_val_loss']:.4f} ({r['best_step']})"
        body.append([r["name"], _fmt(r["parameters"]), _fmt(r["steps"]), _fmt(r["train_tokens"]),
                     _fmt(r["minutes"], 1), _fmt(r["final_train_loss"]), best, _fmt(r["final_val_loss"]),
                     _fmt(r["bits_per_byte"]), _fmt(r["quiz_accuracy"], 3), r["status"]])
    widths = [max(len(str(row[i])) for row in [header, *body]) for i in range(len(header))]
    lines = ["  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)) for row in [header, *body]]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def build_summary(plan, results, sweep_dir):
    rows = []
    status = {r["name"]: r for r in results}
    for item in plan:
        row = summarise(item["name"], item["output"], item["log"])
        result = status.get(item["name"], {})
        row["status"] = result.get("status", "reported" if row["steps"] is not None else "not run")
        if "error" in result:
            row["error"] = result["error"]
        rows.append(row)
    return {"sweep_dir": str(sweep_dir), "runs": rows}


def write_summary(sweep_dir, summary):
    (Path(sweep_dir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, help="JSON file with common options and a list of runs")
    ap.add_argument("--sweep-dir", type=Path, required=True,
                    help="directory inside cache/tomcat_lm for run folders, logs and summary.json")
    ap.add_argument("--dry-run", action="store_true", help="print the commands that would run; change nothing")
    ap.add_argument("--summary-only", action="store_true", help="do not train; summarise existing reports")
    args = ap.parse_args(argv)
    sweep_dir = args.sweep_dir if args.sweep_dir.is_absolute() else ROOT / args.sweep_dir
    sweep_dir = sweep_dir.resolve()
    if not sweep_dir.is_relative_to(PRIVATE.resolve()):
        ap.error("--sweep-dir must be inside cache/tomcat_lm")
    try:
        _, runs = load_config(args.config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        ap.error(f"bad config: {exc}")
    plan = plan_runs(runs, sweep_dir)
    if args.dry_run:
        for item in plan:
            if item["action"] == "skip":
                print(f"# {item['name']}: skip (report.json exists)")
            else:
                print(f"# {item['name']}: {item['action']}")
                print(" ".join(item["argv"]))
        return 0
    sweep_dir.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        results = []
    else:
        def checkpoint(partial):
            write_summary(sweep_dir, build_summary(plan, partial, sweep_dir))
            print(format_table(build_summary(plan, partial, sweep_dir)["runs"]), flush=True)
            print(flush=True)
        results = run_plan(plan, on_result=checkpoint)
    summary = build_summary(plan, results, sweep_dir)
    write_summary(sweep_dir, summary)
    print(format_table(summary["runs"]))
    failed = [r["name"] for r in summary["runs"] if r["status"] == "failed"]
    if failed:
        print(f"failed: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
