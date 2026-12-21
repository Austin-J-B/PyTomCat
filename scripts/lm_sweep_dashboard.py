#!/usr/bin/env python3
"""Read-only live dashboard for an LM training sweep.

Reads <sweep-dir>/*.log (JSON lines, other lines skipped), plus optional
<sweep-dir>/summary.json, <sweep-dir>/<run>/report.json and
<sweep-dir>/<run>/metrics.jsonl (written by lm_watch_metrics.py: one chart per
metric vs step, and latest values as table columns). Writes one self-contained
HTML file (inline SVG and CSS, no JavaScript, no network).

Usage:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_sweep_dashboard.py cache/tomcat_lm/sweeps/stage_c
  ... --watch 60    rebuild every 60 s and let the open browser tab refresh itself
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import tempfile
import time
from pathlib import Path

PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf", "#393b79", "#e7ba52", "#ad494a", "#637939", "#7b4173", "#3182bd",
]
SMOOTH_WINDOW = 10      # moving average over this many logged train points
LOSS_MIN_STEP = 500     # loss-chart y ranges ignore steps before this
W, H = 900, 380         # SVG viewBox
PAD_L, PAD_T, PAD_B, PAD_R = 70, 16, 50, 170
# Metric keys written by lm_watch_metrics.py: key -> (label, value format, best direction).
METRIC_SPECS = {
    "quiz_accuracy": ("Quiz acc (large)", "pct", "max"),
    "cat_rank_corrected_mrr": ("Cat-rank MRR (corrected)", "loss", "max"),
    "cat_rank_corrected_top5": ("Cat-rank top-5 (corrected)", "pct", "max"),
    "cat_rank_raw_mrr": ("Cat-rank MRR (raw)", "loss", "max"),
    "cat_rank_raw_top5": ("Cat-rank top-5 (raw)", "pct", "max"),
    "swap_prefers_own": ("Swap: prefers own", "pct", "max"),
    "swap_lift": ("Swap lift (nats/token)", "loss", "max"),
    "mem_ge6_8gram": ("Memorised: >=6 words, 8-gram", "pct", "min"),
    "mem_ge6_6gram": ("Memorised: >=6 words, 6-gram", "pct", "min"),
    "mem_ge6_exact": ("Memorised: >=6 words, exact", "pct", "min"),
}
METRIC_PREFIX = "m:"    # table column key prefix for metric columns


def num(x):
    """Return x as a finite float, or None for anything else (bools included)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(x) else None


def first(*values):
    for v in values:
        n = num(v)
        if n is not None:
            return n
    return None


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_log(path: Path) -> dict:
    """Parse one run log. Non-JSON lines and a truncated last line are skipped."""
    data = {"train": {}, "val": {}, "lr": {}, "max_seconds": None, "last_step": None,
            "parameters": None, "complete": None}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        if rec.get("stage") == "complete":
            data["complete"] = rec
        elif data["parameters"] is None and num(rec.get("parameters")) is not None:
            data["parameters"] = int(rec["parameters"])
        seconds = num(rec.get("seconds"))
        if seconds is not None:
            data["max_seconds"] = max(seconds, data["max_seconds"] or 0.0)
        step = num(rec.get("step"))
        if step is None:
            continue
        step = int(step)
        data["last_step"] = max(step, data["last_step"] or 0)
        train_loss = first(rec.get("train_loss_mean"), rec.get("train_loss"))
        if train_loss is not None:
            data["train"][step] = train_loss
            if num(rec.get("learning_rate")) is not None:
                data["lr"][step] = float(rec["learning_rate"])
        if num(rec.get("val_loss")) is not None:
            data["val"][step] = float(rec["val_loss"])
    return data


def dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def read_metrics(run_dir: Path) -> dict:
    """Per-metric (step, value) points and latest values from <run-dir>/metrics.jsonl (may be absent)."""
    try:
        text = (run_dir / "metrics.jsonl").read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    rows = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        step = num(row.get("step")) if isinstance(row, dict) else None
        metrics = row.get("metrics") if isinstance(row, dict) else None
        if step is not None and isinstance(metrics, dict):
            rows.append((int(step), metrics))
    points = {}
    for step, metrics in sorted(rows, key=lambda r: r[0]):
        for key, value in metrics.items():
            v = num(value)
            if v is not None:
                points.setdefault(key, []).append((step, v))
    return {"points": points, "latest": {k: pts[-1][1] for k, pts in points.items()}}


def metric_keys(runs: list[dict]) -> list[str]:
    """Metric keys present in any run: known ones in METRIC_SPECS order, then the rest sorted."""
    present = {k for r in runs for k in r["metric_points"]}
    return [k for k in METRIC_SPECS if k in present] + sorted(present - set(METRIC_SPECS))


def collect_runs(sweep: Path) -> list[dict]:
    """One dict per run log, in log-file creation order (st_ctime; Windows = creation time)."""
    summary = load_json(sweep / "summary.json")
    by_name = {}
    if isinstance(summary, dict):
        for r in summary.get("runs") or []:
            if isinstance(r, dict) and "name" in r:
                by_name[r["name"]] = r
    logs = []
    for path in sweep.glob("*.log"):
        try:
            logs.append((path.stat().st_ctime, path.name, path))
        except OSError:
            continue
    runs = []
    for _, _, path in sorted(logs):
        try:
            data = read_log(path)
        except OSError:
            continue
        name = path.stem
        metric_data = read_metrics(sweep / name)
        report = load_json(sweep / name / "report.json")
        report = report if isinstance(report, dict) else {}
        summ = by_name.get(name, {})
        complete = data["complete"] or {}
        val = data["val"]
        best_step = min(val, key=lambda s: (val[s], s)) if val else None
        latest_step = max(val) if val else None
        minutes = first(data["max_seconds"] / 60 if data["max_seconds"] else None, summ.get("minutes"))
        runs.append({
            "index": len(runs),
            "name": name,
            "color": PALETTE[len(runs) % len(PALETTE)],
            "finished": bool(complete) or name in by_name,
            "parameters": first(data["parameters"], report.get("parameters"), summ.get("parameters")),
            "last_step": first(data["last_step"], complete.get("steps")),
            "latest_val": val[latest_step] if val else None,
            "best_val": val[best_step] if val else None,
            "best_step": best_step,
            "bpb": first(dig(complete, "byte_validation", "bits_per_utf8_byte"),
                         dig(report, "byte_validation", "bits_per_utf8_byte"),
                         summ.get("bits_per_byte")),
            "quiz": first(dig(complete, "quiz", "accuracy"),
                          dig(report, "quiz", "accuracy"),
                          summ.get("quiz_accuracy")),
            "minutes": minutes,
            "train": sorted(data["train"].items()),
            "val": sorted(val.items()),
            "lr": sorted(data["lr"].items()),
            "metric_points": metric_data["points"],
            "metric_latest": metric_data["latest"],
        })
    return runs


def smooth(points):
    """Trailing moving average over SMOOTH_WINDOW points; starts once a full window exists."""
    vals = [v for _, v in points]
    out = []
    for i in range(SMOOTH_WINDOW - 1, len(points)):
        window = vals[i - SMOOTH_WINDOW + 1:i + 1]
        out.append((points[i][0], sum(window) / len(window)))
    return out


def gap_points(run):
    """Smoothed train loss minus val loss at each evaluation step."""
    sm = dict(smooth(run["train"]))
    return [(s, sm[s] - v) for s, v in run["val"] if s in sm]


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        lo, hi = 0.0, 1.0
    if hi <= lo:
        hi = lo + (abs(lo) * 0.1 or 1.0)
    raw = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.floor(lo / step + 1e-9) * step
    end = math.ceil(hi / step - 1e-9) * step
    ticks, t = [], start
    while t <= end + step * 1e-9:
        ticks.append(round(t, 12))
        t += step
    return ticks if len(ticks) >= 2 else [start, start + step]


def fmt_tick(v: float) -> str:
    if v == 0:
        return "0"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) < 0.01:
        return f"{v:.1e}"
    return f"{v:.3g}" if abs(v) < 10 else f"{v:.1f}"


def chart_svg(chart_id: str, series: list[dict], y_label: str, loss_range: bool, end_labels: bool,
              min_step: int = LOSS_MIN_STEP, min_y_span: float = 0.0) -> str:
    """Plot sorted (step, value) series. min_y_span limits zoom on loss charts."""
    xs = [s for ser in series for s, _ in ser["points"]]
    x_ticks = nice_ticks(0, max(xs) if xs else 1, 6)
    x0, x1 = x_ticks[0], x_ticks[-1]
    if loss_range:
        ys = [v for ser in series for s, v in ser["points"] if s >= min_step]
        lo, hi = (min(ys), max(ys)) if ys else (0.0, 1.0)
        if hi - lo < min_y_span:
            midpoint = (lo + hi) / 2
            lo, hi = midpoint - min_y_span / 2, midpoint + min_y_span / 2
        pad = (hi - lo) * 0.05 or 0.05
        y_ticks = nice_ticks(lo - pad, hi + pad, 5)
    else:
        ys = [v for ser in series for _, v in ser["points"]]
        y_ticks = nice_ticks(0.0, max(ys) if ys else 1.0, 5)
    y0, y1 = y_ticks[0], y_ticks[-1]
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B

    def px(x):
        return PAD_L + (x - x0) / (x1 - x0) * pw

    def py(y):
        return PAD_T + (1 - (y - y0) / (y1 - y0)) * ph

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(y_label)} chart" '
           f'xmlns="http://www.w3.org/2000/svg">']
    out.append(f'<clipPath id="clip-{chart_id}"><rect x="{PAD_L}" y="{PAD_T}" width="{pw}" height="{ph}"/></clipPath>')
    out.append(f'<rect class="plot" x="{PAD_L}" y="{PAD_T}" width="{pw}" height="{ph}"/>')
    tick_labels = [fmt_tick(t) for t in y_ticks]
    if len(set(tick_labels)) != len(y_ticks):
        tick_labels = [f"{t:.12f}".rstrip("0").rstrip(".") for t in y_ticks]
    for t, label in zip(y_ticks, tick_labels):
        out.append(f'<line class="grid" x1="{PAD_L}" x2="{PAD_L + pw}" y1="{py(t):.1f}" y2="{py(t):.1f}"/>')
        out.append(f'<text class="tick" x="{PAD_L - 8}" y="{py(t) + 4:.1f}" text-anchor="end">{label}</text>')
    for t in x_ticks:
        out.append(f'<line class="grid" x1="{px(t):.1f}" x2="{px(t):.1f}" y1="{PAD_T}" y2="{PAD_T + ph}"/>')
        out.append(f'<text class="tick" x="{px(t):.1f}" y="{PAD_T + ph + 16}" text-anchor="middle">{fmt_tick(t)}</text>')
    out.append(f'<rect class="axis" x="{PAD_L}" y="{PAD_T}" width="{pw}" height="{ph}"/>')
    out.append(f'<text class="lbl" x="{PAD_L + pw / 2:.1f}" y="{H - 10}" text-anchor="middle">step</text>')
    out.append(f'<text class="lbl" transform="translate(16 {PAD_T + ph / 2:.1f}) rotate(-90)" '
               f'text-anchor="middle">{html.escape(y_label)}</text>')
    out.append(f'<g clip-path="url(#clip-{chart_id})">')
    for ser in series:
        points = ser["points"]
        if len(points) == 1 and not end_labels:
            step, value = points[0]
            out.append(f'<circle cx="{px(step):.1f}" cy="{py(value):.1f}" r="3" '
                       f'fill="{ser["color"]}"><title>{html.escape(ser["name"])}</title></circle>')
        elif points:
            pts = " ".join(f"{px(s):.1f},{py(v):.1f}" for s, v in points)
            out.append(f'<polyline fill="none" stroke="{ser["color"]}" stroke-width="1.5" '
                       f'stroke-linejoin="round" points="{pts}"><title>{html.escape(ser["name"])}</title></polyline>')
    for ser in series:
        for step, value in ser["points"]:
            if not y0 <= value <= y1:
                continue
            label = html.escape(f'{ser["name"]} · step {step:,} · {value:.4f}', quote=True)
            series_name = html.escape(ser["name"], quote=True)
            y_axis = html.escape(y_label, quote=True)
            out.append(f'<circle class="chart-point" cx="{px(step):.1f}" cy="{py(value):.1f}" r="7" '
                       f'fill="{ser["color"]}" fill-opacity="0" stroke="{ser["color"]}" '
                       f'stroke-opacity="0" tabindex="0" aria-label="{label}" data-series="{series_name}" '
                       f'data-step="{step:,}" data-value="{value:.4f}" data-y-label="{y_axis}"/>')
    out.append("</g>")
    if end_labels:
        ends = sorted((py(ser["points"][-1][1]), ser) for ser in series if ser["points"])
        last_y = None
        for y, ser in ends:
            ly = y if last_y is None else max(y, last_y + 12)
            last_y = ly
            end_step, end_value = ser["points"][-1]
            ex = px(end_step)
            title = html.escape(f'{ser["name"]} · step {end_step:,} · {end_value:.4f}')
            out.append(f'<circle class="chart-end" cx="{ex:.1f}" cy="{y:.1f}" r="2.5" fill="{ser["color"]}">'
                       f'<title>{title}</title></circle>')
            out.append(f'<line class="lead" x1="{ex + 3:.1f}" y1="{y:.1f}" x2="{PAD_L + pw + 6}" y2="{ly:.1f}"/>')
            out.append(f'<text class="lbl" x="{PAD_L + pw + 8}" y="{ly + 4:.1f}">{html.escape(ser["name"])}</text>')
    out.append("</svg>")
    return "\n".join(out)


def fmt(v, kind):
    if v is None:
        return "-"
    if kind == "int":
        return f"{int(round(v)):,}"
    if kind == "loss":
        return f"{v:.4f}"
    if kind == "lr":
        return f"{v:.2e}"
    if kind == "min":
        return f"{v:.1f}"
    if kind == "pct":
        return f"{100 * v:.1f}%"
    return str(v)


TABLE_COLUMNS = [
    # key, header, format, best direction (None = not ranked)
    ("latest_val", "Latest val loss", "loss", "min"),
    ("best_val", "Best val loss", "loss", "min"),
    ("best_step", "Best step", "int", None),
    ("bpb", "Bits/byte", "loss", "min"),
    ("quiz", "Quiz acc", "pct", "max"),
    ("parameters", "Params", "int", None),
    ("last_step", "Last step", "int", None),
    ("minutes", "Minutes", "min", None),
]


def cell_value(run: dict, key: str):
    if key.startswith(METRIC_PREFIX):
        return run["metric_latest"].get(key[len(METRIC_PREFIX):])
    return run[key]


def table_columns(runs: list[dict]) -> list[tuple]:
    """TABLE_COLUMNS, plus one column per metric key (latest value) when metrics exist."""
    cols = list(TABLE_COLUMNS)
    for key in metric_keys(runs):
        label, kind, direction = METRIC_SPECS.get(key, (key, "loss", None))
        cols.append((METRIC_PREFIX + key, label, kind, direction))
    return cols


def table_html(runs: list[dict]) -> str:
    cols = table_columns(runs)
    best = {}
    for key, _, _, direction in cols:
        vals = [cell_value(r, key) for r in runs if cell_value(r, key) is not None]
        if direction and vals:
            best[key] = min(vals) if direction == "min" else max(vals)
    head = "".join(f"<th>{h}</th>" for _, h, _, _ in cols)
    rows = ["<table>", f"<thead><tr><th>Run</th><th>Status</th>{head}</tr></thead>", "<tbody>"]
    for r in runs:
        cells = []
        for key, _, kind, _ in cols:
            value = cell_value(r, key)
            text = fmt(value, kind)
            if key in best and value is not None and value == best[key]:
                text = f"<b>{text}</b>"
            cells.append(f'<td class="num">{text}</td>')
        status = "finished" if r["finished"] else "running"
        rows.append(
            f'<tr><td><span class="swatch" style="background:{r["color"]}"></span>{html.escape(r["name"])}</td>'
            f'<td class="{status}">{status}</td>{"".join(cells)}</tr>'
        )
    rows += ["</tbody>", "</table>"]
    return "\n".join(rows)


def legend_html(runs: list[dict]) -> str:
    items = "".join(f'<li><i style="background:{r["color"]}"></i>{html.escape(r["name"])}</li>' for r in runs)
    return f'<ul class="legend">{items}</ul>'


def render_html(sweep_name: str, runs: list[dict], refresh: int | None) -> str:
    val_series = [{"name": r["name"], "color": r["color"], "points": r["val"]} for r in runs]
    train_series = [{"name": r["name"], "color": r["color"], "points": smooth(r["train"])} for r in runs]
    lr_series = [{"name": r["name"], "color": r["color"], "points": r["lr"]} for r in runs]
    gap_series = [{"name": r["name"], "color": r["color"], "points": gap_points(r)} for r in runs]
    n_fin = sum(1 for r in runs if r["finished"])
    charts = [
        ("a", "Held-out val loss", "val loss", val_series, True, True),
        ("b", "Train loss (moving average, 10 logged points)", "train loss", train_series, True, False),
        ("c", "Learning rate", "learning rate", lr_series, False, False),
        ("d", "Gap: smoothed train loss minus val loss (more negative = more overfit)",
         "train - val", gap_series, True, False),
    ]
    sections = []
    for cid, title, ylabel, series, loss_range, end_labels in charts:
        sections.append(
            f'<section class="chart"><h2>({cid}) {html.escape(title)}</h2>'
            f'{chart_svg(cid, series, ylabel, loss_range, end_labels)}'
            f'{legend_html(runs)}</section>'
        )
    for i, key in enumerate(metric_keys(runs)):
        label, _, _ = METRIC_SPECS.get(key, (key, "loss", None))
        series = [{"name": r["name"], "color": r["color"], "points": r["metric_points"].get(key, [])}
                  for r in runs]
        sections.append(
            f'<section class="chart"><h2>{html.escape(label)} by step</h2>'
            f'{chart_svg(f"m{i}", series, label, True, True, min_step=0)}'
            f'{legend_html(runs)}</section>'
        )
    refresh_tag = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    updated = time.strftime("%Y-%m-%d %H:%M:%S")
    note = f" Auto-refreshes every {refresh} s." if refresh else ""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{refresh_tag}
<title>LM sweep: {html.escape(sweep_name)}</title>
<style>
:root {{ --bg:#ffffff; --text:#1d1f23; --muted:#5f656d; --grid:#e3e6ea; --axis:#9aa0a6;
  --plot:#fafbfc; --rule:#d9dce1; --ok:#1a7f4b; --run:#9a6700; }}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{ --bg:#16181c; --text:#e6e8eb; --muted:#9aa0a6; --grid:#2c3036;
    --axis:#5f656d; --plot:#1c1f24; --rule:#2c3036; --ok:#6fd39a; --run:#e7b65c; }}
}}
body {{ background:var(--bg); color:var(--text); margin:0; padding:16px;
  font:14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }}
h1 {{ font-size:20px; margin:0 0 4px; }}
h2 {{ font-size:15px; margin:0 0 6px; }}
.meta {{ color:var(--muted); margin-bottom:16px; }}
.tablewrap {{ overflow-x:auto; margin-bottom:20px; }}
table {{ border-collapse:collapse; width:100%; }}
th, td {{ padding:4px 8px; border-bottom:1px solid var(--rule); white-space:nowrap; text-align:left; }}
th {{ color:var(--muted); font-weight:600; }}
td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
td.finished {{ color:var(--muted); }}
td.running {{ color:var(--run); }}
.swatch {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:middle; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 560px), 1fr)); gap:20px; }}
.chart {{ min-width:0; }}
.chart svg {{ width:100%; height:auto; display:block; }}
.plot {{ fill:var(--plot); }}
.grid {{ stroke:var(--grid); stroke-width:1; }}
.axis {{ fill:none; stroke:var(--axis); stroke-width:1; }}
.lead {{ stroke:var(--axis); stroke-width:0.75; }}
.tick {{ fill:var(--muted); font-size:11px; }}
.lbl {{ fill:var(--text); font-size:11px; }}
.legend {{ list-style:none; padding:0; margin:6px 0 0; display:flex; flex-wrap:wrap; gap:4px 12px; font-size:12px; }}
.legend li {{ white-space:nowrap; }}
.legend i {{ display:inline-block; width:12px; height:3px; margin-right:5px; vertical-align:middle; }}
</style>
</head>
<body>
<h1>LM sweep: {html.escape(sweep_name)}</h1>
<div class="meta">{len(runs)} runs, {n_fin} finished, {len(runs) - n_fin} running. Updated {updated}.{note}
Bold = best in column (lowest loss or bits/byte, highest quiz accuracy).</div>
<div class="tablewrap">
{table_html(runs)}
</div>
<div class="charts">
{"".join(sections)}
</div>
</body>
</html>
"""


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".dashboard-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def build(sweep: Path, output: Path, refresh: int | None) -> int:
    runs = collect_runs(sweep)
    atomic_write(output, render_html(sweep.name, runs, refresh))
    return len(runs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dir", help="sweep directory containing <run>.log files")
    ap.add_argument("--output", help="HTML path (default: <sweep-dir>/dashboard.html)")
    ap.add_argument("--watch", type=int, metavar="SECONDS",
                    help="rebuild every SECONDS and add an auto-refresh meta tag")
    args = ap.parse_args(argv)
    sweep = Path(args.sweep_dir)
    if not sweep.is_dir():
        ap.error(f"not a directory: {sweep}")
    output = Path(args.output) if args.output else sweep / "dashboard.html"
    if args.watch is None:
        print(f"{build(sweep, output, None)} runs -> {output}")
        return 0
    if args.watch <= 0:
        ap.error("--watch must be a positive number of seconds")
    try:
        while True:
            n = build(sweep, output, args.watch)
            print(f"{time.strftime('%H:%M:%S')} {n} runs -> {output}", flush=True)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
