"""Plot training loss for TomCat LM trial runs from their logs.

Reads every cache/tomcat_lm/trials/*.log (one JSON object per line) and writes
cache/tomcat_lm/trials/loss.png: smoothed training loss against training
minutes, one line per run, plus validation points when a log has them.

    python scripts/lm_plot_trials.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRIALS = Path("cache/tomcat_lm/trials")
COLORS = ["#2a6fdb", "#e0782b", "#1f9e74", "#b8489c"]


def read(path: Path):
    steps, val = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "train_loss" in row and "seconds" in row:
            steps.append((row["seconds"] / 60, row["train_loss"]))
        for key in ("validation_loss", "val_loss"):
            if key in row and "seconds" in row:
                val.append((row["seconds"] / 60, row[key]))
    return steps, val


def smooth(values, k=25):
    out, run = [], []
    for v in values:
        run.append(v)
        if len(run) > k:
            run.pop(0)
        out.append(sum(run) / len(run))
    return out


def main() -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
    logs = sorted(TRIALS.glob("*.log"))
    for color, path in zip(COLORS, logs):
        steps, val = read(path)
        if not steps:
            continue
        x = [s[0] for s in steps]
        y = [s[1] for s in steps]
        ax.plot(x, y, color=color, alpha=0.15, linewidth=1)
        ax.plot(x, smooth(y), color=color, linewidth=2, label=path.stem)
        ax.annotate(f"{path.stem}  {smooth(y)[-1]:.2f}", (x[-1], smooth(y)[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#333")
        if val:
            ax.scatter([v[0] for v in val], [v[1] for v in val], color=color, s=36, zorder=3,
                       edgecolor="white", linewidth=2)
    ax.set_xlabel("training minutes")
    ax.set_ylabel("training loss (nats per token)")
    ax.set_title("TomCat LM trials: training loss", loc="left")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if len(logs) > 1:
        ax.legend(frameon=False)
    ax.set_ylim(top=min(ax.get_ylim()[1], 7))
    fig.tight_layout()
    out = TRIALS / "loss.png"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
