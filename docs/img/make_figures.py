#!/usr/bin/env python3
"""Draw the README figures from figures.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "figures.json").read_text(encoding="utf-8"))

# Palette shared by all repos. OURS = our result; STOCK = baseline.
OURS, OURS_LIGHT, OURS_PALE = "#f47230", "#f9a77e", "#fcd3be"
STOCK, STOCK_DARK = "#8c8c8c", "#555555"
BLUE, SKY, GREEN, PURPLE = "#0072b2", "#56b4e9", "#009e73", "#cc79a7"
INK, MUTED = "#222222", "#666666"

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK, "figure.dpi": 150, "savefig.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "font.family": "DejaVu Sans",
})


def clean(ax, grid="x"):
    ax.grid(axis=grid, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def finish(fig, name, source, y=-0.06):
    fig.text(0.01, y, source, fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.savefig(HERE / name, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)

d = D["final"]
fig, ax = plt.subplots(figsize=(8, 3))
for i, r in enumerate(d["rows"]):
    v = r["usd"]
    ax.barh(i, v, color=STOCK if "control" in r["label"] else OURS_LIGHT if "booked" in r["label"] else OURS, height=0.62)
    pct = v / d["reporting_capital_usd"] * 100
    ax.text(v + (90 if v > 0 else -90), i, f'{"+" if v > 0 else "-"}${abs(v):,.0f}  ({pct:+.1f}%)', va="center",
            ha="left" if v > 0 else "right", fontsize=10)
ax.set_yticks(range(len(d["rows"])), [r["label"] for r in d["rows"]])
ax.invert_yaxis()
ax.set_xlim(-5800, 2900)
ax.axvline(0, color="#999999", lw=1)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+,.0f}" if v else "0"))
ax.set_title("Booked equity ended up; the closed trades, with costs, ended down", loc="left", x=-0.52)
clean(ax)
finish(fig, "final-pnl.png", "US dollars; percent of \\$25,000 risk capital. Final snapshot 2026-11-18 (docs/results.md). Too few trades to be significant.")
