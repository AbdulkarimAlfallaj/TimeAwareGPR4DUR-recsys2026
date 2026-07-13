"""Generate fig5_ext_bc_failure.pdf for the RecSys 2026 paper.

Top panel:    Extension B kernel variants on ML-1M vs. Ext A best (IR@50, 3-seed mean+std).
Bottom panel: Extension C per-user tau strategies on ML-1M (IR@50, 3-seed mean+std).

Data sources:
  - Ext B mean/std from results/summary_table.md (top-3 Ext B configs on ML-1M).
  - Ext C means from results/ext_c_ml1m_20260313_111612.json; std computed across seeds.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib
import matplotlib.pyplot as plt

# ACM camera-ready requires Type-1 / TrueType fonts (TeX font type 42).
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
OUT = REPO / "assets" / "fig5_ext_bc_failure.pdf"

# Colour-blind safe palette (Okabe-Ito)
COLOUR_EXTA = "#0072B2"  # blue    (Ext A reference line)
COLOUR_EXTB = "#D55E00"  # vermilion
COLOUR_EXTC = "#009E73"  # bluish green

# Ext A reference (ML-1M, 3-seed mean)
EXT_A_BEST = 0.8833
# Ext A exponential-decay base (the regime Ext C attaches to)
EXT_A_EXP_BASE = 0.8634


def ext_b_ml1m() -> list[tuple[str, float, float]]:
    """Return (label, mean, std) for top Ext B configurations on ML-1M.

    Values from results/summary_table.md -- these are 3-seed evaluations.
    """
    return [
        ("additive\n$\\tau_k{=}0.5$, $\\alpha{=}0.01$", 0.8815, 0.0105),
        ("product\n$\\tau_k{=}1.0$",                   0.8814, 0.0026),
        ("product\n$\\tau_k{=}0.5$",                   0.8766, 0.0034),
    ]


def ext_c_ml1m() -> list[tuple[str, float, float]]:
    """Return (label, mean_IR@50, std_IR@50) across seeds for each Ext C config."""
    path = RESULTS / "ext_c_ml1m_20260313_111612.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    label_map = {
        "ext_c_grid":      "grid (per-user)",
        "ext_c_bucket_b3": "bucket b=3",
        "ext_c_bucket_b5": "bucket b=5",
        "ext_c_bucket_b10": "bucket b=10",
    }
    out = []
    for key, label in label_map.items():
        block = data[key]
        sr = block["seed_results"]
        # IR is list at cut-offs 10, 20, 50, 100 --- index 2 = @50
        vals = [sr[s]["IR"][2] for s in sr]
        out.append((label, mean(vals), stdev(vals) if len(vals) > 1 else 0.0))
    return out


def _bar_panel(ax, rows, colour, title, *, show_exp_base: bool = False):
    labels, means, stds = zip(*rows)
    x = list(range(len(labels)))
    ax.bar(x, means, yerr=stds, capsize=4, color=colour, edgecolor="black",
           linewidth=0.6, alpha=0.85)
    # Reference line: Ext A best (none + tuned GP)
    ax.axhline(EXT_A_BEST, color=COLOUR_EXTA, linestyle="--", linewidth=1.2,
               label=f"Ext A best ({EXT_A_BEST:.4f})")
    # Optional: Ext A exp-decay base --- the regime Ext C actually attaches to.
    if show_exp_base:
        ax.axhline(EXT_A_EXP_BASE, color=COLOUR_EXTA, linestyle=":",
                   linewidth=1.2, alpha=0.7,
                   label=f"Ext A exp base ({EXT_A_EXP_BASE:.4f})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("IR@50 (3-seed mean)")
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0.76, 0.90)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=7, framealpha=0.9)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(4.5, 5.2), constrained_layout=True)

    _bar_panel(axes[0], ext_b_ml1m(), COLOUR_EXTB,
               "Ext B: spatio-temporal kernel variants (ML-1M)")
    _bar_panel(axes[1], ext_c_ml1m(), COLOUR_EXTC,
               "Ext C: per-user temporal scale strategies (ML-1M)",
               show_exp_base=True)

    # Annotate the gap to Ext A best on each panel
    for ax, rows in zip(axes, [ext_b_ml1m(), ext_c_ml1m()]):
        best_idx = max(range(len(rows)), key=lambda i: rows[i][1])
        best = rows[best_idx][1]
        gap = EXT_A_BEST - best
        ax.annotate(f"gap = {gap:+.4f}",
                    xy=(best_idx, best),
                    xytext=(best_idx + 0.15, best + 0.01),
                    arrowprops=dict(arrowstyle="->", color="black", lw=0.7),
                    fontsize=8)

    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
