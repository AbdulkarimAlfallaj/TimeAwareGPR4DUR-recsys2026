"""Generate the headline results figure: baseline vs. best time-aware config.

One panel per dataset (ML-1M, Amazon CDs), two bars each:
  - Reproduced GPR4DUR baseline (positional decay), IR@50.
  - Best timestamp-aware configuration (Ext A routing + co-tuned GP params),
    3-seed mean with std error bar.

Data source: results/summary_table.md (Cross-Dataset Summary + Ext A tables).

Outputs:
  - assets/fig_main_results.png (README figure)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "assets" / "fig_main_results.png"

# Colour-blind safe palette (Okabe-Ito), consistent with the other figures.
COLOUR_BASELINE = "#8C8C8C"  # neutral grey (reference)
COLOUR_TIMEAWARE = "#0072B2"  # blue (our best config)

# From results/summary_table.md (3-seed full eval).
DATASETS = [
    {
        "name": "MovieLens-1M",
        "baseline": 0.8052,
        "best": 0.8833,
        "best_std": 0.0091,
        "best_label": "none, o_noise=1.5",
        "delta_pct": "+9.7%",
    },
    {
        "name": "Amazon CDs & Vinyl",
        "baseline": 0.8602,
        "best": 0.9651,
        "best_std": 0.0022,
        "best_label": "none, scale=0.005",
        "delta_pct": "+12.2%",
    },
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=False)

    for ax, ds in zip(axes, DATASETS):
        bars = ax.bar(
            [0, 1],
            [ds["baseline"], ds["best"]],
            width=0.55,
            color=[COLOUR_BASELINE, COLOUR_TIMEAWARE],
        )
        ax.errorbar(
            1, ds["best"], yerr=ds["best_std"],
            fmt="none", capsize=4, linewidth=1.2, ecolor="black",
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["GPR4DUR\nbaseline", "Time-aware\n(best config)"])
        ax.set_title(ds["name"], fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=0.4, alpha=0.35)
        ax.set_axisbelow(True)

        lo = min(ds["baseline"], ds["best"])
        hi = max(ds["baseline"], ds["best"])
        ax.set_ylim(lo - 0.06, hi + 0.045)

        # Direct value labels; the best bar's label clears the error bar cap.
        ax.annotate(
            f"{ds['baseline']:.4f}",
            xy=(0, ds["baseline"]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
        ax.annotate(
            f"{ds['best']:.4f}",
            xy=(1, ds["best"] + ds["best_std"]),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
        ax.annotate(
            ds["delta_pct"],
            xy=(1, ds["best"] + ds["best_std"]),
            xytext=(0, 20),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=COLOUR_TIMEAWARE,
        )
        ax.annotate(
            ds["best_label"],
            xy=(1, lo - 0.052),
            ha="center",
            fontsize=8,
            style="italic",
            color="white",
        )

    axes[0].set_ylabel("Interest Relevance @ 50", fontsize=10)
    fig.suptitle(
        "Timestamp routing + co-tuned GP parameters vs. reproduced baseline (IR@50, 3 seeds)",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
