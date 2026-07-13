"""Generate fig6_timestamp_density.pdf: inter-event gap distributions.

For each dataset, compute per-user inter-event intervals (in log10 seconds) and
plot the overall density for ML-1M and Amazon CDs on a shared axis, to show why
the best GP hyper-parameters (o_noise on ML-1M, scale on Amazon CDs) differ
substantially between datasets.

Inputs:
  - MovieLens-1M: data_raw/ml-1m/ratings.dat (UserID::MovieID::Rating::Timestamp, '::')
  - Amazon CDs:   data_raw/CDs_and_Vinyl.json.gz (JSON-line, field ``unixReviewTime``)

Outputs:
  - assets/fig6_timestamp_density.pdf
"""

from __future__ import annotations

import gzip
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# ACM camera-ready requires Type-1 / TrueType fonts (TeX font type 42).
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

REPO = Path(__file__).resolve().parent.parent
DATA_RAW = REPO / "data_raw"
OUT = REPO / "assets" / "fig6_timestamp_density.pdf"

COLOUR_ML1M = "#0072B2"
COLOUR_CDS  = "#D55E00"

SAMPLE_USERS = 5000  # cap sample size for speed; far larger than per-user ensemble needs.
MIN_HISTORY = 3      # need at least 3 events to compute 2+ gaps.


def _per_user_gaps(user_events: dict[str, list[int]]) -> np.ndarray:
    gaps: list[float] = []
    for events in user_events.values():
        if len(events) < MIN_HISTORY:
            continue
        events.sort()
        deltas = np.diff(events)  # seconds
        deltas = deltas[deltas > 0]  # drop duplicate-timestamp noise
        gaps.extend(np.log10(deltas).tolist())
    return np.asarray(gaps, dtype=np.float64)


def load_ml1m() -> np.ndarray:
    path = DATA_RAW / "ml-1m" / "ratings.dat"
    users: dict[str, list[int]] = defaultdict(list)
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            uid, _mid, _r, ts = line.strip().split("::")
            users[uid].append(int(ts))
            if len(users) > SAMPLE_USERS and len(users[uid]) > 500:
                break
    return _per_user_gaps(users)


def load_amazon_cds() -> np.ndarray:
    path = DATA_RAW / "CDs_and_Vinyl.json.gz"
    users: dict[str, list[int]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i % 1_000_000 == 0 and i > 0:
                print(f"  [amazon CDs] read {i:,} lines, {len(users):,} users")
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            uid = rec.get("reviewerID")
            ts = rec.get("unixReviewTime")
            if uid is None or ts is None:
                continue
            users[uid].append(int(ts))
            if len(users) > SAMPLE_USERS * 5 and len(users[uid]) < 2:
                # early-out once we have enough candidate users
                if i > 2_500_000:
                    break
    return _per_user_gaps(users)


def _require(path: Path, human_name: str, download_hint: str) -> None:
    if not path.exists():
        print(f"ERROR: {human_name} not found at {path}.\n"
              f"  {download_hint}\n"
              "See docs/REPRODUCING.md section 2.1 for dataset download instructions.",
              file=sys.stderr)
        sys.exit(1)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)

    _require(DATA_RAW / "ml-1m" / "ratings.dat",
             "MovieLens-1M ratings.dat",
             "Download: https://files.grouplens.org/datasets/movielens/ml-1m.zip")
    _require(DATA_RAW / "CDs_and_Vinyl.json.gz",
             "Amazon CDs JSON.gz",
             "Download: https://nijianmo.github.io/amazon/index.html (CDs and Vinyl, 5-core)")

    print("loading ML-1M ...")
    ml = load_ml1m()
    print(f"  ML-1M gaps: {ml.size:,}, log10-median={np.median(ml):.2f}")

    print("loading Amazon CDs (this can take a minute) ...")
    cds = load_amazon_cds()
    print(f"  Amazon CDs gaps: {cds.size:,}, log10-median={np.median(cds):.2f}")

    fig, ax = plt.subplots(figsize=(5.0, 3.2), constrained_layout=True)

    bins = np.linspace(0, math.log10(3600 * 24 * 365 * 20), 60)  # up to 20 years
    ax.hist(ml,  bins=bins, density=True, alpha=0.60,
            color=COLOUR_ML1M, label=f"MovieLens-1M  (n={ml.size:,})",
            edgecolor="white", linewidth=0.3)
    ax.hist(cds, bins=bins, density=True, alpha=0.60,
            color=COLOUR_CDS,  label=f"Amazon CDs  (n={cds.size:,})",
            edgecolor="white", linewidth=0.3)

    # Reference verticals: 1 day, 1 week, 1 year
    for seconds, lbl in [(86400, "1 day"), (86400*7, "1 wk"),
                         (86400*30, "1 mo"), (86400*365, "1 yr")]:
        ax.axvline(math.log10(seconds), color="black", linestyle=":", linewidth=0.7)
        ax.text(math.log10(seconds), ax.get_ylim()[1] * 0.96, lbl,
                rotation=90, va="top", ha="right", fontsize=7, color="black")

    ax.set_xlabel(r"Inter-event interval $\log_{10}\Delta t$ (seconds)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of per-user inter-event intervals")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.savefig(OUT, bbox_inches="tight")
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
