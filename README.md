# TimeAwareGPR4DUR: Timestamp-Aware Extensions to GPR4DUR

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![JAX](https://img.shields.io/badge/JAX-0.4.34-orange.svg)](https://github.com/google/jax)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![RecSys 2026](https://img.shields.io/badge/RecSys%202026-Reproducibility%20Track-8A2BE2.svg)](https://recsys.acm.org/)

Official repository for **"Timestamp-Aware GPR4DUR: A Reproducibility Study of Density-Based Multi-Interest Retrieval under Real Temporal Signals"** (RecSys 2026 Reproducibility & Replicability Track, to appear).

![Pipeline: user history → SUR embedding → time-aware GP → UCB retrieval](assets/fig_pipeline.png)

This project reproduces and extends **GPR4DUR** ([Wu et al., NeurIPS 2024](https://openreview.net/pdf?id=Px1hQM72iX)) — a density-based user representation method using Gaussian Process Regression for multi-interest personalized retrieval. We first reproduce the published baselines on MovieLens-1M and Amazon CDs & Vinyl, then study three timestamp-aware extensions across **188 configurations**.

**Headline finding:** the *simplest* temporal intervention wins. Routing real timestamps into the GP stage and co-tuning the GP observation noise and kernel length scale beats spatio-temporal kernels and per-user temporal adaptation — improving IR@50 by **+9.7%** on ML-1M and **+12.2%** on Amazon CDs. Temporal *data representation* matters more than architectural complexity.

> **Based on**: [Density-based User Representation using Gaussian Process Regression for Multi-interest Personalized Retrieval](https://openreview.net/pdf?id=Px1hQM72iX) (NeurIPS 2024)
> **Original repo**: [haolun-wu/GPR4DUR](https://github.com/haolun-wu/GPR4DUR)

## Motivation

GPR4DUR uses positional-index decay to weight observations in the GP (`helper/prediction.py`):

$$w_{\text{pos}}(i) = \exp\!\big(-0.01 \cdot (L - 1 - i)\big)$$

where $L$ is the padded sequence length and $i \in \{0, \ldots, L-1\}$ indexes position. The most recent interaction ($i = L - 1$) receives weight $1$; earlier ones are exponentially downweighted by position. This ignores *when* interactions actually occurred — a user who binged 50 movies in one weekend looks identical to one who watched 50 movies over 3 years. Our extensions address this by preserving and leveraging real Unix timestamps throughout the pipeline.

![Positional decay vs real-timestamp decay](assets/fig_decay_comparison.png)

## Extensions

### Extension A: Time-Weighted Observations
Replaces positional decay with timestamp-based exponential decay:

$$w(t) = \exp\!\left(-\frac{\Delta t}{\tau}\right)$$

where $\Delta t = t_{\text{now}} - t_{\text{interaction}}$ is the elapsed time and $\tau$ is a configurable time constant. Supports exponential, linear, and no-decay modes. Includes a sweep over $\tau$ values (1 day to 180 days).

### Extension B: Spatio-Temporal Kernels
Extends the GP kernel to jointly model item similarity and temporal proximity. All three variants first rescale timestamps to a per-user $[0,1]$ window:

$$\tilde{t}_i^{(u)} = \frac{t_i - t_{\min}^{(u)}}{t_{\max}^{(u)} - t_{\min}^{(u)}}$$

so that the most-recent interaction maps to $\tilde{t} = 1$ and the oldest to $\tilde{t} = 0$. Candidate items at retrieval are placed at $\tilde{t} = 1$ (each user's "now").

- **Augmented**: append $\tilde{t}_i$ to the item embedding $e_i$ and apply a standard RBF kernel

  $$k_{\text{aug}}(x_i, x_j) = k_{\text{RBF}}\!\big([\,e_i;\ \tilde{t}_i\,],\ [\,e_j;\ \tilde{t}_j\,]\big)$$

- **Product**: interactions must be *both* semantically similar *and* temporally close

  $$k_{\text{prod}}(x_i, x_j) = k_{\text{RBF}}(e_i, e_j)\,\cdot\,\exp\!\left(-\frac{|\tilde{t}_i - \tilde{t}_j|}{\tau_k}\right)$$

- **Additive**: spatial and temporal relevance contribute independently

  $$k_{\text{add}}(x_i, x_j) = k_{\text{RBF}}(e_i, e_j) + \alpha \,\cdot\, \exp\!\left(-\frac{|\tilde{t}_i - \tilde{t}_j|}{\tau_k}\right)$$

Here $\tau_k$ is a *normalized-space* kernel length scale (default $0.3$, i.e. $30\%$ of each user's active window) and is **distinct** from Extension A's $\tau$, which is expressed in raw seconds.

### Extension C: Per-User Learned Tau
Different users have different temporal dynamics — a daily active user's interests drift faster than a casual browser's. This extension learns a personalized $\tau_u$ per user (or per user bucket) via grid search over the closed-form leave-one-out GP predictive log-likelihood (adapted from Rasmussen & Williams, Eq. 5.12, with per-observation noise weighted by the temporal decay):

$$\tau_u^{\star} = \arg\max_{\tau\ \in\ \mathcal{T}_{\text{grid}}}\ \sum_{i=1}^{n_u} \log p\!\left(y_i \,\middle|\, X_u,\ y_{-i},\ \tau\right)$$

Two approaches:
- **Grid search**: Evaluate candidate tau values per user via LOO cross-validation
- **Bucketing**: Group users by activity level, learn one tau per bucket

## Key Results

Timestamp routing with co-tuned GP parameters consistently improves over the positional baseline. The best configuration across both datasets is `decay_type=none` (timestamp routing without explicit decay weighting) with dataset-specific GP observation noise.

| Dataset | Baseline IR@50 | Best Config | Best IR@50 | Improvement | Configs tested |
|---------|---------------|-------------|-----------|-------------|----------------|
| ML-1M | 0.8052 | `none, o_noise=1.5` | **0.8833 ± 0.0091** | **+9.7%** | 120 |
| Amazon CDs | 0.8602 | `none, scale=0.005` | **0.9651 ± 0.0022** | **+12.2%** | 68 |

![Main results: baseline vs best time-aware configuration](assets/fig_main_results.png)

**Finding:** GP parameters must be co-tuned with timestamp routing — paper defaults were optimized for positional indices. The optimal observation noise (`o_noise`) correlates inversely with interaction density, and the optimal kernel length scale (`scale`) correlates inversely with dataset time span. No decay function, spatio-temporal kernel, or per-user tau optimization improves over simple timestamp routing with tuned GP params.

### Why dataset-specific tuning matters

The two datasets live in different temporal regimes: ML-1M users rate in dense bursts (median inter-event gap under a minute), while Amazon CDs reviews are spread over weeks to years. A single temporal hyper-parameter setting cannot serve both:

![Inter-event interval distributions, ML-1M vs Amazon CDs](assets/fig_timestamp_density.png)

### The negative result: complexity doesn't pay

Both sophisticated extensions land *below* the simple Ext A reference — spatio-temporal kernels (Ext B) fall just short, while per-user learned temporal scales (Ext C) trail by a wide margin:

![Extensions B and C underperform the simple Ext A reference](assets/fig_ext_bc_failure.png)

Full seed-level numbers: [`results/summary_table.md`](results/summary_table.md).

## Project Structure

```
TimeAwareGPR4DUR/
├── extensions/          # Extension implementations
│   ├── ext_a.py         # Time-weighted observations
│   ├── ext_b.py         # Spatio-temporal kernel augmentation
│   ├── ext_c.py         # Per-user learned tau
│   └── kernels.py       # Custom TFP kernel classes
├── func/                # Training and evaluation functions
│   ├── train_sur.py     # SUR model training
│   ├── tune_gpr.py      # GPR hyperparameter tuning
│   └── test_gpr.py      # GPR evaluation
├── helper/              # Data loading, prediction, metrics
│   ├── data_iterator.py # Dataset iterator (with timestamp support)
│   ├── prediction.py    # GP prediction pipeline
│   ├── eval_new.py      # IC, IR, ED, TEI metrics
│   └── evaluation.py    # Recall, nDCG metrics
├── model/               # Baseline model architectures
├── preprocess/          # Data preprocessing
│   ├── data.py          # Original preprocessing (positional index)
│   └── data_with_timestamps.py  # Timestamp-preserving preprocessing
├── scripts/             # Experiment automation + figures
│   ├── run_baseline.py  # Baseline reproduction
│   ├── run_ext_a.py     # Extension A sweep
│   ├── run_ext_b.py     # Extension B experiments
│   ├── run_ext_c.py     # Extension C experiments
│   ├── run_all.py       # Master orchestrator
│   └── plot_*.py        # Paper / README figure generation
├── notebooks/           # Analysis and visualization (01–04)
├── best_model/          # Pre-trained SUR (YDNN) checkpoints per dataset/seed
├── results/             # Seed-level result JSONs + summary_table.md
├── assets/              # README figures + TikZ sources
├── docs/REPRODUCING.md  # Step-by-step paper reproduction guide
├── synthetic/           # Online simulation experiments
├── run_exp.py           # Main entry point
└── requirements.txt
```

## Setup

```bash
conda create -n gpr4dur python=3.10 -y
conda activate gpr4dur
pip install -r requirements.txt
```

**Note**: Python 3.10 is required for TensorFlow 1.x compatibility layer (`tf.compat.v1`).

**GPU note**: the GP stage uses JAX with CUDA 12. JAX CUDA does not run on native Windows — use Linux or WSL2. CPU-only execution works but is ~10–20× slower on the GP stage.

### Data Preparation

We evaluate on three datasets of increasing scale:

| Dataset | Source | Users | Items | Time Span |
|---------|--------|-------|-------|-----------|
| MovieLens 1M (primary) | [GroupLens](https://grouplens.org/datasets/movielens/1m/) | ~4,500 | ~2,900 | 3 years |
| Amazon CDs (secondary) | [McAuley Lab](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) | ~5,000 | ~32,800 | ~15 years |
| MovieLens 20M (scalability probe) | [GroupLens](https://grouplens.org/datasets/movielens/20m/) | ~98,400 | ~12,500 | 20 years |

1. Download raw data into `data_raw/`:
   - ML-1M: `data_raw/ml-1m/` (ratings.dat, movies.dat)
   - Amazon CDs: `data_raw/CDs_and_Vinyl.json.gz`, `data_raw/meta_CDs_and_Vinyl.json.gz`
   - ML-20M: `data_raw/ml-20m/` (ratings.csv, movies.csv)

2. Run preprocessing (repeat for each dataset: `ml1m`, `cd`, `ml20m`):
```bash
cd preprocess
python data.py ml1m 25
python category.py ml1m
python data_with_timestamps.py ml1m 25
```

## Running Experiments

All scripts accept `--dataset` to select the dataset (`ml1m`, `cd`, or `ml20m`).

### Baseline Reproduction
```bash
python scripts/run_baseline.py --dataset=ml1m
```
Trains SUR and tunes/tests GPR across 3 seeds (19, 42, 7). Pre-trained SUR checkpoints are provided in `best_model/`, so only the GP phase needs to run.

### Individual Extensions
```bash
python scripts/run_ext_a.py --dataset=ml1m
python scripts/run_ext_b.py --dataset=ml1m
python scripts/run_ext_c.py --dataset=ml1m
```

### Run Everything
```bash
python scripts/run_all.py --dataset=ml1m
# Or selectively:
python scripts/run_all.py --only=ext_a --dataset=cd
```

## Evaluation Metrics

Following GPR4DUR, we evaluate multi-interest retrieval quality at k = {10, 20, 50, 100}:

| Metric | Description | Direction |
|--------|-------------|-----------|
| **IC** (Interest Coverage) | Fraction of user interests covered | Higher is better |
| **IR** (Interest Relevance) | Relevance of retrieved items to user interests | Higher is better |
| **ED** (Exposure Deviation) | Deviation from fair category exposure | Lower is better |
| **TEI** (Tail Exposure Improvement) | Exposure of tail/niche items | Higher is better |

Results are saved as JSON in `results/` and analyzed in the notebooks.

## Reproducing the Paper

A step-by-step guide — quick 5-minute verification and full ~2-hour reproduction, with expected metric ranges and known failure modes — is in [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{timeaware-gpr4dur-2026,
  title     = {Timestamp-Aware GPR4DUR: A Reproducibility Study of Density-Based
               Multi-Interest Retrieval under Real Temporal Signals},
  author    = {Alfallaj, Abdulkarim and Lim, You Kun Jedd},
  booktitle = {Proceedings of the 20th ACM Conference on Recommender Systems
               (RecSys '26), Reproducibility Track},
  year      = {2026}
}
```

## License

Released under the [MIT License](LICENSE).

## Acknowledgments

This work builds directly on GPR4DUR by Wu et al.; we thank the original authors for releasing [their implementation](https://github.com/haolun-wu/GPR4DUR).

- Wu, H., Manocha, U., Gao, Z., & Nie, J.-Y. (2024). *Density-based User Representation using Gaussian Process Regression for Multi-interest Personalized Retrieval*. NeurIPS 2024.
- Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
