# Timestamp-Aware GPR4DUR — Reproducing the Paper

This repository accompanies the RecSys 2026 Reproducibility & Replicability Track paper "Timestamp-Aware GPR4DUR". It contains all source code, pre-trained SUR checkpoints (`best_model/`), seed-level result logs (`results/*.json`), and figure-generation scripts required to reproduce every numerical claim in the paper.

**Target ACM badges:** Artifacts Available, Artifacts Reusable.

---

## 1. Quick verification (~5 minutes)

This path re-runs Extension A on ML-1M for a single seed and prints the top-line number from the paper.

```bash
# Clone / extract this artifact, then:
conda create -n gpr4dur-artifact python=3.10 -y
conda activate gpr4dur-artifact
pip install -r requirements.txt

# Quick sanity check: load pre-computed Ext-A results
python - <<'PY'
import json, pathlib
d = json.load(open("results/ext_a_ml1m_20260313_045846.json"))
# Any 'none'+o_noise=1.5 config should report IR@50 ≈ 0.8833 (3-seed mean)
import json as _j
print(_j.dumps({k: v["mean_metrics_at50"]["IR"] if "mean_metrics_at50" in v else None
                for k, v in d.items()}, indent=2))
PY
```

Expected: one configuration (labelled `none, on=1.5` or equivalent) reports IR@50 between 0.875 and 0.895 (the paper's 3-seed mean is 0.8833 ± 0.0091).

---

## 2. Full reproduction (~2 hours on NVIDIA RTX 5080)

The paper reports results from 188 configurations. Re-running all of them from scratch is not needed to reproduce the headline numbers: the top-3 configurations per dataset can be re-run in ~2 hours.

### 2.1. Datasets

The artifact does NOT redistribute the raw datasets (size + licensing). Download them yourself:

| Dataset       | URL                                                       | Destination                   |
|---------------|-----------------------------------------------------------|-------------------------------|
| MovieLens-1M  | https://files.grouplens.org/datasets/movielens/ml-1m.zip  | `data_raw/ml-1m/`             |
| Amazon CDs    | https://nijianmo.github.io/amazon/index.html              | `data_raw/CDs_and_Vinyl.json.gz` |

Then run the timestamp-aware preprocessor:

```bash
cd preprocess
python data_with_timestamps.py ml1m 25
python data_with_timestamps.py cd 25
cd ..
```

### 2.2. Re-run the baseline + Extension A

```bash
# Baseline (positional decay), 3 seeds
python scripts/run_baseline.py --dataset=ml1m    # ~15 min
python scripts/run_baseline.py --dataset=cd      # ~15 min

# Extension A sweep — includes the best configs
# (`none, o_noise=1.5` on ML-1M; `none, scale=0.005` on Amazon CDs)
python scripts/run_ext_a.py --dataset=ml1m
python scripts/run_ext_a.py --dataset=cd
```

To re-run a *single* configuration instead of the sweep, invoke `run_exp.py` directly (see `build_cmd()` in `scripts/run_ext_a.py` for the full argument set), e.g. the ML-1M best config for one seed:

```bash
python run_exp.py --p=test-gpr --dataset=ml1m --model_type=YDNN --random_seed=19 \
  --time_mode=timestamp --decay_type=none --o_noise=1.5 --scale=0.1 --gamma=1.0 \
  --kernel_type=expon --gpr_method=ucb --amp=1.0 --embedding_dim=16
```

### 2.3. Re-run Extensions B and C (for the failure-analysis figure)

```bash
# Sweep scripts cover all kernel variants (Ext B) and tau strategies (Ext C)
python scripts/run_ext_b.py --dataset=ml1m
python scripts/run_ext_c.py --dataset=ml1m
```

### 2.4. Regenerate the figures

```bash
python scripts/plot_ext_bc_failure.py       # -> assets/fig5_ext_bc_failure.pdf
python scripts/plot_timestamp_density.py    # -> assets/fig6_timestamp_density.pdf
python scripts/plot_main_results.py         # -> assets/fig_main_results.png
```

---

## 3. Hardware and software requirements

- **GPU:** NVIDIA GPU with CUDA 12 support. Authors used RTX 5080 (16 GB VRAM). A 12 GB GPU is sufficient for ML-1M; Amazon CDs needs more memory at higher batch sizes.
- **OS:** Linux (tested on Ubuntu 24.04 via WSL2). JAX CUDA does NOT run on native Windows.
- **Python:** 3.10 (pinned — JAX 0.4.34 + TensorFlow Probability 0.23 are incompatible with 3.12+).
- **Key libraries:** TensorFlow 2.15, TensorFlow Probability 0.23, JAX / JAXlib 0.4.34 (CUDA-enabled), scipy, scikit-learn, matplotlib.

CPU-only execution works but is ~10-20× slower on the GP stage (~30 h instead of ~2 h for full sweep).

---

## 4. Expected metric ranges

The paper reports 3-seed means. On a reviewer's machine, differences of ±0.01 on IR@50 are within seed-selection variance; differences of ±0.05 indicate a genuine discrepancy that warrants investigation.

| Metric            | Dataset      | Paper value | Acceptable range |
|-------------------|--------------|-------------|------------------|
| Baseline IR@50    | ML-1M        | 0.8052      | 0.79 – 0.82      |
| Baseline IR@50    | Amazon CDs   | 0.8602      | 0.85 – 0.87      |
| Ext A best IR@50  | ML-1M        | 0.8833      | 0.87 – 0.90      |
| Ext A best IR@50  | Amazon CDs   | 0.9651      | 0.95 – 0.98      |

---

## 5. Known failure modes

- **MovieLens-20M**: GP stage is infeasible at 20 M ratings — the per-user GP inversions OOM on a 16 GB GPU. We report ML-20M as a scalability probe only, not a main result. Reviewers wishing to confirm the OOM can run `scripts/run_ext_a.py --dataset ml20m` on a 16 GB GPU.
- **WSL2 memory pressure**: if the WSL2 VM has less than 32 GB of RAM, the Amazon CDs preprocessing (`data_with_timestamps.py`) can OOM during the five-core filter. Solution: increase `.wslconfig` memory or run preprocessing on native Linux.
- **Non-determinism**: despite seed pinning, the exact IR@50 may vary by ±0.003 between runs because of JAX CUDA non-deterministic kernel selection. Seed-level results in `results/*.json` were recorded on the authors' machine.

---

## 6. Licence

This repository is released under the MIT licence (see `LICENSE`).

The raw datasets are not redistributed here; they are available under their respective original licences:
- MovieLens: see https://grouplens.org/datasets/movielens/
- Amazon Reviews: see https://nijianmo.github.io/amazon/

---

## 7. Contacting the authors

Please open a GitHub issue on this repository for questions about reproduction.
