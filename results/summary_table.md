# GPR4DUR Extension Results — Iterative Autoresearch (2026-03-15)

## Cross-Dataset Summary

| Dataset | Baseline IR@50 | Best Config | Best IR@50 | Delta | Improvement | Experiments |
|---------|---------------|-------------|-----------|-------|-------------|-------------|
| ML-1M | 0.8052 | `none, o_noise=1.5` | **0.8833** | +0.0781 | +9.7% | 120 |
| Amazon CDs | 0.8602 | `none, scale=0.005` | **0.9651** | +0.1049 | +12.2% | 68 |

## ML-1M Detailed Results

### Ext A — Top 5 (Full 3-Seed Eval)

| Config | Seed 19 | Seed 42 | Seed 7 | Mean | Std | Delta |
|--------|---------|---------|--------|------|-----|-------|
| **none, on=1.5** | 0.8733 | 0.8954 | 0.8812 | **0.8833** | 0.0091 | **+0.0781** |
| none, on=2.0 | 0.8768 | 0.8913 | 0.8804 | 0.8828 | 0.0062 | +0.0776 |
| none, on=1.0 | 0.8689 | 0.8961 | 0.8819 | 0.8823 | 0.0111 | +0.0771 |
| none, on=3.0 | 0.8744 | 0.8843 | 0.8736 | 0.8774 | 0.0049 | +0.0722 |
| exp_365d, on=2.0 | 0.8634 | 0.8819 | 0.8707 | 0.8720 | 0.0076 | +0.0668 |

### Ext B — Top 3 (Full 3-Seed Eval)
*Reference: Ext A best = 0.8833*

| Config | Mean | Std | vs Ext A |
|--------|------|-----|----------|
| additive tk=0.5 a=0.01 | 0.8815 | 0.0105 | -0.0018 |
| product tk=1.0 | 0.8814 | 0.0026 | -0.0019 |
| product tk=0.5 | 0.8766 | 0.0034 | -0.0067 |

### Ext C — Not effective (decay_type=none makes per-user tau a no-op)

## Amazon CDs Detailed Results

### Ext A — Top 5 (Full 3-Seed Eval)

| Config | Seed 19 | Seed 42 | Seed 7 | Mean | Std | Delta |
|--------|---------|---------|--------|------|-----|-------|
| **none, sc=0.005** | 0.9632 | 0.9682 | 0.9639 | **0.9651** | 0.0022 | **+0.1049** |
| none, sc=0.003 | 0.9631 | 0.9681 | 0.9639 | 0.9650 | 0.0022 | +0.1048 |
| none, sc=0.002 | 0.9631 | 0.9681 | 0.9639 | 0.9650 | 0.0022 | +0.1048 |
| none, sc=0.001 | 0.9631 | 0.9681 | 0.9639 | 0.9650 | 0.0022 | +0.1048 |
| none, sc=0.007 | 0.9619 | 0.9518 | 0.9609 | 0.9582 | 0.0045 | +0.0980 |

## GP Parameter Sensitivity

### ML-1M: o_noise curve (decay=none, scale=0.1, gamma=1.0)

| o_noise | IR@50 (screen) | Delta |
|---------|---------------|-------|
| 0.3 | 0.8246 | +0.019 |
| 0.5 | 0.8452 | +0.040 |
| 1.0 | 0.8689 | +0.064 |
| **1.5** | **0.8733** | **+0.068** |
| **2.0** | **0.8768** | **+0.072** |
| 3.0 | 0.8744 | +0.069 |
| 5.0 | 0.8618 | +0.057 |
| 10.0 | 0.8258 | +0.021 |

### Amazon CDs: scale curve (decay=none, o_noise=10.0, gamma=1.0)

| scale | IR@50 (screen) | Delta |
|-------|---------------|-------|
| 0.001 | 0.9631 | +0.103 |
| **0.005** | **0.9632** | **+0.103** |
| 0.01 | 0.9138 | +0.054 |
| 0.02 | 0.8792 | +0.019 |
| 0.05 | 0.8233 | -0.037 |
| 0.1 | 0.8350 | -0.025 |

## Methodology

- **Approach:** Iterative direction-following (not grid sweep)
- **Screening:** Seed 19 only (~30s/experiment on GPU)
- **Full eval:** Seeds 19, 42, 7
- **GPU:** RTX 5080 via WSL2 (JAX CUDA 12), 10-20x speedup over CPU
- **Total wall time:** ~2 hours (vs 30+ hours with CPU grid sweep)
