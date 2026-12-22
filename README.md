# Does Low-Rank Structure Accelerate Grokking?
**A Controlled Study on Modular Arithmetic**

*Deep Learning Project 3 · Fall 2026*  
*Author(s): [Your Name(s)]*

## Overview

This project investigates what governs the delay between memorization (\(t_{\text{mem}}\)) and generalization (\(t_{\text{grok}}\)) in small Transformers trained on modular arithmetic (\(a \circ b \bmod 97\)), and tests whether imposing **low-rank structure** accelerates grokking.

Specifically, we:
1. **Reproduce classic grokking** on a 2-layer decoder-only Transformer (Nanda et al. setup, no LayerNorm, ~420k parameters) trained in FP32 with AdamW.
2. **Run controlled sweeps** across weight decay, training data fraction, and 6 modular arithmetic operations (3 model seeds per condition, strict train/val/test split).
3. **Evaluate low-rank extensions** comparing hard \(W = UV\) factorization (on embeddings vs. MLP layers) against soft nuclear-norm regularization (\(\lambda \Vert W \Vert_*\)) and parameter-matched smaller full-rank controls.
4. **Analyze internal mechanisms** via weight norm dynamics, embedding effective rank, Discrete Fourier Transform (DFT) power spectra, and 2D PCA projections.

---

## Repository Structure

```text
grokking-lowrank/
├── README.md
├── requirements.txt
├── configs/
│   ├── sweep_wd.yaml          # Exp 1: Weight decay sweep (18 runs)
│   ├── sweep_frac.yaml        # Exp 2: Train fraction sweep (15 runs)
│   ├── sweep_ops.yaml         # Exp 3: Modular operations (18 runs)
│   └── lowrank.yaml           # Exp 4: Hard/soft low-rank & controls (42 runs)
├── src/
│   ├── data.py                # Modular arithmetic dataset & train/val/test split
│   ├── model.py               # 2-layer Transformer, LowRankLinear, LowRankEmbedding
│   ├── metrics.py             # L2 weight norm, effective rank, nuclear norm, t_mem/t_grok
│   ├── train.py               # Single-run FP32 training loop & logging
│   └── analysis.py            # Baseline curves, sweep plots, Fourier spectrum, PCA
├── scripts/
│   ├── run_sweep.py           # Parallel multi-seed sweep runner
│   ├── aggregate.py           # Aggregates logs into mean ± std Markdown/CSV/LaTeX tables
│   └── plot_acc_curves.py     # Clean Train/Val accuracy trajectories & Exp 4 3-panel plots
├── results/                   # Per-run config.json, log.csv, and experiment summary.csv/.tex
└── figures/                   # Generated report figures (.png)
```

---

## Environment Setup

Tested with Python 3.12 and PyTorch (CUDA):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install PyTorch with CUDA support (adjust cu128 to your CUDA version if needed)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Minimal `requirements.txt`:
```text
numpy
pyyaml
matplotlib
scipy
```

---

## One-Command Reproduction

### 1. Quick Baseline Sanity Check (Experiment 0)
```bash
python src/train.py --op add --frac 0.3 --wd 1.0 --steps 30000 --model_seed 0 --out_dir results/exp0_seed0
```

### 2. Run All Controlled Sweeps (Experiments 1–4)
Runs 4 workers in parallel on a single GPU (~45–75 minutes total for all 93 runs on an RTX 5080; `--skip-existing` safely resumes interrupted sweeps):

```bash
python scripts/run_sweep.py configs/sweep_wd.yaml --workers 4 --skip-existing
python scripts/run_sweep.py configs/sweep_frac.yaml --workers 4 --skip-existing
python scripts/run_sweep.py configs/sweep_ops.yaml --workers 4 --skip-existing
python scripts/run_sweep.py configs/lowrank.yaml --workers 4 --skip-existing
```

### 3. Aggregate Metrics & Generate Report Figures
```bash
# Compute mean ± std tables (Markdown, CSV, and LaTeX)
python scripts/aggregate.py results --all --latex

# Generate baseline, sweep, Delta bar, Fourier spectrum, and PCA figures
python src/analysis.py --results-dir results --out-dir figures

# Generate Train+Val trajectory plots and 3-panel Exp 4 comparison
python scripts/plot_acc_curves.py
```

---

## References
* Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*. arXiv:2201.02177.
* Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress Measures for Grokking via Mechanistic Interpretability*. ICLR 2023.
