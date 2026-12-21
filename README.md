# Does Low-Rank Structure Accelerate Grokking?
**A Controlled Study on Modular Arithmetic**

*Deep Learning Project 3 · Fall 2026*

## Overview

This project investigates what governs the delay between memorization ($t_{\text{mem}}$) and generalization ($t_{\text{grok}}$) in small Transformers trained on modular arithmetic ($a \circ b \bmod 97$), and tests whether imposing **low-rank structure** accelerates grokking.

Specifically, we:
1. **Reproduce classic grokking** on a 2-layer decoder-only Transformer (Nanda et al. setup, no LayerNorm, ~420k parameters) trained in FP32 with AdamW.
2. **Run controlled sweeps** across weight decay, training data fraction, and 6 modular arithmetic operations (3 model seeds per condition, strict train/val/test split).
3. **Evaluate low-rank extensions** comparing hard $W = UV$ factorization (on embeddings vs. MLP layers) against soft nuclear-norm regularization ($\lambda \Vert{}W\Vert{}_*$) and parameter-matched smaller full-rank controls.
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