import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def natural_sort_key(text: str) -> list[int | float | str]:
    parts = re.split(r"(\d+(?:\.\d+)?)", text)
    key: list[int | float | str] = []
    for part in parts:
        if not part:
            continue
        try:
            key.append(float(part))
        except ValueError:
            key.append(part)
    return key


def parse_group_name(run_dir_name: str) -> str:
    return re.sub(r"_seed-\d+$", "", run_dir_name)


def load_log(log_path: Path) -> dict[str, np.ndarray]:
    cols: dict[str, list[float]] = defaultdict(list)
    with log_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if None in row or any(v is None or v == "" for v in row.values()):
                continue
            for k, v in row.items():
                cols[k].append(float(v))
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def load_grouped_logs(exp_dir: Path) -> dict[str, list[dict[str, np.ndarray]]]:
    """Return {condition_name: [log_dict_seed0, log_dict_seed1, ...]}."""
    groups: dict[str, list[dict[str, np.ndarray]]] = defaultdict(list)
    for log_path in sorted(exp_dir.glob("*/log.csv")):
        group = parse_group_name(log_path.parent.name)
        groups[group].append(load_log(log_path))
    return dict(sorted(groups.items(), key=lambda kv: natural_sort_key(kv[0])))


def load_numeric_embeddings(run_dir: Path) -> np.ndarray:
    """
    Load the effective (p, d_model) numeric token embedding matrix from final.pt.
    Works for both full-rank (nn.Embedding) and low-rank (U @ V^T) checkpoints.
    """
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    p = int(cfg["p"])
    state = torch.load(run_dir / "final.pt", map_location="cpu", weights_only=True)

    if "token_embed.embed.weight" in state:
        weight = state["token_embed.embed.weight"]
    elif "token_embed.u.weight" in state and "token_embed.v.weight" in state:
        weight = state["token_embed.u.weight"] @ state["token_embed.v.weight"].T
    else:
        raise KeyError(f"Could not find token_embed weights in {run_dir / 'final.pt'}")

    return weight[:p].float().numpy()


# ---------------------------------------------------------------------------
# Plotting: Grokking curves & Sweeps
# ---------------------------------------------------------------------------

def plot_baseline_grokking(
    run_dirs: list[Path],
    out_path: Path | None = None,
    title: str = "Baseline Grokking (Mod Addition, f=0.3, wd=1.0)",
) -> plt.Figure:
    """Plot classic log-x train/val accuracy + weight norm & effective rank."""
    logs = [load_log(d / "log.csv") for d in run_dirs]
    steps = logs[0]["step"]
    # Avoid log(0) on x-axis
    x = np.maximum(steps, 1.0)

    def stack_stats(key: str) -> tuple[np.ndarray, np.ndarray]:
        arr = np.stack([lg[key] for lg in logs], axis=0)
        return arr.mean(axis=0), arr.std(axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # 1. Accuracy
    for key, label, color in [
        ("train_acc", "Train Acc", "#1f77b4"),
        ("val_acc", "Val Acc", "#d62728"),
    ]:
        m, s = stack_stats(key)
        axes[0].plot(x, m, label=label, color=color, linewidth=2)
        axes[0].fill_between(x, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=color, alpha=0.2)
    axes[0].set_xscale("log")
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].set_xlabel("Optimization Steps (log)")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. L2 Weight Norm
    m, s = stack_stats("weight_norm")
    axes[1].plot(x, m, color="#2ca02c", linewidth=2)
    axes[1].fill_between(x, m - s, m + s, color="#2ca02c", alpha=0.2)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Optimization Steps (log)")
    axes[1].set_ylabel("L2 Weight Norm")
    axes[1].set_title("Weight Norm")
    axes[1].grid(True, alpha=0.3)

    # 3. Embedding Effective Rank
    m, s = stack_stats("embed_erank")
    axes[2].plot(x, m, color="#9467bd", linewidth=2)
    axes[2].fill_between(x, m - s, m + s, color="#9467bd", alpha=0.2)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Optimization Steps (log)")
    axes[2].set_ylabel("Effective Rank")
    axes[2].set_title("Embedding Effective Rank")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def plot_sweep_curves(
    exp_dir: Path,
    metric: str = "val_acc",
    conditions: list[str] | None = None,
    log_x: bool = True,
    out_path: Path | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Overlay mean ± std curves for each condition in an experiment directory."""
    groups = load_grouped_logs(exp_dir)
    if conditions is not None:
        groups = {k: groups[k] for k in conditions if k in groups}

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for cond, logs in groups.items():
        min_len = min(len(lg[metric]) for lg in logs)
        steps = logs[0]["step"][:min_len]
        x = np.maximum(steps, 1.0) if log_x else steps
        arr = np.stack([lg[metric][:min_len] for lg in logs], axis=0)
        mean, std = arr.mean(axis=0), arr.std(axis=0)
        (line,) = ax.plot(x, mean, label=cond, linewidth=2)
        ax.fill_between(x, mean - std, mean + std, color=line.get_color(), alpha=0.15)

    if log_x:
        ax.set_xscale("log")
    if metric.endswith("acc"):
        ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Optimization Steps (log)" if log_x else "Optimization Steps")
    ax.set_ylabel(metric)
    ax.set_title(title or f"{exp_dir.name}: {metric}")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def plot_delta_bar(
    summary_csv: Path,
    conditions: list[str] | None = None,
    out_path: Path | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Plot Grokking Delay (Delta = t_grok - t_mem) with error bars from summary.csv."""
    rows = []
    with summary_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if conditions is None or r["condition"] in conditions:
                rows.append(r)

    labels = [f"{r['condition']}\n({r['grokked']})" for r in rows]
    means = [float(r["delta_mean"]) if r["delta_mean"] else np.nan for r in rows]
    stds = [float(r["delta_std"]) if r["delta_std"] else 0.0 for r in rows]
    budget = max(int(r["budget"]) for r in rows) if rows else 30000

    fig, ax = plt.subplots(figsize=(max(6.5, len(rows) * 0.9), 4.2))
    x = np.arange(len(rows))
    bar_heights = [m if not np.isnan(m) else budget for m in means]
    colors = ["#1f77b4" if not np.isnan(m) else "#cccccc" for m in means]

    bars = ax.bar(x, bar_heights, yerr=stds, capsize=4, color=colors, edgecolor="black", alpha=0.85)
    for bar, m in zip(bars, means):
        if np.isnan(m):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                budget * 0.5,
                "No Grok",
                ha="center",
                va="center",
                rotation=90,
                fontsize=8,
                color="#333333",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Grokking Delay Δ = t_grok − t_mem (steps)")
    ax.set_title(title or f"Grokking Delay: {summary_csv.parent.name}")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Mechanistic Analysis: Fourier Spectrum & PCA Circle
# ---------------------------------------------------------------------------

def compute_fourier_spectrum(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute DFT power spectrum along the token dimension (0..p-1).
    Returns (frequencies 0..p//2, L2 norm per frequency).
    """
    # Center embeddings across tokens
    emb = embeddings - embeddings.mean(axis=0, keepdims=True)
    fft_vals = np.fft.rfft(emb, axis=0)  # shape: (p//2 + 1, d_model)
    power = np.linalg.norm(fft_vals, axis=1)
    freqs = np.arange(len(power))
    return freqs, power


def plot_fourier_spectrum(
    run_dir: Path,
    top_k: int = 5,
    out_path: Path | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Plot Fourier frequency norms of the learned numeric token embeddings."""
    emb = load_numeric_embeddings(run_dir)
    freqs, power = compute_fourier_spectrum(emb)

    # Identify top-k non-DC frequencies
    top_idx = np.argsort(power[1:])[-top_k:][::-1] + 1

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(freqs, power, color="#1f77b4", alpha=0.85)
    for idx in top_idx:
        ax.bar(idx, power[idx], color="#d62728")
        ax.text(idx, power[idx] * 1.02, f"k={idx}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Frequency k")
    ax.set_ylabel("Fourier Component L2 Norm")
    ax.set_title(title or f"Embedding Fourier Spectrum ({run_dir.name})")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def plot_embedding_pca(
    run_dir: Path,
    out_path: Path | None = None,
    title: str | None = None,
) -> plt.Figure:
    """Project the p numeric token embeddings onto their top 2 principal components."""
    emb = load_numeric_embeddings(run_dir)
    p = emb.shape[0]
    emb_centered = emb - emb.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(emb_centered, full_matrices=False)
    coords = u[:, :2] * s[:2]
    var_ratio = (s[:2] ** 2) / np.sum(s ** 2)

    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=np.arange(p),
        cmap="hsv",
        s=35,
        edgecolors="black",
        linewidths=0.4,
    )
    for i in range(0, p, max(1, p // 16)):
        ax.annotate(str(i), (coords[i, 0], coords[i, 1]), fontsize=7, xytext=(3, 3), textcoords="offset points")

    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Token value (0 to p−1)")
    ax.set_xlabel(f"PC1 ({var_ratio[0] * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({var_ratio[1] * 100:.1f}% var)")
    ax.set_title(title or f"Embedding PCA ({run_dir.name})")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# CLI entry point: batch-generate figures for all completed experiments
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grokking analysis figures.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # 1. Baseline & Mechanistic analysis from exp1 wd-1 runs (or exp0_seed0)
    wd1_runs = sorted((args.results_dir / "exp1_sweep_wd").glob("wd-1_seed-*"))
    if wd1_runs:
        plot_baseline_grokking(wd1_runs, out_path=out / "fig1_baseline_grokking.png")
        plot_fourier_spectrum(wd1_runs[0], out_path=out / "fig_mech_fourier_wd1.png")
        plot_embedding_pca(wd1_runs[0], out_path=out / "fig_mech_pca_wd1.png")
        print(f"Saved baseline + mechanistic plots from {len(wd1_runs)} wd-1 runs.")

    wd0_runs = sorted((args.results_dir / "exp1_sweep_wd").glob("wd-0_seed-*"))
    if wd0_runs:
        plot_fourier_spectrum(wd0_runs[0], out_path=out / "fig_mech_fourier_wd0.png")
        plot_embedding_pca(wd0_runs[0], out_path=out / "fig_mech_pca_wd0.png")
        print("Saved wd-0 (memorization-only) mechanistic comparison plots.")

    # 2. Sweep overlays & Delta bar charts for all experiments
    for exp_name in ["exp1_sweep_wd", "exp2_sweep_frac", "exp3_sweep_ops", "exp4_lowrank"]:
        exp_dir = args.results_dir / exp_name
        if not exp_dir.exists():
            continue
        plot_sweep_curves(exp_dir, metric="val_acc", out_path=out / f"{exp_name}_val_acc.png")
        plot_sweep_curves(exp_dir, metric="weight_norm", out_path=out / f"{exp_name}_weight_norm.png")
        plot_sweep_curves(exp_dir, metric="embed_erank", out_path=out / f"{exp_name}_erank.png")

        summary_csv = exp_dir / "summary.csv"
        if summary_csv.exists():
            plot_delta_bar(summary_csv, out_path=out / f"{exp_name}_delta.png")
        print(f"Saved sweep plots for {exp_name}.")

    plt.close("all")


if __name__ == "__main__":
    main()