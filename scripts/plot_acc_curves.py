import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Allow importing helpers from src/analysis.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import load_grouped_logs


def plot_train_val_panel(
    ax: plt.Axes,
    groups: dict[str, list[dict[str, np.ndarray]]],
    conditions: list[str] | None = None,
    log_x: bool = True,
    title: str = "",
) -> None:
    selected = (
        {k: groups[k] for k in conditions if k in groups}
        if conditions is not None
        else groups
    )

    for cond, logs in selected.items():
        min_len = min(len(lg["step"]) for lg in logs)
        steps = logs[0]["step"][:min_len]
        x = np.maximum(steps, 1.0) if log_x else steps

        val_arr = np.stack([lg["val_acc"][:min_len] for lg in logs], axis=0)
        tr_arr = np.stack([lg["train_acc"][:min_len] for lg in logs], axis=0)

        val_m, val_s = val_arr.mean(axis=0), val_arr.std(axis=0)
        tr_m = tr_arr.mean(axis=0)

        # Solid line = Val Acc (with ±1 std band), faint dashed line = Train Acc
        (line,) = ax.plot(x, val_m, label=cond, linewidth=2.0)
        color = line.get_color()
        ax.fill_between(
            x,
            np.clip(val_m - val_s, 0, 1),
            np.clip(val_m + val_s, 0, 1),
            color=color,
            alpha=0.15,
        )
        ax.plot(x, tr_m, color=color, linestyle="--", linewidth=1.1, alpha=0.55)

    if log_x:
        ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Training Steps (log)" if log_x else "Training Steps")
    ax.set_ylabel("Accuracy (solid=Val, dashed=Train)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)


def main() -> None:
    results_dir = Path("results")
    out_dir = Path("figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Experiments 1–3: Train + Val accuracy curves (log-scale & linear-scale)
    exp_titles = {
        "exp1_sweep_wd": "Exp 1: Weight Decay Sweep",
        "exp2_sweep_frac": "Exp 2: Train Fraction Sweep",
        "exp3_sweep_ops": "Exp 3: Modular Operations",
    }
    for exp_name, title in exp_titles.items():
        exp_dir = results_dir / exp_name
        if not exp_dir.exists():
            continue
        groups = load_grouped_logs(exp_dir)

        for log_x, suffix in [(True, "log"), (False, "linear")]:
            fig, ax = plt.subplots(figsize=(7.2, 4.4))
            plot_train_val_panel(ax, groups, log_x=log_x, title=f"{title} ({suffix} x)")
            fig.tight_layout()
            fig.savefig(out_dir / f"{exp_name}_train_val_{suffix}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

    # 2. Experiment 4: Clean 3-panel split so the 14 conditions don't overlap
    exp4_dir = results_dir / "exp4_lowrank"
    if exp4_dir.exists():
        groups = load_grouped_logs(exp4_dir)
        panels = [
            (
                "A. Hard Low-Rank (Embeddings)",
                ["embed_full", "embed_r32", "embed_r16", "embed_r8", "embed_r4"],
            ),
            (
                "B. Hard Low-Rank (MLP) vs. Controls",
                ["embed_full", "mlp_r32", "mlp_r16", "mlp_r8", "mlp_r4", "ctrl_d96", "ctrl_d64"],
            ),
            (
                "C. Soft Low-Rank (Nuclear Norm)",
                ["embed_full", "nuc_1e-4", "nuc_1e-3", "nuc_1e-2"],
            ),
        ]

        for log_x, suffix in [(True, "log"), (False, "linear")]:
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
            for ax, (panel_title, conds) in zip(axes, panels):
                plot_train_val_panel(ax, groups, conditions=conds, log_x=log_x, title=panel_title)
            axes[1].set_ylabel("")
            axes[2].set_ylabel("")
            fig.suptitle(f"Exp 4: Low-Rank Training Trajectories ({suffix} x)", fontsize=13)
            fig.tight_layout()
            fig.savefig(out_dir / f"exp4_lowrank_panels_{suffix}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

    print(f"Saved clean train/val accuracy trajectories to {out_dir}/")


if __name__ == "__main__":
    main()