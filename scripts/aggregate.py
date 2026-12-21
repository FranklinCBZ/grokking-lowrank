import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def natural_sort_key(text: str) -> list[int | float | str]:
    """Sort strings like wd-0.01, wd-0.1, wd-1, embed_r4, embed_r16 naturally."""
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
    """Strip trailing `_seed-<int>` from a run folder name to get its condition group."""
    return re.sub(r"_seed-\d+$", "", run_dir_name)


def recompute_from_log(log_path: Path, thr: float) -> tuple[int | None, int | None]:
    """Recompute (t_mem, t_grok) from log.csv at a custom accuracy threshold."""
    t_mem: int | None = None
    t_grok: int | None = None
    with log_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            step = int(row["step"])
            if t_mem is None and float(row["train_acc"]) >= thr:
                t_mem = step
            if t_grok is None and float(row["val_acc"]) >= thr:
                t_grok = step
    return t_mem, t_grok


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    """Compute sample mean and std (ddof=1 if n > 1 else 0.0)."""
    n = len(values)
    if n == 0:
        return None, None
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var)


def fmt_mean_std(
    mean: float | None,
    std: float | None,
    n_valid: int,
    budget: int | None = None,
    is_pct: bool = False,
) -> str:
    if mean is None or std is None or n_valid == 0:
        return f"> {budget}" if budget is not None else "N/A"
    if is_pct:
        return f"{mean * 100:.2f} ± {std * 100:.2f}%"
    if n_valid == 1:
        return f"{mean:.0f}"
    return f"{mean:.0f} ± {std:.0f}"


def aggregate_experiment(exp_dir: Path, thr: float | None = None) -> list[dict[str, Any]]:
    """Aggregate all seed runs inside an experiment directory."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for cfg_path in sorted(exp_dir.glob("*/config.json")):
        run_dir = cfg_path.parent
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)

        if thr is not None:
            log_path = run_dir / "log.csv"
            if log_path.exists():
                t_mem, t_grok = recompute_from_log(log_path, thr)
                cfg["t_mem"] = t_mem
                cfg["t_grok"] = t_grok
                cfg["delta"] = (
                    t_grok - t_mem if (t_mem is not None and t_grok is not None) else None
                )

        group_name = parse_group_name(run_dir.name)
        groups[group_name].append(cfg)

    rows: list[dict[str, Any]] = []
    for group_name in sorted(groups.keys(), key=natural_sort_key):
        runs = groups[group_name]
        n_seeds = len(runs)
        budget = max(int(r.get("steps", 0)) for r in runs)
        num_params = runs[0].get("num_params", None)

        t_mems = [float(r["t_mem"]) for r in runs if r.get("t_mem") is not None]
        t_groks = [float(r["t_grok"]) for r in runs if r.get("t_grok") is not None]
        deltas = [float(r["delta"]) for r in runs if r.get("delta") is not None]
        test_accs = [float(r["test_acc"]) for r in runs if r.get("test_acc") is not None]

        t_mem_m, t_mem_s = mean_std(t_mems)
        t_grok_m, t_grok_s = mean_std(t_groks)
        delta_m, delta_s = mean_std(deltas)
        acc_m, acc_s = mean_std(test_accs)

        n_grokked = len(t_groks)
        rows.append(
            {
                "condition": group_name,
                "params": num_params,
                "grokked": f"{n_grokked}/{n_seeds}",
                "n_grokked": n_grokked,
                "n_seeds": n_seeds,
                "budget": budget,
                "t_mem_fmt": fmt_mean_std(t_mem_m, t_mem_s, len(t_mems), budget=budget),
                "t_grok_fmt": fmt_mean_std(t_grok_m, t_grok_s, n_grokked, budget=budget),
                "delta_fmt": fmt_mean_std(delta_m, delta_s, len(deltas), budget=budget),
                "test_acc_fmt": fmt_mean_std(acc_m, acc_s, len(test_accs), is_pct=True),
                "t_mem_mean": t_mem_m,
                "t_mem_std": t_mem_s,
                "t_grok_mean": t_grok_m,
                "t_grok_std": t_grok_s,
                "delta_mean": delta_m,
                "delta_std": delta_s,
                "test_acc_mean": acc_m,
                "test_acc_std": acc_s,
            }
        )

    return rows


def to_markdown(rows: list[dict[str, Any]]) -> str:
    headers = ["Condition", "Params", "Grokked", "t_mem", "t_grok", "Delta (Δ)", "Test Acc"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        params_str = f"{r['params']:,}" if r["params"] is not None else "N/A"
        lines.append(
            f"| {r['condition']} | {params_str} | {r['grokked']} | "
            f"{r['t_mem_fmt']} | {r['t_grok_fmt']} | {r['delta_fmt']} | {r['test_acc_fmt']} |"
        )
    return "\n".join(lines)


def to_latex(rows: list[dict[str, Any]], caption: str) -> str:
    def esc(s: str) -> str:
        return (
            s.replace("_", r"\_")
            .replace("%", r"\%")
            .replace("±", r"$\pm$")
            .replace(">", r"$>$")
        )

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Condition & Params & Grokked & $t_{\mathrm{mem}}$ & $t_{\mathrm{grok}}$ & $\Delta$ & Test Acc \\",
        r"\midrule",
    ]
    for r in rows:
        params_str = f"{r['params']:,}" if r["params"] is not None else "--"
        lines.append(
            f"{esc(r['condition'])} & {params_str} & {r['grokked']} & "
            f"{esc(r['t_mem_fmt'])} & {esc(r['t_grok_fmt'])} & "
            f"{esc(r['delta_fmt'])} & {esc(r['test_acc_fmt'])} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{esc(caption)}}}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def save_outputs(exp_dir: Path, rows: list[dict[str, Any]], write_latex: bool) -> None:
    if not rows:
        print(f"[WARN] No completed runs (config.json) found in {exp_dir}")
        return

    # 1. Numeric CSV for notebooks / plotting
    csv_fields = [
        "condition",
        "params",
        "grokked",
        "n_grokked",
        "n_seeds",
        "budget",
        "t_mem_mean",
        "t_mem_std",
        "t_grok_mean",
        "t_grok_std",
        "delta_mean",
        "delta_std",
        "test_acc_mean",
        "test_acc_std",
    ]
    csv_path = exp_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # 2. Markdown table
    md_text = to_markdown(rows)
    (exp_dir / "summary.md").write_text(md_text + "\n", encoding="utf-8")

    print(f"\n=== {exp_dir.name} ===")
    print(md_text)
    print(f"Saved: {csv_path}")

    # 3. Optional LaTeX table
    if write_latex:
        tex_path = exp_dir / "summary.tex"
        tex_path.write_text(to_latex(rows, caption=f"Results for {exp_dir.name}") + "\n", encoding="utf-8")
        print(f"Saved: {tex_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Grokking experiment logs.")
    parser.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("results"),
        help="Experiment directory (e.g. results/exp1_sweep_wd) or root results/ folder with --all",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Aggregate every experiment subfolder inside target",
    )
    parser.add_argument(
        "--thr",
        type=float,
        default=None,
        help="Optional custom accuracy threshold (e.g. 0.95) recomputed from log.csv",
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="Also export a booktabs LaTeX table (summary.tex)",
    )
    args = parser.parse_args()

    if args.all:
        exp_dirs = sorted(p for p in args.target.iterdir() if p.is_dir())
    else:
        exp_dirs = [args.target]

    for exp_dir in exp_dirs:
        rows = aggregate_experiment(exp_dir, thr=args.thr)
        save_outputs(exp_dir, rows, write_latex=args.latex)


if __name__ == "__main__":
    main()
