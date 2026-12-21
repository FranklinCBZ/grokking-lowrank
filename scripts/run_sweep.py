import argparse
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os

import yaml


def format_run_name(overrides: dict) -> str:
    """Build a readable, filesystem-safe directory name from overridden params."""
    parts = []
    for k, v in overrides.items():
        if v is None:
            val_str = "full"
        elif isinstance(v, float):
            val_str = f"{v:g}"
        else:
            val_str = str(v)
        parts.append(f"{k}-{val_str}")
    return "_".join(parts)


def build_jobs(cfg: dict) -> list[dict]:
    """Expand a sweep YAML into a list of concrete job dicts."""
    exp_name = cfg["experiment"]
    base = cfg.get("base", {})
    seeds = cfg.get("seeds", [0, 1, 2])
    out_root = Path(cfg.get("out_root", "results")) / exp_name

    # Collect parameter combinations from either `grid` or `variants`
    combos: list[dict] = []

    if "grid" in cfg:
        keys = list(cfg["grid"].keys())
        values = [cfg["grid"][k] for k in keys]
        for prod in itertools.product(*values):
            combos.append(dict(zip(keys, prod)))

    if "variants" in cfg:
        for variant in cfg["variants"]:
            combos.append(dict(variant))

    if not combos:
        combos.append({})

    jobs = []
    for combo in combos:
        # Optional human-readable tag inside a variant (not passed to train.py)
        variant_tag = combo.pop("name", None)
        for seed in seeds:
            params = {**base, **combo, "model_seed": seed}
            run_name = (
                f"{variant_tag}_seed-{seed}"
                if variant_tag
                else f"{format_run_name({**combo, 'seed': seed})}"
            )
            params["out_dir"] = str(out_root / run_name)
            jobs.append(params)

    return jobs


def build_command(params: dict, train_script: Path) -> list[str]:
    cmd = [sys.executable, str(train_script)]
    for k, v in params.items():
        if v is None:
            continue
        if isinstance(v, bool):
            if v:
                cmd.append(f"--{k}")
        else:
            cmd.extend([f"--{k}", str(v)])
    return cmd


def run_job(params: dict, train_script: Path, skip_existing: bool, dry_run: bool) -> str:
    out_dir = Path(params["out_dir"])
    if skip_existing and (out_dir / "config.json").exists():
        return f"[SKIP] {out_dir}"

    cmd = build_command(params, train_script)
    if dry_run:
        return f"[DRY]  {' '.join(cmd)}"

    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "stdout.log"

    with log_file.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)

    status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
    return f"[{status}] {out_dir}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Grokking experiment sweeps.")
    parser.add_argument("config", type=Path, help="Path to YAML sweep config")
    parser.add_argument("--workers", type=int, default=3, help="Parallel GPU processes")
    parser.add_argument("--skip-existing", action="store_true", help="Skip completed runs")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument(
        "--train-script",
        type=Path,
        default=Path("src/train.py"),
        help="Path to train.py",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    jobs = build_jobs(cfg)
    print(f"Loaded {len(jobs)} runs from {args.config} (workers={args.workers})")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(run_job, job, args.train_script, args.skip_existing, args.dry_run)
            for job in jobs
        ]
        for fut in as_completed(futures):
            print(fut.result())

    for i, fut in enumerate(as_completed(futures), 1):
            print(f"({i}/{len(jobs)}) {fut.result()}", flush=True)

def run_job(params: dict, train_script: Path, skip_existing: bool, dry_run: bool) -> str:
    out_dir = Path(params["out_dir"])
    if skip_existing and (out_dir / "config.json").exists():
        return f"[SKIP] {out_dir}"

    cmd = build_command(params, train_script)
    if dry_run:
        return f"[DRY]  {' '.join(cmd)}"

    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "stdout.log"
    print(f"[START] {out_dir}", flush=True)

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with log_file.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, check=False)

    status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
    return f"[{status}] {out_dir}"

if __name__ == "__main__":
    main()