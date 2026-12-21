import argparse
import csv
import json
import os
import random
import numpy as np
import torch
import torch.nn.functional as F

from data import make_dataset, split_dataset
from model import GrokTransformer
from metrics import weight_norm, effective_rank, nuclear_norm, find_t


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["model_seed"])

    # 1. Data
    x, y = make_dataset(p=cfg["p"], op=cfg["op"])
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = split_dataset(
        x, y, frac=cfg["frac"], split_seed=cfg["split_seed"]
    )
    x_train, y_train = x_train.to(device), y_train.to(device)
    x_val, y_val = x_val.to(device), y_val.to(device)
    x_test, y_test = x_test.to(device), y_test.to(device)

    # 2. Model
    model = GrokTransformer(
        p=cfg["p"],
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_mlp=cfg["d_mlp"],
        embed_rank=cfg["embed_rank"],
        mlp_rank=cfg["mlp_rank"],
        use_ln=cfg["use_ln"],
    ).to(device)

    cfg["num_params"] = model.count_parameters()

    # 3. Optimizer & 10-step warmup scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        betas=(0.9, 0.98),
        weight_decay=cfg["wd"],
    )
    warmup_steps = cfg.get("warmup_steps", 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: min(1.0, (step + 1) / warmup_steps)
    )

    # 4. Output directory
    os.makedirs(cfg["out_dir"], exist_ok=True)
    log_path = os.path.join(cfg["out_dir"], "log.csv")
    log_fields = ["step", "train_loss", "train_acc", "val_loss", "val_acc", "weight_norm", "embed_erank"]
    history = {k: [] for k in log_fields}

    # 5. Training loop (FP32)
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_fields)
        writer.writeheader()

        for step in range(cfg["steps"] + 1):
            model.train()
            logits = model(x_train)[:, -1, :]
            loss = F.cross_entropy(logits, y_train)

            if cfg["nuc_lambda"] > 0.0:
                loss = loss + cfg["nuc_lambda"] * nuclear_norm(model, target=cfg["nuc_target"])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            if step % cfg["log_every"] == 0:
                model.eval()
                with torch.no_grad():
                    tr_logits = model(x_train)[:, -1, :]
                    tr_loss = F.cross_entropy(tr_logits, y_train).item()
                    tr_acc = (tr_logits.argmax(dim=-1) == y_train).float().mean().item()

                    va_logits = model(x_val)[:, -1, :]
                    va_loss = F.cross_entropy(va_logits, y_val).item()
                    va_acc = (va_logits.argmax(dim=-1) == y_val).float().mean().item()

                    w_norm = weight_norm(model)
                    e_rank = effective_rank(model.token_embed.effective_weight()[: cfg["p"]])

                row = {
                    "step": step,
                    "train_loss": tr_loss,
                    "train_acc": tr_acc,
                    "val_loss": va_loss,
                    "val_acc": va_acc,
                    "weight_norm": w_norm,
                    "embed_erank": e_rank,
                }
                writer.writerow(row)
                for k, v in row.items():
                    history[k].append(v)

                if step % (cfg["log_every"] * 20) == 0:
                    print(
                        f"Step {step:5d} | tr_acc {tr_acc:.4f} | val_acc {va_acc:.4f} | "
                        f"w_norm {w_norm:.2f} | erank {e_rank:.2f}"
                    )

    # 6. Final Test Evaluation (evaluated once at the end)
    model.eval()
    with torch.no_grad():
        te_logits = model(x_test)[:, -1, :]
        test_acc = (te_logits.argmax(dim=-1) == y_test).float().mean().item()
        test_loss = F.cross_entropy(te_logits, y_test).item()

    t_mem = find_t(history["step"], history["train_acc"], thr=0.99)
    t_grok = find_t(history["step"], history["val_acc"], thr=0.99)
    delta = (t_grok - t_mem) if (t_mem is not None and t_grok is not None) else None

    summary = {
        **cfg,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "t_mem": t_mem,
        "t_grok": t_grok,
        "delta": delta,
    }
    with open(os.path.join(cfg["out_dir"], "config.json"), "w") as f:
        json.dump(summary, f, indent=2)

    torch.save(model.state_dict(), os.path.join(cfg["out_dir"], "final.pt"))
    print(f"Done! t_mem={t_mem}, t_grok={t_grok}, delta={delta}, test_acc={test_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--p", type=int, default=97)
    parser.add_argument("--op", type=str, default="add")
    parser.add_argument("--frac", type=float, default=0.3)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--model_seed", type=int, default=0)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--d_mlp", type=int, default=512)
    parser.add_argument("--embed_rank", type=int, default=None)
    parser.add_argument("--mlp_rank", type=int, default=None)
    parser.add_argument("--use_ln", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1.0)
    parser.add_argument("--nuc_lambda", type=float, default=0.0)
    parser.add_argument("--nuc_target", type=str, default="embed")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--out_dir", type=str, default="results/baseline_seed0")
    args = parser.parse_args()

    train(vars(args))
    