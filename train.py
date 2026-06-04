"""
train.py — Unified training script for REMUL experiments.

Usage:
    # QM9, REMUL (lambda=1.0), target=gap
    python train.py --config configs/qm9.yaml --lambda 1.0 --target_idx 4

    # QM9, vanilla GNN baseline (lambda=0)
    python train.py --config configs/qm9.yaml --lambda 0.0

    # QM9, EGNN baseline
    python train.py --config configs/qm9.yaml --model egnn --lambda 0.0

    # N-body, REMUL
    python train.py --config configs/nbody.yaml --lambda 1.0

    # Lambda sweep
    python train.py --config configs/qm9.yaml --lambda 0.1
    python train.py --config configs/qm9.yaml --lambda 0.5
    python train.py --config configs/qm9.yaml --lambda 1.0
    python train.py --config configs/qm9.yaml --lambda 5.0
"""

import os
import sys
import argparse
import yaml
import time
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR

from models import GNN, EGNN
from losses import remul_loss, empirical_equivariance_error
from data import get_qm9_loaders, get_nbody_loaders, TARGET_NAMES


# -----------------------------------------------------------------------
# Argument Parsing
# -----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="REMUL Training")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to YAML config file")
    # Override any config value from CLI
    parser.add_argument("--lambda",    type=float, dest="lam",     default=None)
    parser.add_argument("--model",     type=str,                   default=None)
    parser.add_argument("--target_idx",type=int,                   default=None)
    parser.add_argument("--epochs",    type=int,                   default=None)
    parser.add_argument("--lr",        type=float,                 default=None)
    parser.add_argument("--seed",      type=int,                   default=None)
    parser.add_argument("--device",    type=str,                   default=None)
    parser.add_argument("--run_name",  type=str,                   default=None)
    return parser.parse_args()


def load_config(path: str, overrides: dict) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict) -> torch.nn.Module:
    model_cls = GNN if cfg["model"] == "gnn" else EGNN
    return model_cls(
        in_node_dim=cfg["in_node_dim"],
        hidden_dim=cfg["hidden_dim"],
        out_dim=cfg.get("out_dim", 1),
        num_layers=cfg["num_layers"],
        task=cfg["task"],
    )


def get_run_name(cfg: dict) -> str:
    if cfg.get("run_name"):
        return cfg["run_name"]
    lam = cfg.get("lam", cfg.get("lambda", 0.0))
    if cfg["dataset"] == "qm9":
        target = TARGET_NAMES[cfg["target_idx"]]
        return f"{cfg['model']}_qm9_{target}_lambda{lam}"
    else:
        return f"{cfg['model']}_nbody_lambda{lam}"


# -----------------------------------------------------------------------
# Training / Evaluation Steps
# -----------------------------------------------------------------------

def train_epoch(model, loader, optimizer, cfg, device):
    model.train()
    total_task_loss = 0.0
    total_equiv_loss = 0.0
    lam = cfg.get("lam", cfg.get("lambda", 0.0))
    K   = cfg.get("K", 3)
    output_type = cfg.get("output_type", "scalar")

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        pred = model(batch)

        # Task loss
        if output_type == "scalar":
            # Normalize targets
            target = (batch.y - cfg["mean"]) / cfg["std"]
            task_loss = F.l1_loss(pred, target)
        else:
            task_loss = F.mse_loss(pred, batch.y)

        # REMUL loss
        total_loss, equiv_loss = remul_loss(
            model, batch, task_loss, lam=lam, K=K, output_type=output_type
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_task_loss  += task_loss.item()
        total_equiv_loss += equiv_loss.item()

    n = len(loader)
    return total_task_loss / n, total_equiv_loss / n


@torch.no_grad()
def evaluate(model, loader, cfg, device):
    """Returns MAE (in original units) for scalar, MSE for position."""
    model.eval()
    output_type = cfg.get("output_type", "scalar")
    total_err = 0.0
    total_samples = 0

    for batch in loader:
        batch = batch.to(device)
        pred = model(batch)

        if output_type == "scalar":
            # Denormalize
            pred_real = pred * cfg["std"] + cfg["mean"]
            err = F.l1_loss(pred_real, batch.y, reduction="sum").item()
            total_samples += batch.y.numel()
        else:
            err = F.mse_loss(pred, batch.y, reduction="sum").item()
            total_samples += batch.y.numel()

        total_err += err

    return total_err / total_samples


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    args = parse_args()
    overrides = {k: v for k, v in vars(args).items() if k != "config"}
    cfg = load_config(args.config, overrides)

    set_seed(cfg.get("seed", 42))

    # Device
    if cfg.get("device", "cuda") == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    run_name = get_run_name(cfg)
    print(f"Run: {run_name}")

    # Optional W&B
    use_wandb = cfg.get("wandb", False)
    if use_wandb:
        import wandb
        wandb.init(project=cfg.get("wandb_project", "remul"), name=run_name, config=cfg)

    # ---- Data ----
    if cfg["dataset"] == "qm9":
        train_loader, val_loader, test_loader, mean, std = get_qm9_loaders(
            root=cfg.get("data_root", "./data/qm9"),
            target_idx=cfg.get("target_idx", 4),
            batch_size=cfg["batch_size"],
            num_workers=cfg.get("num_workers", 4),
            cutoff=cfg.get("cutoff", 5.0),
        )
        cfg["mean"] = mean
        cfg["std"]  = std
    else:
        train_loader, val_loader, test_loader = get_nbody_loaders(
            n_train=cfg.get("n_train", 3000),
            n_val=cfg.get("n_val", 2000),
            n_test=cfg.get("n_test", 2000),
            n_particles=cfg.get("n_particles", 5),
            t_out=cfg.get("t_out", 40),
            batch_size=cfg["batch_size"],
            num_workers=cfg.get("num_workers", 0),
        )

    # ---- Model ----
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {cfg['model'].upper()} | Parameters: {n_params:,}")

    # ---- Optimizer ----
    optimizer = Adam(model.parameters(), lr=cfg["lr"],
                     weight_decay=cfg.get("weight_decay", 1e-8))

    if cfg.get("lr_scheduler") == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer, patience=cfg.get("lr_patience", 50),
            factor=cfg.get("lr_factor", 0.5),
            min_lr=cfg.get("min_lr", 1e-6),
        )
    else:
        scheduler = CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"], eta_min=cfg.get("min_lr", 1e-6)
        )

    # ---- Training loop ----
    best_val_err = float("inf")
    best_epoch   = 0
    save_dir     = cfg.get("save_dir", "./checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    save_path    = os.path.join(save_dir, f"{run_name}.pt")

    log_interval = cfg.get("log_interval", 10)

    print("\nStarting training...\n")
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        train_task_loss, train_equiv_loss = train_epoch(
            model, train_loader, optimizer, cfg, device
        )
        val_err = evaluate(model, val_loader, cfg, device)

        if cfg.get("lr_scheduler") == "plateau":
            scheduler.step(val_err)
        else:
            scheduler.step()

        if val_err < best_val_err:
            best_val_err = val_err
            best_epoch   = epoch
            torch.save(model.state_dict(), save_path)

        if epoch % log_interval == 0 or epoch == 1:
            elapsed = time.time() - t0
            lr_now  = optimizer.param_groups[0]["lr"]
            metric  = "MAE" if cfg["output_type"] == "scalar" else "MSE"
            print(
                f"Epoch {epoch:4d}/{cfg['epochs']} | "
                f"Task Loss: {train_task_loss:.4f} | "
                f"Equiv Loss: {train_equiv_loss:.4f} | "
                f"Val {metric}: {val_err:.4f} | "
                f"Best: {best_val_err:.4f} (ep {best_epoch}) | "
                f"LR: {lr_now:.1e} | {elapsed:.1f}s"
            )

            if use_wandb:
                import wandb
                wandb.log({
                    "epoch": epoch,
                    "train/task_loss": train_task_loss,
                    "train/equiv_loss": train_equiv_loss,
                    f"val/{metric.lower()}": val_err,
                    "lr": lr_now,
                })

    # ---- Test evaluation ----
    print(f"\nLoading best model from epoch {best_epoch}...")
    model.load_state_dict(torch.load(save_path, map_location=device))

    test_err = evaluate(model, test_loader, cfg, device)
    metric   = "MAE" if cfg["output_type"] == "scalar" else "MSE"
    print(f"\n{'='*50}")
    print(f"  Test {metric}: {test_err:.4f}")
    print(f"{'='*50}\n")

    # Compute empirical equivariance error on a test batch
    test_batch = next(iter(test_loader)).to(device)
    eq_err = empirical_equivariance_error(
        model, test_batch, K=50, output_type=cfg["output_type"]
    )
    print(f"  Empirical equivariance error (K=50): {eq_err:.6f}")
    print(f"{'='*50}\n")

    if use_wandb:
        import wandb
        wandb.log({f"test/{metric.lower()}": test_err, "test/equiv_error": eq_err})
        wandb.finish()

    return test_err


if __name__ == "__main__":
    main()
