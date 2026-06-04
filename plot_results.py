"""
plot_results.py — Generate figures for the final report.

Produces:
  1. Lambda ablation plot (metric vs. equivariance error Pareto curve)
  2. Training curves comparison (task loss + equiv loss over epochs)

Usage:
    python plot_results.py --csv lambda_sweep_results.csv
"""

import argparse
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 150,
})


def plot_lambda_sweep(csv_path: str, output_dir: str = "."):
    """
    Scatter plot of test metric vs. equivariance error,
    with points labeled by lambda value.
    """
    lambdas, metrics, equiv_errors = [], [], []

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["test_metric"] and row["equiv_error"]:
                lambdas.append(float(row["lambda"]))
                metrics.append(float(row["test_metric"]))
                equiv_errors.append(float(row["equiv_error"]))

    if not lambdas:
        print("No data found in CSV.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- Left: metric vs lambda ---
    ax = axes[0]
    ax.plot(lambdas, metrics, "o-", color="#2563eb", lw=2, ms=8)
    for lam, m in zip(lambdas, metrics):
        ax.annotate(f"λ={lam}", (lam, m), textcoords="offset points",
                    xytext=(5, 5), fontsize=9, color="gray")
    ax.set_xlabel("λ (equivariance weight)")
    ax.set_ylabel("Test MAE / MSE")
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_title("Task Performance vs. λ")
    ax.grid(True, alpha=0.3)

    # --- Right: Pareto curve (metric vs. equiv error) ---
    ax = axes[1]
    scatter = ax.scatter(equiv_errors, metrics, c=lambdas, cmap="plasma",
                         s=100, zorder=3)
    ax.plot(equiv_errors, metrics, "--", color="gray", alpha=0.5, zorder=2)
    for lam, m, eq in zip(lambdas, metrics, equiv_errors):
        ax.annotate(f"λ={lam}", (eq, m), textcoords="offset points",
                    xytext=(5, 5), fontsize=9)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("λ value")
    ax.set_xlabel("Empirical Equivariance Error")
    ax.set_ylabel("Test MAE / MSE")
    ax.set_title("Task Performance vs. Equivariance Error (Pareto Curve)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "lambda_ablation.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close()


def plot_training_curves(log_data: dict, output_dir: str = "."):
    """
    Plot training curves (task loss + equiv loss) for multiple lambda values.

    log_data: dict mapping lambda -> {"task_loss": [...], "equiv_loss": [...]}
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = plt.cm.viridis(np.linspace(0, 1, len(log_data)))

    for (lam, data), color in zip(log_data.items(), colors):
        epochs = range(1, len(data["task_loss"]) + 1)
        axes[0].plot(epochs, data["task_loss"],  label=f"λ={lam}", color=color)
        axes[1].plot(epochs, data["equiv_loss"], label=f"λ={lam}", color=color)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Task Loss (MAE)")
    axes[0].set_title("Task Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Equivariance Loss")
    axes[1].set_title("Equivariance Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "training_curves.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="lambda_sweep_results.csv")
    parser.add_argument("--output_dir", type=str, default=".")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    plot_lambda_sweep(args.csv, args.output_dir)
