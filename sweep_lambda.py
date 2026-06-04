"""
sweep_lambda.py — Run the lambda ablation for the report.

Trains the GNN with REMUL across multiple lambda values and
saves results to a CSV for plotting.

Usage:
    python sweep_lambda.py --config configs/qm9.yaml --target_idx 4
    python sweep_lambda.py --config configs/nbody.yaml
"""

import os
import csv
import argparse
import subprocess
import sys


LAMBDA_VALUES = [0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--target_idx", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=300,
                        help="Use fewer epochs for sweep (300 vs 1000 for speed)")
    parser.add_argument("--output_csv", type=str, default="lambda_sweep_results.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    results = []

    for lam in LAMBDA_VALUES:
        print(f"\n{'='*60}")
        print(f"Running lambda = {lam}")
        print(f"{'='*60}")

        cmd = [
            sys.executable, "train.py",
            "--config", args.config,
            "--lambda", str(lam),
            "--epochs", str(args.epochs),
            "--target_idx", str(args.target_idx),
            "--run_name", f"sweep_lambda{lam}",
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        print(result.stdout)
        if result.returncode != 0:
            print(f"ERROR: {result.stderr}")
            continue

        # Parse test metric from stdout
        test_metric = None
        equiv_error = None
        for line in result.stdout.splitlines():
            if "Test MAE:" in line or "Test MSE:" in line:
                try:
                    test_metric = float(line.split(":")[-1].strip())
                except ValueError:
                    pass
            if "Empirical equivariance error" in line:
                try:
                    equiv_error = float(line.split(":")[-1].strip())
                except ValueError:
                    pass

        results.append({
            "lambda": lam,
            "test_metric": test_metric,
            "equiv_error": equiv_error,
        })
        print(f"  lambda={lam} → metric={test_metric}, equiv_err={equiv_error}")

    # Write CSV
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["lambda", "test_metric", "equiv_error"])
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {args.output_csv}")
    print("\nSummary:")
    for r in results:
        print(f"  lambda={r['lambda']:.3f} | metric={r['test_metric']} | equiv_err={r['equiv_error']}")


if __name__ == "__main__":
    main()
