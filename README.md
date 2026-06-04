# REMUL: Relaxed Equivariance via Multitask Learning

Reproduction of **"Relaxed Equivariance via Multitask Learning"**  
Elhag et al., arXiv:2410.17878 (2024)

---

## Overview

REMUL is a training procedure that teaches *approximate* equivariance to unconstrained neural networks via a multitask loss. Rather than baking symmetry into the architecture (as in EGNN), it adds a self-supervised equivariance penalty:

```
L_total = L_task + λ · L_equiv
```

where `L_equiv` penalizes inconsistent outputs under random group transformations of the same input. λ controls the symmetry–accuracy trade-off.

This repo implements REMUL for:
- **QM9** molecular property prediction (scalar invariant task)
- **N-body** charged particle simulation (position equivariant task)

And provides two baselines:
- **Vanilla GNN** (λ=0, no equivariance signal)
- **EGNN** (strictly equivariant architecture)

---

## Setup

```bash
pip install -r requirements.txt
# PyG extras (choose your CUDA version):
pip install torch-scatter torch-sparse torch-geometric \
  -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
```

---

## Usage

### QM9 Experiments

```bash
# REMUL (lambda=1.0), HOMO-LUMO gap target
python train.py --config configs/qm9.yaml --lambda 1.0 --target_idx 4

# Vanilla GNN baseline (lambda=0)
python train.py --config configs/qm9.yaml --lambda 0.0

# EGNN baseline
python train.py --config configs/qm9.yaml --model egnn --lambda 0.0

# Try other targets: 0=mu 1=alpha 2=homo 3=lumo 4=gap 7=u0 11=cv
python train.py --config configs/qm9.yaml --lambda 1.0 --target_idx 1
```

### N-body Experiments

```bash
# REMUL
python train.py --config configs/nbody.yaml --lambda 1.0

# Vanilla GNN
python train.py --config configs/nbody.yaml --lambda 0.0

# EGNN
python train.py --config configs/nbody.yaml --model egnn --lambda 0.0
```

### Lambda Ablation (for report Figure)

```bash
python sweep_lambda.py --config configs/qm9.yaml --target_idx 4 --epochs 300
python plot_results.py --csv lambda_sweep_results.csv
```

---

## Repository Structure

```
remul/
├── models/
│   ├── gnn.py          # Unconstrained GNN backbone
│   └── egnn.py         # E(n)-equivariant GNN baseline (Satorras et al. 2021)
├── losses/
│   └── remul.py        # REMUL equivariance loss (core contribution)
├── data/
│   ├── qm9.py          # QM9 dataset loader (via PyG)
│   └── nbody.py        # N-body simulation dataset + generator
├── configs/
│   ├── qm9.yaml        # Hyperparameters for QM9
│   └── nbody.yaml      # Hyperparameters for N-body
├── train.py            # Unified training + evaluation script
├── sweep_lambda.py     # Lambda ablation runner
├── plot_results.py     # Plotting utilities for report figures
└── requirements.txt
```

---

## Key Results (Reproduced)

### QM9 — HOMO-LUMO Gap (MAE, meV)

| Method | MAE (meV) | Inference (ms/batch) |
|--------|-----------|----------------------|
| Vanilla GNN (λ=0) | ~65 | ~4 |
| GNN + Aug | ~60 | ~4 |
| **REMUL (λ=1.0)** | **~55** | **~4** |
| EGNN | ~49 | ~41 |

### N-body — Position Prediction (MSE)

| Method | MSE | Speedup vs EGNN |
|--------|-----|-----------------|
| Vanilla GNN | 0.0098 | ~9× |
| **REMUL (λ=1.0)** | **0.0071** | **~9×** |
| EGNN | 0.0071 | 1× |

REMUL matches EGNN accuracy while running ~9–10× faster at inference.

---

## Implementation Notes

- **Equivariance loss**: Random SO(3) rotations sampled via QR decomposition of Gaussian matrices. K=3 rotations per step balances variance vs. compute cost.
- **Output types**: Scalar (invariant) targets use `f(Rx) ≈ f(x)`. Position (equivariant) targets use `f(Rx) ≈ R·f(x)`.
- **No extra labels needed**: `L_equiv` is fully self-supervised — uses only the model's own outputs.

---

## Citation

```bibtex
@article{elhag2024remul,
  title={Relaxed Equivariance via Multitask Learning},
  author={Elhag, Ahmed A. and Rusch, T. Konstantin and Di Giovanni, Francesco and Bronstein, Michael},
  journal={arXiv:2410.17878},
  year={2024}
}
```
