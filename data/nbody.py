"""
N-body Gravitational / Charged Particle Simulation Dataset.

Follows the setup from:
  Brehmer et al. (2023) and Satorras et al. (2021) EGNN paper.

The dataset simulates N particles interacting under a central force law.
The task is to predict final positions given initial positions, velocities,
and charges/masses.

Two variants:
  - 'charged': Coulomb-like interactions (used in EGNN paper)
  - 'gravity':  Gravitational interactions

This file includes:
  1. A simulator to generate data on the fly (no download needed)
  2. A PyTorch Dataset wrapper
  3. DataLoader factory

Dataset structure (per sample):
  loc:   [T, N, 3]  positions over time
  vel:   [T, N, 3]  velocities over time
  edges: [2, N*(N-1)]  fully-connected edge list
  charges: [N, 1]   particle charges (+1 or -1)

Task: given loc[0:t_in], vel[0:t_in], predict loc[t_out]
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch


# -----------------------------------------------------------------------
# Physics Simulator
# -----------------------------------------------------------------------

def simulate_charged_particles(
    n_particles: int = 5,
    n_steps: int = 1000,
    delta_t: float = 0.001,
    box_size: float = 5.0,
    charge_std: float = 1.0,
    seed: int = None,
) -> dict:
    """
    Simulate N charged particles using Euler integration.

    Returns dict with:
        loc:     [n_steps, N, 3]
        vel:     [n_steps, N, 3]
        charges: [N, 1]
        edges:   [2, N*(N-1)]
    """
    rng = np.random.default_rng(seed)

    # Initial conditions
    loc = rng.uniform(-box_size, box_size, size=(n_particles, 3))
    vel = rng.randn(n_particles, 3)
    charges = rng.choice([-1.0, 1.0], size=(n_particles, 1))

    # Build fully-connected edge list (no self-loops)
    rows, cols = [], []
    for i in range(n_particles):
        for j in range(n_particles):
            if i != j:
                rows.append(i)
                cols.append(j)
    edges = np.array([rows, cols])  # [2, N*(N-1)]

    loc_traj = np.zeros((n_steps, n_particles, 3))
    vel_traj = np.zeros((n_steps, n_particles, 3))

    for t in range(n_steps):
        loc_traj[t] = loc
        vel_traj[t] = vel

        # Compute pairwise forces
        forces = np.zeros_like(loc)
        for i in range(n_particles):
            for j in range(n_particles):
                if i == j:
                    continue
                diff = loc[j] - loc[i]          # [3]
                dist = np.linalg.norm(diff) + 1e-8
                # Coulomb-like force: F ~ q_i * q_j / r^2
                f_mag = charges[i, 0] * charges[j, 0] / (dist ** 2)
                forces[i] += f_mag * diff / dist

        # Euler step
        vel = vel + delta_t * forces
        loc = loc + delta_t * vel

        # Reflective boundary
        for d in range(3):
            mask_pos = loc[:, d] > box_size
            mask_neg = loc[:, d] < -box_size
            vel[mask_pos, d] *= -1
            vel[mask_neg, d] *= -1
            loc[:, d] = np.clip(loc[:, d], -box_size, box_size)

    return {
        "loc": loc_traj.astype(np.float32),
        "vel": vel_traj.astype(np.float32),
        "charges": charges.astype(np.float32),
        "edges": edges,
    }


# -----------------------------------------------------------------------
# PyTorch Dataset
# -----------------------------------------------------------------------

class NBodyDataset(Dataset):
    """
    N-body dataset.

    Each sample is a PyG Data object with:
        x:          [N, feat_dim]  node features (velocity + charge)
        pos:        [N, 3]        initial positions
        y:          [N, 3]        target positions at t_out
        edge_index: [2, E]        fully-connected graph
        charges:    [N, 1]
    """

    def __init__(
        self,
        n_samples: int = 3000,
        n_particles: int = 5,
        t_in: int = 30,           # input window length
        t_out: int = 40,          # prediction target step index
        n_steps: int = 1000,
        delta_t: float = 0.001,
        seed_offset: int = 0,
    ):
        super().__init__()
        self.samples = []

        print(f"Generating {n_samples} N-body trajectories...")
        for i in range(n_samples):
            sim = simulate_charged_particles(
                n_particles=n_particles,
                n_steps=n_steps,
                delta_t=delta_t,
                seed=seed_offset + i,
            )
            # Input: mean position over input window, initial velocity, charge
            pos_in  = torch.tensor(sim["loc"][0])          # [N, 3] initial pos
            vel_in  = torch.tensor(sim["vel"][0])          # [N, 3] initial vel
            charges = torch.tensor(sim["charges"])         # [N, 1]

            # Node features: velocity + charge
            node_feat = torch.cat([vel_in, charges], dim=-1)  # [N, 4]

            # Target: position at t_out
            pos_out = torch.tensor(sim["loc"][t_out])      # [N, 3]

            # Edge index
            edge_index = torch.tensor(sim["edges"], dtype=torch.long)

            data = Data(
                x=node_feat,
                pos=pos_in,
                y=pos_out,
                edge_index=edge_index,
                charges=charges,
            )
            self.samples.append(data)

        print(f"Done. {n_samples} samples ready.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# -----------------------------------------------------------------------
# DataLoader factory
# -----------------------------------------------------------------------

def get_nbody_loaders(
    n_train: int = 3000,
    n_val: int = 2000,
    n_test: int = 2000,
    n_particles: int = 5,
    t_out: int = 40,
    batch_size: int = 100,
    num_workers: int = 0,   # 0 works best for in-memory generated data
):
    """
    Returns train/val/test DataLoaders for N-body simulation.

    Args:
        n_train / n_val / n_test:  Dataset sizes.
        n_particles:   Number of particles per simulation.
        t_out:         Target time step index to predict.
        batch_size:    Mini-batch size.
        num_workers:   DataLoader workers.

    Returns:
        train_loader, val_loader, test_loader
    """
    from torch_geometric.data import DataLoader as PyGLoader

    train_set = NBodyDataset(n_samples=n_train, n_particles=n_particles,
                              t_out=t_out, seed_offset=0)
    val_set   = NBodyDataset(n_samples=n_val,   n_particles=n_particles,
                              t_out=t_out, seed_offset=n_train)
    test_set  = NBodyDataset(n_samples=n_test,  n_particles=n_particles,
                              t_out=t_out, seed_offset=n_train + n_val)

    train_loader = PyGLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    val_loader   = PyGLoader(val_set,   batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = PyGLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"N-body | particles: {n_particles} | t_out: {t_out} | "
          f"train: {n_train} | val: {n_val} | test: {n_test}")

    return train_loader, val_loader, test_loader
