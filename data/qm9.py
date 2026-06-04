"""
QM9 Dataset Loader.

QM9 contains ~134k small organic molecules (up to 9 heavy atoms: C, H, O, N, F)
with 19 quantum-chemical properties computed at DFT level.

We use the PyTorch Geometric built-in QM9 dataset and apply the standard
110k/10k/~10.8k train/val/test split used in EGNN and related work.

Target indices (0-indexed, matching PyG QM9):
  0: mu     (dipole moment, D)
  1: alpha  (isotropic polarizability, Bohr^3)
  2: homo   (HOMO energy, eV)
  3: lumo   (LUMO energy, eV)
  4: gap    (HOMO-LUMO gap, eV)
  5: r2     (electronic spatial extent, Bohr^2)
  6: zpve   (zero-point vibrational energy, eV)
  7: u0     (internal energy at 0K, eV)
  8: u298   (internal energy at 298.15K, eV)
  9: h298   (enthalpy at 298.15K, eV)
 10: g298   (Gibbs free energy at 298.15K, eV)
 11: cv     (heat capacity at 298.15K, cal/(mol K))
"""

import torch
import os
from torch_geometric.datasets import QM9
from torch_geometric.data import DataLoader
from torch_geometric.transforms import BaseTransform, RadiusGraph


# Unit conversion factors (to match the meV / Bohr^3 / etc. units in the paper)
# PyG QM9 stores energies in eV; multiply by 1000 to get meV
UNIT_CONVERSION = {
    0: 1.0,      # mu: Debye
    1: 1.0,      # alpha: Bohr^3
    2: 1000.0,   # homo: meV
    3: 1000.0,   # lumo: meV
    4: 1000.0,   # gap: meV
    5: 1.0,      # r2: Bohr^2
    6: 1000.0,   # zpve: meV
    7: 1000.0,   # u0: meV
    8: 1000.0,   # u298: meV
    9: 1000.0,   # h298: meV
    10: 1000.0,  # g298: meV
    11: 1.0,     # cv: cal/(mol K)
}

TARGET_NAMES = [
    "mu", "alpha", "homo", "lumo", "gap",
    "r2", "zpve", "u0", "u298", "h298", "g298", "cv"
]


class SelectTarget(BaseTransform):
    """Selects a single QM9 target property and moves it to data.y."""

    def __init__(self, target_idx: int):
        self.target_idx = target_idx
        self.scale = UNIT_CONVERSION[target_idx]

    def __call__(self, data):
        data.y = data.y[:, self.target_idx] * self.scale
        return data


class AddEdges(BaseTransform):
    """Builds a radius graph if edge_index is not present or fully-connected is desired."""

    def __init__(self, cutoff: float = 5.0):
        self.cutoff = cutoff
        self._radius_graph = RadiusGraph(r=cutoff, loop=False, max_num_neighbors=32)

    def __call__(self, data):
        return self._radius_graph(data)


def get_qm9_loaders(
    root: str = "./data/qm9",
    target_idx: int = 4,        # HOMO-LUMO gap by default
    batch_size: int = 96,
    num_workers: int = 4,
    cutoff: float = 5.0,
):
    """
    Returns train/val/test DataLoaders for QM9.

    Split: 110,000 train / 10,000 val / remaining test
    (standard split used in EGNN paper)

    Args:
        root:        Directory to store/cache the dataset.
        target_idx:  Which of the 12 properties to predict (0-11).
        batch_size:  Mini-batch size.
        num_workers: DataLoader workers.
        cutoff:      Radius cutoff (Å) for building the molecular graph.

    Returns:
        train_loader, val_loader, test_loader, mean, std
        (mean and std computed on training set for normalization)
    """
    from torch_geometric.transforms import Compose

    transform = Compose([
        AddEdges(cutoff=cutoff),
        SelectTarget(target_idx),
    ])

    dataset = QM9(root=root, transform=transform)

    # Standard split
    n_train = 110_000
    n_val   = 10_000

    # Shuffle with fixed seed for reproducibility
    torch.manual_seed(42)
    perm = torch.randperm(len(dataset))

    train_idx = perm[:n_train]
    val_idx   = perm[n_train:n_train + n_val]
    test_idx  = perm[n_train + n_val:]

    train_set = dataset[train_idx]
    val_set   = dataset[val_idx]
    test_set  = dataset[test_idx]

    # Compute mean/std on training targets for normalization
    train_targets = torch.cat([data.y for data in train_set])
    mean = train_targets.mean().item()
    std  = train_targets.std().item()

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"QM9 | target: {TARGET_NAMES[target_idx]} | "
          f"train: {len(train_set)} | val: {len(val_set)} | test: {len(test_set)}")
    print(f"Target mean: {mean:.4f}, std: {std:.4f}")

    return train_loader, val_loader, test_loader, mean, std
