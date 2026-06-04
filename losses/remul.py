"""
REMUL Equivariance Loss.

Implements the self-supervised equivariance penalty from:
  "Relaxed Equivariance via Multitask Learning" (Elhag et al., 2024)

The key idea:
  Given an unconstrained model f and a group G (here SO(3) / SE(3)),
  penalize inconsistent outputs across random group transformations of
  the same input:

    L_equiv = (1/K) * sum_k || f(g_k . x) - rho(g_k) . f(x) ||^2

  where rho is the group representation on the output space.
  - For invariant scalar outputs (QM9): rho(g) = identity
  - For equivariant position outputs (N-body): rho(g) = g (rotate the output)

  The total REMUL loss is:
    L_total = L_task + (beta/alpha) * L_equiv
  which we simplify to:
    L_total = L_task + lambda * L_equiv    (lambda = beta/alpha)
"""

import torch
import torch.nn.functional as F
from copy import deepcopy


def random_rotation(device: torch.device) -> torch.Tensor:
    """
    Sample a uniformly random rotation matrix from SO(3).
    Uses the QR decomposition of a random Gaussian matrix.

    Returns:
        R: [3, 3] orthogonal matrix with det(R) = +1
    """
    # Random Gaussian matrix
    A = torch.randn(3, 3, device=device)
    # QR decomposition gives orthogonal Q
    Q, R_diag = torch.linalg.qr(A)
    # Ensure det = +1 (not -1 reflection)
    sign = torch.det(Q).sign()
    Q = Q * sign.unsqueeze(-1).unsqueeze(-1)
    return Q  # [3, 3]


def apply_rotation_to_data(data, R: torch.Tensor):
    """
    Apply rotation R ∈ SO(3) to the 3D positions in a PyG Data object.
    Returns a new Data object with rotated positions.
    Node features and connectivity are unchanged.

    Args:
        data: PyG Data with data.pos of shape [N, 3]
        R:    Rotation matrix [3, 3]
    Returns:
        Rotated copy of data
    """
    rotated = data.__class__()
    for key in data.keys():
        rotated[key] = data[key]
    # Rotate positions: pos_new = pos @ R.T  (row vectors)
    rotated.pos = data.pos @ R.T
    return rotated


def equivariance_loss_scalar(
    model,
    data,
    K: int = 3,
) -> torch.Tensor:
    """
    Equivariance loss for INVARIANT (scalar) outputs, e.g. QM9 properties.

    For a scalar output, invariance means f(R.x) == f(x).
    Loss = (1/K) * sum_k (f(R_k . x) - f(x))^2

    Args:
        model:  The neural network f_theta.
        data:   PyG batch data.
        K:      Number of random rotations to sample.

    Returns:
        Scalar loss tensor.
    """
    device = data.pos.device

    # Compute f(x) once — no gradient needed for the "anchor"
    with torch.no_grad():
        y_base = model(data)  # [B]

    total_loss = torch.tensor(0.0, device=device)

    for _ in range(K):
        R = random_rotation(device)
        data_rot = apply_rotation_to_data(data, R)
        y_rot = model(data_rot)  # [B]
        total_loss = total_loss + F.mse_loss(y_rot, y_base.detach())

    return total_loss / K


def equivariance_loss_position(
    model,
    data,
    K: int = 3,
) -> torch.Tensor:
    """
    Equivariance loss for EQUIVARIANT (position) outputs, e.g. N-body.

    For position outputs, equivariance means f(R.x) == R . f(x).
    Loss = (1/K) * sum_k || f(R_k . x) - R_k . f(x) ||_F^2

    Args:
        model:  The neural network f_theta.
        data:   PyG batch data.
        K:      Number of random rotations to sample.

    Returns:
        Scalar loss tensor.
    """
    device = data.pos.device

    # Compute f(x) once
    with torch.no_grad():
        y_base = model(data)  # [N, 3]

    total_loss = torch.tensor(0.0, device=device)

    for _ in range(K):
        R = random_rotation(device)
        data_rot = apply_rotation_to_data(data, R)
        y_rot = model(data_rot)             # [N, 3] = f(R.x)
        y_base_rot = y_base.detach() @ R.T  # [N, 3] = R . f(x)
        total_loss = total_loss + F.mse_loss(y_rot, y_base_rot)

    return total_loss / K


def remul_loss(
    model,
    data,
    task_loss: torch.Tensor,
    lam: float,
    K: int = 3,
    output_type: str = "scalar",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Full REMUL objective:
        L_total = L_task + lambda * L_equiv

    Args:
        model:        Neural network f_theta.
        data:         PyG batch.
        task_loss:    Already-computed primary task loss (MAE or MSE).
        lam:          Lambda — weight on the equivariance penalty.
        K:            Number of random rotations.
        output_type:  'scalar' (invariant) or 'position' (equivariant).

    Returns:
        total_loss:   L_task + lambda * L_equiv
        equiv_loss:   L_equiv (for logging)
    """
    if lam == 0.0:
        return task_loss, torch.tensor(0.0, device=data.pos.device)

    if output_type == "scalar":
        equiv_loss = equivariance_loss_scalar(model, data, K=K)
    elif output_type == "position":
        equiv_loss = equivariance_loss_position(model, data, K=K)
    else:
        raise ValueError(f"Unknown output_type '{output_type}'.")

    total_loss = task_loss + lam * equiv_loss
    return total_loss, equiv_loss


def empirical_equivariance_error(
    model,
    data,
    K: int = 50,
    output_type: str = "scalar",
) -> float:
    """
    Compute the empirical equivariance error (metric, not loss) at test time.
    Higher = less equivariant.

    Uses more rotations (K=50 default) for a stable estimate.
    """
    model.eval()
    device = data.pos.device

    with torch.no_grad():
        y_base = model(data)
        total_err = 0.0

        for _ in range(K):
            R = random_rotation(device)
            data_rot = apply_rotation_to_data(data, R)
            y_rot = model(data_rot)

            if output_type == "scalar":
                err = ((y_rot - y_base) ** 2).mean().item()
            else:
                y_base_rot = y_base @ R.T
                err = ((y_rot - y_base_rot) ** 2).mean().item()

            total_err += err

    return total_err / K
