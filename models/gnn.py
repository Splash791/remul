"""
Plain (non-equivariant) Graph Neural Network backbone.

Uses only scalar inter-atomic distances as geometric features,
so the architecture is NOT equivariant by construction.
REMUL trains it to be approximately equivariant via a loss penalty.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


class MLP(nn.Module):
    """Two-layer MLP with SiLU activations and optional LayerNorm."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, norm: bool = True):
        super().__init__()
        layers = [
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        ]
        if norm:
            layers.append(nn.LayerNorm(out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GNNLayer(MessagePassing):
    """
    Single message-passing layer.

    Messages are computed from (h_i, h_j, ||x_i - x_j||).
    Node updates use aggregated messages + skip connection.
    """

    def __init__(self, hidden_dim: int):
        super().__init__(aggr="sum")
        self.edge_mlp = MLP(2 * hidden_dim + 1, hidden_dim, hidden_dim)
        self.node_mlp = MLP(2 * hidden_dim, hidden_dim, hidden_dim)

    def forward(
        self,
        h: torch.Tensor,          # [N, d]
        pos: torch.Tensor,         # [N, 3]
        edge_index: torch.Tensor,  # [2, E]
    ) -> torch.Tensor:
        return self.propagate(edge_index, h=h, pos=pos)

    def message(self, h_i, h_j, pos_i, pos_j):
        dist = (pos_i - pos_j).norm(dim=-1, keepdim=True)  # [E, 1]
        edge_feat = torch.cat([h_i, h_j, dist], dim=-1)    # [E, 2d+1]
        return self.edge_mlp(edge_feat)

    def update(self, agg: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([h, agg], dim=-1)  # [N, 2d]
        return h + self.node_mlp(combined)       # residual connection


class GNN(nn.Module):
    """
    Unconstrained GNN for molecular property prediction (QM9)
    and N-body trajectory prediction.

    Args:
        in_node_dim:  Dimension of input node features (atom type one-hot etc.)
        hidden_dim:   Width of all hidden layers.
        out_dim:      Output dimension (1 for scalar property, 3*N for positions).
        num_layers:   Number of message-passing layers.
        task:         'scalar' (QM9) or 'position' (N-body).
    """

    def __init__(
        self,
        in_node_dim: int = 11,
        hidden_dim: int = 128,
        out_dim: int = 1,
        num_layers: int = 4,
        task: str = "scalar",
    ):
        super().__init__()
        self.task = task
        self.hidden_dim = hidden_dim

        # Input embedding
        self.node_embedding = nn.Sequential(
            nn.Linear(in_node_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )

        # Message-passing layers
        self.layers = nn.ModuleList(
            [GNNLayer(hidden_dim) for _ in range(num_layers)]
        )

        # Output head
        if task == "scalar":
            # Graph-level scalar (sum over nodes then MLP)
            self.output_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, out_dim),
            )
        elif task == "position":
            # Node-level position output (used for N-body)
            self.output_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 3),
            )
        else:
            raise ValueError(f"Unknown task '{task}'. Choose 'scalar' or 'position'.")

    def forward(self, data) -> torch.Tensor:
        """
        Args:
            data: PyG Data object with attributes:
                  x        [N, in_node_dim]  node features
                  pos      [N, 3]            3D positions
                  edge_index [2, E]          graph connectivity
                  batch    [N]               batch assignment
        Returns:
            Tensor of shape [B] for scalar tasks or [N, 3] for position tasks.
        """
        h = self.node_embedding(data.x)

        for layer in self.layers:
            h = layer(h, data.pos, data.edge_index)

        if self.task == "scalar":
            # Sum-pool to graph level
            from torch_geometric.nn import global_add_pool
            h_graph = global_add_pool(h, data.batch)       # [B, d]
            return self.output_head(h_graph).squeeze(-1)   # [B]

        elif self.task == "position":
            delta_pos = self.output_head(h)                # [N, 3]
            return data.pos + delta_pos                    # predict displacement
