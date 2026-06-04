"""
E(n)-Equivariant Graph Neural Network (EGNN).
Re-implementation of Satorras et al. (2021) "E(n) Equivariant Graph Neural Networks"
https://arxiv.org/abs/2102.09844

Used as the equivariant baseline to compare against REMUL.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing, global_add_pool


class EGNNLayer(MessagePassing):
    """
    Single EGNN layer that propagates both scalar features h
    and equivariant coordinates x.

    Equations (following the paper):
        m_ij  = phi_e(h_i, h_j, ||x_i - x_j||^2, a_ij)
        x_i'  = x_i + sum_j (x_i - x_j) * phi_x(m_ij)
        h_i'  = phi_h(h_i, sum_j m_ij)
    """

    def __init__(self, hidden_dim: int, update_coords: bool = True):
        super().__init__(aggr="sum")
        self.update_coords = update_coords

        # Edge MLP: (h_i, h_j, ||x_i-x_j||^2) -> message
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Coordinate update MLP: message -> scalar weight for (x_i - x_j)
        if update_coords:
            self.coord_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
                nn.Tanh(),   # bound the update magnitude
            )

        # Node update MLP: (h_i, agg_message) -> h_i'
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, h, pos, edge_index):
        # Propagate messages and accumulate coordinate updates
        agg_msg, coord_update = self.propagate(
            edge_index, h=h, pos=pos, size=(h.size(0), h.size(0))
        )

        # Update node features
        h_new = h + self.node_mlp(torch.cat([h, agg_msg], dim=-1))

        # Update coordinates (equivariantly)
        if self.update_coords:
            pos_new = pos + coord_update
        else:
            pos_new = pos

        return h_new, pos_new

    def message(self, h_i, h_j, pos_i, pos_j):
        diff = pos_i - pos_j                                  # [E, 3]
        dist_sq = (diff ** 2).sum(dim=-1, keepdim=True)      # [E, 1]
        edge_feat = torch.cat([h_i, h_j, dist_sq], dim=-1)   # [E, 2d+1]
        msg = self.edge_mlp(edge_feat)                        # [E, d]
        # Store diff for coordinate update (attached as extra return)
        self._diff = diff
        self._msg = msg
        return msg

    def aggregate(self, inputs, index, ptr=None, dim_size=None):
        # Aggregate messages for node update
        agg_msg = super().aggregate(inputs, index, ptr=ptr, dim_size=dim_size)

        # Coordinate update: sum_j (x_i - x_j) * phi_x(m_ij)  [equivariant!]
        if self.update_coords:
            coord_weights = self.coord_mlp(self._msg)         # [E, 1]
            coord_contributions = self._diff * coord_weights  # [E, 3]
            coord_update = super().aggregate(
                coord_contributions, index, ptr=ptr, dim_size=dim_size
            )                                                  # [N, 3]
        else:
            coord_update = torch.zeros(dim_size, 3, device=inputs.device)

        return agg_msg, coord_update

    def update(self, agg, h=None, pos=None):
        # MessagePassing.update receives the output of aggregate
        return agg  # returned directly; we handle update in forward()


class EGNN(nn.Module):
    """
    Full EGNN model for molecular property prediction and N-body simulation.

    Args:
        in_node_dim:    Input node feature dimension.
        hidden_dim:     Hidden dimension throughout.
        out_dim:        Output dimension.
        num_layers:     Number of EGNN layers.
        task:           'scalar' (QM9) or 'position' (N-body).
        update_coords:  Whether coordinate updates are applied (True for N-body,
                        True works for QM9 too since we only read scalar output).
    """

    def __init__(
        self,
        in_node_dim: int = 11,
        hidden_dim: int = 128,
        out_dim: int = 1,
        num_layers: int = 4,
        task: str = "scalar",
        update_coords: bool = True,
    ):
        super().__init__()
        self.task = task

        self.node_embedding = nn.Sequential(
            nn.Linear(in_node_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )

        self.layers = nn.ModuleList(
            [EGNNLayer(hidden_dim, update_coords=update_coords) for _ in range(num_layers)]
        )

        if task == "scalar":
            self.output_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, out_dim),
            )
        elif task == "position":
            # EGNN directly outputs updated coordinates
            pass
        else:
            raise ValueError(f"Unknown task '{task}'.")

    def forward(self, data) -> torch.Tensor:
        h = self.node_embedding(data.x)
        pos = data.pos.clone()

        for layer in self.layers:
            h, pos = layer(h, pos, data.edge_index)

        if self.task == "scalar":
            h_graph = global_add_pool(h, data.batch)
            return self.output_head(h_graph).squeeze(-1)

        elif self.task == "position":
            return pos  # [N, 3] — equivariantly updated positions
