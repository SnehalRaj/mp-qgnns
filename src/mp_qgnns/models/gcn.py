"""The classical graph convolutional network of the main-text TSP comparison.

The producer's ConfigurableGCN with the options of its Pareto study: edge
features from coordinate differences, mean aggregation over the other cities,
batch norm on nodes and edges, residual connections and a two-layer edge head.
The graph is complete without self-loops. Parameter names and initialisation
order follow the producer, so a seed gives the same weights.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchNormNode(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(hidden, track_running_stats=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class BatchNormEdge(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(hidden, track_running_stats=False)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return self.bn(e.transpose(1, 3)).transpose(1, 3)


class GCNLayer(nn.Module):
    """h_i <- h_i + relu(BN(W h_i + mean_j m(e_ij) * h_j)), e_ij = BN(relu(U (x_j - x_i)))."""

    def __init__(self, hidden: int):
        super().__init__()
        self.node_lin = nn.Linear(hidden, hidden)
        self.edge_lin = nn.Linear(2, hidden)
        self.msg_lin = nn.Linear(hidden, hidden)
        self.bn_node = BatchNormNode(hidden)
        self.bn_edge = BatchNormEdge(hidden)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        edge = (~torch.eye(n, dtype=torch.bool, device=x.device)).float()
        e = self.bn_edge(F.relu(self.edge_lin(coords.unsqueeze(1) - coords.unsqueeze(2))))
        msgs = self.msg_lin(e) * edge.unsqueeze(-1)
        agg = (msgs * x.unsqueeze(1).expand(-1, n, -1, -1)).sum(dim=2) / edge.sum(dim=-1, keepdim=True)
        return x + F.relu(self.bn_node(self.node_lin(x) + agg))


class TSPGCN(nn.Module):
    """coords [B, n, 2] -> edge logits [B, n, n], diagonal set to -1e9.

    The batch norms use batch statistics in training and evaluation alike.
    """

    def __init__(self, hidden: int, depth: int):
        super().__init__()
        self.node_proj = nn.Linear(2, hidden)
        self.layers = nn.ModuleList(GCNLayer(hidden) for _ in range(depth))
        self.edge_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        n = coords.shape[1]
        x = F.relu(self.node_proj(coords))
        for layer in self.layers:
            x = layer(x, coords)
        logits = self.edge_head((x.unsqueeze(1) + x.unsqueeze(2)) / 2).squeeze(-1)
        diag = torch.eye(n, dtype=torch.bool, device=coords.device).unsqueeze(0)
        return logits.masked_fill(diag, -1e9)
