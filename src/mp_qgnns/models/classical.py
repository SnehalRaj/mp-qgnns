"""Classical baselines for the CFI(K3) experiment, trained end to end.

GIN (Xu et al., 2019) with constant node features has exactly 1-WL power, so it
cannot separate the CFI pair. PPGN (Maron et al., 2019) is the standard 3-WL
architecture. Both are the models behind the baseline numbers in the paper.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GIN(nn.Module):
    """h <- MLP((1 + eps) h + A h) on dense adjacency, constant input features."""

    def __init__(self, hidden_dim: int, num_layers: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.eps = nn.Parameter(torch.zeros(num_layers, dtype=torch.float64))
        dims = [1] + [hidden_dim] * num_layers
        self.mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(dims[i], hidden_dim, dtype=torch.float64), nn.ReLU(),
                          nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64), nn.ReLU())
            for i in range(num_layers))

    def forward(self, adj: torch.Tensor) -> torch.Tensor:          # [B, n, n] -> [B, n, d]
        h = torch.ones(adj.shape[0], adj.shape[1], 1, dtype=adj.dtype)
        for i, mlp in enumerate(self.mlps):
            h = mlp((1.0 + self.eps[i]) * h + adj @ h)
        return h


class PPGNBlock(nn.Module):
    """y = m3(cat(x, m1(x) @ m2(x))) on an order-2 tensor [B, n, n, d]."""

    def __init__(self, hidden_dim: int):
        super().__init__()

        def mlp(d_in):
            return nn.Sequential(nn.Linear(d_in, hidden_dim, dtype=torch.float64), nn.ReLU(),
                                 nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64))

        self.m1, self.m2, self.m3 = mlp(hidden_dim), mlp(hidden_dim), mlp(2 * hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ab = torch.einsum("bijd,bjkd->bikd", self.m1(x), self.m2(x))
        return self.m3(torch.cat([x, ab], dim=-1))


class PPGN(nn.Module):
    """PPGN encoder. The input is the adjacency alone, lifted to one channel."""

    def __init__(self, hidden_dim: int, num_layers: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(1, hidden_dim, dtype=torch.float64)
        self.blocks = nn.ModuleList(PPGNBlock(hidden_dim) for _ in range(num_layers))

    def forward(self, adj: torch.Tensor) -> torch.Tensor:          # [B, n, n] -> [B, n*n, d]
        x = self.input_proj(adj.unsqueeze(-1))
        for block in self.blocks:
            x = block(x)
        return x.reshape(adj.shape[0], -1, self.hidden_dim)


class GraphClassifier(nn.Module):
    """Encoder, sum pool, two-layer head returning one logit per graph."""

    def __init__(self, encoder: nn.Module, mlp_hidden: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Linear(encoder.hidden_dim, mlp_hidden, dtype=torch.float64),
                                  nn.ReLU(), nn.Linear(mlp_hidden, 1, dtype=torch.float64))

    def forward(self, adj: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(adj).sum(dim=1)).squeeze(-1)


# The three parameter budgets per model used in the paper.
BASELINE_CONFIGS = {
    "gin": [{"hidden_dim": 16, "num_layers": 3, "mlp_hidden": 16},
            {"hidden_dim": 24, "num_layers": 3, "mlp_hidden": 24},
            {"hidden_dim": 32, "num_layers": 3, "mlp_hidden": 32}],
    "ppgn": [{"hidden_dim": 12, "num_layers": 1, "mlp_hidden": 16},
             {"hidden_dim": 16, "num_layers": 1, "mlp_hidden": 16},
             {"hidden_dim": 16, "num_layers": 2, "mlp_hidden": 16}],
}


def build_baseline(name: str, hidden_dim: int, num_layers: int, mlp_hidden: int) -> GraphClassifier:
    enc = {"gin": GIN, "ppgn": PPGN}[name](hidden_dim, num_layers)
    return GraphClassifier(enc, mlp_hidden)
