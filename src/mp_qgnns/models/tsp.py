"""The quantum graph neural network behind the paper's TSP numbers.

Two registers. The node register is the unary subspace of n qubits, one basis
state per city. The embedding register is the weight-3 subspace of 6 qubits,
whose 20 states are kept in Ehrlich Gray-code order. A state is X[B, n, 20].

Each layer loads the coordinates into the embedding register, mixes the node
register along the graph edges (``core.adjacency``), and evolves the embedding
register with compound pyramids (``core.compound``). The second and later loads
first apply a fixed RBS cascade to the node register. A final RBS pyramid over
all n + 6 qubits couples the registers, and an MLP reads ordered pairs of city
amplitudes.

Three parts of the model depend on the city labels: the fixed node cascade, the
final pyramid over labelled wires, and the ordered edge features. The model is
therefore not permutation equivariant (experiments/check_equivariance.py
measures the gap). Post-quantum scaling is an affine map on the amplitudes and
has no circuit form. Parameter names, initialisation order and arithmetic follow
the producer code, so a seed gives the same weights and a producer checkpoint
loads as it is.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch
import torch.nn as nn

from ..core.adjacency import EquivariantAdjacencyLayer
from ..core.compound import CompoundPyramidLayer

D, K = 6, 3
# The weight-3 strings on 6 qubits in Ehrlich order (character p is qubit p).
# Consecutive strings differ by one swap, so loader gate g mixes states g and g + 1.
EMBEDDING_BASIS = (
    "000111", "100011", "010011", "001011", "001101", "100101", "010101",
    "011001", "101001", "110001", "111000", "110100", "101100", "011100",
    "011010", "101010", "110010", "100110", "010110", "001110",
)
EMB = len(EMBEDDING_BASIS)


def rbs(x: torch.Tensor, i: torch.Tensor, j: torch.Tensor, theta: torch.Tensor,
        dim: int) -> torch.Tensor:
    """RBS gate on the index sets i, j of ``dim``.

    (x_i, x_j) -> (c x_i - s x_j, s x_i + c x_j) with c, s = cos, sin(theta / 2).
    """
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    xi, xj = x.index_select(dim, i), x.index_select(dim, j)
    return x.index_copy(dim, i, c * xi - s * xj).index_copy(dim, j, s * xi + c * xj)


def hypersphere_angles(v: torch.Tensor) -> torch.Tensor:
    """Angles [..., d - 1] of the RBS cascade that loads each row of v [..., d]."""
    d = v.shape[-1]
    out = [torch.atan2(torch.norm(v[..., k + 1:], dim=-1), v[..., k]) for k in range(d - 2)]
    out.append(torch.atan2(v[..., -1], v[..., -2]))
    return torch.stack(out, dim=-1)


class FinalPyramid(nn.Module):
    """Nearest-neighbour RBS pyramid on all n + 6 qubits, in the weight-4 sector.

    The sector holds every weight-4 bitstring on the n + 6 wires in increasing
    integer order (wire 0 is the most significant bit). The input and output are
    the block with one city wire set. Angles are grouped by the wires a gate
    joins: ``a`` two city wires, ``b`` two embedding wires, ``c`` one of each.
    """

    def __init__(self, n_cities: int, init_std: float):
        super().__init__()
        wires = n_cities + D
        basis = np.array(sorted(sum(1 << (wires - 1 - w) for w in s)
                                for s in combinations(range(wires), 1 + K)), dtype=np.int64)
        self.dim = len(basis)
        block = [[(1 << (wires - 1 - c)) | int(e, 2) for e in EMBEDDING_BASIS]
                 for c in range(n_cities)]
        self.register_buffer("block", torch.from_numpy(np.searchsorted(basis, block)),
                             persistent=False)

        # Gate (p, p + 1) mixes |..01..> (index i) with |..10..> (index j).
        pair_i, pair_j = [], []
        for p in range(wires - 1):
            lo = wires - 2 - p
            i = np.flatnonzero(((basis >> (lo + 1)) & 1 == 0) & ((basis >> lo) & 1 == 1))
            pair_i.append(i)
            pair_j.append(np.searchsorted(basis, basis[i] ^ (3 << lo)))
        self.register_buffer("pair_i", torch.from_numpy(np.stack(pair_i)), persistent=False)
        self.register_buffer("pair_j", torch.from_numpy(np.stack(pair_j)), persistent=False)

        self.gates, count = [], {"a": 0, "b": 0, "c": 0}
        for top in range(1, wires):
            for p in range(top - 1, -1, -1):
                group = "a" if p < n_cities - 1 else "b" if p >= n_cities else "c"
                self.gates.append((p, group, count[group]))
                count[group] += 1
        self.angles_a = nn.Parameter(torch.randn(count["a"]) * init_std)
        self.angles_b = nn.Parameter(torch.randn(count["b"]) * init_std)
        self.angles_c = nn.Parameter(torch.randn(count["c"]) * init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, n, 20] -> amplitudes [B, n, 20] of the evolved state on the same block."""
        B = x.shape[0]
        flat = self.block.view(-1)
        psi = x.new_zeros(B, self.dim).scatter(1, flat.expand(B, -1), x.reshape(B, -1))
        angles = {"a": self.angles_a, "b": self.angles_b, "c": self.angles_c}
        for p, group, idx in self.gates:
            psi = rbs(psi, self.pair_i[p], self.pair_j[p], angles[group][idx], dim=1)
        return psi[:, flat].view(B, *self.block.shape)


class PostQuantumScaling(nn.Module):
    """Learnable per-dimension scale and shift of the amplitudes."""

    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.shift = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.shift


class ReadoutHead(nn.Module):
    """Edge logits from ordered city pairs (i < j) with features [a, b, a - b, a * b]."""

    def __init__(self, emb_dim: int, hidden: int):
        super().__init__()
        self.linear1 = nn.Linear(4 * emb_dim, hidden)
        self.bn = nn.BatchNorm1d(hidden, track_running_stats=False)
        self.linear2 = nn.Linear(hidden, 1)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        B, N, _ = nodes.shape
        iu = torch.triu_indices(N, N, offset=1, device=nodes.device)
        a, b = nodes[:, iu[0]], nodes[:, iu[1]]
        h = self.linear1(torch.cat([a, b, a - b, a * b], dim=-1))
        h = self.bn(h.reshape(-1, h.shape[-1])).reshape(h.shape)
        scores = self.linear2(torch.relu(h)).squeeze(-1)
        logits = torch.zeros(B, N, N, device=nodes.device, dtype=nodes.dtype)
        logits[:, iu[0], iu[1]] = scores
        logits[:, iu[1], iu[0]] = scores
        return logits


class TSPQGNN(nn.Module):
    """coords [B, n, 2] -> edge logits [B, n, n], diagonal set to -1e9.

    Both batch norms use batch statistics in training and evaluation alike, so an
    instance's logits depend on the rest of its batch.
    """

    def __init__(self, n_cities: int, num_layers: int, num_pyramids: int,
                 readout_hidden: int, init_std: float):
        super().__init__()
        self.n_cities = n_cities
        self.embed_layers = nn.ModuleList(nn.Linear(2, EMB) for _ in range(num_layers))
        self.embed_norm = nn.BatchNorm1d(EMB, track_running_stats=False)
        self.adjacency = EquivariantAdjacencyLayer(n_cities, 16)
        self.trainable_layers = nn.ModuleList(
            nn.ModuleList(CompoundPyramidLayer(D, K, init_std) for _ in range(num_pyramids))
            for _ in range(num_layers)
        )
        self.final_pyramid = FinalPyramid(n_cities, init_std)
        self.readout = ReadoutHead(EMB, readout_hidden)
        self.pre_readout_norm = nn.LayerNorm(EMB)
        self.post_quantum_scaling = PostQuantumScaling(EMB)
        self.register_buffer("_index", torch.arange(max(n_cities, EMB)), persistent=False)

    def _cascade(self, x: torch.Tensor, angles: torch.Tensor, dim: int) -> torch.Tensor:
        """RBS gate g on indices (g, g + 1) of ``dim`` with angle angles[..., g]."""
        ix = self._index
        for g in range(angles.shape[-1]):
            x = rbs(x, ix[g:g + 1], ix[g + 1:g + 2], angles[..., g], dim)
        return x

    def _load(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Apply each city's loader cascade, set by its embedding z [B, n, 20], to its row of x."""
        z = torch.where(z.abs() < 1e-10, torch.tensor(1e-10, device=z.device, dtype=z.dtype), z)
        z = z / (torch.norm(z, dim=-1, keepdim=True) + 1e-10)
        angles = hypersphere_angles(z.view(-1, EMB)).view(*z.shape[:2], 1, -1)
        return self._cascade(x, angles, dim=2)

    def state(self, coords: torch.Tensor) -> torch.Tensor:
        """The two-register state [B, n, 20] after the last layer (unit norm per instance)."""
        B, n, _ = coords.shape
        x = None
        for layer, embed in enumerate(self.embed_layers):
            z = self.embed_norm(embed(coords).reshape(B * n, EMB)).reshape(B, n, EMB)
            if x is None:
                x = torch.zeros(B, n, EMB, device=coords.device, dtype=coords.dtype)
                x[:, :, 0] = 1.0
                x = self._load(x, z) / np.sqrt(n)
            else:
                uniform = torch.ones(n, device=x.device, dtype=x.dtype) / np.sqrt(n)
                x = self._cascade(x, hypersphere_angles(uniform), dim=1)
                x = self._load(x, z)
            x = self.adjacency(x, coords)
            for pyramid in self.trainable_layers[layer]:
                x = pyramid(x)
        return x

    def node_embeddings(self, coords: torch.Tensor) -> torch.Tensor:
        """Normalised city amplitudes [B, n, 20] after scaling and the final pyramid."""
        amp = self.final_pyramid(self.post_quantum_scaling(self.state(coords)))
        return amp / (amp.norm(dim=-1, keepdim=True) + 1e-10)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        n = coords.shape[1]
        logits = self.readout(self.pre_readout_norm(self.node_embeddings(coords)))
        diag = torch.eye(n, device=coords.device, dtype=torch.bool).unsqueeze(0)
        return logits.masked_fill(diag, -1e9)


def build_tsp_model(n_cities: int, config: dict) -> TSPQGNN:
    """The paper's model for one entry of ``configs.TSP_CONFIGS``."""
    return TSPQGNN(n_cities, config["num_layers"], config["num_pyramids"],
                   config["readout_hidden"], config["init_std"])
