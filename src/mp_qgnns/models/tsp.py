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

Options used outside the benchmark runs. ``equivariant=True`` removes the three
label-dependent parts: no node cascade, a final pyramid on the embedding wires
only, and symmetric edge features. The model is then permutation equivariant
(Fig. 3). ``adjacency="fixed"`` applies the edge gates in label order instead
of the canonical order (the fixed-order arm of Fig. 3). The gradient-variance
runs (Fig. 4a) vary (D, k) and switch off the edge mixing, both batch norms,
the layer norm and the scaling. ``ansatz="ehrlich"`` replaces each compound
pyramid by an RBS chain along the Ehrlich order (Supplementary Table 12).
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
import torch
import torch.nn as nn

from ..core.adjacency import EquivariantAdjacencyLayer
from ..core.compound import CompoundPyramidLayer



def ehrlich_basis(D: int, k: int) -> tuple[str, ...]:
    """The weight-k strings on D qubits in Ehrlich Gray-code order (arXiv:2405.20408).

    Character p is qubit p. Consecutive strings differ by one swap, so loader
    gate g mixes states g and g + 1. A port of the producer's ehrlich_algorithm.
    """
    def tail(bits):
        """Positions of the final run of equal bits."""
        run = {D - 1}
        for i in range(D - 2, -1, -1):
            if bits[i] != bits[-1]:
                break
            run.add(i)
        return run

    bits = [1] * k + [0] * (D - k)
    markers = set(range(D)) - tail(bits)
    out = [bits]
    for _ in range(comb(D, k) - 1):
        m = max(markers)
        ones = [i for i in range(m + 1, D) if bits[i]]
        new = list(bits)
        if bits[m] == 0 and ones:
            new[m], new[ones[0]] = 1, 0
        else:
            stop = ones[0] if ones else D
            new[m], new[max(i for i in range(m + 1, stop) if not bits[i])] = 0, 1
        markers = (markers - {m}) | (set(range(m + 1, D)) - tail(new))
        bits = new
        out.append(bits)
    return tuple("".join(map(str, b[::-1])) for b in out)


D, K = 6, 3
EMBEDDING_BASIS = ehrlich_basis(D, K)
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


@lru_cache(maxsize=None)
def _sector(n_cities: int, D: int, k: int):
    """Basis and index tables of the weight-(k + 1) sector on n + D wires, built once per size."""
    wires = n_cities + D
    basis = np.array(sorted(sum(1 << (wires - 1 - w) for w in s)
                            for s in combinations(range(wires), 1 + k)), dtype=np.int64)
    block = [[(1 << (wires - 1 - c)) | int(e, 2) for e in ehrlich_basis(D, k)]
             for c in range(n_cities)]
    # Gate (p, p + 1) mixes |..01..> (index i) with |..10..> (index j).
    pair_i, pair_j = [], []
    for p in range(wires - 1):
        lo = wires - 2 - p
        i = np.flatnonzero(((basis >> (lo + 1)) & 1 == 0) & ((basis >> lo) & 1 == 1))
        pair_i.append(i)
        pair_j.append(np.searchsorted(basis, basis[i] ^ (3 << lo)))
    return basis, np.searchsorted(basis, block), np.stack(pair_i), np.stack(pair_j)


class FinalPyramid(nn.Module):
    """Nearest-neighbour RBS pyramid on all n + D qubits, in the weight-(k + 1) sector.

    The sector holds every weight-(k + 1) bitstring on the n + D wires in
    increasing integer order (wire 0 is the most significant bit). The input and
    output are the block with one city wire set. Angles are grouped by the wires
    a gate joins: ``a`` two city wires, ``b`` two embedding wires, ``c`` one of
    each. With ``embedding_only`` the pyramid keeps only the ``b`` gates, in
    order, with their angles in one tensor; it then acts the same way on every
    city and commutes with relabelling.
    """

    def __init__(self, n_cities: int, init_std: float, D: int = D, k: int = K,
                 embedding_only: bool = False):
        super().__init__()
        wires = n_cities + D
        basis, block, pair_i, pair_j = _sector(n_cities, D, k)
        self.dim = len(basis)
        self.register_buffer("basis", torch.from_numpy(basis), persistent=False)
        self.register_buffer("block", torch.from_numpy(block), persistent=False)
        self.register_buffer("pair_i", torch.from_numpy(pair_i), persistent=False)
        self.register_buffer("pair_j", torch.from_numpy(pair_j), persistent=False)

        self.gates, count = [], {"a": 0, "b": 0, "c": 0}
        for top in range(1, wires):
            for p in range(top - 1, -1, -1):
                group = "a" if p < n_cities - 1 else "b" if p >= n_cities else "c"
                if group == "b" or not embedding_only:
                    self.gates.append((p, group, count[group]))
                    count[group] += 1
        self.embedding_only = embedding_only
        if embedding_only:
            self.angles = nn.Parameter(torch.randn(count["b"]) * init_std)
        else:
            self.angles_a = nn.Parameter(torch.randn(count["a"]) * init_std)
            self.angles_b = nn.Parameter(torch.randn(count["b"]) * init_std)
            self.angles_c = nn.Parameter(torch.randn(count["c"]) * init_std)

    def sector(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, n, C(D, k)] -> the evolved state [B, dim] on the whole sector (``basis`` order)."""
        B = x.shape[0]
        flat = self.block.view(-1)
        psi = x.new_zeros(B, self.dim).scatter(1, flat.expand(B, -1), x.reshape(B, -1))
        if self.embedding_only:
            angles = {"b": self.angles}
        else:
            angles = {"a": self.angles_a, "b": self.angles_b, "c": self.angles_c}
        for p, group, idx in self.gates:
            psi = rbs(psi, self.pair_i[p], self.pair_j[p], angles[group][idx], dim=1)
        return psi

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, n, C(D, k)] -> amplitudes of the evolved state on the same block."""
        return self.sector(x)[:, self.block.view(-1)].view(x.shape[0], *self.block.shape)


class EhrlichLayer(nn.Module):
    """Trainable RBS chain on the weight-k subspace: gate g mixes Ehrlich states g and g + 1.

    One angle per consecutive pair, C(D, k) - 1 in all. Consecutive states differ
    by one swap, so each gate is a Givens rotation controlled on the other
    occupied qubits; the chain generates so(C(D, k)). The producer's HWKLayer.
    """

    def __init__(self, D: int, k: int, init_std: float):
        super().__init__()
        self.angles = nn.Parameter(torch.randn(comb(D, k) - 1) * init_std)
        self.register_buffer("_index", torch.arange(comb(D, k)), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ix, dim = self._index, x.dim() - 1
        for g in range(len(self.angles)):
            x = rbs(x, ix[g:g + 1], ix[g + 1:g + 2], self.angles[g], dim)
        return x


EVOLUTION = {"pyramid": CompoundPyramidLayer, "ehrlich": EhrlichLayer}


class PostQuantumScaling(nn.Module):
    """Learnable per-dimension scale and shift of the amplitudes."""

    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.shift = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.shift


class ReadoutHead(nn.Module):
    """Edge logits from city pairs (i < j).

    The features are [a, b, a - b, a * b], which depend on which city is first,
    or with ``symmetric`` [a + b, |a - b|, a * b], which do not.
    """

    def __init__(self, emb_dim: int, hidden: int, symmetric: bool = False,
                 batch_norm: bool = True):
        super().__init__()
        self.symmetric = symmetric
        self.linear1 = nn.Linear((3 if symmetric else 4) * emb_dim, hidden)
        if batch_norm:
            self.bn = nn.BatchNorm1d(hidden, track_running_stats=False)
        else:
            self.bn = None
        self.linear2 = nn.Linear(hidden, 1)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        B, N, _ = nodes.shape
        iu = torch.triu_indices(N, N, offset=1, device=nodes.device)
        a, b = nodes[:, iu[0]], nodes[:, iu[1]]
        feats = [a + b, (a - b).abs(), a * b] if self.symmetric else [a, b, a - b, a * b]
        h = self.linear1(torch.cat(feats, dim=-1))
        if self.bn is not None:
            h = self.bn(h.reshape(-1, h.shape[-1])).reshape(h.shape)
        scores = self.linear2(torch.relu(h)).squeeze(-1)
        logits = torch.zeros(B, N, N, device=nodes.device, dtype=nodes.dtype)
        logits[:, iu[0], iu[1]] = scores
        logits[:, iu[1], iu[0]] = scores
        return logits


class FixedOrderAdjacency(EquivariantAdjacencyLayer):
    """The edge mixing with its gates in label order (i < j), oriented by label.

    Relabelling the cities changes the gate order, so the layer is not
    equivariant. It has the same parameters as the canonical layer.
    """

    def orient_and_sort_edges(self, coords: torch.Tensor):
        B = coords.shape[0]
        return self.edge_pairs[:, 0].expand(B, -1), self.edge_pairs[:, 1].expand(B, -1)


ADJACENCY = {"canonical": EquivariantAdjacencyLayer, "fixed": FixedOrderAdjacency}


class TSPQGNN(nn.Module):
    """coords [B, n, 2] -> edge logits [B, n, n], diagonal set to -1e9.

    Both batch norms use batch statistics in training and evaluation alike, so an
    instance's logits depend on the rest of its batch. ``adjacency`` is
    "canonical", "fixed" or None (no edge mixing); see the module docstring for
    ``equivariant``.
    """

    def __init__(self, n_cities: int, num_layers: int, num_pyramids: int,
                 readout_hidden: int, init_std: float, *, D: int = D, k: int = K,
                 adjacency: str | None = "canonical", batch_norm: bool = True,
                 layer_norm: bool = True, post_scaling: bool = True,
                 equivariant: bool = False, ansatz: str = "pyramid"):
        super().__init__()
        if equivariant and adjacency != "canonical":
            raise ValueError("an equivariant model needs the canonical edge order")
        self.n_cities, self.equivariant = n_cities, equivariant
        self.D, self.k, self.emb = D, k, comb(D, k)
        self.embed_layers = nn.ModuleList(nn.Linear(2, self.emb) for _ in range(num_layers))
        if batch_norm:
            self.embed_norm = nn.BatchNorm1d(self.emb, track_running_stats=False)
        else:
            self.embed_norm = None
        self.adjacency = ADJACENCY[adjacency](n_cities, 16) if adjacency else None
        self.trainable_layers = nn.ModuleList(
            nn.ModuleList(EVOLUTION[ansatz](D, k, init_std) for _ in range(num_pyramids))
            for _ in range(num_layers)
        )
        self.final_pyramid = FinalPyramid(n_cities, init_std, D, k, embedding_only=equivariant)
        self.readout = ReadoutHead(self.emb, readout_hidden, symmetric=equivariant,
                                   batch_norm=batch_norm)
        self.pre_readout_norm = nn.LayerNorm(self.emb) if layer_norm else None
        self.post_quantum_scaling = PostQuantumScaling(self.emb) if post_scaling else None
        self.register_buffer("_index", torch.arange(max(n_cities, self.emb)), persistent=False)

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
        angles = hypersphere_angles(z.view(-1, self.emb)).view(*z.shape[:2], 1, -1)
        return self._cascade(x, angles, dim=2)

    def state(self, coords: torch.Tensor) -> torch.Tensor:
        """The two-register state [B, n, C(D, k)] after the last layer (unit norm per instance)."""
        B, n, _ = coords.shape
        x = None
        for layer, embed in enumerate(self.embed_layers):
            z = embed(coords)
            if self.embed_norm is not None:
                z = self.embed_norm(z.reshape(B * n, self.emb)).reshape(B, n, self.emb)
            if x is None:
                x = torch.zeros(B, n, self.emb, device=coords.device, dtype=coords.dtype)
                x[:, :, 0] = 1.0
                x = self._load(x, z) / np.sqrt(n)
            else:
                if not self.equivariant:
                    uniform = torch.ones(n, device=x.device, dtype=x.dtype) / np.sqrt(n)
                    x = self._cascade(x, hypersphere_angles(uniform), dim=1)
                x = self._load(x, z)
            if self.adjacency is not None:
                x = self.adjacency(x, coords)
            for pyramid in self.trainable_layers[layer]:
                x = pyramid(x)
        return x

    def final_state(self, coords: torch.Tensor) -> torch.Tensor:
        """The sector state [B, dim] after scaling and the final pyramid (``final_pyramid.basis`` order).

        With post-quantum scaling on, it is not normalised.
        """
        x = self.state(coords)
        if self.post_quantum_scaling is not None:
            x = self.post_quantum_scaling(x)
        return self.final_pyramid.sector(x)

    def node_embeddings(self, coords: torch.Tensor) -> torch.Tensor:
        """Normalised city amplitudes [B, n, C(D, k)] after scaling and the final pyramid."""
        x = self.state(coords)
        if self.post_quantum_scaling is not None:
            x = self.post_quantum_scaling(x)
        amp = self.final_pyramid(x)
        return amp / (amp.norm(dim=-1, keepdim=True) + 1e-10)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        n = coords.shape[1]
        nodes = self.node_embeddings(coords)
        if self.pre_readout_norm is not None:
            nodes = self.pre_readout_norm(nodes)
        logits = self.readout(nodes)
        diag = torch.eye(n, device=coords.device, dtype=torch.bool).unsqueeze(0)
        return logits.masked_fill(diag, -1e9)


OPTIONS = ("D", "k", "adjacency", "batch_norm", "layer_norm", "post_scaling", "equivariant",
           "ansatz")


def build_tsp_model(n_cities: int, config: dict) -> TSPQGNN:
    """The model for one entry of ``configs.TSP_CONFIGS``, plus any keys of ``OPTIONS``."""
    return TSPQGNN(n_cities, config["num_layers"], config["num_pyramids"],
                   config["readout_hidden"], config["init_std"],
                   **{key: config[key] for key in OPTIONS if key in config})
