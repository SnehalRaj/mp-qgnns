"""Quantum graph neural network for molecular property regression (QM9).

The model behind the paper's QM9 numbers, ported from the research code
(src/qgnn/models/qm9.py, QM9EquivariantQGNN). Each round mixes the subset axis
by U_r = exp(i*alpha_r*A_J), re-uploads the iso-type features, masks and
renormalises. The mixing is the message-passing step on the Johnson lift and
has the circuit form in ``core.circuits.mixing_unitary`` (tests/test_qm9.py).

Parameter names, buffers and initialisation order match the research code, so a
seed gives the same weights and a research checkpoint loads as it is. The
per-round renormalisation and the validity mask break exact unitarity, as in
the CFI model. Everything runs in float64 / complex128.
"""
from __future__ import annotations

from math import comb

import torch
import torch.nn as nn

from ..core.subsets import johnson_adjacency
from ..data_io.qm9 import NUM_ATOM_TYPES, NUM_BOND_TYPES, molecular_features
from .cfi import SubsetEncoder


class JohnsonMixing(nn.Module):
    """exp(i*alpha*A_J) on the C(n, j) subsets, with one trainable scalar alpha."""

    def __init__(self, n: int, j: int, alpha_init: float):
        super().__init__()
        A = torch.tensor(johnson_adjacency(n, j).toarray(), dtype=torch.float64)
        w, V = torch.linalg.eigh(A)
        self.register_buffer("_w", w)
        self.register_buffer("_V", V)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float64))

    def unitary(self) -> torch.Tensor:
        """U = V diag(exp(i*alpha*w)) V^T, [C(n,j), C(n,j)] complex128."""
        V = self._V.to(torch.complex128)
        return (V * torch.exp(1j * (self.alpha * self._w))) @ V.conj().T


class QM9QGNN(nn.Module):
    """``n`` is the padded atom count; the prediction is invariant under any
    permutation of the n slots, real and padded alike.

    The round-r mixing angles are drawn in float32 from N(0, alpha_init_std^2) by
    a generator seeded at 0, as in the research code, so they depend on neither
    the global seed nor the default dtype.
    """

    def __init__(self, n: int, j: int, D: int = 6, k: int = 3, num_rounds: int = 2,
                 encoder_hidden: int = 32, readout_hidden: int = 32,
                 alpha_init_std: float = 0.3):
        super().__init__()
        self.n, self.j, self.num_rounds = n, j, num_rounds
        emb = comb(D, k)
        feat_dim = 1 + j + NUM_ATOM_TYPES + NUM_BOND_TYPES
        self.embed_dim = (num_rounds + 1) * 2 * emb
        gen = torch.Generator().manual_seed(0)
        self.mixes = nn.ModuleList(
            JohnsonMixing(n, j, float(torch.randn((), generator=gen, dtype=torch.float32)
                                      * alpha_init_std))
            for _ in range(num_rounds)
        )
        self.enc0 = SubsetEncoder(feat_dim, emb, encoder_hidden)
        self.encs = nn.ModuleList(
            SubsetEncoder(feat_dim, emb, encoder_hidden) for _ in range(num_rounds)
        )
        self.head = nn.Sequential(
            nn.Linear(self.embed_dim, readout_hidden, dtype=torch.float64), nn.ReLU(),
            nn.Linear(readout_hidden, 1, dtype=torch.float64),
        )

    def embed(self, adj, atom_types, bond_types, node_mask) -> torch.Tensor:
        feats, valid = molecular_features(
            adj.to(torch.float64), atom_types, bond_types, node_mask, self.n, self.j
        )
        mask_f = valid.unsqueeze(-1).to(torch.float64)
        mask_c = mask_f.to(torch.complex128)

        def pool(z: torch.Tensor) -> torch.Tensor:
            return (torch.cat([z.real, z.imag], dim=-1) * mask_f).sum(dim=1)

        x = (self.enc0(feats) * mask_f).to(torch.complex128)
        pools = [pool(x)]
        for r in range(self.num_rounds):
            x = torch.einsum("pq,bqd->bpd", self.mixes[r].unitary(), x) * mask_c
            x = x + (self.encs[r](feats) * mask_f).to(torch.complex128)
            x = x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-12)
            x = x * mask_c
            pools.append(pool(x))
        return torch.cat(pools, dim=-1)                # [B, embed_dim] float64

    def forward(self, adj, atom_types, bond_types, node_mask) -> torch.Tensor:
        """Dense molecule tensors -> prediction [B]."""
        return self.head(self.embed(adj, atom_types, bond_types, node_mask)).squeeze(-1)
