"""QM9 molecular graphs, the paper's sampling and split, and per-subset features.

Molecules are padded to a fixed atom count and described by an adjacency matrix,
per-atom types, per-bond types, and a node mask. Each j-subset of atoms carries
the iso-type of its induced subgraph together with histograms of the atom and
bond types it contains.

The sampling, collation and split follow the research code that produced the
paper's numbers (src/qgnn/data/qm9.py and scripts/cluster/run_qm9_clean_jsweep.py):
a uniform subset drawn with seed 0, molecules larger than the atom cap truncated
(not dropped), and an 80/10/10 random permutation drawn with the run seed. QM9 is
read through PyTorch Geometric; ``synthetic_molecules`` exercises the package
without the download.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F

NUM_ATOM_TYPES = 5   # H, C, N, O, F: the first five columns of PyG's x
NUM_BOND_TYPES = 4   # single, double, triple, aromatic; 0 = no bond
TARGET_GAP = 4       # PyG QM9 target column 4: HOMO-LUMO gap in eV


_SUBSET_IDX_CACHE: dict = {}


def _subset_indices(n: int, j: int, device) -> torch.Tensor:
    key = (n, j, str(device))
    if key not in _SUBSET_IDX_CACHE:
        _SUBSET_IDX_CACHE[key] = torch.tensor(
            list(combinations(range(n), j)), dtype=torch.long, device=device
        )
    return _SUBSET_IDX_CACHE[key]


def molecular_features(adj, atom_types, bond_types, node_mask, n: int, j: int):
    """Per-subset iso-type features and a validity mask.

    Each of the C(n, j) subsets carries ``[slot0, sorted internal degrees (j),
    atom-type histogram, bond-type histogram]``. slot0 is the full-graph degree at
    j = 1 and the internal edge count at j >= 2; a single atom induces no edges, so
    an edge count at j = 1 would leave every structural slot zero.

    ``valid`` is one where all atoms of the subset are real and, at j >= 2, the
    induced subgraph has an internal edge. Invalid rows are zeroed.
    """
    subset_idx = _subset_indices(n, j, adj.device)
    m = subset_idx.shape[0]
    row_idx = subset_idx.unsqueeze(-1).expand(m, j, j)
    col_idx = subset_idx.unsqueeze(-2).expand(m, j, j)

    sub_adj = adj[:, row_idx, col_idx]                          # [B, m, j, j]
    int_edges = sub_adj.sum(dim=(-2, -1)) / 2.0                 # [B, m]
    if j == 1:
        slot0 = adj.sum(dim=-1)                                 # full-graph degree [B, n]
        sorted_degs = slot0.unsqueeze(-1)                       # [B, m, 1]
    else:
        slot0 = int_edges
        sorted_degs, _ = sub_adj.sum(dim=-1).sort(dim=-1)       # [B, m, j]

    atom_hist = (
        F.one_hot(atom_types[:, subset_idx], num_classes=NUM_ATOM_TYPES)
        .sum(dim=2)
        .to(adj.dtype)
    )
    bond_hist = (
        F.one_hot(bond_types[:, row_idx, col_idx].long(), num_classes=NUM_BOND_TYPES + 1)[..., 1:]
        .sum(dim=(2, 3))
        .to(adj.dtype)
        / 2.0
    )

    feats = torch.cat(
        [slot0.unsqueeze(-1), sorted_degs.to(adj.dtype), atom_hist, bond_hist], dim=-1
    )
    valid = node_mask[:, subset_idx].bool().all(dim=-1)
    if j >= 2:
        valid = valid & (int_edges > 0)
    return feats * valid.unsqueeze(-1).to(feats.dtype), valid


def subset_indices(n_total: int, n_subset: int, seed: int = 0) -> np.ndarray:
    """Sorted indices of a uniform subset of ``n_subset`` molecules out of ``n_total``."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(n_total, size=min(n_subset, n_total), replace=False)
    idx.sort()
    return idx


def load_qm9(root: str, n_subset: int, max_nodes_cap: int, seed: int = 0):
    """The paper's QM9 sample: ``(molecules, max_nodes)``.

    ``molecules`` is the PyG dataset restricted to ``subset_indices``; ``max_nodes``
    is the largest molecule in it, capped at ``max_nodes_cap``. Requires
    ``torch_geometric``; QM9 is downloaded to ``root`` on first use.
    """
    from torch_geometric.datasets import QM9

    full = QM9(root=root)
    molecules = full[subset_indices(len(full), n_subset, seed).tolist()]
    largest = max(int(g.num_nodes) for g in molecules)
    return molecules, min(largest, max_nodes_cap)


def collate(molecules, max_nodes: int, target: int = TARGET_GAP):
    """PyG molecules -> dense tensors ``(adj, atom_types, bond_types, node_mask, y)``.

    Atoms beyond the first ``max_nodes`` are dropped together with their bonds.
    PyG lists the hydrogens after the heavy atoms (in all but 417 molecules), and
    in the paper's two samples the truncation removes hydrogens only.
    """
    B, N = len(molecules), max_nodes
    adj = torch.zeros(B, N, N, dtype=torch.float64)
    atom_types = torch.zeros(B, N, dtype=torch.long)
    bond_types = torch.zeros(B, N, N, dtype=torch.long)
    node_mask = torch.zeros(B, N, dtype=torch.bool)
    y = torch.zeros(B, dtype=torch.float64)
    for i, data in enumerate(molecules):
        n = min(int(data.num_nodes), N)
        atom_types[i, :n] = data.x[:n, :NUM_ATOM_TYPES].argmax(dim=-1).long()
        src, dst = data.edge_index
        keep = (src < n) & (dst < n)
        s, d = src[keep], dst[keep]
        adj[i, s, d] = 1.0
        bond_types[i, s, d] = data.edge_attr[keep].argmax(dim=-1).long() + 1
        node_mask[i, :n] = True
        y[i] = float(data.y[0, target])
    return adj, atom_types, bond_types, node_mask, y


def split_indices(n_total: int, seed: int) -> dict:
    """80/10/10 train/val/test split, a random permutation drawn with ``seed``."""
    perm = np.random.RandomState(seed).permutation(n_total)
    n_tr, n_va = int(0.8 * n_total), int(0.1 * n_total)
    return {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}


def synthetic_molecules(n_max: int, n_samples: int, seed: int = 0):
    """Random connected molecular graphs with a smooth synthetic target."""
    rng = np.random.default_rng(seed)
    adj = torch.zeros(n_samples, n_max, n_max, dtype=torch.float64)
    atom_types = torch.zeros(n_samples, n_max, dtype=torch.long)
    bond_types = torch.zeros(n_samples, n_max, n_max, dtype=torch.long)
    node_mask = torch.zeros(n_samples, n_max, dtype=torch.bool)
    targets = torch.zeros(n_samples, dtype=torch.float64)
    for i in range(n_samples):
        n = int(rng.integers(max(3, n_max - 4), n_max + 1))
        node_mask[i, :n] = True
        atom_types[i, :n] = torch.tensor(rng.integers(0, NUM_ATOM_TYPES, n))
        order = rng.permutation(n)
        for a, b in zip(order[:-1], order[1:], strict=True):
            bt = int(rng.integers(1, NUM_BOND_TYPES + 1))
            adj[i, a, b] = adj[i, b, a] = 1.0
            bond_types[i, a, b] = bond_types[i, b, a] = bt
        targets[i] = atom_types[i, :n].double().mean() + adj[i].sum() / n
    return adj, atom_types, bond_types, node_mask, targets
