"""QM9 model, sampling, split and training loop, without the dataset.

Pinned values come from the research code at f099de03 (QM9EquivariantQGNN and
run_pair in scripts/cluster/run_qm9_clean_jsweep.py).
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mp_qgnns.configs import QM9_CONFIGS, QM9_PROTOCOL
from mp_qgnns.core.circuits import mixing_unitary
from mp_qgnns.data_io.qm9 import (
    collate,
    molecular_features,
    split_indices,
    subset_indices,
    synthetic_molecules,
)
from mp_qgnns.models.qm9 import QM9QGNN
from mp_qgnns.training.qm9 import mae, train

N_MAX = 7


def as_pyg(adj, atom_types, bond_types, node_mask, y):
    """Dense molecules -> objects with the fields of PyG's QM9 that ``collate`` reads."""
    mols = []
    for i in range(len(y)):
        n = int(node_mask[i].sum())
        s, d = adj[i, :n, :n].nonzero(as_tuple=True)
        x = torch.zeros(n, 11, dtype=torch.float32)
        x[torch.arange(n), atom_types[i, :n]] = 1
        edge_attr = torch.zeros(len(s), 4, dtype=torch.float32)
        edge_attr[torch.arange(len(s)), bond_types[i, s, d] - 1] = 1
        target = torch.zeros(1, 19, dtype=torch.float32)
        target[0, 4] = float(y[i])
        mols.append(SimpleNamespace(num_nodes=n, x=x, edge_index=torch.stack([s, d]),
                                    edge_attr=edge_attr, y=target))
    return mols


@pytest.mark.parametrize("n", [18, 20])
def test_parameter_counts(n):
    for j in (1, 2, 3):
        count = sum(p.numel() for p in QM9QGNN(n, j).parameters() if p.requires_grad)
        assert count == QM9_CONFIGS["full"]["paper"]["params"][j]


@pytest.mark.parametrize("j,expected", [
    (1, [-0.36898876564722694, -0.4583226449168242, -0.4271601846911075, -0.5560427679332293]),
    (2, [0.6899695136614208, 0.5339045313700244, 0.7173872708498852, 0.5840654310095997]),
    (3, [4.400621556635714, 2.2518644850857874, 2.848546459642512, 1.6645524919052352]),
])
def test_forward_matches_research_model(j, expected):
    adj, atom, bond, mask, _ = synthetic_molecules(20, 4, seed=0)
    torch.manual_seed(0)
    out = QM9QGNN(20, j)(adj, atom, bond, mask)
    assert np.allclose(out.detach().numpy(), expected, rtol=0, atol=1e-12)


def test_subset_and_split_are_deterministic():
    assert subset_indices(130831, 3000, seed=0)[:5].tolist() == [24, 28, 39, 88, 246]
    full = subset_indices(130831, 130000, seed=0)
    assert len(np.unique(full)) == 130000 and np.all(np.diff(full) > 0)
    s = split_indices(3000, seed=42)
    assert [len(s[k]) for k in ("train", "val", "test")] == [2400, 300, 300]
    assert s["train"][:5].tolist() == [1801, 1190, 1817, 251, 2505]
    assert s["test"][:3].tolist() == [1158, 1415, 2713]
    assert sorted(np.concatenate(list(s.values()))) == list(range(3000))
    assert all(np.array_equal(s[k], split_indices(3000, seed=42)[k]) for k in s)


def test_collate_truncates_to_the_cap():
    adj, atom, bond, mask, y = synthetic_molecules(9, 3, seed=2)
    mols = as_pyg(adj, atom, bond, mask, y)
    A, at, bt, nm, t = collate(mols, 6)
    for i, m in enumerate(mols):
        n = min(m.num_nodes, 6)
        assert nm[i].sum() == n
        assert torch.equal(A[i], adj[i, :6, :6])
        assert torch.equal(bt[i], bond[i, :6, :6])
        assert torch.equal(at[i, :n], atom[i, :n])
    assert torch.equal(t, y.float().double())


def test_training_matches_research_driver():
    """Two epochs of run_pair on 120 synthetic molecules at j = 2, seed 42."""
    mols = as_pyg(*synthetic_molecules(8, 120, seed=1))
    tensors = collate(mols, 8)
    cfg = {**{k: QM9_PROTOCOL[k] for k in ("lr", "weight_decay", "eta_min", "batch_size")},
           "epochs": 2}
    torch.manual_seed(42)
    np.random.seed(42)
    idx = split_indices(len(mols), 42)
    data = {k: tuple(t[torch.as_tensor(i)] for t in tensors) for k, i in idx.items()}
    model = QM9QGNN(8, 2)
    res = train(model, data["train"], data["val"], cfg, log=lambda *a: None)
    losses = [h["train_loss"] for h in res["history"]]
    n_tr = len(idx["train"])
    expected = [(0.8155296629905215 * 64 + 0.8199616957023157 * (n_tr - 64)) / n_tr,
                (0.7892564734900636 * 64 + 0.7810917664799647 * (n_tr - 64)) / n_tr]
    assert np.allclose(losses, expected, rtol=0, atol=1e-12)
    assert res["best_epoch"] == 1 and abs(res["val_mae"] - 0.45254) < 1e-5
    test = mae(model, data["test"], res["target_mean"], res["target_std"], 64)
    assert abs(test - 0.51604) < 1e-5


def test_permutation_invariance():
    adj, atom, bond, mask, _ = synthetic_molecules(N_MAX, 1, seed=0)
    torch.manual_seed(0)
    model = QM9QGNN(N_MAX, j=2).eval()
    base = model(adj, atom, bond, mask).item()
    n_real = int(mask[0].sum())
    rng = np.random.default_rng(1)
    for _ in range(10):
        p = np.arange(N_MAX)
        p[:n_real] = rng.permutation(n_real)
        out = model(adj[:, p][:, :, p], atom[:, p], bond[:, p][:, :, p], mask[:, p]).item()
        assert abs(out - base) < 1e-9


@pytest.mark.parametrize("j", [1, 2, 3])
def test_mixing_matches_pennylane_circuit(j):
    """Subset mixing equals exp(i*alpha*H) on the weight-j block."""
    mix = QM9QGNN(N_MAX, j=j).mixes[0]
    U = mix.unitary().detach().numpy()
    assert np.abs(U - mixing_unitary(N_MAX, j, mix.alpha.item())).max() < 1e-10


def test_j1_features_carry_graph_structure():
    """At j = 1 the structural slot is the full-graph degree, not an edge count."""
    adj, atom, bond, mask, _ = synthetic_molecules(N_MAX, 2, seed=0)
    feats, _ = molecular_features(adj, atom, bond, mask, N_MAX, 1)
    degrees = (adj.sum(dim=-1) * mask)[0]
    assert feats[..., :2].abs().sum() > 0
    assert torch.allclose(feats[0, :, 0], degrees)


def test_subsets_exchange_information():
    """Mixing moves amplitude between subsets: guards against a per-subset encoder."""
    U = QM9QGNN(N_MAX, j=2).mixes[0].unitary()
    assert U[1:, 0].abs().max().item() > 1e-6
