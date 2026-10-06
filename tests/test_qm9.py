"""QM9 model, without the dataset.

Pinned values come from the research model at f099de03 (QM9EquivariantQGNN).
"""
import numpy as np
import pytest
import torch

from mp_qgnns.core.circuits import mixing_unitary
from mp_qgnns.data_io.qm9 import molecular_features, synthetic_molecules
from mp_qgnns.models.qm9 import QM9QGNN
from mp_qgnns.training.qm9 import mae, train

torch.set_default_dtype(torch.float64)
N_MAX = 7
PARAMS = {1: 7039, 2: 7135, 3: 7231}


@pytest.mark.parametrize("n", [18, 20])
def test_parameter_counts(n):
    for j in (1, 2, 3):
        count = sum(p.numel() for p in QM9QGNN(n, j).parameters() if p.requires_grad)
        assert count == PARAMS[j]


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


def test_training_reduces_mae():
    adj, atom, bond, mask, t = synthetic_molecules(N_MAX, 80, seed=0)
    te = synthetic_molecules(N_MAX, 40, seed=1)
    te_inp, te_t = te[:4], te[4]
    torch.manual_seed(0)
    model = QM9QGNN(N_MAX, j=2, num_rounds=2)
    before = mae(model, te_inp, te_t)
    train(model, (adj, atom, bond, mask), t, epochs=300, lr=3e-3)
    assert mae(model, te_inp, te_t) < before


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
