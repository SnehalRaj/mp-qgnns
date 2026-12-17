from itertools import combinations, permutations

import numpy as np
import pennylane as qml
import pytest
import torch

from mp_qgnns.configs import EQUIVARIANCE_ARMS, TSP_CONFIGS
from mp_qgnns.core.adjacency import EquivariantAdjacencyLayer
from mp_qgnns.core.circuits import tsp_adjacency_unitary
from mp_qgnns.models.tsp import EMBEDDING_BASIS, FinalPyramid, build_tsp_model, ehrlich_basis
from mp_qgnns.training.tsp import beam_search

COORDS = torch.tensor([[[0.10, 0.20], [0.80, 0.30], [0.45, 0.90], [0.25, 0.65], [0.70, 0.75]],
                       [[0.05, 0.95], [0.60, 0.10], [0.35, 0.40], [0.90, 0.85], [0.15, 0.55]]])


@pytest.mark.parametrize("n", sorted(TSP_CONFIGS))
def test_parameter_count_matches_paper(n):
    model = build_tsp_model(n, TSP_CONFIGS[n])
    assert sum(p.numel() for p in model.parameters()) == TSP_CONFIGS[n]["paper"]["params"]


def test_forward_matches_producer():
    """TSP-5 logits at seed 0, from the TSP model of the authors' research code.

    The port reproduced them bit for bit in float32; the tolerance covers platforms.
    """
    torch.manual_seed(0)
    model = build_tsp_model(5, TSP_CONFIGS[5]).eval()
    with torch.no_grad():
        logits = model(COORDS)
    iu = torch.triu_indices(5, 5, offset=1)
    expected = torch.tensor([
        [-0.407144, 1.191505, 0.054783, -0.385424, 0.949748,
         0.316099, 0.046238, -0.588043, -0.932707, -0.132171],
        [0.064908, 0.222027, 0.228955, 0.186905, 0.020948,
         -0.050439, 0.027297, -0.514138, -0.427784, 0.075528],
    ])
    assert torch.allclose(logits[:, iu[0], iu[1]], expected, atol=1e-5)
    assert torch.equal(logits, logits.transpose(1, 2))
    assert (logits.diagonal(dim1=1, dim2=2) == -1e9).all()


def test_state_stays_normalised():
    """Loads, reloads, edge mixing and compound pyramids are all orthogonal."""
    torch.manual_seed(1)
    model = build_tsp_model(5, TSP_CONFIGS[5])
    coords = torch.rand(6, 5, 2, dtype=torch.float64)
    norms = model.double().state(coords).pow(2).sum(dim=(1, 2))
    assert torch.allclose(norms, torch.ones(6, dtype=torch.float64), atol=1e-12)


def test_embedding_basis_is_the_producer_order():
    assert EMBEDDING_BASIS == (
        "000111", "100011", "010011", "001011", "001101", "100101", "010101",
        "011001", "101001", "110001", "111000", "110100", "101100", "011100",
        "011010", "101010", "110010", "100110", "010110", "001110",
    )


@pytest.mark.parametrize("D, k", [(4, 2), (6, 3), (8, 4), (10, 5)])
def test_embedding_basis_is_a_gray_code(D, k):
    """All C(D, k) weight-k strings, starting at 0..01..1, consecutive ones one swap apart."""
    basis = ehrlich_basis(D, k)
    assert sorted(basis) == sorted(
        "".join("1" if q in s else "0" for q in range(D)) for s in combinations(range(D), k))
    assert int(basis[0], 2) == (1 << k) - 1
    for a, b in zip(basis, basis[1:]):
        assert sum(x != y for x, y in zip(a, b)) == 2


def test_final_pyramid_matches_pennylane_circuit():
    """The final pyramid equals its SingleExcitation circuit on 2 + 6 wires, on the city block."""
    n, wires = 2, 8
    torch.manual_seed(0)
    layer = FinalPyramid(n, init_std=0.7).double()
    angles = {"a": layer.angles_a, "b": layer.angles_b, "c": layer.angles_c}
    theta = [angles[g][i].item() for _, g, i in layer.gates]
    U = np.asarray(qml.matrix(lambda: [qml.SingleExcitation(t, wires=[p, p + 1])
                                       for t, (p, _, _) in zip(theta, layer.gates)],
                              wire_order=range(wires))()).real
    idx = [(1 << (wires - 1 - c)) | int(e, 2) for c in range(n) for e in EMBEDDING_BASIS]
    x = torch.randn(3, n, 20, dtype=torch.float64)
    with torch.no_grad():
        out = layer(x).reshape(3, -1).numpy()
    assert np.abs(out - x.reshape(3, -1).numpy() @ U[np.ix_(idx, idx)].T).max() < 1e-12


def test_beam_search_returns_the_highest_scoring_path():
    """Full-width beam search finds the best path score; width one is greedy."""
    gen = torch.Generator().manual_seed(0)
    log_probs = torch.log(torch.rand(4, 6, 6, generator=gen))
    best = beam_search(log_probs, beam_width=120)
    greedy = beam_search(log_probs, beam_width=1)
    for b in range(4):
        lp = log_probs[b]
        score = {(0,) + r: sum(lp[a, c] for a, c in zip((0,) + r, r)).item()
                 for r in permutations(range(1, 6))}
        top = max(score, key=score.get)
        assert tuple(best[b].tolist()) == top
        path = [0]
        while len(path) < 6:
            path.append(max((c for c in range(6) if c not in path), key=lambda c: lp[path[-1], c]))
        assert greedy[b].tolist() == path


def test_adjacency_mixes_nodes():
    """The edge layer moves amplitude between cities: guards against a per-city encoder."""
    torch.manual_seed(0)
    layer = EquivariantAdjacencyLayer(5)
    x = torch.zeros(1, 5, 4)
    x[0, 0] = 1.0
    assert layer(x, COORDS[:1])[0, 1:].abs().max().item() > 1e-6


@pytest.mark.parametrize("n", [4, 5, 6])
def test_adjacency_matches_pennylane_circuit(n):
    """The node mixing equals its SingleExcitation circuit on the unary subspace."""
    coords = torch.rand(1, n, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(n))
    torch.manual_seed(0)
    layer = EquivariantAdjacencyLayer(n).double()
    si, sj = layer.orient_and_sort_edges(coords)
    angles = layer.compute_angles(coords, si, sj)
    torch_u = layer(torch.eye(n, dtype=torch.float64).unsqueeze(0), coords)[0].detach().numpy()
    pl_u = tsp_adjacency_unitary(si[0].tolist(), sj[0].tolist(), angles[0].detach().tolist(), n)
    assert np.abs(torch_u - pl_u).max() < 1e-10


def test_adjacency_is_equivariant_and_orthogonal():
    coords = torch.rand(1, 6, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    layer = EquivariantAdjacencyLayer(6).double()
    u = layer(torch.eye(6, dtype=torch.float64).unsqueeze(0), coords)[0].detach()
    assert torch.allclose(u.T @ u, torch.eye(6, dtype=torch.float64), atol=1e-10)
    p = torch.tensor([3, 0, 5, 1, 4, 2])
    up = layer(torch.eye(6, dtype=torch.float64).unsqueeze(0), coords[:, p])[0].detach()
    assert torch.allclose(up, u[p][:, p], atol=1e-12)


def ablation_model(arm):
    return build_tsp_model(5, {**TSP_CONFIGS[5], **EQUIVARIANCE_ARMS[arm]})


@pytest.mark.parametrize("arm, params", [("equivariant", 5773), ("fixed_order", 5813),
                                         ("benchmark", 5813)])
def test_ablation_parameter_counts(arm, params):
    assert sum(p.numel() for p in ablation_model(arm).parameters()) == params


@pytest.mark.parametrize("arm, expected", [
    ("fixed_order", [[-0.248375, 1.032125, 0.292426, -0.169661, 0.860344,
                      0.276849, 0.064610, -0.621752, -1.056743, -0.208963],
                     [-0.004244, 0.296985, 0.109449, 0.165639, -0.097150,
                      -0.093426, 0.049244, -0.537729, -0.318227, 0.132365]]),
    ("equivariant", [[-0.140628, 0.033974, -0.051773, -0.010662, -0.221972,
                      -0.575290, -0.051854, 0.317612, 0.294765, 0.103056],
                     [-1.005293, -0.596928, -0.241808, -0.052136, -0.352438,
                      -0.239192, 0.109432, -0.182036, 0.007631, 0.112520]]),
])
def test_ablation_arms_match_producer(arm, expected):
    """Seed-0 logits of the symmetry_broken and r7_equivariant arms of the authors' research code."""
    torch.manual_seed(0)
    model = ablation_model(arm).eval()
    with torch.no_grad():
        logits = model(COORDS)
    iu = torch.triu_indices(5, 5, offset=1)
    assert torch.allclose(logits[:, iu[0], iu[1]], torch.tensor(expected), atol=1e-5)


def test_only_the_equivariant_arm_is_equivariant():
    """Relabelling the cities permutes the equivariant arm's logits and changes the others'."""
    coords = torch.rand(8, 5, 2, generator=torch.Generator().manual_seed(1))
    perm = torch.tensor([2, 4, 0, 3, 1])
    gaps = {}
    for arm in EQUIVARIANCE_ARMS:
        torch.manual_seed(0)
        model = ablation_model(arm).eval()
        with torch.no_grad():
            base, moved = model(coords), model(coords[:, perm])
        gaps[arm] = (moved - base[:, perm][:, :, perm]).abs().max().item()
    assert gaps["equivariant"] < 1e-5
    assert gaps["fixed_order"] > 0.1 and gaps["benchmark"] > 0.1
