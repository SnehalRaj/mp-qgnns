"""Permutation-invariance guardrail.

Every model must give the same graph-level output for all relabellings of a
fixed graph, at randomly initialised (non-zero) parameters. This is the test
that tells an equivariant construction from one that leaks vertex-label
structure.
"""
import numpy as np
import pytest
import torch

from mp_qgnns import BASELINE_CONFIGS, EquivariantQGNN, build_baseline, load_cfi, prism_vs_k33, relabel

DEFAULT_DTYPE = torch.float64  # set around each test by conftest.py


def _relabellings(adj, n_relabel=50, seed=1):
    rng = np.random.default_rng(seed)
    return torch.tensor(np.stack([relabel(np.asarray(adj), rng) for _ in range(n_relabel)]))


def _spread(out):
    return float((out.amax(0) - out.amin(0)).abs().max())


@pytest.mark.parametrize("j", [2, 3])
def test_equivariant_qgnn_is_permutation_invariant(j):
    a0, _, n, _ = prism_vs_k33()
    torch.manual_seed(0)
    with torch.no_grad():
        assert _spread(EquivariantQGNN(n, j).embed(_relabellings(a0))) < 1e-6


def test_equivariant_qgnn_is_invariant_on_the_cfi_gadget():
    a0, _, n, _ = load_cfi("k3")
    torch.manual_seed(0)
    with torch.no_grad():
        assert _spread(EquivariantQGNN(n, 3).embed(_relabellings(a0, n_relabel=20))) < 1e-6


@pytest.mark.parametrize("name", ["gin", "ppgn"])
def test_baselines_are_permutation_invariant(name):
    a0, _, _, _ = load_cfi("k3")
    torch.manual_seed(0)
    model = build_baseline(name, **BASELINE_CONFIGS[name][0]).eval()
    with torch.no_grad():
        assert _spread(model(_relabellings(a0, n_relabel=20))) < 1e-9


@pytest.mark.parametrize("name, expected", [("gin", [1684, 3676, 6436]), ("ppgn", [1329, 2209, 4097])])
def test_baseline_parameter_budgets(name, expected):
    counts = [sum(p.numel() for p in build_baseline(name, **cfg).parameters())
              for cfg in BASELINE_CONFIGS[name]]
    assert counts == expected
