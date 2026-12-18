"""The CFI(K3) result of Supplementary Note 3 at the paper's protocol, for seed 0.

The paper's run gives seed 0 the test accuracy 0.425 at j = 2 and 1.0 at j = 3
(paper_results/tables/supp_note_03_cfi). The message passing is frozen and the
run is in float64. Below j = 3 the readout returns a constant, so the accuracy
is the share of one class in the test split (0.425 or 0.575); which class wins
is a near tie that can change with the library version.
"""
import torch

from mp_qgnns import EquivariantQGNN, evaluate, load_cfi

DEFAULT_DTYPE = torch.float64  # set around each test by conftest.py


def test_cfi_k3_separates_at_j3_and_not_below():
    a0, a1, n, sep = load_cfi("k3")
    assert (n, sep) == (18, 3)
    below = evaluate(lambda: EquivariantQGNN(n, 2), a0, a1, n, 2, seeds=(0,))
    at = evaluate(lambda: EquivariantQGNN(n, 3), a0, a1, n, 3, seeds=(0,))
    assert below["per_seed_acc"][0] in (0.425, 0.575)
    assert at["per_seed_acc"] == [1.0]
    assert at["invariance_spread_max"] < 1e-2
    assert sum(p.numel() for p in EquivariantQGNN(n, 3).parameters()) + 2 == 3285
