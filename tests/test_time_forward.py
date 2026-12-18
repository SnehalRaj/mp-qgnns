"""The timing script of Supplementary Tables 6 and 7."""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import time_forward  # noqa: E402


def test_one_pass_times_build_and_gradient():
    wall, cpu, fwd_bwd = time_forward.one_pass(5, 6, 3, time_forward.torch.rand(1, 5, 2), seed=0)
    assert wall >= fwd_bwd > 0 and cpu > 0


def test_paper_columns_give_the_quoted_exponents():
    """Supplementary Note 5: time ~ D_sub^1.1 across N and D_sub^1.3 across (D, k)."""
    table6 = [(D, k, N) for D, k, N in time_forward.PAPER if (D, k) == (6, 3)]
    table7 = [(D, k, N) for D, k, N in time_forward.PAPER if N == 20]
    for cells, exponent in ((table6, 1.1), (table7, 1.3)):
        dims = [comb(N + D, k + 1) for D, k, N in cells]
        assert round(time_forward.slope(dims, [time_forward.PAPER[c] for c in cells]), 1) == exponent
