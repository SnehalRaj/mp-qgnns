"""The 1-RDM against explicit Jordan-Wigner operators on the full 2^D space."""
import numpy as np
import pytest

from mp_qgnns.readout import OneRDM, haar_states, hw_basis


def _annihilation(D, j):
    """a_j on 2^D, mode j = bit j, Jordan-Wigner string over the lower modes."""
    a = np.zeros((2 ** D, 2 ** D))
    for b in range(2 ** D):
        if (b >> j) & 1:
            a[b ^ (1 << j), b] = (-1) ** bin(b & ((1 << j) - 1)).count("1")
    return a


@pytest.mark.parametrize("D, k", [(4, 2), (5, 2), (6, 3)])
def test_one_rdm_matches_jordan_wigner(D, k):
    rdm = OneRDM(D, k)
    psi = haar_states(rdm.dim, 3, np.random.default_rng(0))
    full = np.zeros((3, 2 ** D))
    full[:, hw_basis(D, k)] = psi
    a = [_annihilation(D, j) for j in range(D)]
    expected = np.array([[[f @ a[i].T @ a[j] @ f for j in range(D)] for i in range(D)] for f in full])
    gamma = rdm(psi)
    assert np.allclose(gamma, expected, atol=1e-12)
    assert np.allclose(np.trace(gamma, axis1=1, axis2=2), k)
    ev = np.linalg.eigvalsh(gamma)
    assert ev.min() > -1e-12 and ev.max() < 1 + 1e-12
