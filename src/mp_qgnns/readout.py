"""One-particle reduced density matrix (1-RDM) of the embedding register.

For a state sum_S c_S |S> in the weight-k subspace of D fermionic modes,
gamma_ii = sum_{S ni i} c_S^2 and, for i != j, gamma_ij = sum sign * c_T c_S
over S containing j but not i, with T = S - {j} + {i} and the Jordan-Wigner
sign (-1)^(number of occupied modes strictly between i and j). The basis is
the weight-k bit strings in increasing integer order. States are real, as
produced by RBS (Givens) circuits.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def hw_basis(D: int, k: int) -> list[int]:
    return sorted(sum(1 << p for p in c) for c in combinations(range(D), k))


class OneRDM:
    """Exact 1-RDM of real weight-k states: ``OneRDM(D, k)(psi)`` maps [B, C(D,k)] to [B, D, D]."""

    def __init__(self, D: int, k: int):
        self.D, self.k = D, k
        basis = hw_basis(D, k)
        index = {b: i for i, b in enumerate(basis)}
        self.dim = len(basis)
        self.occupation = np.array([[(b >> i) & 1 for i in range(D)] for b in basis], dtype=np.float64)
        rows, cols, src, tgt, sign = [], [], [], [], []
        for i in range(D):
            for j in range(D):
                if i == j:
                    continue
                lo, hi = min(i, j), max(i, j)
                between = ((1 << hi) - 1) & ~((1 << (lo + 1)) - 1)
                for b in basis:
                    if (b >> j) & 1 and not (b >> i) & 1:
                        rows.append(i)
                        cols.append(j)
                        src.append(index[b])
                        tgt.append(index[b ^ (1 << j) ^ (1 << i)])
                        sign.append(-1.0 if bin(b & between).count("1") % 2 else 1.0)
        self._rows, self._cols = np.array(rows), np.array(cols)
        self._src, self._tgt, self._sign = np.array(src), np.array(tgt), np.array(sign)

    def __call__(self, psi: np.ndarray) -> np.ndarray:
        psi = np.atleast_2d(np.asarray(psi, dtype=np.float64))
        gamma = np.zeros((psi.shape[0], self.D, self.D))
        diag = np.arange(self.D)
        gamma[:, diag, diag] = (psi ** 2) @ self.occupation
        hops = self._sign * psi[:, self._tgt] * psi[:, self._src]
        np.add.at(gamma, (slice(None), self._rows, self._cols), hops)
        return gamma


def haar_states(dim: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform real unit vectors in R^dim (the O(dim)-invariant measure)."""
    psi = rng.standard_normal((n, dim))
    return psi / np.linalg.norm(psi, axis=1, keepdims=True)


def zz_estimate(rdm: OneRDM, p_hat: np.ndarray) -> np.ndarray:
    """Z and ZZ shots measure occupations only: the estimate is diagonal."""
    n_hat = p_hat @ rdm.occupation
    return np.einsum("bi,ij->bij", n_hat, np.eye(rdm.D))


def amplitude_estimate(rdm: OneRDM, p_hat: np.ndarray) -> np.ndarray:
    """Amplitudes from computational-basis shots, sqrt(p_hat); signs are not observable."""
    return rdm(np.sqrt(p_hat))


def analytic_error(D: int, n_shots: int, variance: float) -> float:
    """Shot-noise scaling sqrt(D(D+1)/2 * variance / n_shots) of a 1-RDM estimator."""
    return float(np.sqrt(D * (D + 1) / 2 * variance / n_shots))
