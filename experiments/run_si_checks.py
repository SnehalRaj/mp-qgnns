"""Numerical checks behind statements in the Supplementary Information.

    python experiments/run_si_checks.py            # all checks (~1 min)
    python experiments/run_si_checks.py --only jacobian dla

closed_walk  the closed-walk triple (tr A^2, tr A^3, tr A^4) separates all graphs on
             j <= 4 vertices and has one collision on 5 vertices.
haar         Monte-Carlo check of Var[g_p] = 8 ||O - tr(O)/d I||_F^2 / (d (d-1) (d+2)) for
             Haar SO(d) (2e5 samples per case).
hodge        gamma(star psi) = I - gamma(psi) at half filling.
jacobian     generic rank of psi -> gamma(psi) on the unit sphere, every (D, k) with D <= 10.
dla          dimension of the Lie closure of two-mode hopping generators on the weight-w
             subspace of n modes: all-pair hops without Jordan-Wigner signs (qubit
             SingleExcitation gates), all-pair hops with them (fermionic), nearest-neighbour hops.
Writes results/si_checks.json.
"""
import argparse
import time
from collections import defaultdict
from itertools import combinations
from math import comb

import networkx as nx
import numpy as np
from networkx.generators.atlas import graph_atlas_g

from common import save
from mp_qgnns.readout import OneRDM, haar_states, hw_basis


def closed_walk():
    out = {}
    for n in (3, 4, 5):
        groups = defaultdict(list)
        for g in (g for g in graph_atlas_g() if g.number_of_nodes() == n):
            A = nx.to_numpy_array(g)
            key = tuple(int(round(np.trace(np.linalg.matrix_power(A, p)))) for p in (2, 3, 4))
            groups[key].append(sorted(d for _, d in g.degree()))
        collisions = {str(k): v for k, v in groups.items() if len(v) > 1}
        out[n] = {"graphs": sum(len(v) for v in groups.values()), "distinct": len(groups),
                  "collisions": collisions}
        print(f"closed_walk  n={n}: {out[n]['graphs']} graphs, {len(groups)} distinct triples, "
              f"collisions {collisions or 'none'} (degree sequences)")
    return out


def _haar_so(d, n, rng):
    q, r = np.linalg.qr(rng.standard_normal((n, d, d)))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    q[np.linalg.det(q) < 0, :, 0] *= -1
    return q


def _variance_mc(O, n_samples, seed, chunk=20_000):
    d, rng, g = O.shape[0], np.random.default_rng(seed), []
    H = np.zeros((d, d))
    H[0, 1], H[1, 0] = 1.0, -1.0
    for _ in range(n_samples // chunk):
        U = _haar_so(d, chunk, rng)
        M = np.transpose(U, (0, 2, 1)) @ O @ U
        phi = rng.standard_normal((chunk, d))
        phi /= np.linalg.norm(phi, axis=1, keepdims=True)
        g.append(np.einsum("bi,bij,bj->b", phi, M @ H - H @ M, phi))
    return float(np.concatenate(g).var())


def haar(n_samples=200_000):
    def formula(O):
        d = O.shape[0]
        Oc = O - np.trace(O) / d * np.eye(d)
        return float(8 / (d * (d - 1) * (d + 2)) * np.sum(Oc ** 2))

    cases = {"Z0Z1 on (D,k)=(6,3), d=20": np.diag([(1 - 2 * (0 in c)) * (1 - 2 * (1 in c))
                                                    for c in combinations(range(6), 3)]).astype(float)}
    rng = np.random.default_rng(7)
    for d in (5, 10, 20, 50):
        A = rng.standard_normal((d, d))
        cases[f"random symmetric O, d={d}"] = (A + A.T) / 2
    out = {}
    for i, (name, O) in enumerate(cases.items()):
        f, m = formula(O), _variance_mc(O, n_samples, seed=i)
        out[name] = {"formula": f, "monte_carlo": m, "relative_difference": (m - f) / f}
        print(f"haar         {name}: formula {f:.5f}  Monte Carlo {m:.5f}  ({(m - f) / f:+.2%})")
    return out


def _perm_sign(seq):
    return (-1) ** sum(1 for i in range(len(seq)) for j in range(i + 1, len(seq)) if seq[i] > seq[j])


def hodge(n_states=1000):
    out = {}
    for D in (4, 6, 8):
        k = D // 2
        basis = hw_basis(D, k)
        index = {b: i for i, b in enumerate(basis)}
        star_idx, star_sign = [], []
        for b in basis:
            S = [i for i in range(D) if b >> i & 1]
            Sc = [i for i in range(D) if not b >> i & 1]
            star_idx.append(index[((1 << D) - 1) ^ b])
            star_sign.append(_perm_sign(S + Sc))
        rdm = OneRDM(D, k)
        psi = haar_states(rdm.dim, n_states, np.random.default_rng(D))
        star = np.array(star_sign) * psi[:, star_idx]
        res = float(np.linalg.norm(rdm(star) - (np.eye(D) - rdm(psi)), axis=(1, 2)).max())
        out[f"({D},{k})"] = res
        print(f"hodge        (D,k)=({D},{k}): max residual over {n_states} states {res:.1e}")
    return out


def _quadratic_forms(D, k):
    r = OneRDM(D, k)
    G = {(i, i): np.diag(r.occupation[:, i]) for i in range(D)}
    B = defaultdict(lambda: np.zeros((r.dim, r.dim)))
    for row, col, s, t, sg in zip(r._rows, r._cols, r._src, r._tgt, r._sign, strict=True):
        B[(row, col)][t, s] += sg
    for i in range(D):
        for j in range(i + 1, D):
            G[(i, j)] = (B[(i, j)] + B[(i, j)].T) / 2
    return r.dim, [G[key] for key in sorted(G)]


def jacobian(n_states=5):
    out = {}
    for D in range(2, 11):
        for k in range(1, D):
            dim, forms = _quadratic_forms(D, k)
            ranks = set()
            for psi in haar_states(dim, n_states, np.random.default_rng(0)):
                J = np.stack([2 * G @ psi for G in forms]) @ (np.eye(dim) - np.outer(psi, psi))
                sv = np.linalg.svd(J, compute_uv=False)
                ranks.add(int((sv > 1e-9 * sv[0]).sum()))
            naive = min(comb(D, k) - 1, D * (D + 1) // 2 - 1)
            out[f"({D},{k})"] = {"source": comb(D, k) - 1, "target": D * (D + 1) // 2 - 1,
                                 "rank": sorted(ranks)}
            if sorted(ranks) != [naive] or (D, k) in {(6, 2), (6, 3), (8, 3), (8, 4), (10, 5)}:
                print(f"jacobian     (D,k)=({D},{k}): source {comb(D, k) - 1}, target "
                      f"{D * (D + 1) // 2 - 1}, rank {sorted(ranks)}"
                      + ("  <- below min(source, target)" if sorted(ranks) != [naive] else ""))
    return out


def _hop(n, w, a, b, signed):
    basis = [sum(1 << p for p in c) for c in combinations(range(n), w)]
    index = {x: i for i, x in enumerate(basis)}
    H = np.zeros((len(basis), len(basis)))
    lo, hi = min(a, b), max(a, b)
    between = ((1 << hi) - 1) & ~((1 << (lo + 1)) - 1)
    for x in basis:
        if (x >> a) & 1 and not (x >> b) & 1:
            H[index[x ^ (1 << a) ^ (1 << b)], index[x]] += (-1) ** bin(x & between).count("1") if signed else 1
    return H - H.T


def _closure_dim(gens, tol=1e-9):
    basis = []

    def add(M):
        v = M.ravel().copy()
        for q in basis:
            v -= (q @ v) * q
        if np.linalg.norm(v) > tol:
            basis.append(v / np.linalg.norm(v))
            return True
        return False

    frontier = [g for g in gens if add(g)]
    while frontier:
        frontier = [C for A in frontier for g in gens if add(C := A @ g - g @ A)]
    return len(basis)


def dla():
    out = {}
    for N, D, j, k in [(3, 3, 1, 1), (4, 3, 1, 1), (2, 4, 1, 2), (3, 3, 1, 2)]:
        n, w = N + D, j + k
        d = comb(n, w)
        all_pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
        nearest = [(a, a + 1) for a in range(n - 1)]
        rec = {"d_J": d, "so(d_J)": d * (d - 1) // 2, "so(n)": n * (n - 1) // 2,
               "all_pair_unsigned": _closure_dim([_hop(n, w, a, b, False) for a, b in all_pairs]),
               "all_pair_jordan_wigner": _closure_dim([_hop(n, w, a, b, True) for a, b in all_pairs]),
               "nearest_neighbour": _closure_dim([_hop(n, w, a, b, False) for a, b in nearest])}
        out[f"({N},{D},{j},{k})"] = rec
        print(f"dla          (N,D,j,k)=({N},{D},{j},{k}): so(d_J)={rec['so(d_J)']}, so(n)={rec['so(n)']}; "
              f"all-pair unsigned {rec['all_pair_unsigned']}, all-pair JW {rec['all_pair_jordan_wigner']}, "
              f"nearest-neighbour {rec['nearest_neighbour']}")
    return out


CHECKS = {"closed_walk": closed_walk, "haar": haar, "hodge": hodge, "jacobian": jacobian, "dla": dla}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", choices=list(CHECKS), default=list(CHECKS))
    args = ap.parse_args()
    started = time.time()
    save("si_checks", {name: CHECKS[name]() for name in args.only}, started)


if __name__ == "__main__":
    main()
