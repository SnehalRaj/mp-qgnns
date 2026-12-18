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
fwl          rounds at which 1-WL, set-3-WL and folklore 2-WL first separate the CFI(K3) pair.
ppgn_probe   PPGN with Maron's input (adjacency and identity channels) and a diagonal /
             off-diagonal readout, at random weights: largest output difference on the CFI(K3)
             pair and on C6 against two triangles, over widths, depths and activations.
Writes results/si_checks.json. A run of some checks (--only), or a run while that
record exists, writes results/si_checks-<UTC time>.json instead, unless it has
--overwrite.
"""
import argparse
import time
from collections import defaultdict
from itertools import combinations
from math import comb

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from networkx.generators.atlas import graph_atlas_g

from common import RESULTS, save
from mp_qgnns import load_cfi, set_j_wl_histograms
from mp_qgnns.readout import OneRDM, haar_states, hw_basis
from mp_qgnns.training.runs import record_name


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


def _first_round(histograms_at):
    for r in range(1, 50):
        h0, h1 = histograms_at(r)
        if h0 != h1:
            return r
    return None


def _fwl2_histograms(adjs, rounds):
    n = adjs[0].shape[0]
    cols = [{(u, v): (int(A[u, v]), u == v) for u in range(n) for v in range(n)} for A in adjs]
    for _ in range(rounds):
        sigs = [{(u, v): (c[(u, v)], tuple(sorted((c[(u, w)], c[(w, v)]) for w in range(n))))
                 for u in range(n) for v in range(n)} for c in cols]
        order = {s: i for i, s in enumerate(sorted({s for g in sigs for s in g.values()}))}
        cols = [{k: order[s] for k, s in g.items()} for g in sigs]
    return [sorted(c.values()) for c in cols]


def fwl():
    a0, a1, n, _ = load_cfi("k3")
    out = {"set_1_wl": _first_round(lambda r: set_j_wl_histograms([a0, a1], n, 1, max_rounds=r)),
           "set_3_wl": _first_round(lambda r: set_j_wl_histograms([a0, a1], n, 3, max_rounds=r)),
           "folklore_2_wl": _first_round(lambda r: _fwl2_histograms([a0, a1], r))}
    for name, r in out.items():
        print(f"fwl          CFI(K3): {name} first separates at round {r if r else 'never (50 rounds)'}")
    return out


class _MaronPPGN(nn.Module):
    def __init__(self, width, depth, act):
        super().__init__()
        self.inp = nn.Linear(2, width, dtype=torch.float64)

        def mlp(d_in):
            return nn.Sequential(nn.Linear(d_in, width, dtype=torch.float64), act(),
                                 nn.Linear(width, width, dtype=torch.float64))

        self.blocks = nn.ModuleList(nn.ModuleList([mlp(width), mlp(width), mlp(2 * width)]) for _ in range(depth))

    def forward(self, adj):
        x = self.inp(torch.stack([adj, torch.eye(adj.shape[0], dtype=adj.dtype)], dim=-1))
        for m1, m2, m3 in self.blocks:
            x = m3(torch.cat([x, torch.einsum("ijd,jkd->ikd", m1(x), m2(x))], dim=-1))
        diag = torch.diagonal(x, dim1=0, dim2=1).sum(-1)
        return torch.cat([diag, x.sum((0, 1)) - diag])


def ppgn_probe(tol=1e-10):
    a0, a1, _, _ = load_cfi("k3")
    c6 = nx.to_numpy_array(nx.cycle_graph(6))
    two_k3 = nx.to_numpy_array(nx.disjoint_union(nx.complete_graph(3), nx.complete_graph(3)))
    pairs = {"cfi_k3": (a0, a1), "c6_vs_2k3": (c6, two_k3)}
    gaps = {name: [] for name in pairs}
    for width in (16, 64, 128):
        for depth in (1, 4, 16):
            for act in (nn.ReLU, nn.Tanh, nn.GELU):
                for seed in range(3):
                    torch.manual_seed(seed)
                    model = _MaronPPGN(width, depth, act)
                    with torch.no_grad():
                        for name, (g0, g1) in pairs.items():
                            o0, o1 = model(torch.tensor(g0)), model(torch.tensor(g1))
                            gaps[name].append(float((o0 - o1).abs().max() / (o0.abs().max() + 1e-300)))
    out = {}
    for name, g in gaps.items():
        g = np.array(g)
        out[name] = {"configs": len(g), "separated": int((g > tol).sum()),
                     "max_relative_gap": float(g.max()), "median_relative_gap": float(np.median(g))}
        print(f"ppgn_probe   {name}: separated in {out[name]['separated']}/{len(g)} random networks "
              f"(relative output gap > {tol:g}); max gap {g.max():.1e}, median {np.median(g):.1e}")
    return out


TOLERANCE = """expected agreement with the Supplementary Information:
  closed_walk, hodge, jacobian, dla and fwl are exact: the counts, ranks and
  rounds must agree exactly (hodge: residual below 1e-12). haar is a Monte Carlo
  estimate from 2e5 samples; expect it within about 1% of the formula. ppgn_probe
  uses seeded random weights: 0 of 81 networks separate CFI(K3) and 54 of 81
  separate C6 from two triangles."""

CHECKS = {"closed_walk": closed_walk, "haar": haar, "hodge": hodge, "jacobian": jacobian, "dla": dla,
          "fwl": fwl, "ppgn_probe": ppgn_probe}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(CHECKS), default=list(CHECKS))
    ap.add_argument("--overwrite", action="store_true", help="replace an existing results/si_checks.json")
    args = ap.parse_args()
    started = time.time()
    out = {name: CHECKS[name]() for name in args.only}
    name = record_name(RESULTS, "si_checks", partial=sorted(args.only) != sorted(CHECKS),
                       overwrite=args.overwrite)
    save(name, out, started)


if __name__ == "__main__":
    main()
