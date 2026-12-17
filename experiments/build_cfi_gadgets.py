"""Rebuild data/cfi_gadgets.json from the Cai-Furer-Immerman construction.

    python experiments/build_cfi_gadgets.py           # compare the build with data/cfi_gadgets.json
    python experiments/build_cfi_gadgets.py --write   # overwrite data/cfi_gadgets.json

CFI(G) for a base graph G: a vertex v of degree d becomes the 2^(d-1) even-parity
strings in {0,1}^d, plus one pair (a_i, b_i) of edge vertices per incident edge i.
String s joins a_i if s[i] = 0 and b_i otherwise. A base edge joins its two pairs
a-a and b-b (even) or a-b and b-a (odd, the twist). adj0 has no twist; adj1 twists
the first base edge. Over K3 this gives 18 vertices, over K4 40.

The first separating set-j-WL level of each pair is checked by
experiments/run_wl_ground_truth.py and tests/test_exact_wl.py.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "cfi_gadgets.json"

DESCRIPTIONS = {
    3: "Cai-Furer-Immerman construction over K3: 18 vertices, both graphs 2-regular "
       "(adj0 = 2 x C9, adj1 = C18, not cospectral). 1-WL indistinguishable; "
       "first separated by set-3-WL.",
    4: "Genuine Cai-Furer-Immerman gadget over K4. 2-WL indistinguishable; "
       "first separated by set-4-WL.",
}
FIRST_SEPARATING_J = {3: 3, 4: 4}


def cfi_pair(base_edges, n_base, twist=0):
    """Return (adj0, adj1): CFI(G) with no twist and with base edge ``twist`` twisted."""
    incident = {v: [e for e, edge in enumerate(base_edges) if v in edge] for v in range(n_base)}
    internal, edge_a, edge_b = {}, {}, {}
    n = 0
    for v in range(n_base):
        d = len(incident[v])
        internal[v] = []
        for bits in itertools.product((0, 1), repeat=d):
            if sum(bits) % 2 == 0:
                internal[v].append((bits, n))
                n += 1
        for e in incident[v]:
            edge_a[v, e], edge_b[v, e] = n, n + 1
            n += 2

    def build(twisted):
        adj = np.zeros((n, n), dtype=int)

        def link(x, y):
            adj[x, y] = adj[y, x] = 1

        for v in range(n_base):
            for bits, node in internal[v]:
                for i, e in enumerate(incident[v]):
                    link(node, edge_a[v, e] if bits[i] == 0 else edge_b[v, e])
        for e, (u, v) in enumerate(base_edges):
            if e == twisted:
                link(edge_a[u, e], edge_b[v, e])
                link(edge_b[u, e], edge_a[v, e])
            else:
                link(edge_a[u, e], edge_a[v, e])
                link(edge_b[u, e], edge_b[v, e])
        return adj

    return build(None), build(twist)


def gadgets():
    out = {}
    for m in (3, 4):
        adj0, adj1 = cfi_pair(list(itertools.combinations(range(m), 2)), m)
        out[f"cfi_k{m}"] = {"n_vertices": len(adj0), "first_separating_j": FIRST_SEPARATING_J[m],
                            "description": DESCRIPTIONS[m],
                            "adj0": adj0.tolist(), "adj1": adj1.tolist()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="overwrite data/cfi_gadgets.json")
    args = ap.parse_args()

    text = json.dumps(gadgets())
    if args.write:
        OUT.write_text(text)
        print(f"Wrote {OUT}")
        return
    if OUT.read_text() == text:
        print(f"The build equals {OUT.relative_to(ROOT)} byte for byte")
    else:
        sys.exit(f"The build differs from {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
