"""Exact set-j-WL on the BREC benchmark pairs (Supplementary Table 2).

    python experiments/run_brec.py --brec-file path/to/BREC/Non-GNNs/brec_nonGNN.npy
    python experiments/run_brec.py --brec-file ... --max-j 4            # adds j = 4 (slow)

The pairs come from BREC (Wang and Zhang, https://github.com/GraphPKU/BREC): the
file Non-GNNs/brec_nonGNN.npy in that repository holds 400 pairs of networkx
graphs, in BREC's category ranges below, followed by 400 reliability pairs that
are not used here. Every BREC pair is 1-WL-indistinguishable by construction, so
the j = 1 row must be zero. By default only pairs with at most 25 vertices are
tested, as in the paper. Writes results/brec.json.
"""
import argparse
import time
from collections import Counter

import networkx as nx
import numpy as np

from common import save
from mp_qgnns import distinguishes

CATEGORIES = {"Basic": (0, 60), "Regular": (60, 160), "Extension": (160, 260), "CFI": (260, 360),
              "4-Vertex Condition": (360, 380), "Distance Regular": (380, 400)}


def category(pair_id: int) -> str:
    return next(name for name, (lo, hi) in CATEGORIES.items() if lo <= pair_id < hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--brec-file", required=True)
    ap.add_argument("--max-nodes", type=int, default=25, help="0 tests every pair")
    ap.add_argument("--max-j", type=int, default=3)
    args = ap.parse_args()

    started = time.time()
    pairs = np.load(args.brec_file, allow_pickle=True)[:400]
    tested = [i for i in range(400)
              if not args.max_nodes or pairs[i][0].number_of_nodes() <= args.max_nodes]
    totals = Counter(category(i) for i in tested)
    separated = {j: Counter() for j in range(1, args.max_j + 1)}
    for i in tested:
        g0, g1 = pairs[i]
        n = g0.number_of_nodes()
        a0 = nx.to_numpy_array(g0, nodelist=sorted(g0))
        a1 = nx.to_numpy_array(g1, nodelist=sorted(g1))
        for j in range(1, args.max_j + 1):
            if distinguishes(a0, a1, n, j):
                separated[j][category(i)] += 1
    names = [c for c in CATEGORIES if totals[c]]
    print(f"{len(tested)} pairs" + (f" with at most {args.max_nodes} vertices" if args.max_nodes else ""))
    print(f"{'':>8}" + "".join(f"{c:>20}" for c in names) + f"{'total':>10}")
    print(f"{'pairs':>8}" + "".join(f"{totals[c]:>20}" for c in names) + f"{len(tested):>10}")
    for j, cnt in separated.items():
        print(f"{'j=' + str(j):>8}" + "".join(f"{cnt[c]:>20}" for c in names) + f"{sum(cnt.values()):>10}")
    save("brec", {"max_nodes": args.max_nodes, "max_j": args.max_j, "pairs_tested": totals,
                  "separated": {j: dict(c) for j, c in separated.items()}}, started)


if __name__ == "__main__":
    main()
