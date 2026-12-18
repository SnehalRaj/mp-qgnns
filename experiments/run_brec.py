"""Exact set-j-WL on the BREC benchmark pairs (Supplementary Table 2).

    python experiments/run_brec.py --brec-file path/to/BREC/Non-GNNs/brec_nonGNN.npy
    python experiments/run_brec.py --brec-file ... --max-j 4            # adds j = 4 (slow)

The pairs come from BREC (Wang and Zhang, https://github.com/GraphPKU/BREC, commit
d09e8c3): the file Non-GNNs/brec_nonGNN.npy in that repository holds 400 pairs of networkx
graphs, in BREC's category ranges below, followed by 400 reliability pairs that
are not used here. Every BREC pair is 1-WL-indistinguishable by construction, so
the j = 1 row must be zero. By default only pairs with at most 25 vertices are
tested, as in the paper. Writes results/brec.json. A run with other limits, or a
run while that record exists, writes results/brec-<UTC time>.json instead, unless
it has --overwrite. With the paper's limit of 25 vertices the script ends with
its counts next to the paper's.
"""
import argparse
import time
from collections import Counter

import networkx as nx

from common import RESULTS, save
from mp_qgnns import distinguishes
from mp_qgnns.data_io.downloads import load_brec_pairs
from mp_qgnns.training.runs import record_name
from summarise_records import load_record, print_comparison

TOLERANCE = """expected agreement with the paper (Supplementary Table 2):
  The set-j-WL test is exact and uses no random numbers, so every count must
  agree exactly."""

CATEGORIES = {"Basic": (0, 60), "Regular": (60, 160), "Extension": (160, 260), "CFI": (260, 360),
              "4-Vertex Condition": (360, 380), "Distance Regular": (380, 400)}


def category(pair_id: int) -> str:
    return next(name for name, (lo, hi) in CATEGORIES.items() if lo <= pair_id < hi)


def compare(totals, separated):
    """Counts against Supplementary Table 2; the set-j-WL test is exact, so no difference is allowed."""
    rows = {r["label"]: r["cells"] for r in load_record("supp_table_02_brec")["rows"]}
    out = []
    for label, counts in [("pairs", totals)] + [(f"j = {j}", c) for j, c in separated.items()]:
        if label not in rows:
            continue
        for column, cell in rows[label].items():
            ours = sum(counts.values()) if column == "Total" else counts[column]
            out.append({"label": f"{label}, {column}", "paper": {"value": cell["value"]}, "ours": ours, "tol": 0})
    return print_comparison("Supplementary Table 2", out, "none: the counts are exact")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brec-file", required=True)
    ap.add_argument("--max-nodes", type=int, default=25, help="0 tests every pair")
    ap.add_argument("--max-j", type=int, default=3)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing results/brec.json")
    args = ap.parse_args()

    started = time.time()
    pairs = load_brec_pairs(args.brec_file)[:400]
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
    comparison = compare(totals, separated) if args.max_nodes == 25 else None
    name = record_name(RESULTS, "brec", partial=args.max_nodes != 25 or args.max_j != 3,
                       overwrite=args.overwrite)
    save(name, {"max_nodes": args.max_nodes, "max_j": args.max_j, "pairs_tested": totals,
                "separated": {j: dict(c) for j, c in separated.items()},
                "paper_comparison": comparison}, started)


if __name__ == "__main__":
    main()
