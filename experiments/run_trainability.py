"""Gradient variance at random initialisation (Fig. 4a, Supplementary Fig. 1 and Table 8).

    python experiments/run_trainability.py --cells 6,3,5 6,3,10      # two cells, 200 initialisations each
    python experiments/run_trainability.py --dk 6,3 --n-inits 20     # the (6,3) N sweep, 20 each
    python experiments/run_trainability.py                           # all 30 recorded cells

A cell is (D, k, N). Without --cells or --dk every cell of
configs.TRAINABILITY_CELLS runs: the 27 cells of Fig. 4a and the N sweep, and
(4,2), (12,6), (14,7) at N = 10 for the D sweep. The protocol is
trainability.gradient_variance. Writes results/trainability.json after every
cell; --resume keeps the cells already there.
"""
import argparse
import json
import time

from common import RESULTS, save
from mp_qgnns.configs import TRAINABILITY_CELLS, TRAINABILITY_PROTOCOL
from mp_qgnns.trainability import gradient_variance


def triple(text):
    return tuple(int(v) for v in text.split(","))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", type=triple, nargs="+", default=None, help="D,k,N")
    ap.add_argument("--dk", type=triple, nargs="+", default=None, help="D,k: every recorded N")
    ap.add_argument("--n-inits", type=int, default=TRAINABILITY_PROTOCOL["n_inits"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.cells:
        cells = args.cells
    else:
        dks = args.dk or list(TRAINABILITY_CELLS)
        cells = [(D, k, N) for D, k in dks for N in TRAINABILITY_CELLS[(D, k)]]
    started = time.time()
    path = RESULTS / "trainability.json"
    rows = json.loads(path.read_text())["cells"] if args.resume and path.exists() else []
    done = {(r["D"], r["k"], r["N"], r["n_inits"]) for r in rows}

    print(f"{'D':>3} {'k':>3} {'N':>3} {'inits':>6} {'quantum mean var':>17} {'s / init':>9}")
    for D, k, N in cells:
        if (D, k, N, args.n_inits) in done:
            continue
        t0 = time.time()
        row = gradient_variance(N, D, k, n_inits=args.n_inits,
                                seed_base=TRAINABILITY_PROTOCOL["seed_base"],
                                input_seed=TRAINABILITY_PROTOCOL["input_seed"])
        row["elapsed_s"] = round(time.time() - t0, 1)
        rows.append(row)
        print(f"{D:>3} {k:>3} {N:>3} {args.n_inits:>6} {row['quantum_mean_var']:>17.6e} "
              f"{row['elapsed_s'] / args.n_inits:>9.2f}")
        save("trainability", {"protocol": TRAINABILITY_PROTOCOL, "cells": rows}, started)


if __name__ == "__main__":
    main()
