"""Gradient variance at random initialisation (Fig. 4a, Supplementary Fig. 1 and Table 8).

    python experiments/run_trainability.py --cells 6,3,5 6,3,10      # two cells, 200 initialisations each
    python experiments/run_trainability.py --dk 6,3 --n-inits 20     # the (6,3) N sweep, 20 each
    python experiments/run_trainability.py                           # all 30 recorded cells

A cell is (D, k, N). Without --cells or --dk every cell of
configs.TRAINABILITY_CELLS runs: the 27 cells of Fig. 4a and the N sweep, and
(4,2), (12,6), (14,7) at N = 10 for the D sweep. The protocol is
trainability.gradient_variance: initialisation i seeds torch with
--seed-base + i, and the one input instance comes from a generator seeded with
--input-seed (the paper: 0 and 42). Writes results/trainability.json after every
cell; --resume keeps the cells already there. A run of fewer cells or
initialisations, other seeds, or a run while that record exists, writes
results/trainability-<UTC time>.json instead, unless it resumes or has --overwrite.
At the end the script prints the cells of Supplementary Table 8 next to the paper.
"""
import argparse
import json
import time

from common import RESULTS, save
from mp_qgnns.configs import TRAINABILITY_CELLS, TRAINABILITY_PROTOCOL
from mp_qgnns.trainability import gradient_variance
from mp_qgnns.training.runs import record_name, set_deterministic
from summarise_records import load_record, print_comparison

TOLERANCE = """expected agreement with the paper (Supplementary Table 8):
  No training is involved: with the paper's seeds and 200 initialisations, a run
  gives the recorded variance up to floating-point rounding. The check allows a
  relative difference of 1e-3."""


def table8():
    """(D, k, N) -> row label of the Supplementary Table 8 record."""
    return {(r["key"]["D"], r["key"]["k"], r["key"]["N"]): r["label"]
            for r in load_record("supp_table_08_gradient_variance")["rows"]}


def compare(rows):
    labels, record = table8(), load_record("supp_table_08_gradient_variance")
    out = []
    for row in rows:
        label = labels.get((row["D"], row["k"], row["N"]))
        if label is None:
            continue
        cell = next(r for r in record["rows"] if r["label"] == label)["cells"]["Var"]
        out.append({"label": f"(D,k,N)=({row['D']},{row['k']},{row['N']}), {row['n_inits']} inits",
                    "paper": {"value": cell["value"], "paper": cell["paper"]},
                    "ours": row["quantum_mean_var"], "tol": 1e-3 * cell["value"]})
    if out:
        return print_comparison("Supplementary Table 8, mean per-tensor gradient variance", out,
                                "relative difference 1e-3")
    return None


def triple(text):
    return tuple(int(v) for v in text.split(","))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", type=triple, nargs="+", default=None, help="D,k,N")
    ap.add_argument("--dk", type=triple, nargs="+", default=None, help="D,k: every recorded N")
    ap.add_argument("--n-inits", type=int, default=TRAINABILITY_PROTOCOL["n_inits"])
    ap.add_argument("--seed-base", type=int, default=TRAINABILITY_PROTOCOL["seed_base"],
                    help="initialisation i uses torch seed seed_base + i")
    ap.add_argument("--input-seed", type=int, default=TRAINABILITY_PROTOCOL["input_seed"],
                    help="seed of the generator that draws the one input instance")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing results/trainability.json")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    if args.cells:
        cells = args.cells
    else:
        dks = args.dk or list(TRAINABILITY_CELLS)
        cells = [(D, k, N) for D, k in dks for N in TRAINABILITY_CELLS[(D, k)]]
    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
    protocol = {"n_inits": args.n_inits, "seed_base": args.seed_base, "input_seed": args.input_seed}
    every = [(D, k, N) for (D, k), ns in TRAINABILITY_CELLS.items() for N in ns]
    partial = sorted(cells) != sorted(every) or protocol != TRAINABILITY_PROTOCOL
    name = record_name(RESULTS, "trainability", partial=partial, resume=args.resume, overwrite=args.overwrite)
    path = RESULTS / f"{name}.json"
    rows = json.loads(path.read_text())["cells"] if args.resume and path.exists() else []
    done = {(r["D"], r["k"], r["N"], r["n_inits"], r.get("seed_base", 0), r.get("input_seed", 42))
            for r in rows}

    print(f"{'D':>3} {'k':>3} {'N':>3} {'inits':>6} {'quantum mean var':>17} {'s / init':>9}")
    for D, k, N in cells:
        if (D, k, N, args.n_inits, args.seed_base, args.input_seed) in done:
            continue
        t0 = time.time()
        row = gradient_variance(N, D, k, n_inits=args.n_inits, seed_base=args.seed_base,
                                input_seed=args.input_seed)
        row.update(seed_base=args.seed_base, input_seed=args.input_seed,
                   elapsed_s=round(time.time() - t0, 1))
        rows.append(row)
        print(f"{D:>3} {k:>3} {N:>3} {args.n_inits:>6} {row['quantum_mean_var']:>17.6e} "
              f"{row['elapsed_s'] / args.n_inits:>9.2f}")
        save(name, {"protocol": protocol, "determinism": determinism, "cells": rows}, started)
    paper = [r for r in rows if (r.get("seed_base", 0), r.get("input_seed", 42), r["n_inits"])
             == (TRAINABILITY_PROTOCOL["seed_base"], TRAINABILITY_PROTOCOL["input_seed"],
                 TRAINABILITY_PROTOCOL["n_inits"])]
    comparison = compare(paper)
    if comparison:
        save(name, {"protocol": protocol, "determinism": determinism, "cells": rows,
                    "paper_comparison": comparison}, started)


if __name__ == "__main__":
    main()
