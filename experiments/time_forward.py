"""Build + forward + backward time of one gradient-variance initialisation (Supp. Tables 6 and 7).

    python experiments/time_forward.py                       # the seven cells of Tables 6 and 7, ~1 min
    python experiments/time_forward.py --cells 6,3,5 6,3,10  # chosen (D, k, N) cells
    python experiments/time_forward.py --quick               # N = 5 and 10 only, seconds

One pass does the work of one initialisation of trainability.gradient_variance:
it builds the model of configs.TRAINABILITY_CONFIG at (D, k) for N cities, runs
it on one instance and backpropagates the mean edge logit. The script uses one
thread. It times a first pass per cell, which also builds the cached index
tables of the simulated sector. It then reports the median of --repeats further
passes: the wall time and the CPU time of the whole pass, and the wall time of
the forward and backward part without the model build. The CPU time does not
grow when other jobs share the machine. The script prints the machine and fits
the CPU time against the subspace dimension binom(N+D, k+1), as the SI text does
for the paper's column (D_sub^1.1 across N, D_sub^1.3 across (D, k)).

The paper's column is the wall time of 200 initialisations of the authors'
research code divided by 200, on one CPU core of the cluster. This script times
the model of this repository. On an Apple M2 its passes take 0.03 to 4.5 s, and
the largest cells need about 1.4 GB of memory. Writes results/time_forward.json.
"""
import argparse
import os
import platform
import statistics
import subprocess
import time
from math import comb

import numpy as np
import torch

from common import save
from mp_qgnns.configs import TRAINABILITY_CONFIG, TRAINABILITY_PROTOCOL
from mp_qgnns.models.tsp import build_tsp_model

# (D, k, N) -> seconds per initialisation in the paper's build+fwd+bwd column, research code
# (Supp. Table 6: (6, 3); Table 7: N = 20).
PAPER = {(6, 3, 5): 0.07, (6, 3, 10): 0.12, (6, 3, 20): 1.0, (6, 3, 30): 7.1, (6, 3, 50): 114,
         (8, 4, 20): 8.4, (10, 5, 20): 116}


def cpu_name() -> str:
    for cmd in (["sysctl", "-n", "machdep.cpu.brand_string"], ["lscpu"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        for line in out.splitlines():
            if cmd[0] == "sysctl" or line.startswith("Model name"):
                return line.split(":", 1)[-1].strip()
    return platform.processor() or "unknown"


def one_pass(N: int, D: int, k: int, coords: torch.Tensor, seed: int) -> tuple[float, float, float]:
    """Wall seconds of the whole pass, CPU seconds of the whole pass, wall seconds of fwd + bwd."""
    torch.manual_seed(seed)
    t0, c0 = time.perf_counter(), time.process_time()
    model = build_tsp_model(N, {**TRAINABILITY_CONFIG, "D": D, "k": k}).eval()
    t1 = time.perf_counter()
    model(coords).mean().backward()
    t2, c2 = time.perf_counter(), time.process_time()
    return t2 - t0, c2 - c0, t2 - t1


def slope(dims, seconds) -> float:
    return float(np.polyfit(np.log(dims), np.log(seconds), 1)[0])


def triple(text):
    return tuple(int(v) for v in text.split(","))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", type=triple, nargs="+", default=list(PAPER), help="D,k,N")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="(6,3) at N = 5 and 10")
    args = ap.parse_args()
    cells = [(6, 3, 5), (6, 3, 10)] if args.quick else args.cells

    torch.set_num_threads(1)
    load = [round(x, 1) for x in os.getloadavg()] if hasattr(os, "getloadavg") else None
    machine = {"cpu": cpu_name(), "platform": platform.platform(), "torch_threads": torch.get_num_threads(),
               "torch": torch.__version__, "dtype": str(torch.get_default_dtype()), "load_average": load}
    print(f"machine: {machine['cpu']}, {machine['platform']}, torch {machine['torch']}, "
          f"{machine['torch_threads']} thread, load average {machine['load_average']}")
    started = time.time()
    rows = []
    print(f"{'D':>3} {'k':>2} {'N':>3} {'qubits':>6} {'subspace':>9} {'first (s)':>9} {'wall (s)':>9}"
          f" {'CPU (s)':>9} {'fwd+bwd (s)':>11} {'paper (s)':>9}")
    for D, k, N in cells:
        seed = TRAINABILITY_PROTOCOL["input_seed"]
        coords = torch.rand(1, N, 2, generator=torch.Generator().manual_seed(seed))
        first = one_pass(N, D, k, coords, seed=0)[0]
        times = [one_pass(N, D, k, coords, seed=i + 1) for i in range(args.repeats)]
        row = {"D": D, "k": k, "N": N, "qubits": N + D, "subspace_dim": comb(N + D, k + 1),
               "first_pass_s": first, "repeats": args.repeats, "wall_s": [t[0] for t in times],
               "cpu_s": [t[1] for t in times], "fwd_bwd_wall_s": [t[2] for t in times],
               "wall_median_s": statistics.median(t[0] for t in times),
               "cpu_median_s": statistics.median(t[1] for t in times),
               "fwd_bwd_median_s": statistics.median(t[2] for t in times), "paper_s": PAPER.get((D, k, N))}
        rows.append(row)
        paper = f"{row['paper_s']:>9}" if row["paper_s"] is not None else f"{'-':>9}"
        print(f"{D:>3} {k:>2} {N:>3} {N + D:>6} {row['subspace_dim']:>9,} {first:>9.3f}"
              f" {row['wall_median_s']:>9.3f} {row['cpu_median_s']:>9.3f}"
              f" {row['fwd_bwd_median_s']:>11.3f} {paper}")

    fits = {}
    for name, keep in (("across N at (6,3)", lambda r: (r["D"], r["k"]) == (6, 3)),
                       ("across (D,k) at N = 20", lambda r: r["N"] == 20)):
        sel = [r for r in rows if keep(r)]
        if len(sel) < 2:
            continue
        dims = [r["subspace_dim"] for r in sel]
        here = slope(dims, [r["cpu_median_s"] for r in sel])
        paper = slope(dims, [PAPER[r["D"], r["k"], r["N"]] for r in sel]) if all(
            (r["D"], r["k"], r["N"]) in PAPER for r in sel) else None
        fits[name] = {"cells": [(r["D"], r["k"], r["N"]) for r in sel], "exponent": here,
                      "paper_exponent": paper}
        print(f"time ~ subspace^p {name}: p = {here:.2f} here"
              + (f", {paper:.2f} from the paper's column" if paper is not None else ""))
    save("time_forward", {"machine": machine, "rows": rows, "fits": fits}, started)


if __name__ == "__main__":
    main()
