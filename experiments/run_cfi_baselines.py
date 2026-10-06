"""Classical baselines on CFI(K3): 1-WL GIN (Fig. 2a line) and PPGN (Supplementary Note 3).

    python experiments/run_cfi_baselines.py                 # GIN and PPGN, 3 budgets x 5 seeds (~1 min)
    python experiments/run_cfi_baselines.py --models gin

Same graphs, relabellings and splits as run_cfi_climb.py. Unlike the quantum
model, the baselines are trained end to end (Adam 1e-3, batch 32, BCE, early
stopping on validation accuracy with patience 30, at most 200 epochs). Writes
results/cfi_baselines.json.
"""
import argparse
import time

import numpy as np
import torch

from common import save
from mp_qgnns import BASELINE_CONFIGS, evaluate_baseline, load_cfi

torch.set_default_dtype(torch.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", choices=list(BASELINE_CONFIGS), default=["gin", "ppgn"])
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    started = time.time()
    a0, a1, n, _ = load_cfi("k3")
    seeds = tuple(range(args.seeds))
    runs, summary = [], {}
    for name in args.models:
        accs = []
        for cfg in BASELINE_CONFIGS[name]:
            res = evaluate_baseline(name, cfg, a0, a1, seeds=seeds)
            runs.append(res)
            accs += res["per_seed_acc"]
            print(f"{name:>5} {res['n_params']:>6,} params  {res['test_acc_mean']:.3f} +/- {res['test_acc_std']:.3f}")
        summary[name] = {"mean": float(np.mean(accs)), "std": float(np.std(accs)), "n_runs": len(accs)}
        print(f"{name:>5} over all budgets and seeds: {summary[name]['mean']:.3f} +/- {summary[name]['std']:.3f}"
              f" ({len(accs)} runs)")
    save("cfi_baselines", {"seeds": list(seeds), "runs": runs, "summary": summary}, started)


if __name__ == "__main__":
    main()
