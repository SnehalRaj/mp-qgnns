"""CFI separation with the quantum model (Fig. 2a bars, Supplementary Note 3).

    python experiments/run_cfi_climb.py              # CFI(K3), j = 1, 2, 3, five seeds (~25 s)
    python experiments/run_cfi_climb.py --family prism --seeds 2   # small sanity pair (~3 s)

The model's message passing is frozen at initialisation and only the Fisher
readout's affine is trained (training.cfi.evaluate). A model that ascends the
hierarchy scores at chance for j below the pair's WL threshold and separates the
pair at it. The test split is not stratified, so "chance" is the majority-class
share of each seed's test split. Writes results/cfi_climb_<family>.json.
"""
import argparse
import time

import torch

from common import save
from mp_qgnns import EquivariantQGNN, evaluate, load_cfi, prism_vs_k33

torch.set_default_dtype(torch.float64)

FAMILIES = {"k3": lambda: load_cfi("k3"), "prism": prism_vs_k33}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", choices=list(FAMILIES), default="k3")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()

    started = time.time()
    a0, a1, n, sep = FAMILIES[args.family]()
    seeds = tuple(range(args.seeds))
    print(f"family={args.family} (n={n}, WL threshold j={sep})  seeds={len(seeds)}")
    print(f"{'j':>3} {'params':>8} {'test acc':>16} {'invariance':>11}")
    rows = []
    for j in range(1, sep + 1):
        res = evaluate(lambda j=j: EquivariantQGNN(n, j), a0, a1, n, j, seeds=seeds,
                       epochs=args.epochs)
        res["n_params_model"] = sum(p.numel() for p in EquivariantQGNN(n, j).parameters())
        res["n_params_trained"] = 2
        rows.append(res)
        print(f"{j:>3} {res['n_params_model']:>8,} {res['test_acc_mean']:>7.3f} +/- {res['test_acc_std']:.3f}"
              f" {res['invariance_spread_max']:>11.1e}   per seed {[round(a, 3) for a in res['per_seed_acc']]}")
    print("params: model parameters, all frozen at initialisation; 2 readout parameters are trained")
    save(f"cfi_climb_{args.family}", {"family": args.family, "n": n, "wl_threshold": sep,
                                      "seeds": list(seeds), "epochs": args.epochs, "rows": rows},
         started)


if __name__ == "__main__":
    main()
