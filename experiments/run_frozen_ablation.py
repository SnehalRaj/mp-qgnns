"""Frozen-parameter ablation on TSP-5 (Supplementary Table 13).

    python experiments/generate_tsp.py --n-cities 5 --train 50000 --test 10000   # once
    python experiments/run_frozen_ablation.py --regimes full freeze_quantum --seeds 42
    python experiments/run_frozen_ablation.py                         # every regime and seed
    python experiments/run_frozen_ablation.py --quick

The TSP-5 model trains with configs.EARLY_TSP5_PROTOCOL under three regimes:
all 5,813 parameters, "freeze_quantum" (the 115 angles of the trainable layers
and the final pyramid stay at their initial values: the table's classical-only
row) and "freeze_classical" (the other 5,698 stay: quantum-only). Writes
results/frozen_ablation*.json.
"""
import argparse
import time

import numpy as np

from common import save
from mp_qgnns.configs import EARLY_TSP5_PROTOCOL, FROZEN_REGIMES, FROZEN_SEEDS, TSP_CONFIGS
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.tsp import fit_and_test, freeze
from run_tsp import load_data


def build(regime):
    model = build_tsp_model(5, TSP_CONFIGS[5])
    if regime != "full":
        freeze(model, regime.removeprefix("freeze_"))
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regimes", nargs="+", choices=FROZEN_REGIMES, default=list(FROZEN_REGIMES))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(FROZEN_SEEDS))
    ap.add_argument("--quick", action="store_true", help="500 train / 200 val / 200 test, 3 epochs, one seed")
    args = ap.parse_args()

    started = time.time()
    cfg = dict(EARLY_TSP5_PROTOCOL)
    sizes = {"train": cfg["n_train"], "val": cfg["n_val"], "test": cfg["n_test"]}
    if args.quick:
        sizes, cfg["epochs"], args.seeds = {"train": 500, "val": 200, "test": 200}, 3, args.seeds[:1]
    data = load_data(5, sizes)
    rows = []
    for regime in args.regimes:
        for seed in args.seeds:
            t0 = time.time()
            res = fit_and_test(lambda: build(regime), data["train"][:2], data["val"][:2], data["test"],
                               cfg, seed, patience=cfg["patience"])
            model = res.pop("model")
            rows.append({"regime": regime, "seed": seed,
                         "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                         **res, "train_time_s": round(time.time() - t0, 1)})
            print(f"{regime:>16} seed {seed}: {rows[-1]['trainable_params']} trainable, test BCE "
                  f"{res['test_bce']:.4f}, tour ratio {res['tour_mean']:.4f}, {res['epochs_run']} epochs")
    for regime in args.regimes:
        bce = [r["test_bce"] for r in rows if r["regime"] == regime]
        tour = [r["tour_mean"] for r in rows if r["regime"] == regime]
        ddof = 1 if len(bce) > 1 else 0
        print(f"{regime:>16}: test BCE {np.mean(bce):.3f} +/- {np.std(bce, ddof=ddof):.3f}, "
              f"tour ratio {np.mean(tour):.3f} +/- {np.std(tour, ddof=ddof):.3f} (sample s.d.)")
    save("frozen_ablation" + ("_quick" if args.quick else ""),
         {"protocol": cfg, "sizes": sizes, "rows": rows}, started)


if __name__ == "__main__":
    main()
