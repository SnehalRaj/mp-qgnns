"""Nearest-neighbour pyramid against Ehrlich connectivity on TSP-5 (Supplementary Table 12).

    python experiments/generate_tsp.py --n-cities 5 --train 50000 --test 10000   # once
    python experiments/run_gate_ablation.py --variance                # the variance column, ~10 s
    python experiments/run_gate_ablation.py --arms pyramid ehrlich --seeds 42
    python experiments/run_gate_ablation.py                           # every arm and seed
    python experiments/run_gate_ablation.py --quick

--variance measures the gradient variance at random initialisation
(trainability.gradient_variance at configs.GATE_VARIANCE_CELL) for both
ansatzes; the table reports the mean over the four trainable-layer tensors.
Otherwise each arm of configs.GATE_ABLATION_ARMS trains on TSP-5 with
configs.EARLY_TSP5_PROTOCOL: the pyramid model (5,813 parameters), the Ehrlich
model (5,829) and "identity", the pyramid model with every quantum angle set to
zero and frozen (5,698 trainable). Writes results/gate_ablation*.json.
"""
import argparse
import time

import numpy as np

from common import save
from mp_qgnns.configs import (EARLY_TSP5_PROTOCOL, GATE_ABLATION_ARMS, GATE_ABLATION_SEEDS,
                              GATE_VARIANCE_CELL, TSP_CONFIGS)
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.trainability import gradient_variance
from mp_qgnns.training.tsp import fit_and_test, freeze
from run_tsp import load_data


def build(arm):
    model = build_tsp_model(5, {**TSP_CONFIGS[5], **GATE_ABLATION_ARMS[arm]})
    if arm == "identity":
        freeze(model, "quantum", zero=True)
    return model


def variance(started):
    cell, rows = GATE_VARIANCE_CELL, {}
    for ansatz in ("pyramid", "ehrlich"):
        row = gradient_variance(cell["N"], cell["D"], cell["k"], n_inits=cell["n_inits"], ansatz=ansatz)
        row["W_mean_var"] = float(np.mean([v for name, v in row["per_param_var"].items()
                                           if name.startswith("trainable_layers")]))
        rows[ansatz] = row
        print(f"{ansatz:>8}: per-parameter variance of W {row['W_mean_var']:.3e} "
              f"({row['n_quantum_params']} quantum parameters)")
    ratio = rows["pyramid"]["W_mean_var"] / rows["ehrlich"]["W_mean_var"]
    print(f"pyramid / Ehrlich: {ratio:.1f}")
    save("gate_ablation_variance", {"cell": cell, "ratio": ratio, "rows": rows}, started)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variance", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=list(GATE_ABLATION_ARMS), default=list(GATE_ABLATION_ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(GATE_ABLATION_SEEDS))
    ap.add_argument("--quick", action="store_true", help="500 train / 200 val / 200 test, 3 epochs, one seed")
    args = ap.parse_args()

    started = time.time()
    if args.variance:
        return variance(started)
    cfg = dict(EARLY_TSP5_PROTOCOL)
    sizes = {"train": cfg["n_train"], "val": cfg["n_val"], "test": cfg["n_test"]}
    if args.quick:
        sizes, cfg["epochs"], args.seeds = {"train": 500, "val": 200, "test": 200}, 3, args.seeds[:1]
    data = load_data(5, sizes)
    rows = []
    for arm in args.arms:
        for seed in args.seeds:
            t0 = time.time()
            res = fit_and_test(lambda: build(arm), data["train"][:2], data["val"][:2], data["test"],
                               cfg, seed, patience=cfg["patience"])
            model = res.pop("model")
            rows.append({"arm": arm, "seed": seed,
                         "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                         **res, "train_time_s": round(time.time() - t0, 1)})
            print(f"{arm:>8} seed {seed}: {rows[-1]['trainable_params']} trainable, test BCE "
                  f"{res['test_bce']:.4f}, tour ratio {res['tour_mean']:.4f}, {res['epochs_run']} epochs")
    for arm in args.arms:
        bce = [r["test_bce"] for r in rows if r["arm"] == arm]
        tour = [r["tour_mean"] for r in rows if r["arm"] == arm]
        print(f"{arm:>8}: test BCE {np.mean(bce):.3f} +/- {np.std(bce):.3f}, tour ratio {np.mean(tour):.3f}")
    save("gate_ablation" + ("_quick" if args.quick else ""),
         {"protocol": cfg, "sizes": sizes, "rows": rows}, started)


if __name__ == "__main__":
    main()
