"""A classical GCN against the QGNN at matched parameter counts on TSP-5 (main text, TSP section).

    python experiments/generate_tsp.py --n-cities 5 --train 50000 --test 10000   # once
    python experiments/run_pareto.py --params                         # parameter count of every grid point
    python experiments/run_pareto.py --models gcn --seeds 42
    python experiments/run_pareto.py                                  # both grids, three seeds
    python experiments/run_pareto.py --quick

Grids of configs.PARETO_GCN_GRID (models.gcn.TSPGCN, 305 to 30,721 parameters)
and configs.PARETO_QGNN_GRID (the TSP-5 model at readout width 32, 3,020 to
3,215). Each point trains with configs.EARLY_TSP5_PROTOCOL, except that epochs
and learning rate follow the parameter count (configs.PARETO_SCHEDULE). Writes
results/pareto*.json.
"""
import argparse
import time

import numpy as np

from common import save
from mp_qgnns.configs import (EARLY_TSP5_PROTOCOL, PARETO_GCN_GRID, PARETO_QGNN, PARETO_QGNN_GRID,
                              PARETO_SCHEDULE, PARETO_SEEDS, TSP_CONFIGS)
from mp_qgnns.models.gcn import TSPGCN
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.tsp import fit_and_test
from run_tsp import load_data


def grid(models):
    points = []
    if "gcn" in models:
        points += [("gcn", {"hidden": h, "depth": d}) for h, d in PARETO_GCN_GRID]
    if "qgnn" in models:
        points += [("qgnn", {"num_layers": L, "num_pyramids": P}) for L, P in PARETO_QGNN_GRID]
    return points


def build(model, point):
    if model == "gcn":
        return TSPGCN(point["hidden"], point["depth"])
    return build_tsp_model(5, {**TSP_CONFIGS[5], **PARETO_QGNN, **point})


def schedule(n_params):
    return next((epochs, lr) for bound, epochs, lr in PARETO_SCHEDULE if n_params < bound)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", choices=["gcn", "qgnn"], default=["gcn", "qgnn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(PARETO_SEEDS))
    ap.add_argument("--params", action="store_true", help="print parameter counts and exit")
    ap.add_argument("--quick", action="store_true", help="500 train / 200 val / 200 test, 3 epochs, one seed")
    args = ap.parse_args()

    started = time.time()
    points = grid(args.models)
    if args.params:
        for model, point in points:
            n = sum(p.numel() for p in build(model, point).parameters())
            print(f"{model:>4} {point}: {n:,} parameters, {schedule(n)[0]} epochs at lr {schedule(n)[1]}")
        return
    sizes = {"train": EARLY_TSP5_PROTOCOL["n_train"], "val": EARLY_TSP5_PROTOCOL["n_val"],
             "test": EARLY_TSP5_PROTOCOL["n_test"]}
    if args.quick:
        sizes, args.seeds = {"train": 500, "val": 200, "test": 200}, args.seeds[:1]
    data = load_data(5, sizes)
    rows = []
    for model, point in points:
        n_params = sum(p.numel() for p in build(model, point).parameters())
        epochs, lr = schedule(n_params)
        cfg = {**EARLY_TSP5_PROTOCOL, "epochs": 3 if args.quick else epochs, "lr": lr}
        for seed in args.seeds:
            t0 = time.time()
            res = fit_and_test(lambda: build(model, point), data["train"][:2], data["val"][:2], data["test"],
                               cfg, seed, patience=cfg["patience"])
            res.pop("model")
            rows.append({"model": model, "config": point, "seed": seed, "n_params": n_params,
                         "epochs": cfg["epochs"], "lr": lr, **res, "train_time_s": round(time.time() - t0, 1)})
            print(f"{model:>4} {point} seed {seed}: {n_params:,} parameters, test BCE {res['test_bce']:.4f}, "
                  f"tour ratio {res['tour_mean']:.4f}")
    print(f"\n{'model':>5} {'params':>7} {'test BCE':>17}")
    for model, point in points:
        sel = [r for r in rows if r["model"] == model and r["config"] == point]
        bce = [r["test_bce"] for r in sel]
        print(f"{model:>5} {sel[0]['n_params']:>7,} {np.mean(bce):>8.4f} +/- {np.std(bce):.4f}")
    save("pareto" + ("_quick" if args.quick else ""), {"sizes": sizes, "rows": rows}, started)


if __name__ == "__main__":
    main()
