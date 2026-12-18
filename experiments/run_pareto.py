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
results/pareto*.json. A run of fewer models or seeds, or a run while that record
exists, writes results/pareto-<UTC time>.json instead, unless it has --overwrite.
The spread is the SD over seeds with divisor n - 1. The paper states the result
in words and prints no value; at the end the script prints its values next to
the research record behind that sentence (paper_results/tables/main_text_gcn_comparison).
"""
import argparse
import ast
import time

import numpy as np

from common import RESULTS, save
from mp_qgnns.configs import (EARLY_TSP5_PROTOCOL, PARETO_GCN_GRID, PARETO_QGNN, PARETO_QGNN_GRID,
                              PARETO_SCHEDULE, PARETO_SEEDS, TSP_CONFIGS)
from mp_qgnns.models.gcn import TSPGCN
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.tsp import fit_and_test
from mp_qgnns.training.runs import MANUAL_STOP, record_name, seed_sd, set_deterministic
from run_tsp import load_data
from summarise_records import load_record, paper_stats, print_comparison

TOLERANCE = """expected agreement with the research record:
  Parameter counts must agree exactly. Training on other hardware changes the
  test BCE; expect the mean over the three seeds within two record seed SDs
  (divisor n - 1)."""
RECORD = "main_text_gcn_comparison"


def record_label(model, point):
    """The record's row label of one grid point."""
    for row in load_record(RECORD)["rows"]:
        cfg = ast.literal_eval(row["key"]["config"])
        if model == "gcn" and row["key"]["model"] == "GCN" and \
                (cfg["hidden_dim"], cfg["depth"]) == (point["hidden"], point["depth"]):
            return row["label"]
        if model == "qgnn" and row["key"]["model"] == "QGCN" and \
                (cfg["num_layers"], cfg["num_pyramids_per_layer"]) == (point["num_layers"], point["num_pyramids"]):
            return row["label"]
    return None


def compare(rows, points):
    out = []
    for model, point in points:
        sel = [r for r in rows if r["model"] == model and r["config"] == point]
        label = record_label(model, point)
        if not sel or label is None:
            continue
        out.append({"label": f"{label}, params", "paper": paper_stats(RECORD, label, "Params"),
                    "ours": sel[0]["n_params"], "tol": 0})
        out.append({"label": f"{label}, test BCE", "paper": paper_stats(RECORD, label, "Test BCE"),
                    "ours": [r["test_bce"] for r in sel], "ddof": 1})
    return print_comparison("GCN against QGNN on TSP-5 (research record; the paper prints no value)",
                            out, "parameters exact; two record seed SDs (divisor n - 1)")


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
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=["gcn", "qgnn"], default=["gcn", "qgnn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(PARETO_SEEDS))
    ap.add_argument("--params", action="store_true", help="print parameter counts and exit")
    ap.add_argument("--quick", action="store_true", help="500 train / 200 val / 200 test, 3 epochs, one seed")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing record of the same name")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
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
    rows, stopped = [], False
    for model, point in points:
        n_params = sum(p.numel() for p in build(model, point).parameters())
        epochs, lr = schedule(n_params)
        cfg = {**EARLY_TSP5_PROTOCOL, "epochs": 3 if args.quick else epochs, "lr": lr}
        for seed in args.seeds:
            if stopped:
                break
            t0 = time.time()
            res = fit_and_test(lambda: build(model, point), data["train"][:2], data["val"][:2], data["test"],
                               cfg, seed, patience=cfg["patience"])
            res.pop("model")
            rows.append({"model": model, "config": point, "seed": seed, "n_params": n_params,
                         "epochs": cfg["epochs"], "lr": lr, **res, "train_time_s": round(time.time() - t0, 1)})
            print(f"{model:>4} {point} seed {seed}: {n_params:,} parameters, test BCE {res['test_bce']:.4f}, "
                  f"tour ratio {res['tour_mean']:.4f}, {res['epochs_run']} epochs ({res['end_reason']})")
            stopped = res["end_reason"] == MANUAL_STOP
    print("\n+/- over seeds: SD with divisor n - 1")
    print(f"{'model':>5} {'params':>7} {'test BCE':>17}")
    for model, point in points:
        sel = [r for r in rows if r["model"] == model and r["config"] == point]
        if not sel:
            continue
        bce = [r["test_bce"] for r in sel]
        print(f"{model:>5} {sel[0]['n_params']:>7,} {np.mean(bce):>8.4f} +/- {seed_sd(bce, 1):.4f}")
    partial = (sorted(args.models) != ["gcn", "qgnn"] or sorted(args.seeds) != sorted(PARETO_SEEDS)
               or stopped)
    name = "pareto" + ("_quick" if args.quick else "")
    name = record_name(RESULTS, name, partial=partial and not args.quick,
                       overwrite=args.overwrite or args.quick)
    payload = {"sizes": sizes, "determinism": determinism, "sd_ddof": 1, "rows": rows}
    if not args.quick:
        payload["paper_comparison"] = compare(rows, points)
    save(name, payload, started)


if __name__ == "__main__":
    main()
