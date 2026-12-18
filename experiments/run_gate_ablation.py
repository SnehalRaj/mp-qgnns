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
zero and frozen (5,698 trainable). Writes results/gate_ablation*.json. A run of
fewer arms or seeds, or a run while that record exists, writes
results/gate_ablation-<UTC time>.json instead, unless it has --overwrite. The
spread is the SD over seeds with divisor n, as Supplementary Table 12. At the
end the script prints its values next to the paper's.
"""
import argparse
import time

import numpy as np

from common import RESULTS, save
from mp_qgnns.configs import (EARLY_TSP5_PROTOCOL, GATE_ABLATION_ARMS, GATE_ABLATION_SEEDS,
                              GATE_VARIANCE_CELL, TSP_CONFIGS)
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.trainability import gradient_variance
from mp_qgnns.training.tsp import fit_and_test, freeze
from mp_qgnns.training.runs import MANUAL_STOP, record_name, seed_sd, set_deterministic
from run_tsp import load_data
from summarise_records import load_record, paper_stats, print_comparison

TOLERANCE = """expected agreement with the paper (Supplementary Table 12):
  Var at init.: no training is involved, so a run gives the recorded variance
    and their ratio (52.6) up to a relative difference of 1e-3.
  Test BCE, tour ratio: training on other hardware changes the result; expect
    the mean over the five seeds within two paper seed SDs (divisor n)."""
ROWS = {"pyramid": "Nearest-neighbour pyramid", "ehrlich": "Ehrlich connectivity"}


def build(arm):
    model = build_tsp_model(5, {**TSP_CONFIGS[5], **GATE_ABLATION_ARMS[arm]})
    if arm == "identity":
        freeze(model, "quantum", zero=True)
    return model


def variance(started, overwrite=False):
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
    record = load_record("supp_table_12_gate_ablation")
    paper = {x["label"]: x["cells"]["Var at init."]["value"] for x in record["rows"]}
    paper_ratio = paper[ROWS["pyramid"]] / paper[ROWS["ehrlich"]]
    comparison = print_comparison(
        "Supplementary Table 12, variance at initialisation",
        [{"label": f"{ROWS[a]}, Var at init.", "paper": {"value": paper[ROWS[a]]},
          "ours": rows[a]["W_mean_var"], "tol": 1e-3 * paper[ROWS[a]]} for a in ROWS]
        + [{"label": "pyramid / Ehrlich ratio (SI: 52.6)", "paper": {"value": paper_ratio},
            "ours": ratio, "tol": 1e-3 * paper_ratio}],
        "relative difference 1e-3")
    save(record_name(RESULTS, "gate_ablation_variance", partial=False, overwrite=overwrite),
         {"cell": cell, "ratio": ratio, "rows": rows, "paper_comparison": comparison}, started)


def compare(rows, seeds):
    out = []
    for arm, label in ROWS.items():
        r = [x for x in rows if x["arm"] == arm]
        if not r:
            continue
        for column, key in (("Test BCE", "test_bce"), ("Tour ratio", "tour_mean")):
            out.append({"label": f"{label}, {column}",
                        "paper": paper_stats("supp_table_12_gate_ablation", label, column),
                        "ours": [x[key] for x in r], "ddof": 0})
    if out:
        return print_comparison("Supplementary Table 12, training on TSP-5", out,
                                "two paper seed SDs (divisor n)")
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variance", action="store_true")
    ap.add_argument("--arms", nargs="+", choices=list(GATE_ABLATION_ARMS), default=list(GATE_ABLATION_ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(GATE_ABLATION_SEEDS))
    ap.add_argument("--quick", action="store_true", help="500 train / 200 val / 200 test, 3 epochs, one seed")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing record of the same name")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
    if args.variance:
        return variance(started, args.overwrite)
    cfg = dict(EARLY_TSP5_PROTOCOL)
    sizes = {"train": cfg["n_train"], "val": cfg["n_val"], "test": cfg["n_test"]}
    if args.quick:
        sizes, cfg["epochs"], args.seeds = {"train": 500, "val": 200, "test": 200}, 3, args.seeds[:1]
    data = load_data(5, sizes)
    rows, stopped = [], False
    for arm in args.arms:
        for seed in args.seeds:
            if stopped:
                break
            t0 = time.time()
            res = fit_and_test(lambda: build(arm), data["train"][:2], data["val"][:2], data["test"],
                               cfg, seed, patience=cfg["patience"])
            model = res.pop("model")
            rows.append({"arm": arm, "seed": seed,
                         "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                         **res, "train_time_s": round(time.time() - t0, 1)})
            print(f"{arm:>8} seed {seed}: {rows[-1]['trainable_params']} trainable, test BCE "
                  f"{res['test_bce']:.4f}, tour ratio {res['tour_mean']:.4f}, {res['epochs_run']} epochs "
                  f"({res['end_reason']})")
            stopped = res["end_reason"] == MANUAL_STOP
    print("\n+/- over seeds: SD with divisor n, as Supplementary Table 12")
    for arm in args.arms:
        bce = [r["test_bce"] for r in rows if r["arm"] == arm]
        tour = [r["tour_mean"] for r in rows if r["arm"] == arm]
        if bce:
            print(f"{arm:>8}: test BCE {np.mean(bce):.3f} +/- {seed_sd(bce, 0):.3f}, "
                  f"tour ratio {np.mean(tour):.3f}")
    partial = (sorted(args.arms) != sorted(GATE_ABLATION_ARMS)
               or sorted(args.seeds) != sorted(GATE_ABLATION_SEEDS) or stopped)
    name = "gate_ablation" + ("_quick" if args.quick else "")
    name = record_name(RESULTS, name, partial=partial and not args.quick,
                       overwrite=args.overwrite or args.quick)
    payload = {"protocol": cfg, "sizes": sizes, "determinism": determinism, "sd_ddof": 0, "rows": rows}
    if not args.quick:
        payload["paper_comparison"] = compare(rows, args.seeds)
    save(name, payload, started)


if __name__ == "__main__":
    main()
