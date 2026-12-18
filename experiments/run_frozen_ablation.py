"""Frozen-parameter ablation on TSP-5 (Supplementary Table 13).

    python experiments/generate_tsp.py --n-cities 5 --train 50000 --test 10000   # once
    python experiments/run_frozen_ablation.py --regimes full freeze_quantum --seeds 42
    python experiments/run_frozen_ablation.py                         # every regime and seed
    python experiments/run_frozen_ablation.py --quick

The TSP-5 model trains with configs.EARLY_TSP5_PROTOCOL under three regimes:
all 5,813 parameters, "freeze_quantum" (the 115 angles of the trainable layers
and the final pyramid stay at their initial values: the table's classical-only
row) and "freeze_classical" (the other 5,698 stay: quantum-only). Writes
results/frozen_ablation*.json. A run of fewer regimes or seeds, or a run while
that record exists, writes results/frozen_ablation-<UTC time>.json instead,
unless it has --overwrite. The spread is the SD over seeds with divisor n - 1,
as Supplementary Table 13. At the end the script prints its values next to the
paper's.
"""
import argparse
import time

import numpy as np

from common import RESULTS, save
from mp_qgnns.configs import EARLY_TSP5_PROTOCOL, FROZEN_REGIMES, FROZEN_SEEDS, TSP_CONFIGS
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.tsp import fit_and_test, freeze
from mp_qgnns.training.runs import MANUAL_STOP, record_name, seed_sd, set_deterministic
from run_tsp import load_data
from summarise_records import paper_stats, print_comparison

TOLERANCE = """expected agreement with the paper (Supplementary Table 13):
  Trainable parameters must agree exactly. Training on other hardware changes
  the test BCE and tour ratio; expect the mean over the five seeds within two
  paper seed SDs (divisor n - 1)."""
ROWS = {"full": "Full", "freeze_classical": "Quantum-only", "freeze_quantum": "Classical-only"}


def build(regime):
    model = build_tsp_model(5, TSP_CONFIGS[5])
    if regime != "full":
        freeze(model, regime.removeprefix("freeze_"))
    return model


def compare(rows):
    out = []
    for regime, label in ROWS.items():
        r = [x for x in rows if x["regime"] == regime]
        if not r:
            continue
        out.append({"label": f"{label}, trainable parameters",
                    "paper": paper_stats("supp_table_13_frozen_ablation", label, "Trainable params"),
                    "ours": r[0]["trainable_params"], "tol": 0})
        for column, key in (("Test BCE", "test_bce"), ("Tour ratio", "tour_mean")):
            out.append({"label": f"{label}, {column}",
                        "paper": paper_stats("supp_table_13_frozen_ablation", label, column),
                        "ours": [x[key] for x in r], "ddof": 1})
    return print_comparison("Supplementary Table 13", out, "parameters exact; two paper seed SDs (divisor n - 1)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regimes", nargs="+", choices=FROZEN_REGIMES, default=list(FROZEN_REGIMES))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(FROZEN_SEEDS))
    ap.add_argument("--quick", action="store_true", help="500 train / 200 val / 200 test, 3 epochs, one seed")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing record of the same name")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
    cfg = dict(EARLY_TSP5_PROTOCOL)
    sizes = {"train": cfg["n_train"], "val": cfg["n_val"], "test": cfg["n_test"]}
    if args.quick:
        sizes, cfg["epochs"], args.seeds = {"train": 500, "val": 200, "test": 200}, 3, args.seeds[:1]
    data = load_data(5, sizes)
    rows, stopped = [], False
    for regime in args.regimes:
        for seed in args.seeds:
            if stopped:
                break
            t0 = time.time()
            res = fit_and_test(lambda: build(regime), data["train"][:2], data["val"][:2], data["test"],
                               cfg, seed, patience=cfg["patience"])
            model = res.pop("model")
            rows.append({"regime": regime, "seed": seed,
                         "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                         **res, "train_time_s": round(time.time() - t0, 1)})
            print(f"{regime:>16} seed {seed}: {rows[-1]['trainable_params']} trainable, test BCE "
                  f"{res['test_bce']:.4f}, tour ratio {res['tour_mean']:.4f}, {res['epochs_run']} epochs "
                  f"({res['end_reason']})")
            stopped = res["end_reason"] == MANUAL_STOP
    print("\n+/- over seeds: SD with divisor n - 1, as Supplementary Table 13")
    for regime in args.regimes:
        bce = [r["test_bce"] for r in rows if r["regime"] == regime]
        tour = [r["tour_mean"] for r in rows if r["regime"] == regime]
        if bce:
            print(f"{regime:>16}: test BCE {np.mean(bce):.3f} +/- {seed_sd(bce, 1):.3f}, "
                  f"tour ratio {np.mean(tour):.3f} +/- {seed_sd(tour, 1):.3f}")
    partial = (sorted(args.regimes) != sorted(FROZEN_REGIMES)
               or sorted(args.seeds) != sorted(FROZEN_SEEDS) or stopped)
    name = "frozen_ablation" + ("_quick" if args.quick else "")
    name = record_name(RESULTS, name, partial=partial and not args.quick,
                       overwrite=args.overwrite or args.quick)
    payload = {"protocol": cfg, "sizes": sizes, "determinism": determinism, "sd_ddof": 1, "rows": rows}
    if not args.quick:
        payload["paper_comparison"] = compare(rows)
    save(name, payload, started)


if __name__ == "__main__":
    main()
