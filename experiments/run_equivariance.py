"""Equivariance ablation on TSP-5 (Fig. 3, Supplementary Note 1 and Table 1).

    python experiments/generate_tsp.py --n-cities 5                # data/tsp/tsp5_*.pkl, once
    python experiments/run_equivariance.py --sizes 500 --seeds 42  # one run per arm, ~7 min each
    python experiments/run_equivariance.py                         # the 18 runs Fig. 3 plots
    python experiments/run_equivariance.py --arms equivariant fixed_order benchmark  # all 27

Each run seeds torch with its seed, builds the arm, and trains it on the first
n training instances for 200 epochs with no early stopping (Adam, weight decay
1e-4, cosine annealing). The validation BCE over the 2,000 validation
instances is recorded every 5 epochs; the table reads it at the cap epoch of
each size. The best validation state is then scored on the first 200 test
instances (BCE and beam-search tour ratio). The arms are in configs.EQUIVARIANCE_ARMS:
``equivariant`` is the model of Fig. 3's blue curve, ``fixed_order`` the red
one, and ``benchmark`` the paper's TSP-5 model, which the job also ran.
Writes results/equivariance.json after every run; --resume keeps the runs
already there. A run of fewer arms, sizes, seeds or epochs than the default, or
a run while that record exists, writes results/equivariance-<UTC time>.json
instead, unless it resumes or has --overwrite. The table's spread is the SD
over seeds with divisor n - 1, as Supplementary Table 1 (the Fig. 3 bands use n).
"""
import argparse
import json
import time

import numpy as np
import torch

from common import RESULTS, save
from run_tsp import load_data
from mp_qgnns.configs import EQUIVARIANCE_ARMS, EQUIVARIANCE_PROTOCOL, TSP_CONFIGS
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.runs import MANUAL_STOP, record_name, seed_sd, set_deterministic
from mp_qgnns.training.tsp import fit, make_loader, mean_bce, tour_ratios
from summarise_records import paper_stats, print_comparison

TOLERANCE = """expected agreement with the paper (Supplementary Table 1):
  The runs train on CPU in float32. Run against the research code on the same
  machine, the port gives the same learning curves. On other machines or library
  versions, expect each cap-epoch mean within two paper seed SDs."""
TABLE_ARMS = {"equivariant": "Equivariant BCE", "fixed_order": "Non-equivariant BCE"}


def summarise(runs, caps):
    """Validation BCE at the cap epoch, mean and SD (divisor n - 1) over seeds, per arm and size."""
    rows = []
    for arm in EQUIVARIANCE_ARMS:
        for n, cap in caps.items():
            vals = [next(p["val_bce"] for p in r["learning_curve"] if p["epoch"] == cap)
                    for r in runs if r["arm"] == arm and r["train_size"] == n]
            if vals:
                rows.append({"arm": arm, "train_size": n, "cap_epoch": cap, "seeds": len(vals),
                             "val_bce_mean": float(np.mean(vals)), "val_bce_std": seed_sd(vals, 1),
                             "per_seed": vals})
    return rows


def compare(rows):
    return print_comparison(
        "Supplementary Table 1",
        [{"label": f"{row['arm']} n={row['train_size']} epoch {row['cap_epoch']}",
          "paper": paper_stats("supp_table_01_equivariance", f"n_train = {row['train_size']}",
                               TABLE_ARMS[row["arm"]]),
          "ours": row["per_seed"]}
         for row in rows if row["arm"] in TABLE_ARMS],
        "two paper seed SDs")


def main():
    proto = EQUIVARIANCE_PROTOCOL
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", choices=list(EQUIVARIANCE_ARMS),
                    default=["equivariant", "fixed_order"])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(proto["train_sizes"]))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(proto["seeds"]))
    ap.add_argument("--epochs", type=int, default=proto["epochs"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing results/equivariance.json")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
    cfg = {**proto, "epochs": args.epochs}
    caps = {n: c for n, c in proto["caps"].items() if c < args.epochs}
    data = load_data(5, {"train": max(args.sizes), "val": proto["n_val"], "test": proto["n_test"]})
    test_loader = make_loader(*data["test"][:2], proto["test_batch_size"], shuffle=False)
    partial = (sorted(args.arms) != ["equivariant", "fixed_order"] or sorted(args.sizes) != sorted(proto["train_sizes"])
               or sorted(args.seeds) != sorted(proto["seeds"]) or args.epochs != proto["epochs"])
    name = record_name(RESULTS, "equivariance", partial=partial, resume=args.resume, overwrite=args.overwrite)
    path = RESULTS / f"{name}.json"
    runs = json.loads(path.read_text())["runs"] if args.resume and path.exists() else []
    done = {(r["arm"], r["train_size"], r["seed"]) for r in runs}

    stopped = False
    for n in args.sizes:
        for arm in args.arms:
            for seed in args.seeds:
                if (arm, n, seed) in done or stopped:
                    continue
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = build_tsp_model(5, {**TSP_CONFIGS[5], **EQUIVARIANCE_ARMS[arm]})
                train_set = (data["train"][0][:n], data["train"][1][:n])
                t0 = time.time()
                res = fit(model, train_set, data["val"][:2], {**cfg, "batch_size": min(32, n)},
                          record_every=proto["record_every"])
                r = tour_ratios(model, data["test"][0], data["test"][2], proto["beam_width"],
                                proto["test_batch_size"])
                runs.append({"arm": arm, "train_size": n, "seed": seed,
                             "n_params": sum(p.numel() for p in model.parameters()),
                             "best_val_bce": res["best_val_bce"],
                             "epochs_run": res["epochs_run"], "end_reason": res["end_reason"],
                             "test_bce": mean_bce(model, test_loader),
                             "tour_ratio_mean": float(r.mean()), "tour_ratio_std": float(r.std()),
                             "train_time_s": round(time.time() - t0, 1),
                             "learning_curve": res["curve"]})
                print(f"{arm:>12} n={n:<5} seed {seed}: best val BCE {res['best_val_bce']:.4f}, "
                      f"test BCE {runs[-1]['test_bce']:.4f}, tour {r.mean():.4f}, "
                      f"{res['epochs_run']} epochs ({res['end_reason']}), {runs[-1]['train_time_s']:.0f} s")
                save(name, {"protocol": cfg, "arms": EQUIVARIANCE_ARMS, "determinism": determinism,
                            "sd_ddof": 1, "runs": runs, "capped": summarise(runs, caps)}, started)
                stopped = res["end_reason"] == MANUAL_STOP
    if stopped:
        print("stopped by hand; the record holds the runs so far")

    print("\nvalidation BCE at the cap epoch, mean +/- SD over seeds (divisor n - 1)")
    capped = summarise(runs, caps)
    for row in capped:
        print(f"{row['arm']:>12} n={row['train_size']:<5} epoch {row['cap_epoch']:<4} "
              f"{row['val_bce_mean']:.4f} +/- {row['val_bce_std']:.4f}  ({row['seeds']} seeds)")
    if capped and args.epochs == proto["epochs"]:
        comparison = compare(capped)
        save(name, {"protocol": cfg, "arms": EQUIVARIANCE_ARMS, "determinism": determinism, "sd_ddof": 1,
                    "runs": runs, "capped": capped, "paper_comparison": comparison}, started)


if __name__ == "__main__":
    main()
