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
already there.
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
from mp_qgnns.training.tsp import fit, make_loader, mean_bce, tour_ratios


def summarise(runs, caps):
    """Validation BCE at the cap epoch, mean and std (ddof 0) over seeds, per arm and size."""
    rows = []
    for arm in EQUIVARIANCE_ARMS:
        for n, cap in caps.items():
            vals = [next(p["val_bce"] for p in r["learning_curve"] if p["epoch"] == cap)
                    for r in runs if r["arm"] == arm and r["train_size"] == n]
            if vals:
                rows.append({"arm": arm, "train_size": n, "cap_epoch": cap, "seeds": len(vals),
                             "val_bce_mean": float(np.mean(vals)), "val_bce_std": float(np.std(vals))})
    return rows


def main():
    proto = EQUIVARIANCE_PROTOCOL
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", nargs="+", choices=list(EQUIVARIANCE_ARMS),
                    default=["equivariant", "fixed_order"])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(proto["train_sizes"]))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(proto["seeds"]))
    ap.add_argument("--epochs", type=int, default=proto["epochs"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    started = time.time()
    cfg = {**proto, "epochs": args.epochs}
    caps = {n: c for n, c in proto["caps"].items() if c < args.epochs}
    data = load_data(5, {"train": max(args.sizes), "val": proto["n_val"], "test": proto["n_test"]})
    test_loader = make_loader(*data["test"][:2], proto["test_batch_size"], shuffle=False)
    path = RESULTS / "equivariance.json"
    runs = json.loads(path.read_text())["runs"] if args.resume and path.exists() else []
    done = {(r["arm"], r["train_size"], r["seed"]) for r in runs}

    for n in args.sizes:
        for arm in args.arms:
            for seed in args.seeds:
                if (arm, n, seed) in done:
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
                             "test_bce": mean_bce(model, test_loader),
                             "tour_ratio_mean": float(r.mean()), "tour_ratio_std": float(r.std()),
                             "train_time_s": round(time.time() - t0, 1),
                             "learning_curve": res["curve"]})
                print(f"{arm:>12} n={n:<5} seed {seed}: best val BCE {res['best_val_bce']:.4f}, "
                      f"test BCE {runs[-1]['test_bce']:.4f}, tour {r.mean():.4f}, "
                      f"{runs[-1]['train_time_s']:.0f} s")
                save("equivariance", {"protocol": cfg, "arms": EQUIVARIANCE_ARMS, "runs": runs,
                                      "capped": summarise(runs, caps)}, started)

    print("\nvalidation BCE at the cap epoch, mean +/- std over seeds")
    for row in summarise(runs, caps):
        print(f"{row['arm']:>12} n={row['train_size']:<5} epoch {row['cap_epoch']:<4} "
              f"{row['val_bce_mean']:.4f} +/- {row['val_bce_std']:.4f}  ({row['seeds']} seeds)")


if __name__ == "__main__":
    main()
