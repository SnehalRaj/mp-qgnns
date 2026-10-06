"""Train and evaluate the TSP model with the paper's configuration (Fig. 2c, Supplementary Note 5).

    python experiments/generate_tsp.py --n-cities 5          # data/tsp/tsp5_*.pkl, once
    python experiments/run_tsp.py --n-cities 5 --quick       # 500 instances, 3 epochs, one seed
    python experiments/run_tsp.py --n-cities 5 --seeds 42    # one paper seed
    python experiments/run_tsp.py --n-cities 5               # all paper seeds
    python experiments/run_tsp.py --n-cities 20 --eval-checkpoint results/checkpoints/tsp20_seed42.pt

Each seed trains with early stopping, keeps the best validation state (also
written to results/checkpoints/), and is scored by the tour ratio of the
beam-search tours on the test split. Writes results/tsp<N>.json.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import ROOT, save
from mp_qgnns.configs import TSP_CONFIGS, TSP_PROTOCOL
from mp_qgnns.data_io.tsp import load_split
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.tsp import tour_ratios, train


def load_data(n, sizes):
    data = {}
    for split, size in sizes.items():
        path = ROOT / "data" / "tsp" / f"tsp{n}_{split}.pkl"
        if not path.exists():
            sys.exit(f"{path} not found: run python experiments/generate_tsp.py --n-cities {n}")
        data[split] = load_split(path, size)
        if len(data[split][0]) < size:
            sys.exit(f"{path} has {len(data[split][0])} instances, the run needs {size}")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-cities", type=int, choices=sorted(TSP_CONFIGS), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--quick", action="store_true", help="500 train / 200 val / 200 test, 3 epochs")
    ap.add_argument("--eval-checkpoint", type=Path, default=None)
    args = ap.parse_args()

    started = time.time()
    n, cfg, proto = args.n_cities, dict(TSP_CONFIGS[args.n_cities]), TSP_PROTOCOL
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":  # as the producer's cluster runs
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    sizes = {"train": cfg["n_train"], "val": proto["n_val"], "test": proto["n_test"]}
    if args.quick:
        sizes, cfg["epochs"] = {"train": 500, "val": 200, "test": 200}, 3
    seeds = args.seeds or (cfg["seeds"][:1] if args.quick else cfg["seeds"])

    if args.eval_checkpoint:
        test = load_data(n, {"test": sizes["test"]})["test"]
        ckpt = torch.load(args.eval_checkpoint, map_location=device, weights_only=False)
        model = build_tsp_model(n, cfg).to(device)
        model.load_state_dict(ckpt["state_dict"])
        r = tour_ratios(model, test[0], test[2], cfg["beam_width"], proto["test_batch_size"], device)
        row = {"checkpoint": str(args.eval_checkpoint), "seed": ckpt.get("seed"),
               "val_bce": ckpt.get("val_bce"), "epoch": ckpt.get("epoch"),
               "tour_mean": float(r.mean()), "tour_std": float(r.std())}
        print(f"TSP-{n} {args.eval_checkpoint.name}: tour ratio {r.mean():.5f} +/- {r.std():.4f} "
              f"(beam {cfg['beam_width']}, {len(r)} test instances)")
        save(f"tsp{n}_from_checkpoint", {"n_cities": n, "beam_width": cfg["beam_width"], **row}, started)
        return

    data = load_data(n, sizes)
    ckpt_dir = ROOT / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"TSP-{n} on {device}: {sizes['train']} train / {sizes['val']} val / {sizes['test']} test, "
          f"batch {cfg['batch_size']}, up to {cfg['epochs']} epochs, beam {cfg['beam_width']}, seeds {list(seeds)}")
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = build_tsp_model(n, cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        t0 = time.time()
        ckpt = None if args.quick else ckpt_dir / f"tsp{n}_seed{seed}.pt"
        res = train(model, data["train"][:2], data["val"][:2], cfg, proto, seed,
                    device=device, checkpoint=ckpt)
        r = tour_ratios(model, data["test"][0], data["test"][2], cfg["beam_width"],
                        proto["test_batch_size"], device)
        rows.append({"seed": seed, "n_params": n_params, "val_bce": res["val_bce"],
                     "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"],
                     "tour_mean": float(r.mean()), "tour_std": float(r.std()),
                     "train_time_s": round(time.time() - t0, 1), "history": res["history"]})
        print(f"seed {seed}: val BCE {res['val_bce']:.5f} (best epoch {res['best_epoch']}), "
              f"tour ratio {r.mean():.5f} +/- {r.std():.4f}, {rows[-1]['train_time_s']:.0f} s")

    tours = [row["tour_mean"] for row in rows]
    bces = [row["val_bce"] for row in rows]
    print(f"\n{'N':>3} {'params':>7} {'seeds':>5} {'val BCE':>17} {'tour ratio':>19} {'paper':>8}")
    print(f"{n:>3} {rows[0]['n_params']:>7,} {len(rows):>5} {np.mean(bces):>8.4f} +/- {np.std(bces):.4f}"
          f" {np.mean(tours):>9.5f} +/- {np.std(tours):.5f} {cfg['paper']['tour_ratio']:>8.5f}")
    save(f"tsp{n}" + ("_quick" if args.quick else ""),
         {"n_cities": n, "config": cfg, "protocol": proto, "sizes": sizes, "device": str(device),
          "tour_mean": float(np.mean(tours)), "tour_std": float(np.std(tours)),
          "val_bce_mean": float(np.mean(bces)), "val_bce_std": float(np.std(bces)),
          "per_seed": rows}, started)


if __name__ == "__main__":
    main()
