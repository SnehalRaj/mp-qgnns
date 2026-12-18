"""Train and evaluate the TSP model with the paper's configuration (Fig. 2c, Supplementary Note 5).

    python experiments/generate_tsp.py --n-cities 5          # data/tsp/tsp5_*.pkl, once
    python experiments/run_tsp.py --n-cities 5 --quick       # 500 instances, 3 epochs, one seed
    python experiments/run_tsp.py --n-cities 5 --seeds 42    # one paper seed
    python experiments/run_tsp.py --n-cities 5               # all paper seeds
    python experiments/run_tsp.py --n-cities 20 --eval-checkpoint results/checkpoints/tsp20_seed42.pt
    python experiments/run_tsp.py --n-cities 5 --eval-checkpoint results/checkpoints/tsp5_seed4*.pt --beam-widths 1 5 10 25 50 100

Each seed trains with early stopping, keeps the best validation state (also
written to results/checkpoints/), and is scored by the tour ratio of the
five-start, closed-score beam tours on the test split. Each seed records its
epochs run and why it ended: early stop, epoch budget, time limit
(--time-limit-hours) or manual stop (Ctrl-C; the run then records the seed with
its best state and stops). Spreads over seeds use the divisor n - 1, as
Supplementary Table 5. Writes results/tsp<N>.json, or results/tsp<N>-<UTC time>.json
for a subset of the paper's seeds or if that record exists (--overwrite replaces it).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, ROOT, save
from mp_qgnns.configs import TSP_CONFIGS, TSP_PROTOCOL
from mp_qgnns.data_io.tsp import load_split
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.runs import MANUAL_STOP, record_name, seed_sd, set_deterministic
from mp_qgnns.training.tsp import train
from mp_qgnns.tsp_decoder import headline_tour_ratios as tour_ratios
from summarise_records import paper_stats, print_comparison

TOLERANCE = """expected agreement with the paper (Supplementary Table 5):
  Training follows float32 arithmetic, so a run on other hardware or library
  versions follows a different trajectory from the paper's GPU runs. Expect each
  seed mean (validation BCE, tour ratio) within two paper seed SDs. With
  --deterministic, two runs on one machine give the same digits."""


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
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-cities", type=int, choices=sorted(TSP_CONFIGS), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the paper's seeds")
    ap.add_argument("--quick", action="store_true", help="500 train / 200 val / 200 test, 3 epochs")
    ap.add_argument("--eval-checkpoint", type=Path, nargs="+", default=None)
    ap.add_argument("--beam-widths", type=int, nargs="+", default=None,
                    help="with --eval-checkpoint: change width only; retain five starts and closed-tour scoring")
    ap.add_argument("--time-limit-hours", type=float, default=None,
                    help="stop each seed after the first epoch that ends past this time")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing results/<name>.json")
    args = ap.parse_args()

    started = time.time()
    n, cfg, proto = args.n_cities, dict(TSP_CONFIGS[args.n_cities]), TSP_PROTOCOL
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    determinism = set_deterministic() if args.deterministic else None
    if device.type == "cuda" and not args.deterministic:  # as the producer's cluster runs
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    sizes = {"train": cfg["n_train"], "val": proto["n_val"], "test": proto["n_test"]}
    if args.quick:
        sizes, cfg["epochs"] = {"train": 500, "val": 200, "test": 200}, 3
    seeds = args.seeds or (cfg["seeds"][:1] if args.quick else cfg["seeds"])

    if args.eval_checkpoint:
        test = load_data(n, {"test": sizes["test"]})["test"]
        widths = args.beam_widths or [cfg["beam_width"]]
        rows = []
        for path in args.eval_checkpoint:
            ckpt = torch.load(path, map_location=device, weights_only=False)
            model = build_tsp_model(n, cfg).to(device)
            model.load_state_dict(ckpt["state_dict"])
            for width in widths:
                r = tour_ratios(model, test[0], test[2], width, proto["test_batch_size"], device)
                rows.append({"checkpoint": str(path), "seed": ckpt.get("seed"), "beam_width": width,
                             "val_bce": ckpt.get("val_bce"), "epoch": ckpt.get("epoch"),
                             "tour_mean": float(r.mean()), "tour_std": float(r.std())})
                print(f"TSP-{n} {path.name}: beam {width:>4}: tour ratio {r.mean():.5f} +/- {r.std():.4f} "
                      f"({len(r)} test instances)")
        if len(args.eval_checkpoint) > 1:
            for width in widths:
                m = [row["tour_mean"] for row in rows if row["beam_width"] == width]
                print(f"beam {width:>4}: mean over {len(m)} checkpoints {np.mean(m):.5f} +/- "
                      f"{seed_sd(m, 1):.5f} (SD divisor n - 1)")
        name = f"tsp{n}_beam_sweep" if args.beam_widths else f"tsp{n}_from_checkpoint"
        save(record_name(RESULTS, name, partial=False, overwrite=args.overwrite),
             {"n_cities": n, "beam_widths": widths, "rows": rows}, started)
        return

    data = load_data(n, sizes)
    ckpt_dir = ROOT / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"TSP-{n} on {device}: {sizes['train']} train / {sizes['val']} val / {sizes['test']} test, "
          f"batch {cfg['batch_size']}, up to {cfg['epochs']} epochs, beam {cfg['beam_width']}, seeds {list(seeds)}")
    time_limit = None if args.time_limit_hours is None else 3600 * args.time_limit_hours
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = build_tsp_model(n, cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        t0 = time.time()
        ckpt = None if args.quick else ckpt_dir / f"tsp{n}_seed{seed}.pt"
        res = train(model, data["train"][:2], data["val"][:2], cfg, proto, seed,
                    device=device, checkpoint=ckpt, time_limit_s=time_limit)
        r = tour_ratios(model, data["test"][0], data["test"][2], cfg["beam_width"],
                        proto["test_batch_size"], device)
        rows.append({"seed": seed, "n_params": n_params, "val_bce": res["val_bce"],
                     "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"],
                     "end_reason": res["end_reason"],
                     "tour_mean": float(r.mean()), "tour_std": float(r.std()),
                     "train_time_s": round(time.time() - t0, 1), "history": res["history"]})
        print(f"seed {seed}: val BCE {res['val_bce']:.5f} (best epoch {res['best_epoch']}, counted from 1), "
              f"tour ratio {r.mean():.5f} +/- {r.std():.4f}, {res['epochs_run']} epochs "
              f"({res['end_reason']}), {rows[-1]['train_time_s']:.0f} s")
        if res["end_reason"] == MANUAL_STOP:
            break

    tours = [row["tour_mean"] for row in rows]
    bces = [row["val_bce"] for row in rows]
    print(f"\n{'N':>3} {'params':>7} {'seeds':>5} {'val BCE':>17} {'tour ratio':>19} {'paper':>8}")
    print(f"{n:>3} {rows[0]['n_params']:>7,} {len(rows):>5} {np.mean(bces):>8.4f} +/- {seed_sd(bces, 1):.4f}"
          f" {np.mean(tours):>9.5f} +/- {seed_sd(tours, 1):.5f} {cfg['paper']['tour_ratio']:>8.5f}")
    print("+/- over seeds: SD with divisor n - 1, as Supplementary Table 5")
    comparison = None
    if not args.quick:
        label = f"N = {n}"
        comparison = print_comparison(
            f"Supplementary Table 5, N = {n}, seeds {[row['seed'] for row in rows]}",
            [{"label": "trainable parameters", "paper": paper_stats("supp_table_05_tsp", label, "Trainable params"),
              "ours": rows[0]["n_params"], "tol": 0},
             {"label": "validation BCE", "paper": paper_stats("supp_table_05_tsp", label, "Validation BCE"),
              "ours": bces},
             {"label": "test tour ratio", "paper": paper_stats("supp_table_05_tsp", label, "Tour ratio"),
              "ours": tours}],
            "two paper seed SDs for the seed means; parameters exact")
    partial = args.seeds is not None and sorted(seeds) != sorted(cfg["seeds"])
    name = f"tsp{n}" + ("_quick" if args.quick else "")
    save(record_name(RESULTS, name, partial=partial or len(rows) < len(seeds), overwrite=args.overwrite),
         {"n_cities": n, "config": cfg, "protocol": proto, "sizes": sizes, "device": str(device),
          "determinism": determinism, "sd_ddof": 1,
          "tour_mean": float(np.mean(tours)), "tour_std": seed_sd(tours, 1),
          "val_bce_mean": float(np.mean(bces)), "val_bce_std": seed_sd(bces, 1),
          "paper_comparison": comparison, "per_seed": rows}, started)


if __name__ == "__main__":
    main()
