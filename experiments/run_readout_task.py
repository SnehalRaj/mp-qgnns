"""Task-level readout of the trained TSP-5 model (Supplementary Table 10, Note 7).

    python experiments/generate_tsp.py --n-cities 5 --train 50000 --test 10000   # once
    python experiments/run_readout_task.py --checkpoints CKPT_DIR    # qgnn_tsp5_seed{42,456,1024}.pt
    python experiments/run_readout_task.py                           # train the three models first
    python experiments/run_readout_task.py --quick

Per seed: build the TSP-5 model, load its checkpoint or train it for all 300
epochs of configs.EARLY_TSP5_PROTOCOL (best validation state kept, written to
results/checkpoints/readout_task/), read the four feature sets of tsp_readout from the train
and test splits, fit one head per set and sweep the shot budget. The seed also
fixes the heads and the noise, in the order of the producer's
run_measurement_comparison.py. --physical uses the true 1-RDM and Z correlators
instead of the run's reordered ones (see tsp_readout). Writes
results/readout_task.json.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import ROOT, save
from mp_qgnns.configs import EARLY_TSP5_PROTOCOL, READOUT_TASK_PROTOCOL, TSP_CONFIGS
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.tsp import fit
from mp_qgnns.tsp_readout import compare_readouts, features, sector_states
from run_tsp import load_data

ROWS = (("amplitude", "Amplitude"), ("embedding_zz", "Embedding Z+ZZ"), ("hf", "Deterministic HF"),
        ("shadow", "Matchgate shadow"), ("node_zz", "Node ZZ"))


def run_seed(seed, data, cfg, checkpoints=None, physical=False, save_to=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_tsp_model(5, TSP_CONFIGS[5])
    if checkpoints:
        ckpt = torch.load(Path(checkpoints) / f"qgnn_tsp5_seed{seed}.pt", map_location="cpu",
                          weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        val_bce = ckpt.get("best_val", ckpt.get("val_bce"))
    else:
        val_bce = fit(model, data["train"][:2], data["val"][:2], cfg)["best_val_bce"]
        if save_to is not None:
            torch.save({"state_dict": model.state_dict(), "best_val": val_bce, "seed": seed},
                       Path(save_to) / f"qgnn_tsp5_seed{seed}.pt")
    print(f"seed {seed}: QGNN validation BCE {val_bce:.4f}")
    train = features(model, sector_states(model, data["train"][0], cfg["batch_size"]), physical)
    test = features(model, sector_states(model, data["test"][0], cfg["batch_size"]), physical)
    res = compare_readouts(train, test, data["train"][1], data["test"][1], data["test"][0],
                           data["test"][2], cfg, D=model.D)
    return {"seed": seed, "qgnn_val_bce": val_bce, **res}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(READOUT_TASK_PROTOCOL["seeds"]))
    ap.add_argument("--checkpoints", type=Path, default=None,
                    help="directory with qgnn_tsp5_seed<seed>.pt holding a 'state_dict'")
    ap.add_argument("--physical", action="store_true", help="true 1-RDM and Z correlators")
    ap.add_argument("--quick", action="store_true", help="1,000 train / 200 val / 200 test, 3 + 3 epochs")
    args = ap.parse_args()

    started = time.time()
    cfg = {**EARLY_TSP5_PROTOCOL, **READOUT_TASK_PROTOCOL}
    sizes = {"train": cfg["n_train"], "val": cfg["n_val"], "test": cfg["n_test"]}
    if args.quick:
        sizes, cfg["epochs"], cfg["head_epochs"] = {"train": 1000, "val": 200, "test": 200}, 3, 3
        args.seeds = args.seeds[:1]
    data = load_data(5, sizes)
    ckpt_dir = ROOT / "results" / "checkpoints" / "readout_task"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rows = [run_seed(seed, data, cfg, args.checkpoints, args.physical,
                     None if args.quick or args.checkpoints else ckpt_dir) for seed in args.seeds]

    print(f"\n{'':<18}{'exact':>15}" + "".join(f"{s:>15}" for s in (50000, 10000, 1000)))
    for key, label in ROWS:
        cells = [(np.mean([r[key]["bce"] for r in rows]), np.mean([r[key]["tour_ratio"] for r in rows]))]
        for s in (50000, 10000, 1000):
            if "shots" in rows[0][key] and s in rows[0][key]["shots"]:
                cells.append((np.mean([r[key]["shots"][s]["bce_mean"] for r in rows]),
                              np.mean([r[key]["shots"][s]["tour_ratio_mean"] for r in rows])))
        print(f"{label:<18}" + "".join(f"{b:>8.3f} {t:.3f}" for b, t in cells))
    save("readout_task" + ("_quick" if args.quick else ""),
         {"protocol": cfg, "sizes": sizes, "physical": args.physical,
          "checkpoints": str(args.checkpoints) if args.checkpoints else None, "per_seed": rows}, started)


if __name__ == "__main__":
    main()
