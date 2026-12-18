"""Task-level readout of the trained TSP-5 model (Supplementary Table 10, Note 7).

    python experiments/generate_tsp.py --n-cities 5 --train 50000 --test 10000   # once
    python experiments/run_readout_task.py --checkpoints CKPT_DIR    # qgnn_tsp5_seed{42,456,1024}.pt
    python experiments/run_readout_task.py                           # train the three models first
    python experiments/run_readout_task.py --quick

Per seed: build the TSP-5 model, load its checkpoint or train it for all 300
epochs of configs.EARLY_TSP5_PROTOCOL (best validation state kept, written to
results/checkpoints/readout_task/), read the four feature sets of tsp_readout from the train
and test splits, fit one head per set and sweep the shot budget. The seed also
fixes the heads and the noise, in the order of the authors' research code.
--physical uses the true 1-RDM and Z correlators
instead of the run's reordered ones (see tsp_readout). Writes
results/readout_task.json. A run of other seeds, or a run while that record
exists, writes results/readout_task-<UTC time>.json instead, unless it has
--overwrite. Each trained QGNN records its epochs and why its training ended.
At the end the script prints its table next to the paper's (not with --physical,
which the paper did not use).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, ROOT, save
from mp_qgnns.configs import EARLY_TSP5_PROTOCOL, READOUT_TASK_PROTOCOL, TSP_CONFIGS
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.tsp import fit
from mp_qgnns.tsp_readout import compare_readouts, features, sector_states
from mp_qgnns.training.runs import MANUAL_STOP, record_name, set_deterministic
from run_tsp import load_data
from summarise_records import paper_stats, print_comparison

ROWS = (("amplitude", "Amplitude"), ("embedding_zz", "Embedding Z+ZZ"), ("hf", "Deterministic HF"),
        ("shadow", "Matchgate shadow"), ("node_zz", "Node <ZiZj>"))
SHOT_COLUMNS = ((50000, "5e4"), (10000, "1e4"), (1000, "1e3"))
TOLERANCE = """expected agreement with the paper (Supplementary Table 10):
  Feature counts must agree exactly. The QGNN training, the heads and the shot
  noise change with the hardware; expect each mean over the three seeds within
  two paper seed SDs (divisor n - 1). With --checkpoints set to the authors'
  three models, only the heads and the noise vary."""


def compare(rows):
    rid, out = "supp_table_10_readout_task", []
    for key, label in ROWS:
        out.append({"label": f"{label}, features", "paper": paper_stats(rid, label, "Feat."),
                    "ours": rows[0][key]["feature_dim"], "tol": 0})
        out.append({"label": f"{label}, exact BCE", "paper": paper_stats(rid, label, "Exact BCE"),
                    "ours": [r[key]["bce"] for r in rows]})
        out.append({"label": f"{label}, exact tour", "paper": paper_stats(rid, label, "Exact tour"),
                    "ours": [r[key]["tour_ratio"] for r in rows]})
        for shots, column in SHOT_COLUMNS:
            if shots not in rows[0][key].get("shots", {}):
                continue
            for what, field in (("BCE", "bce_mean"), ("tour", "tour_ratio_mean")):
                out.append({"label": f"{label}, {column} shots {what}",
                            "paper": paper_stats(rid, label, f"{column} shots {what}"),
                            "ours": [r[key]["shots"][shots][field] for r in rows]})
    return print_comparison("Supplementary Table 10", out, "features exact; two paper seed SDs (divisor n - 1)")


def run_seed(seed, data, cfg, checkpoints=None, physical=False, save_to=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_tsp_model(5, TSP_CONFIGS[5])
    trained = {"epochs_run": None, "end_reason": None}
    if checkpoints:
        ckpt = torch.load(Path(checkpoints) / f"qgnn_tsp5_seed{seed}.pt", map_location="cpu",
                          weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        val_bce = ckpt.get("best_val", ckpt.get("val_bce"))
    else:
        res = fit(model, data["train"][:2], data["val"][:2], cfg)
        val_bce = res["best_val_bce"]
        trained = {"epochs_run": res["epochs_run"], "end_reason": res["end_reason"]}
        if res["end_reason"] == MANUAL_STOP:
            return None
        if save_to is not None:
            torch.save({"state_dict": model.state_dict(), "best_val": val_bce, "seed": seed},
                       Path(save_to) / f"qgnn_tsp5_seed{seed}.pt")
    print(f"seed {seed}: QGNN validation BCE {val_bce:.4f}")
    train = features(model, sector_states(model, data["train"][0], cfg["batch_size"]), physical)
    test = features(model, sector_states(model, data["test"][0], cfg["batch_size"]), physical)
    res = compare_readouts(train, test, data["train"][1], data["test"][1], data["test"][0],
                           data["test"][2], cfg, D=model.D)
    return {"seed": seed, "qgnn_val_bce": val_bce, "qgnn_epochs_run": trained["epochs_run"],
            "qgnn_end_reason": trained["end_reason"], **res}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(READOUT_TASK_PROTOCOL["seeds"]))
    ap.add_argument("--checkpoints", type=Path, default=None,
                    help="directory with qgnn_tsp5_seed<seed>.pt holding a 'state_dict'")
    ap.add_argument("--physical", action="store_true", help="true 1-RDM and Z correlators")
    ap.add_argument("--quick", action="store_true", help="1,000 train / 200 val / 200 test, 3 + 3 epochs")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing record of the same name")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
    cfg = {**EARLY_TSP5_PROTOCOL, **READOUT_TASK_PROTOCOL}
    sizes = {"train": cfg["n_train"], "val": cfg["n_val"], "test": cfg["n_test"]}
    if args.quick:
        sizes, cfg["epochs"], cfg["head_epochs"] = {"train": 1000, "val": 200, "test": 200}, 3, 3
        args.seeds = args.seeds[:1]
    data = load_data(5, sizes)
    ckpt_dir = ROOT / "results" / "checkpoints" / "readout_task"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        row = run_seed(seed, data, cfg, args.checkpoints, args.physical,
                       None if args.quick or args.checkpoints else ckpt_dir)
        if row is None:
            print(f"seed {seed}: QGNN training stopped by hand; the record holds the seeds before it")
            break
        rows.append(row)
    if not rows:
        return

    print(f"\n{'':<18}{'exact':>15}" + "".join(f"{s:>15}" for s in (50000, 10000, 1000)))
    for key, label in ROWS:
        cells = [(np.mean([r[key]["bce"] for r in rows]), np.mean([r[key]["tour_ratio"] for r in rows]))]
        for s in (50000, 10000, 1000):
            if "shots" in rows[0][key] and s in rows[0][key]["shots"]:
                cells.append((np.mean([r[key]["shots"][s]["bce_mean"] for r in rows]),
                              np.mean([r[key]["shots"][s]["tour_ratio_mean"] for r in rows])))
        print(f"{label:<18}" + "".join(f"{b:>8.3f} {t:.3f}" for b, t in cells))
    partial = sorted(r["seed"] for r in rows) != sorted(READOUT_TASK_PROTOCOL["seeds"])
    name = "readout_task" + ("_quick" if args.quick else "")
    name = record_name(RESULTS, name, partial=partial and not args.quick,
                       overwrite=args.overwrite or args.quick)
    payload = {"protocol": cfg, "sizes": sizes, "physical": args.physical, "determinism": determinism,
               "checkpoints": str(args.checkpoints) if args.checkpoints else None, "per_seed": rows}
    if not args.quick and not args.physical:
        payload["paper_comparison"] = compare(rows)
    save(name, payload, started)


if __name__ == "__main__":
    main()
