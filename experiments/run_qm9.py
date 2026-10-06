"""Train and evaluate the QM9 model with the paper's protocol (Fig. 2b, Supplementary Note 4).

    python experiments/run_qm9.py --synthetic                    # generated molecules, no download
    python experiments/run_qm9.py --setting subset --seeds 42    # one seed of the five-seed subset run
    python experiments/run_qm9.py --setting subset               # 3,000 molecules, five seeds
    python experiments/run_qm9.py --setting full                 # 130,000 molecules: the main-text numbers
    python experiments/run_qm9.py --setting full --eval-checkpoint results/checkpoints/qm9_full_j3_seed42.pt

QM9 is read from --qm9-root (default data/QM9); PyTorch Geometric downloads it on
first use. Each (j, seed) trains for the configured epochs, keeps the best
validation state (also written to results/checkpoints/), and is scored by the
test MAE in eV. Writes results/qm9_<setting>.json.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import ROOT, save
from mp_qgnns.configs import QM9_CONFIGS, QM9_PROTOCOL
from mp_qgnns.data_io.qm9 import collate, load_qm9, split_indices, synthetic_molecules
from mp_qgnns.models.qm9 import QM9QGNN
from mp_qgnns.training.qm9 import mae, train


def build(n, j, proto):
    return QM9QGNN(n, j, D=proto["D"], k=proto["k"], num_rounds=proto["num_rounds"],
                   encoder_hidden=proto["encoder_hidden"], readout_hidden=proto["readout_hidden"],
                   alpha_init_std=proto["alpha_init_std"])


def splits(tensors, seed, device):
    idx = split_indices(len(tensors[4]), seed)
    return {name: tuple(t[torch.as_tensor(i)].to(device) for t in tensors)
            for name, i in idx.items()}


def run_one(tensors, max_nodes, j, seed, cfg, proto, device, checkpoint=None, info=None):
    """One (j, seed) pair, in the order of the producer's run_pair."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = splits(tensors, seed, device)
    model = build(max_nodes, j, proto).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    res = train(model, data["train"], data["val"], cfg, checkpoint=checkpoint, info=info)
    test = mae(model, data["test"], res["target_mean"], res["target_std"], cfg["batch_size"])
    return {"j": j, "seed": seed, "params": n_params, "val_mae": res["val_mae"],
            "test_mae": test, "best_epoch": res["best_epoch"], "seconds": res["seconds"],
            "history": res["history"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setting", choices=sorted(QM9_CONFIGS), default="subset")
    ap.add_argument("--qm9-root", type=Path, default=ROOT / "data" / "QM9")
    ap.add_argument("--j", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override the configured epochs")
    ap.add_argument("--synthetic", action="store_true",
                    help="300 generated molecules of up to 9 atoms, 3 epochs")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--eval-checkpoint", type=Path, default=None)
    args = ap.parse_args()

    started = time.time()
    if args.threads:
        torch.set_num_threads(args.threads)
    proto = QM9_PROTOCOL
    cfg = {**QM9_CONFIGS[args.setting], **{k: proto[k] for k in
                                           ("lr", "weight_decay", "eta_min", "batch_size")}}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.synthetic:
        name, cfg["epochs"], max_nodes = "qm9_synthetic", 3, 9
        tensors = synthetic_molecules(max_nodes, 300, seed=0)
    else:
        name = f"qm9_{args.setting}"
        molecules, max_nodes = load_qm9(str(args.qm9_root), cfg["n_subset"], cfg["max_nodes_cap"],
                                        seed=proto["subset_seed"])
        n_cut = sum(int(g.num_nodes) > max_nodes for g in molecules)
        print(f"QM9 sample: {len(molecules)} molecules, max_nodes {max_nodes} "
              f"({n_cut} truncated)")
        tensors = collate(molecules, max_nodes, proto["target"])
    if args.epochs:
        cfg["epochs"] = args.epochs
    seeds = args.seeds or (cfg["seeds"][:1] if args.synthetic else cfg["seeds"])
    record = cfg["paper"]["test_mae"]

    if args.eval_checkpoint:
        ckpt = torch.load(args.eval_checkpoint, map_location=device, weights_only=False)
        j, seed = ckpt["j"], ckpt["seed"]
        data = splits(tensors, seed, device)
        y = data["train"][4]
        mean, std = float(y.mean()), max(float(y.std()), 1e-6)
        model = build(max_nodes, j, proto).to(device)
        model.load_state_dict(ckpt["state_dict"])
        test = mae(model, data["test"], mean, std, cfg["batch_size"])
        val = mae(model, data["val"], mean, std, cfg["batch_size"])
        print(f"{args.eval_checkpoint.name}: j={j} seed={seed} val {val:.5f} test {test:.5f} eV "
              f"(record {record.get(j, {}).get(seed)})")
        save(f"{name}_from_checkpoint", {"setting": args.setting, "checkpoint": str(args.eval_checkpoint),
                                         "j": j, "seed": seed, "val_mae": val, "test_mae": test},
             started)
        return

    ckpt_dir = ROOT / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"{name} on {device}: j {args.j}, seeds {list(seeds)}, {cfg['epochs']} epochs, "
          f"batch {cfg['batch_size']}, lr {cfg['lr']}")
    rows = []
    for j in args.j:
        for seed in seeds:
            ckpt = None if args.synthetic else ckpt_dir / f"{name}_j{j}_seed{seed}.pt"
            row = run_one(tensors, max_nodes, j, seed, cfg, proto, device, ckpt,
                          info={"seed": seed, "setting": args.setting})
            row["record_test_mae"] = None if args.synthetic else record[j].get(seed)
            rows.append(row)
            rec = row["record_test_mae"]
            print(f"  j={j} seed={seed}: test {row['test_mae']:.5f}"
                  + (f" (record {rec})" if rec is not None else "")
                  + f", val {row['val_mae']:.5f} @ epoch {row['best_epoch']}, "
                  f"{row['params']} params, {row['seconds']:.0f} s")

    print(f"\n{'j':>3} {'params':>7} {'seeds':>5} {'test MAE (eV)':>19} {'record':>8}")
    for j in args.j:
        r = [row for row in rows if row["j"] == j]
        t = np.array([row["test_mae"] for row in r])
        rec = [row["record_test_mae"] for row in r if row["record_test_mae"] is not None]
        sd = t.std(ddof=1) if len(t) > 1 else 0.0
        rec_s = f"{np.mean(rec):>8.4f}" if rec else f"{'-':>8}"
        print(f"{j:>3} {r[0]['params']:>7,} {len(t):>5} {t.mean():>9.4f} +/- {sd:.4f} {rec_s}")
    save(name, {"setting": args.setting, "config": cfg, "protocol": proto, "max_nodes": max_nodes,
                "device": str(device), "runs": rows}, started)


if __name__ == "__main__":
    main()
