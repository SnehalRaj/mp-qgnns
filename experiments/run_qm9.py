"""Train and evaluate the QM9 model with the paper's protocol (Fig. 2b, Supplementary Note 4).

    python experiments/run_qm9.py --synthetic                    # generated molecules, no download
    python experiments/run_qm9.py --setting subset --seeds 42    # one seed of the five-seed subset run
    python experiments/run_qm9.py --setting subset               # 3,000 molecules, five seeds
    python experiments/run_qm9.py --setting full                 # 130,000 molecules: the main-text numbers
    python experiments/run_qm9.py --setting full --eval-checkpoint results/checkpoints/qm9_full_j3_seed42.pt
    python experiments/run_qm9.py --setting full --mean-predictor-only   # the baseline, no training

QM9 is read from --qm9-root (default data/QM9); PyTorch Geometric downloads it on
first use. Each (j, seed) trains for the configured epochs, keeps the best
validation state (also written to results/checkpoints/), and is scored by the
test MAE in eV. Each run also records the test MAE of the training-mean
predictor (every molecule predicted as the mean gap of the training split), the
epochs run and why the run ended. Writes results/qm9_<setting>.json. A run of
other j, seeds or epochs, or a run while that record exists, writes
results/qm9_<setting>-<UTC time>.json instead, unless it has --overwrite. At the
end the script prints its test MAE next to the paper's value for the same seeds.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, ROOT, save
from mp_qgnns.configs import QM9_CONFIGS, QM9_PROTOCOL
from mp_qgnns.data_io.qm9 import collate, load_qm9, split_indices, synthetic_molecules
from mp_qgnns.models.qm9 import QM9QGNN
from mp_qgnns.training.qm9 import mae, train
from mp_qgnns.training.runs import MANUAL_STOP, record_name, seed_sd, set_deterministic
from summarise_records import load_record, print_comparison

TOLERANCE = """expected agreement with the paper:
  subset (Supplementary Note 4): training on other hardware changes the result.
    The check allows two seed SDs of the paper's five seeds (j = 1: 0.050 eV,
    j = 2: 0.060 eV, j = 3: 0.062 eV), for a mean over any subset of the seeds.
  full (Supplementary Table 3): one seed, so the paper gives no spread; the
    script prints the difference without a verdict.
  Parameter counts must agree exactly."""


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
    mean_test = float((data["test"][4] - res["target_mean"]).abs().mean())
    return {"j": j, "seed": seed, "params": n_params, "val_mae": res["val_mae"],
            "test_mae": test, "mean_predictor_test_mae": mean_test, "best_epoch": res["best_epoch"],
            "epochs_run": res["epochs_run"], "end_reason": res["end_reason"],
            "seconds": res["seconds"], "history": res["history"]}


def compare(setting, rows, js):
    """Test MAE and parameter count against the paper, for the seeds this run has."""
    params = {x["label"]: x["cells"]["Params"]["value"] for x in load_record("supp_table_03_qm9")["rows"]}
    out = []
    for j in js:
        r = [row for row in rows if row["j"] == j]
        if not r:
            continue
        if setting == "subset":
            record = load_record("supp_note_04_qm9_subset")
            cell = next(x for x in record["rows"] if x["label"] == f"j = {j}")["cells"]["Test MAE (eV)"]
            paper = [cell["per_seed"][str(row["seed"])] for row in r]
            spread = seed_sd(list(cell["per_seed"].values()), 1)
            out.append({"label": f"j = {j}, test MAE (eV), seeds {[row['seed'] for row in r]}",
                        "paper": {"mean": float(np.mean(paper)), "sd": seed_sd(paper, 1), "n": len(paper)},
                        "ours": [row["test_mae"] for row in r], "ddof": 1, "tol": 2 * spread})
        else:
            record = load_record("supp_table_03_qm9")
            cell = next(x for x in record["rows"] if x["label"] == f"QGNN, j = {j}")["cells"]["MAE (eV)"]
            ours = [row["test_mae"] for row in r if row["seed"] == 42]
            if ours:
                out.append({"label": f"j = {j}, test MAE (eV), seed 42", "paper": {"value": cell["value"]},
                            "ours": ours})
        out.append({"label": f"j = {j}, parameters", "paper": {"value": params[f"QGNN, j = {j}"]},
                    "ours": r[0]["params"], "tol": 0})
    title = ("Supplementary Note 4 (3,000 molecules)" if setting == "subset"
             else "Supplementary Table 3 (130,000 molecules)")
    return print_comparison(title, out, "two paper seed SDs (subset); none (full); parameters exact")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", choices=sorted(QM9_CONFIGS), default="subset")
    ap.add_argument("--qm9-root", type=Path, default=ROOT / "data" / "QM9")
    ap.add_argument("--j", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override the configured epochs")
    ap.add_argument("--synthetic", action="store_true",
                    help="300 generated molecules of up to 9 atoms, 3 epochs")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--eval-checkpoint", type=Path, default=None)
    ap.add_argument("--mean-predictor-only", action="store_true",
                    help="score only the training-mean predictor on each seed's split; no training")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing record of the same name")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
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

    if args.mean_predictor_only:
        rows = []
        for seed in seeds:
            data = splits(tensors, seed, device)
            mean = float(data["train"][4].mean())
            rows.append({"seed": seed, "train_mean": mean, "n_test": len(data["test"][4]),
                         "mean_predictor_test_mae": float((data["test"][4] - mean).abs().mean())})
            print(f"  seed {seed}: training mean {mean:.4f} eV, test MAE of the mean predictor "
                  f"{rows[-1]['mean_predictor_test_mae']:.5f} eV ({rows[-1]['n_test']} test molecules)")
        save(f"{name}_mean_predictor", {"setting": args.setting, "max_nodes": max_nodes, "runs": rows}, started)
        return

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
    partial = (sorted(args.j) != [1, 2, 3] or tuple(seeds) != tuple(cfg["seeds"])
               or args.epochs is not None)
    name = record_name(RESULTS, name, partial=partial and not args.synthetic,
                       overwrite=args.overwrite or args.synthetic)
    rows, stopped = [], False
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
                  + f", training-mean predictor {row['mean_predictor_test_mae']:.5f}"
                  + f", val {row['val_mae']:.5f} @ epoch {row['best_epoch']}, "
                  f"{row['epochs_run']} epochs ({row['end_reason']}), "
                  f"{row['params']} params, {row['seconds']:.0f} s")
            if row["end_reason"] == MANUAL_STOP:
                stopped = True
                break
        if stopped:
            print("stopped by hand; the record holds the runs so far")
            break

    print("\n+/- over seeds: SD with divisor n - 1, as Supplementary Note 4")
    print(f"{'j':>3} {'params':>7} {'seeds':>5} {'test MAE (eV)':>19} {'record':>8} {'mean predictor':>15}")
    for j in args.j:
        r = [row for row in rows if row["j"] == j]
        if not r:
            continue
        t = [row["test_mae"] for row in r]
        rec = [row["record_test_mae"] for row in r if row["record_test_mae"] is not None]
        rec_s = f"{np.mean(rec):>8.4f}" if rec else f"{'-':>8}"
        base = np.mean([row["mean_predictor_test_mae"] for row in r])
        print(f"{j:>3} {r[0]['params']:>7,} {len(t):>5} {np.mean(t):>9.4f} +/- {seed_sd(t, 1):.4f} "
              f"{rec_s} {base:>15.4f}")
    payload = {"setting": args.setting, "config": cfg, "protocol": proto, "max_nodes": max_nodes,
               "device": str(device), "determinism": determinism, "sd_ddof": 1, "runs": rows}
    save(name, payload, started)
    if not args.synthetic:
        payload["paper_comparison"] = compare(args.setting, rows, args.j)
        save(name, payload, started)


if __name__ == "__main__":
    main()
