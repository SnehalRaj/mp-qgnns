"""The classical 1-GNN of Morris et al. on QM9 (Fig. 2b, Supplementary Table 3).

    pip install torch-geometric==2.7.0
    python experiments/run_qm9_morris.py --quick    # 1,000 molecules, 3 epochs
    python experiments/run_qm9_morris.py            # the paper's run: 300 epochs, seed 42

The network and protocol are those of Morris et al. (AAAI 2019, examples/1-qm9.py),
with the settings of configs.MORRIS_QM9: three NNConv layers (32, 64, 64 channels,
each with a 128-unit edge network), mean pooling, a 32-16-1 head, ELU activations,
and MSE on the standardised HOMO-LUMO gap. Edge features are the bond type and the
bond length. The run keeps every QM9 molecule with more than six atoms; --n-subset
draws a sorted uniform sample of them with seed 0. QM9 is read from --qm9-root
(default data/QM9). The test MAE is in eV. Each run also records the test MAE of
the mean predictor (the mean gap of the validation and training molecules), the
epochs run and why the run ended. Writes results/qm9_morris.json. A run of other
seeds, epochs or molecules, or a run while that record exists, writes
results/qm9_morris-<UTC time>.json instead, unless it has --overwrite. At the
end the script prints its test MAE next to the paper's value.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch.nn import Linear, ReLU, Sequential
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from torch_geometric.nn import NNConv
from torch_geometric.utils import scatter

from common import RESULTS, ROOT, save
from mp_qgnns.configs import MORRIS_QM9
from mp_qgnns.data_io.qm9 import fetch_qm9
from mp_qgnns.training.runs import EPOCH_BUDGET, MANUAL_STOP, record_name, set_deterministic
from summarise_records import load_record, print_comparison

TOLERANCE = """expected agreement with the paper (Supplementary Table 3):
  The paper reports one seed, so it gives no spread, and training on other
  hardware changes the result. The script prints the test MAE difference
  without a verdict. The parameter count must agree exactly."""


class MorrisGNN(torch.nn.Module):
    def __init__(self, num_features, num_edge_features):
        super().__init__()

        def conv(c_in, c_out):
            edge_net = Sequential(Linear(num_edge_features, 128), ReLU(), Linear(128, c_in * c_out))
            return NNConv(c_in, c_out, edge_net)

        self.conv1 = conv(num_features, 32)
        self.conv2 = conv(32, 64)
        self.conv3 = conv(64, 64)
        self.fc1 = Linear(64, 32)
        self.fc2 = Linear(32, 16)
        self.fc3 = Linear(16, 1)

    def forward(self, data):
        x = F.elu(self.conv1(data.x, data.edge_index, data.edge_attr))
        x = F.elu(self.conv2(x, data.edge_index, data.edge_attr))
        x = F.elu(self.conv3(x, data.edge_index, data.edge_attr))
        x = scatter(x, data.batch, dim=0, reduce="mean")
        x = F.elu(self.fc1(x))
        x = F.elu(self.fc2(x))
        return self.fc3(x).view(-1)


def load_molecules(root, min_nodes, n_subset=None):
    """QM9 and the indices, in dataset order, of its molecules with more than ``min_nodes`` atoms."""
    fetch_qm9(root)
    full = QM9(root=str(root), transform=T.Distance(norm=False))
    keep = [i for i in range(len(full)) if full.get(i).num_nodes > min_nodes]
    if n_subset is not None and n_subset < len(keep):
        pick = np.sort(np.random.default_rng(0).choice(len(keep), size=n_subset, replace=False))
        keep = [keep[int(i)] for i in pick]
    return full, keep


@torch.no_grad()
def mae(model, loader, std, device):
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        total += (model(batch) * std - batch.y * std).abs().sum().item()
        n += batch.num_graphs
    return total / n


def run_seed(full, keep, seed, cfg, epochs, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = [full[i].clone() for i in keep]
    data = [data[i] for i in np.random.permutation(len(data)).tolist()]
    n_te = n_va = int(0.1 * len(data))
    test, val, train = data[:n_te], data[n_te:n_te + n_va], data[n_te + n_va:]
    y = torch.stack([g.y[0, cfg["target"]] for g in val + train]).float()
    mean, std = y.mean().item(), max(y.std().item(), 1e-6)
    for g in data:
        g.y = ((g.y[0, cfg["target"]] - mean) / std).view(1)

    train_loader = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val, batch_size=cfg["batch_size"])
    test_loader = DataLoader(test, batch_size=cfg["batch_size"])
    model = MorrisGNN(train[0].x.shape[-1], train[0].edge_attr.shape[-1]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=cfg["plateau_factor"], patience=cfg["plateau_patience"],
        min_lr=cfg["min_lr"])

    started = time.time()
    best_val, best_state, best_epoch, history = float("inf"), None, -1, []
    end_reason = EPOCH_BUDGET
    try:
        for epoch in range(epochs):
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                F.mse_loss(model(batch), batch.y).backward()
                optimizer.step()
            val_mae = mae(model, val_loader, std, device)
            scheduler.step(val_mae)
            history.append(val_mae)
            if val_mae < best_val:
                best_val, best_epoch = val_mae, epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    except KeyboardInterrupt:
        if best_state is None:
            raise
        end_reason = MANUAL_STOP
    model.load_state_dict(best_state)
    mean_test = float(torch.cat([g.y for g in test]).abs().mean()) * std
    return {"seed": seed, "params": n_params, "n_train": len(train), "n_val": len(val),
            "n_test": len(test), "target_mean": mean, "target_std": std,
            "val_mae": best_val, "best_epoch": best_epoch, "epochs_run": len(history),
            "end_reason": end_reason, "test_mae": mae(model, test_loader, std, device),
            "mean_predictor_test_mae": mean_test,
            "seconds": time.time() - started, "val_history": history}


def compare(rows, with_mae):
    cells = next(x for x in load_record("supp_table_03_qm9")["rows"]
                 if x["label"] == "Morris 1-GNN")["cells"]
    out = [{"label": "Morris 1-GNN, parameters", "paper": {"value": cells["Params"]["value"]},
            "ours": rows[0]["params"], "tol": 0}]
    ours = [row["test_mae"] for row in rows if row["seed"] == 42]
    if ours and with_mae:
        out.append({"label": "Morris 1-GNN, test MAE (eV), seed 42",
                    "paper": {"value": cells["MAE (eV)"]["value"]}, "ours": ours})
    return print_comparison("Supplementary Table 3, Morris 1-GNN", out,
                            "one paper seed: no verdict on the MAE; parameters exact")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qm9-root", type=Path, default=ROOT / "data" / "QM9")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override the configured epochs")
    ap.add_argument("--n-subset", type=int, default=None, help="sample this many molecules")
    ap.add_argument("--quick", action="store_true", help="1,000 molecules, 3 epochs")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing record of the same name")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = MORRIS_QM9
    n_subset = 1000 if args.quick and args.n_subset is None else args.n_subset
    epochs = args.epochs or (3 if args.quick else cfg["epochs"])
    seeds = args.seeds or cfg["seeds"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full, keep = load_molecules(args.qm9_root, cfg["min_nodes"], n_subset)
    print(f"QM9: {len(keep)} molecules with more than {cfg['min_nodes']} atoms; "
          f"{epochs} epochs on {device}")
    full_run = n_subset is None and epochs == cfg["epochs"]
    name = "qm9_morris" if n_subset is None else f"qm9_morris_{n_subset}"
    name = record_name(RESULTS, name, partial=not full_run or tuple(seeds) != tuple(cfg["seeds"]),
                       overwrite=args.overwrite or args.quick)
    rows = []
    for seed in seeds:
        row = run_seed(full, keep, seed, cfg, epochs, device)
        row["record_test_mae"] = cfg["paper"]["test_mae"].get(seed) if full_run else None
        rows.append(row)
        rec = row["record_test_mae"]
        print(f"  seed {seed}: test {row['test_mae']:.5f} eV"
              + (f" (record {rec})" if rec is not None else "")
              + f", mean predictor {row['mean_predictor_test_mae']:.5f}"
              + f", val {row['val_mae']:.5f} @ epoch {row['best_epoch']}, "
              f"{row['epochs_run']} epochs ({row['end_reason']}), "
              f"{row['params']:,} params (paper {cfg['paper']['params']:,}), {row['seconds']:.0f} s")
        if row["end_reason"] == MANUAL_STOP:
            break
    payload = {"config": cfg, "n_molecules": len(keep), "epochs": epochs, "device": str(device),
               "determinism": determinism, "runs": rows}
    save(name, payload, started)
    payload["paper_comparison"] = compare(rows, full_run)
    save(name, payload, started)


if __name__ == "__main__":
    main()
