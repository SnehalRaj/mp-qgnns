"""CFI separation with the quantum model (Fig. 2a bars, Supplementary Note 3).

    python experiments/run_cfi_climb.py              # CFI(K3), j = 1, 2, 3, five seeds (~25 s)
    python experiments/run_cfi_climb.py --family prism --seeds 0 1   # small sanity pair (~3 s)

The model's message passing is frozen at initialisation and only the Fisher
readout's affine is trained (training.cfi.evaluate). A model that ascends the
hierarchy scores at chance for j below the pair's WL threshold and separates the
pair at it. The test split is not stratified, so "chance" is the majority-class
share of each seed's test split. The spread is the SD over seeds with divisor n,
as Supplementary Note 3. Writes results/cfi_climb_<family>.json. A run of other
seeds or epochs, or a run while that record exists, writes
results/cfi_climb_<family>-<UTC time>.json instead, unless it has --overwrite.
For CFI(K3) the script ends with its accuracies next to the paper's.
"""
import argparse
import time

import torch

from common import RESULTS, save
from mp_qgnns import EquivariantQGNN, evaluate, load_cfi, prism_vs_k33
from mp_qgnns.training.runs import record_name, seed_sd, set_deterministic
from summarise_records import load_record, print_comparison

TOLERANCE = """expected agreement with the paper (Supplementary Note 3):
  The message passing is frozen and the run is in float64. At j = 3 every seed
  separates the pair: accuracy 1, no difference allowed. Below j = 3 the readout
  returns a constant, so a seed scores the share of one class in its test split;
  which class wins is a near tie that can change with the library version, so
  the check allows two paper SDs (divisor n) there. With the pinned environment
  every seed gives the recorded accuracy. Parameter counts must agree exactly."""

torch.set_default_dtype(torch.float64)

FAMILIES = {"k3": lambda: load_cfi("k3"), "prism": prism_vs_k33}


def compare(rows):
    record = {r["label"]: r["cells"] for r in load_record("supp_note_03_cfi")["rows"]}
    out = []
    for res in rows:
        cells = record.get(f"QGNN, j = {res['j']}")
        if cells is None:
            continue
        acc = cells["Test accuracy"]["per_seed"]
        paper = [acc[str(s)] for s in res["seeds"] if str(s) in acc]
        if len(paper) != len(res["seeds"]):
            continue
        out.append({"label": f"j = {res['j']}, parameters (model + readout)",
                    "paper": {"value": cells["Params (model + readout)"]["value"]},
                    "ours": res["n_params_model"] + res["n_params_trained"], "tol": 0})
        out.append({"label": f"j = {res['j']}, test accuracy, seeds {list(res['seeds'])}",
                    "paper": {"mean": sum(paper) / len(paper), "sd": seed_sd(paper, 0), "n": len(paper)},
                    "ours": res["per_seed_acc"], "ddof": 0})
    return print_comparison("Supplementary Note 3, CFI(K3)", out,
                            "two paper SDs (divisor n): none at j = 3; parameters exact")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=list(FAMILIES), default="k3")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing record of the same name")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
    a0, a1, n, sep = FAMILIES[args.family]()
    seeds = tuple(args.seeds)
    print(f"family={args.family} (n={n}, WL threshold j={sep})  seeds={len(seeds)}")
    print(f"{'j':>3} {'params':>8} {'test acc':>16} {'invariance':>11}")
    rows = []
    for j in range(1, sep + 1):
        res = evaluate(lambda j=j: EquivariantQGNN(n, j), a0, a1, n, j, seeds=seeds,
                       epochs=args.epochs)
        res["n_params_model"] = sum(p.numel() for p in EquivariantQGNN(n, j).parameters())
        res["n_params_trained"] = 2
        res["seeds"] = list(seeds)
        rows.append(res)
        print(f"{j:>3} {res['n_params_model']:>8,} {res['test_acc_mean']:>7.3f} +/- {res['test_acc_std']:.3f}"
              f" {res['invariance_spread_max']:>11.1e}   per seed {[round(a, 3) for a in res['per_seed_acc']]}")
    print("params: model parameters, all frozen at initialisation; 2 readout parameters are trained")
    partial = list(seeds) != [0, 1, 2, 3, 4] or args.epochs != 300
    name = record_name(RESULTS, f"cfi_climb_{args.family}", partial=partial, overwrite=args.overwrite)
    payload = {"family": args.family, "n": n, "wl_threshold": sep, "seeds": list(seeds),
               "epochs": args.epochs, "sd_ddof": 0, "determinism": determinism, "rows": rows}
    if args.family == "k3" and args.epochs == 300:
        payload["paper_comparison"] = compare(rows)
    save(name, payload, started)


if __name__ == "__main__":
    main()
