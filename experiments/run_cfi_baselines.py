"""Classical baselines on CFI(K3): 1-WL GIN (Fig. 2a line) and PPGN (Supplementary Note 3).

    python experiments/run_cfi_baselines.py                 # GIN and PPGN, 3 budgets x 5 seeds (~1 min)
    python experiments/run_cfi_baselines.py --models gin

Same graphs, relabellings and splits as run_cfi_climb.py. Unlike the quantum
model, the baselines are trained end to end (Adam 1e-3, batch 32, BCE, early
stopping on validation accuracy with patience 30, at most 200 epochs). Each run
records its epochs and why it ended. The spread is the SD over runs with divisor
n, as Supplementary Note 3. Writes results/cfi_baselines.json. A run of fewer
models or other seeds, or a run while that record exists, writes
results/cfi_baselines-<UTC time>.json instead, unless it has --overwrite. At the
end the script prints its accuracies next to the paper's.
"""
import argparse
import time

import numpy as np
import torch

from common import RESULTS, save
from mp_qgnns import BASELINE_CONFIGS, evaluate_baseline, load_cfi
from mp_qgnns.training.runs import record_name, seed_sd, set_deterministic
from summarise_records import load_record, print_comparison

TOLERANCE = """expected agreement with the paper (Supplementary Note 3):
  The baselines train in float64 on CPU. Expect each mean over the budgets and
  seeds within two paper SDs (divisor n). Parameter counts must agree exactly."""
LABELS = {"gin": "GIN, 3 budgets x 5 seeds", "ppgn": "PPGN, 3 budgets x 5 seeds"}

torch.set_default_dtype(torch.float64)


def compare(runs, models, seeds):
    record = {r["label"]: r["cells"] for r in load_record("supp_note_03_cfi")["rows"]}
    out = []
    for name in models:
        cells = record[LABELS[name]]
        mine = [r for r in runs if r["model"] == name]
        acc = cells["Test accuracy"]["per_seed"]
        paper = [acc.get(f"{r['n_params']}/{s}") for r in mine for s in seeds]
        out.append({"label": f"{name.upper()}, parameters, sum over budgets",
                    "paper": {"value": sum(cells["Params (budgets)"]["value"])},
                    "ours": sum(r["n_params"] for r in mine), "tol": 0})
        if None in paper:
            continue
        spread = seed_sd(list(acc.values()), 0)
        out.append({"label": f"{name.upper()}, test accuracy, {len(paper)} runs",
                    "paper": {"mean": float(np.mean(paper)), "sd": seed_sd(paper, 0), "n": len(paper)},
                    "ours": [a for r in mine for a in r["per_seed_acc"]], "ddof": 0, "tol": 2 * spread})
    return print_comparison("Supplementary Note 3, CFI(K3) baselines", out,
                            "parameters exact (sum over the budgets); two paper SDs (divisor n)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(BASELINE_CONFIGS), default=["gin", "ppgn"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--overwrite", action="store_true", help="replace an existing record of the same name")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
    a0, a1, n, _ = load_cfi("k3")
    seeds = tuple(args.seeds)
    runs, summary = [], {}
    for name in args.models:
        accs = []
        for cfg in BASELINE_CONFIGS[name]:
            res = evaluate_baseline(name, cfg, a0, a1, seeds=seeds)
            runs.append(res)
            accs += res["per_seed_acc"]
            print(f"{name:>5} {res['n_params']:>6,} params  {res['test_acc_mean']:.3f} +/- {res['test_acc_std']:.3f}")
        summary[name] = {"mean": float(np.mean(accs)), "std": seed_sd(accs, 0), "n_runs": len(accs)}
        print(f"{name:>5} over all budgets and seeds: {summary[name]['mean']:.3f} +/- {summary[name]['std']:.3f}"
              f" ({len(accs)} runs)")
    partial = sorted(args.models) != ["gin", "ppgn"] or list(seeds) != [0, 1, 2, 3, 4]
    name = record_name(RESULTS, "cfi_baselines", partial=partial, overwrite=args.overwrite)
    save(name, {"seeds": list(seeds), "sd_ddof": 0, "determinism": determinism, "runs": runs,
                "summary": summary, "paper_comparison": compare(runs, args.models, seeds)}, started)


if __name__ == "__main__":
    main()
