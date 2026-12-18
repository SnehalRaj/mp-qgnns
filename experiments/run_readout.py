"""1-RDM recovery error against shot budget for four readouts (Supplementary Fig. 5, Note 7).

    python experiments/run_readout.py            # (D,k) = (6,3), (8,4), (10,5), 7 shot budgets (~10 s)
    python experiments/run_readout.py --quick

States are uniform real unit vectors in the weight-k subspace, 20 per seed and
three seeds. For each state and shot budget the script reports the Frobenius
error of the estimated 1-RDM:

  offdiag_floor  ||gamma - diag(gamma)||_F, exact.
  emb_zz         Z and ZZ shots: occupations only, so every off-diagonal entry is 0.
  amplitude      computational-basis shots, amplitudes sqrt(p_hat); signs are lost.
  hf, shadow     not simulated: the analytic shot-noise scaling
                 sqrt(D(D+1)/2 * var / n_shots), var = D//2 + 1 (Hartree-Fock
                 measurement) and 2D - 1 (matchgate shadows).

Writes results/readout.json (--quick: readout_quick.json). A run of other seeds
or numbers of states, or a run while that record exists, writes
results/readout-<UTC time>.json instead, unless it has --overwrite.
"""
import argparse
import time

import numpy as np

from common import RESULTS, save
from mp_qgnns.readout import OneRDM, amplitude_estimate, analytic_error, haar_states, zz_estimate
from mp_qgnns.training.runs import record_name

TOLERANCE = """expected agreement with the paper (Supplementary Fig. 5):
  The states and shots come from seeded NumPy generators, so a run prints the
  values of README.md to the last digit. The HF and shadow columns are formulas."""

DK_PAIRS = [(6, 3), (8, 4), (10, 5)]
SHOT_BUDGETS = [100, 300, 1000, 3000, 10000, 30000, 100000]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-states", type=int, default=20)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--quick", action="store_true", help="2 states, 3 shot budgets")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing record of the same name")
    args = ap.parse_args()

    started = time.time()
    shots = [100, 1000, 10000] if args.quick else SHOT_BUDGETS
    n_states = 2 if args.quick else args.n_states
    records = []
    print(f"{'D':>3} {'k':>2} {'shots':>7} {'floor':>8} {'Z+ZZ':>8} {'amp':>8} {'HF':>8} {'shadow':>8}")
    for D, k in DK_PAIRS:
        rdm = OneRDM(D, k)
        states = {}
        for s in args.seeds:
            psi = haar_states(rdm.dim, n_states, np.random.default_rng([s, D, k]))
            states[s] = (psi, rdm(psi))
        for n_shots in shots:
            errs = {"offdiag_floor": [], "emb_zz": [], "amplitude": []}
            for s in args.seeds:
                psi, gamma = states[s]
                rng = np.random.default_rng([s, D, k, n_shots])
                p = psi ** 2
                p_zz = rng.multinomial(n_shots, p) / n_shots
                p_amp = rng.multinomial(n_shots, p) / n_shots
                off = gamma - np.einsum("bii,ij->bij", gamma, np.eye(D))
                errs["offdiag_floor"].append(np.linalg.norm(off, axis=(1, 2)))
                errs["emb_zz"].append(np.linalg.norm(zz_estimate(rdm, p_zz) - gamma, axis=(1, 2)))
                errs["amplitude"].append(np.linalg.norm(amplitude_estimate(rdm, p_amp) - gamma, axis=(1, 2)))
            rec = {"D": D, "k": k, "n_shots": n_shots, "n_states": n_states * len(args.seeds)}
            for key, v in errs.items():
                v = np.concatenate(v)
                rec[f"{key}_mean"], rec[f"{key}_std"] = float(v.mean()), float(v.std())
            for key, var in [("hf", D // 2 + 1), ("shadow", 2 * D - 1)]:
                rec[f"{key}_mean"], rec[f"{key}_source"] = analytic_error(D, n_shots, var), "analytic"
            records.append(rec)
            print(f"{D:>3} {k:>2} {n_shots:>7} {rec['offdiag_floor_mean']:>8.4f} {rec['emb_zz_mean']:>8.4f}"
                  f" {rec['amplitude_mean']:>8.4f} {rec['hf_mean']:>8.4f} {rec['shadow_mean']:>8.4f}")
    partial = args.seeds != [42, 43, 44] or n_states != 20
    name = record_name(RESULTS, "readout_quick" if args.quick else "readout", partial=partial and not args.quick,
                       overwrite=args.overwrite or args.quick)
    save(name, {"seeds": args.seeds, "n_states": n_states, "records": records}, started)


if __name__ == "__main__":
    main()
