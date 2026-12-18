"""Fitted exponents, R^2 values and shot counts of Fig. 4 and Supplementary Note 6.

    python experiments/fit_trainability.py                    # from the paper's records
    python experiments/fit_trainability.py --records results  # from your own full runs

The paper's records are in paper_results/figures/fig4/. --records takes a folder
with trainability.json (from run_trainability.py) and transfer.json (from
run_transfer.py). Each row prints the value from the records next to the value
in the paper, with the data range of the fit. Writes results/fit_trainability.json.

The two records hold two different estimators:

- trainability.json (Fig. 4a, Supp. Fig. 1, Supp. Table 8): the variance across
  200 random initialisations of the gradient of the mean edge logit, for one
  fixed random instance, per quantum parameter tensor; quantum_mean_var is the
  plain mean over the seven tensors.
- transfer.json (Fig. 4b, Supp. Figs. 2-4): the variance across 32 mini-batches,
  which cover 1,000 training instances, of the balanced-BCE gradient at fixed
  weights, per parameter group. The quantum value is the mean over the four
  quantum groups, weighted by their parameter counts.

All fits are least-squares lines in log-log coordinates. Shot counts follow
the paper's convention: a parameter needs 4 / (delta^2 Var) shots for relative
accuracy delta = 0.05, and one gradient step needs that number times the count
of quantum parameters. Across seeds the script takes the mean of the per-seed
values, as the figures do.
"""
from __future__ import annotations

import argparse
import json
import time
from math import comb
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "paper_results" / "figures" / "fig4"
D_TSP = 6  # the transfer study runs at (D, k) = (6, 3)
QUANTUM_GROUPS = ("trainable_layers", "pyramid_a", "pyramid_b", "pyramid_c")
CLASSICAL_GROUPS = ("embedding", "readout", "adjacency")
REGIMES = {"random": "curve_a_random", "identity": "curve_d_identity",
           "transfer": "curve_b_from5", "chain": "curve_c_chain"}
DELTA = 0.05


def load(name: str, records: Path = RECORDS) -> dict:
    return json.loads((Path(records) / f"{name}.json").read_text())


def cells(trainability: dict, D: int, k: int, N: int | None = None) -> list[dict]:
    """Cells of one (D, k), sorted by N; with N, the cells at that N for every (D, k)."""
    if N is not None:
        return sorted((c for c in trainability["cells"] if c["N"] == N), key=lambda c: c["D"])
    return sorted((c for c in trainability["cells"] if (c["D"], c["k"]) == (D, k)),
                  key=lambda c: c["N"])


def weighted_var(curve: dict, groups=QUANTUM_GROUPS, stat: str = "var_mean") -> float:
    """Mean of ``stat`` over the groups, weighted by their parameter counts."""
    total = sum(curve[g]["n_params"] for g in groups)
    return sum(curve[g][stat] * curve[g]["n_params"] for g in groups) / total


def per_size(transfer: dict, value) -> tuple[np.ndarray, list[list[float]]]:
    """The sizes N and, per N, ``value(entry)`` for every seed that has N."""
    entries = [e for seed in transfer["results"].values() for e in seed]
    ns = sorted({e["N"] for e in entries})
    return np.array(ns), [[value(e) for e in entries if e["N"] == n] for n in ns]


def seed_mean(transfer: dict, value) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """N, the mean over seeds and the population SD over seeds (divisor n)."""
    ns, vals = per_size(transfer, value)
    return ns, np.array([np.mean(v) for v in vals]), np.array([np.std(v) for v in vals])


def quantum(regime: str, groups=QUANTUM_GROUPS, stat: str = "var_mean"):
    return lambda e: weighted_var(e[REGIMES[regime]], groups, stat)


def shots(regime: str, per: str):
    """Shots per parameter or per gradient step, at relative accuracy DELTA."""
    def value(e):
        n = 4.0 / (DELTA ** 2 * weighted_var(e[REGIMES[regime]]))
        return n * e["n_quantum_params"] if per == "step" else n
    return value


def power_fit(x, y) -> tuple[float, float, float]:
    """Slope, intercept and R^2 of the least-squares line of log y on log x."""
    fit = stats.linregress(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)))
    return float(fit.slope), float(fit.intercept), float(fit.rvalue ** 2)


def reference_curve(NpD, first_NpD: int, first_var: float, j: int, k: int) -> np.ndarray:
    """The dotted reference of Fig. 4a: binom(N+D, j+k)^-2, scaled to pass through the first point."""
    raw = np.array([comb(int(n), j + k) ** -2.0 for n in NpD])
    return raw * first_var / comb(first_NpD, j + k) ** -2.0


def _range(values, fmt="{:.0f}") -> str:
    return f"{fmt.format(min(values))} to {fmt.format(max(values))}"


def require(trainability: dict, transfer: dict) -> None:
    """Stop with a clear message if the records lack a cell or size that a quantity reads."""
    have = {(c["D"], c["k"], c["N"]) for c in trainability["cells"]}
    need = {(6, 3, 5), (6, 3, 50), (6, 3, 10), (14, 7, 10)}
    sizes = set(per_size(transfer, lambda e: 0)[0].tolist())
    missing = sorted(need - have), sorted({5, 6, 50} - sizes)
    if any(missing):
        raise ValueError(f"the records lack the (D, k, N) cells {missing[0]} or the transfer sizes "
                         f"{missing[1]}; run the full studies or use the paper's records")


def compute(records: Path = RECORDS) -> list[dict]:
    """Every quantity, as rows with the keys quantity, value, paper, range and where."""
    rows = []
    require(load("trainability", records), load("transfer", records))

    def row(where, quantity, value, paper, fit_range=""):
        rows.append({"where": where, "quantity": quantity, "value": value, "paper": paper,
                     "range": fit_range})

    tr = load("trainability", records)
    c63 = cells(tr, 6, 3)
    n63 = [c["N"] for c in c63]
    v63 = [c["quantum_mean_var"] for c in c63]
    where = "Supp. Note 6, Supp. Fig. 1a, Table 8"
    row(where, "(6,3) variance at N = 5", f"{v63[0]:.2e}", "7.5e-04")
    row(where, "(6,3) variance at N = 50", f"{v63[-1]:.2e}", "4.3e-04")
    slope, _, r2 = power_fit(n63, v63)
    row(where, "(6,3) log-log slope in N", f"{slope:.2f} (R^2 {r2:.2f})", "-0.21",
        f"N = {n63[0]}-{n63[-1]}")

    sweep = cells(tr, None, None, N=10)
    ds = [c["D"] for c in sweep]
    dims = [comb(c["D"], c["k"]) for c in sweep]
    vd = [c["quantum_mean_var"] for c in sweep]
    where = "Supp. Note 6, Supp. Fig. 1b, Table 8"
    slope, _, r2 = power_fit(dims, vd)
    row(where, "exponent of binom(D,k), N = 10", f"{slope:.2f} (R^2 {r2:.3f})", "-1.08",
        f"D = {ds[0]}-{ds[-1]}")
    ragone = {c["D"]: comb(c["D"], 2) ** -2.0 / c["quantum_mean_var"] for c in sweep}
    monbroussou = {c["D"]: c["quantum_mean_var"] * comb(c["D"], c["k"]) ** 2 for c in sweep}
    row(where, "Ragone-Larocca value / measured, D = 6", f"{ragone[6]:.1f}", "7")
    row(where, "Ragone-Larocca value / measured, D = 14", f"{ragone[14]:.1f}", "45")
    row(where, "measured below Ragone-Larocca at every D", str(all(v > 1 for v in ragone.values())),
        "yes")
    below = [d for d, v in monbroussou.items() if v < 1]
    row(where, "D with measured below Monbroussou", ", ".join(map(str, below)), "4, 6, 8")
    row(where, "measured / Monbroussou value, D = 14", f"{monbroussou[14]:.1f}", "32")

    tf = load("transfer", records)
    where = "Fig. 4b legend"
    ns, _ = per_size(tf, lambda e: 0)
    npd = ns + D_TSP
    fits = {}
    for regime, skip in (("random", 0), ("identity", 0), ("transfer", 1)):
        _, mean, _ = seed_mean(tf, quantum(regime))
        fits[regime] = power_fit(npd[skip:], mean[skip:])
        row(where, f"R^2, {regime}", f"{fits[regime][2]:.2f} (slope {fits[regime][0]:.2f})",
            {"random": "0.94", "identity": "0.95", "transfer": "0.99"}[regime],
            f"N = {ns[skip]}-{ns[-1]}")

    _, q_random, _ = seed_mean(tf, quantum("random"))
    _, q_transfer, _ = seed_mean(tf, quantum("transfer"))
    ratio = q_transfer / q_random
    where = "Main text (Trainability); Supp. Note 6"
    row(where, "transfer / random quantum variance, N = 5", f"{ratio[0]:.0f}", "51")
    row(where, "transfer / random quantum variance, N > 5", _range(ratio[1:]), "160 to 570",
        f"N = {ns[1]}-{ns[-1]}")
    row(where, "transfer / random quantum variance, every N", _range(ratio),
        "one to three orders of magnitude", f"N = {ns[0]}-{ns[-1]}")

    def all_params(regime):
        return per_size(tf, lambda e: e[REGIMES[regime]]["_global"]["var_mean"]
                        / e[REGIMES["random"]]["_global"]["var_mean"])

    where = "Supp. Note 6 (closing remark)"
    ns20, per_seed = all_params("transfer")
    small = [r for n, rs in zip(ns20, per_seed) if n <= 20 for r in rs]
    row(where, "transfer / random, all parameters, per seed", _range(small), "10 to 240", "N = 5-20")
    ns_c, per_seed = all_params("chain")
    both = [int(n) for n, rs in zip(ns_c, per_seed) if len(rs) > 1 and min(rs) > 1]
    row(where, "N where chain / random > 1 in both seeds, all parameters", ", ".join(map(str, both)),
        "5 and 6 only")

    where = "Supp. Note 6, Supp. Fig. 2"
    group_slope = {}
    for group in ("pyramid_a", "pyramid_b", "pyramid_c", "trainable_layers", "embedding",
                  "readout", "adjacency"):
        _, mean, _ = seed_mean(tf, quantum("random", (group,)))
        group_slope[group] = power_fit(npd, mean)[0]
        if group == "adjacency":
            row(where, "adjacency mean variance, N = 5 and 50", f"{mean[0]:.1e}, {mean[-1]:.1e}",
                "4e-4, 1e-3")
    others = [s for g, s in group_slope.items() if g != "adjacency"]
    row(where, "exponents of the six other groups", _range(others, "{:.2f}"), "-2.8 to -0.9",
        f"N = {ns[0]}-{ns[-1]}")
    row(where, "exponent, city-city pyramid (pyramid_a)", f"{group_slope['pyramid_a']:.2f}", "-2.8")
    row(where, "exponent, compound layers", f"{group_slope['trainable_layers']:.2f}", "-0.9")
    row(where, "exponent, adjacency MLP", f"{group_slope['adjacency']:.2f}",
        "+0.4 (legend: -2.8 to +0.4)")

    where = "Supp. Note 6, Supp. Fig. 3"
    for regime, paper in (("random", "-2.4"), ("identity", "-2.6"), ("transfer", "-2.4")):
        _, mean, _ = seed_mean(tf, quantum(regime))
        row(where, f"quantum exponent in N+D, {regime}", f"{power_fit(npd, mean)[0]:.2f}", paper,
            f"N = {ns[0]}-{ns[-1]}")
    row(where, "quantum exponent in N+D, transfer, fit range of Fig. 4b", f"{fits['transfer'][0]:.2f}", "-2.9",
        f"N = {ns[1]}-{ns[-1]}")
    row(where, "quantum variance, random, N = 5 and 50", f"{q_random[0]:.1e}, {q_random[-1]:.1e}",
        "1.4e-4, 5.5e-6")
    _, c_random, _ = seed_mean(tf, quantum("random", CLASSICAL_GROUPS))
    row(where, "classical variance, random: median, range",
        f"{np.median(c_random):.1e}, {c_random.min():.1e} to {c_random.max():.1e}",
        "flat at about 1.5e-5")
    row(where, "classical exponent in N+D, random", f"{power_fit(npd, c_random)[0]:.2f}", "flat")
    below = [int(n) for n, q, c in zip(ns, q_random, c_random) if q < c]
    row(where, "N where quantum < classical (random)", ", ".join(map(str, below)),
        "25, 40 and 50; above at every other N")

    where = "Supp. Note 6, Supp. Fig. 4"
    budget = {}
    for regime in REGIMES:
        for per in ("param", "step"):
            budget[regime, per] = seed_mean(tf, shots(regime, per))[1]
    for per, paper in (("param", "2.4 to 2.6"), ("step", "4.0 to 4.2; text: random 4.1")):
        exps = [power_fit(npd, budget[r, per])[0] for r in ("random", "transfer", "identity")]
        row(where, f"shot exponents per {per}: random, transfer, identity",
            ", ".join(f"{e:.2f}" for e in exps), paper, f"N = {ns[0]}-{ns[-1]}")
    step = budget["random", "step"]
    row(where, "shots per step, random, N+D = 11 and 56", f"{step[0]:.1e}, {step[-1]:.1e}",
        "1.4e9, 4.7e11")
    row(where, "shots per step, transfer, N+D = 56", f"{budget['transfer', 'step'][-1]:.1e}", "2.9e9")
    cheaper = budget["random", "step"] / budget["transfer", "step"]
    row(where, "random / transfer shots, N = 5", f"{cheaper[0]:.0f}", "56")
    row(where, "random / transfer shots, N > 5", _range(cheaper[1:]), "160 to 680",
        f"N = {ns[1]}-{ns[-1]}")
    row(where, "identity / random shots per step", _range(budget["identity", "step"] / step, "{:.2f}"),
        "0.33 to 0.94", f"N = {ns[0]}-{ns[-1]}")
    chain = budget["chain", "step"]
    below = [int(n) for n, c, r in zip(ns, chain, step) if c < r]
    above = [int(n) for i, n in enumerate(ns)
             if chain[i] > max(budget[r, "step"][i] for r in ("random", "transfer", "identity"))]
    row(where, "N where chain costs less than random", ", ".join(map(str, below)), "N <= 6")
    row(where, "N where chain costs more than every other regime", ", ".join(map(str, above)),
        "from N = 7")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--records", type=Path, default=RECORDS,
                    help="folder with trainability.json and transfer.json")
    args = ap.parse_args()
    started = time.time()
    rows = compute(args.records)
    where = None
    for r in rows:
        if r["where"] != where:
            where = r["where"]
            print(f"\n{where}")
            print(f"  {'quantity':<57} {'records':<26} {'paper':<38} fit range")
        print(f"  {r['quantity']:<57} {r['value']:<26} {r['paper']:<38} {r['range']}")
    from common import save
    records = args.records.resolve()
    shown = records.relative_to(ROOT) if records.is_relative_to(ROOT) else records
    save("fit_trainability", {"records": str(shown), "rows": rows}, started)


if __name__ == "__main__":
    main()
