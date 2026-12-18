"""The figure records in paper_results/figures/ and the values the paper quotes from them."""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "paper_results" / "figures"
sys.path.insert(0, str(ROOT / "experiments"))

import fit_trainability as fit  # noqa: E402


def read(name):
    return json.loads((RECORDS / name).read_text())


def test_records_match_their_hashes():
    sums = read("SHA256SUMS.json")
    files = sorted(str(p.relative_to(RECORDS)) for p in RECORDS.rglob("*.json")
                   if p.name != "SHA256SUMS.json")
    assert sorted(sums) == files
    for name, digest in sums.items():
        data = (RECORDS / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, name
        assert len(data) < 1_000_000, name


def test_fig2_records():
    from mp_qgnns import EquivariantQGNN
    from mp_qgnns.configs import QM9_CONFIGS

    rows = {r["j"]: r for r in read("fig2/cfi_climb_k3.json")["rows"]}
    assert [round(rows[j]["test_acc_mean"], 2) for j in (1, 2, 3)] == [0.47, 0.47, 1.0]
    assert [rows[j]["n_params_model"] + rows[j]["n_params_trained"] for j in (1, 2, 3)] == [3029, 3157, 3285]
    for j in (1, 2):
        assert rows[j]["n_params_model"] == sum(p.numel() for p in EquivariantQGNN(18, j).parameters())
    gin = read("fig2/cfi_baselines.json")["summary"]["gin"]
    assert (round(gin["mean"], 2), round(gin["std"], 2), gin["n_runs"]) == (0.45, 0.07, 15)

    paper = QM9_CONFIGS["full"]["paper"]
    for r in read("fig2/qm9_full.json")["runs"]:
        assert r["test_mae"] == paper["test_mae"][r["j"]][42]
        assert r["params"] == paper["params"][r["j"]]
    skolik = read("fig2/skolik_baseline.json")["rows"]
    assert [round(skolik[n]["mean"], 3) for n in ("5", "10", "20")] == [1.026, 1.047, 1.139]


def test_fig3_record_gives_supp_table1():
    runs = read("fig3/equivariance.json")["runs"]
    table = {500: (20, 0.364, 0.004, 0.535, 0.010), 1000: (60, 0.304, 0.010, 0.451, 0.053),
             2000: (100, 0.263, 0.008, 0.424, 0.038)}
    for n, (cap, eq_mean, eq_sd, fo_mean, fo_sd) in table.items():
        for arm, mean, sd in (("equivariant", eq_mean, eq_sd), ("fixed_order", fo_mean, fo_sd)):
            v = np.array([next(p["val_bce"] for p in r["learning_curve"] if p["epoch"] == cap)
                          for r in runs if r["arm"] == arm and r["train_size"] == n])
            assert (len(v), round(v.mean(), 3), round(v.std(ddof=1), 3)) == (3, mean, sd)
    params = {r["arm"]: r["n_params"] for r in runs}
    assert params == {"equivariant": 5773, "fixed_order": 5813, "benchmark": 5813}


def test_fig4a_record_gives_supp_table8():
    tr = fit.load("trainability")
    n_sweep = [7.47e-4, 6.26e-4, 6.17e-4, 5.93e-4, 5.82e-4, 5.48e-4, 5.68e-4, 5.35e-4, 4.35e-4, 4.26e-4]
    assert [float(f"{c['quantum_mean_var']:.2e}") for c in fit.cells(tr, 6, 3)] == n_sweep
    d_sweep = [2.76e-3, 6.17e-4, 1.46e-4, 4.04e-5, 1.10e-5, 2.71e-6]
    assert [float(f"{c['quantum_mean_var']:.2e}") for c in fit.cells(tr, None, None, N=10)] == d_sweep
    assert len(tr["cells"]) == 30 and {c["n_inits"] for c in tr["cells"]} == {200}


def test_fitted_values():
    tr, tf = fit.load("trainability"), fit.load("transfer")
    c = fit.cells(tr, 6, 3)
    assert round(fit.power_fit([x["N"] for x in c], [x["quantum_mean_var"] for x in c])[0], 2) == -0.21
    c = fit.cells(tr, None, None, N=10)
    assert round(fit.power_fit([comb(x["D"], x["k"]) for x in c], [x["quantum_mean_var"] for x in c])[0],
                 2) == -1.08

    ns, _ = fit.per_size(tf, lambda e: 0)
    npd = ns + fit.D_TSP
    for regime, skip, r2 in (("random", 0, 0.94), ("identity", 0, 0.95), ("transfer", 1, 0.99)):
        mean = fit.seed_mean(tf, fit.quantum(regime))[1]
        assert round(fit.power_fit(npd[skip:], mean[skip:])[2], 2) == r2
    step = fit.seed_mean(tf, fit.shots("random", "step"))[1]
    assert float(f"{step[0]:.1e}") == 1.4e9 and float(f"{step[-1]:.1e}") == 4.7e11
    assert round(fit.power_fit(npd, step)[0], 1) == 4.1
    assert float(f"{fit.seed_mean(tf, fit.shots('transfer', 'step'))[1][-1]:.1e}") == 2.9e9
    for group, exponent in (("pyramid_a", -2.8), ("trainable_layers", -0.9)):
        mean = fit.seed_mean(tf, fit.quantum("random", (group,)))[1]
        assert round(fit.power_fit(npd, mean)[0], 1) == exponent


def test_shot_counts_match_the_research_derivation():
    """Two values of the research code's shots_derived.json (Supp. Fig. 4)."""
    tf = fit.load("transfer")
    random = fit.seed_mean(tf, fit.shots("random", "param"))[1][0]
    assert random == pytest.approx(12390342.794863768, rel=1e-12)
    assert fit.seed_mean(tf, fit.shots("transfer", "step"))[1][0] == pytest.approx(
        25560911.499482326, rel=1e-12)


def test_compute_lists_every_quantity():
    rows = fit.compute()
    assert len(rows) > 30 and all(set(r) == {"where", "quantity", "value", "paper", "range"} for r in rows)
