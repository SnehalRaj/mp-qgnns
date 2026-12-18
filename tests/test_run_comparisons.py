"""The paper comparisons that the run scripts print at the end.

Each test feeds a script's comparison the values of its own record in
paper_results/tables. Every row must then agree.
"""
import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
records = importlib.import_module("summarise_records")


def script(name):
    return importlib.import_module(name)


def cells(rid, label):
    return next(r for r in records.load_record(rid)["rows"] if r["label"] == label)["cells"]


def all_within(out):
    assert out and all(row["verdict"] == "within" for row in out), out


def test_equivariance():
    run = script("run_equivariance")
    capped = []
    for row in records.load_record("supp_table_01_equivariance")["rows"]:
        for arm, column in run.TABLE_ARMS.items():
            capped.append({"arm": arm, "train_size": row["key"]["train_size"], "cap_epoch": row["key"]["cap_epoch"],
                           "per_seed": list(row["cells"][column]["per_seed"].values())})
    all_within(run.compare(capped))


@pytest.mark.parametrize("name, rid, key", [
    ("run_frozen_ablation", "supp_table_13_frozen_ablation", "regime"),
    ("run_gate_ablation", "supp_table_12_gate_ablation", "arm"),
])
def test_ablations(name, rid, key):
    run = script(name)
    rows = []
    for arm, label in run.ROWS.items():
        c = cells(rid, label)
        for seed in c["Test BCE"]["per_seed"]:
            row = {key: arm, "seed": int(seed), "test_bce": c["Test BCE"]["per_seed"][seed],
                   "tour_mean": c["Tour ratio"]["per_seed"][seed]}
            if "Trainable params" in c:
                row["trainable_params"] = c["Trainable params"]["value"]
            rows.append(row)
    all_within(run.compare(rows) if name == "run_frozen_ablation" else run.compare(rows, None))


def test_pareto():
    run = script("run_pareto")
    points, rows = run.grid(["gcn", "qgnn"]), []
    for model, point in points:
        c = cells(run.RECORD, run.record_label(model, point))
        rows += [{"model": model, "config": point, "n_params": c["Params"]["value"], "test_bce": v}
                 for v in c["Test BCE"]["per_seed"].values()]
    all_within(run.compare(rows, points))


def test_readout_task():
    run = script("run_readout_task")
    rid = "supp_table_10_readout_task"
    rows = [{} for _ in range(3)]
    for key, label in run.ROWS:
        c = cells(rid, label)
        for i, seed in enumerate(("42", "456", "1024")):
            entry = {"feature_dim": c["Feat."]["value"], "bce": c["Exact BCE"]["per_seed"][seed],
                     "tour_ratio": c["Exact tour"]["per_seed"][seed], "shots": {}}
            for shots, column in run.SHOT_COLUMNS:
                if c[f"{column} shots BCE"].get("per_seed"):
                    entry["shots"][shots] = {"bce_mean": c[f"{column} shots BCE"]["per_seed"][seed],
                                             "tour_ratio_mean": c[f"{column} shots tour"]["per_seed"][seed]}
            rows[i][key] = entry
    all_within(run.compare(rows))


def test_cfi():
    climb, base = script("run_cfi_climb"), script("run_cfi_baselines")
    rows = []
    for j in (1, 2, 3):
        c = cells("supp_note_03_cfi", f"QGNN, j = {j}")
        rows.append({"j": j, "seeds": [0, 1, 2, 3, 4], "n_params_model": c["Params (model + readout)"]["value"] - 2,
                     "n_params_trained": 2, "per_seed_acc": list(c["Test accuracy"]["per_seed"].values())})
    all_within(climb.compare(rows))
    runs = []
    for name in ("gin", "ppgn"):
        c = cells("supp_note_03_cfi", base.LABELS[name])
        for n_params in c["Params (budgets)"]["value"]:
            runs.append({"model": name, "n_params": n_params,
                         "per_seed_acc": [c["Test accuracy"]["per_seed"][f"{n_params}/{s}"] for s in range(5)]})
    all_within(base.compare(runs, ["gin", "ppgn"], range(5)))


def test_trainability():
    run = script("run_trainability")
    rows = [{**r["key"], "n_inits": 200, "quantum_mean_var": r["cells"]["Var"]["value"]}
            for r in records.load_record("supp_table_08_gradient_variance")["rows"]]
    all_within(run.compare(rows))


def test_qm9_subset():
    run = script("run_qm9")
    rows = []
    for j in (1, 2, 3):
        per_seed = cells("supp_note_04_qm9_subset", f"j = {j}")["Test MAE (eV)"]["per_seed"]
        params = cells("supp_table_03_qm9", f"QGNN, j = {j}")["Params"]["value"]
        rows += [{"j": j, "seed": int(s), "test_mae": v, "params": params} for s, v in per_seed.items()]
    all_within(run.compare("subset", rows, [1, 2, 3]))


def test_brec():
    from collections import Counter
    run = script("run_brec")
    table = {r["label"]: r["cells"] for r in records.load_record("supp_table_02_brec")["rows"]}

    def counts(label):
        return Counter({c: cell["value"] for c, cell in table[label].items() if c != "Total"})
    all_within(run.compare(counts("pairs"), {j: counts(f"j = {j}") for j in (1, 2, 3, 4)}))


def test_transfer_quantum_metric():
    run = script("run_transfer")
    stats = {"trainable_layers": {"var_mean": 2.0, "n_params": 60}, "pyramid_a": {"var_mean": 1.0, "n_params": 34},
             "pyramid_b": {"var_mean": 1.0, "n_params": 15}, "pyramid_c": {"var_mean": 1.0, "n_params": 6},
             "readout": {"var_mean": 100.0, "n_params": 5417}}
    assert run.quantum_variance(stats) == pytest.approx((120 + 55) / 115)
    plan = run.paper_plan((5, 10, 20, 25, 30, 50))
    assert plan == {42: [5, 10, 20, 25, 30, 50], 43: [5, 10, 20, 25]}


def test_transfer_comparison():
    run = script("run_transfer")
    rows = {r["key"]["N"]: r["cells"] for r in records.load_record("supp_note_06_transfer")["rows"]}
    results = {}
    for n, c in rows.items():
        for seed in c["curve_a_random quantum"]["per_seed"]:
            entry = {"N": n}
            for regime in run.REGIMES:
                value = c[f"{regime} quantum"]["per_seed"][seed]
                entry[regime] = {"trainable_layers": {"var_mean": value, "n_params": 1}}
            results.setdefault(seed, []).append(entry)
    out = run.compare(results)
    assert len(out) == 4 * (13 + 10)
    assert all(row["verdict"] == ("within" if "random" in row["label"] or "identity" in row["label"] else "-")
               for row in out)


def test_check_paper_reads_the_readme_readout_table():
    check = script("check_paper")
    table = check.readme_readout()
    assert len(table) == 21 and all(len(v) == 5 for v in table.values())
    assert table[(6, 3, 100)][0] == 0.6213


def test_check_paper_verdicts(capsys):
    check = script("check_paper")
    check.ROWS.clear()
    check.add("a", 1.0, 1.05, 0.1, "s")
    check.add("b", 1.0, 1.2, 0.1, "s")
    check.add("c", "ok", "ok", 0, "s")
    check.add("d", 1.0, 3.0, None, "s")
    check.add("e", 1.0, None, 0, "s")
    assert [r[0] for r in check.ROWS] == ["PASS", "FAIL", "PASS", "INFO", "FAIL"]
    check.ROWS.clear()
