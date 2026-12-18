"""Run every check that fits on a laptop and compare each result with the paper (~3 min).

    python experiments/check_paper.py                    # every laptop check
    python experiments/check_paper.py --only records params gates
    python experiments/check_paper.py --brec-file path/to/BREC/Non-GNNs/brec_nonGNN.npy
    python experiments/check_paper.py --with-data        # hashes of the TSP splits in data/tsp/
    python experiments/check_paper.py --with-qm9         # one QM9 subset run (download, needs torch-geometric)

Each line gives the verdict, the quantity, the expected value, this run's value,
the allowed difference and the source of the expected value. "SI l. n" is line n
of the revised Supplementary Information source (nmi_supplementary.tex, SHA-256
b2e45d1a...); paper_results/tables/<id> holds the record of each table value,
with its research source. PASS and FAIL lines count; INFO lines have no
tolerance and only print the difference. The script runs the other scripts as
subprocesses; their records go to results/ (timestamped when a record of that
name exists). It exits with status 1 if a check fails. On an Apple M2 laptop the
default checks take 160 s; the CFI climb and baselines take most of it.
"""
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
sys.path.insert(0, str(EXP))

from summarise_records import load_record  # noqa: E402

SI = "SI l."
ROWS = []


def add(label, expected, observed, tol, source):
    """One check. tol None gives an INFO line; a non-numeric expected value must match exactly."""
    if observed is None:
        verdict = "FAIL"
    elif tol is None:
        verdict = "INFO"
    elif isinstance(expected, (int, float)) and isinstance(observed, (int, float)):
        verdict = "PASS" if abs(observed - expected) <= tol else "FAIL"
    else:
        verdict = "PASS" if observed == expected else "FAIL"
    ROWS.append((verdict, label, expected, observed, tol, source))
    print(f"{verdict:<5} {label:<52} {fmt(expected):>12} {fmt(observed):>12} {fmt(tol):>9}  {source}")


def skip(label, reason):
    ROWS.append(("SKIP", label, None, None, None, reason))
    print(f"{'SKIP':<5} {label:<52} {'':>12} {'':>12} {'':>9}  {reason}")


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e7:
        v = int(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def run(script, *args):
    """Run an experiment script from the repository root; return (stdout, the record it saved)."""
    proc = subprocess.run([sys.executable, str(EXP / script), *args], cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        raise RuntimeError(f"{script} exited with {proc.returncode}: {' | '.join(tail)}")
    saved = re.findall(r"^saved (\S+)", proc.stdout, re.M)
    record = json.loads((ROOT / saved[-1]).read_text()) if saved else None
    return proc.stdout, record


def from_comparison(record, prefix, source):
    """The rows of a script's paper comparison."""
    rows = record.get("paper_comparison") or []
    if not rows:
        add(f"{prefix}: paper comparison", "rows", None, 0, source)
    for row in rows:
        tol = row["tolerance"]
        expected, observed = row["paper_mean"], row["run_mean"]
        if row["verdict"] == "-":
            tol = None
        add(f"{prefix}: {row['label']}", expected, observed, tol, source)


def where(rid):
    rec = load_record(rid)
    return f"{rec['location']} ({SI} {rec['manuscript']['lines']}; paper_results/tables/{rid})"


def check_records():
    proc = subprocess.run([sys.executable, str(EXP / "summarise_records.py"), "--check"], cwd=ROOT,
                          capture_output=True, text=True)
    last = proc.stdout.strip().splitlines()[-1]
    m = re.match(r"(\d+) printed values checked, (\d+) differ", last)
    add("table records: printed values that differ", 0, int(m.group(2)) if m else None, 0,
        "paper_results/tables (SHA256SUMS and the manuscript strings)")
    add("table records: SHA256SUMS", "ok", "ok" if last.endswith("SHA256SUMS: ok") else last[-40:], 0,
        "paper_results/tables/SHA256SUMS")


def check_params():
    import torch  # noqa: F401  (loaded here so that --only records stays fast)
    from mp_qgnns.configs import EQUIVARIANCE_ARMS, QM9_PROTOCOL, TSP_CONFIGS
    from mp_qgnns.models.qm9 import QM9QGNN
    from mp_qgnns.models.tsp import build_tsp_model

    def count(model, trainable=False):
        return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable)

    for row in load_record("supp_table_05_tsp")["rows"]:
        n = int(row["label"].split("= ")[1])
        add(f"TSP-{n} model, trainable parameters", row["cells"]["Trainable params"]["value"],
            count(build_tsp_model(n, TSP_CONFIGS[n]), True), 0, where("supp_table_05_tsp"))
    for arm, expected in (("equivariant", 5773), ("fixed_order", 5813)):
        model = build_tsp_model(5, {**TSP_CONFIGS[5], **EQUIVARIANCE_ARMS[arm]})
        add(f"equivariance arm {arm}, parameters", expected, count(model), 0, f"{SI} 336")
    import run_frozen_ablation
    import run_gate_ablation
    import run_pareto
    table13 = {r["label"]: r["cells"] for r in load_record("supp_table_13_frozen_ablation")["rows"]}
    for regime, label in run_frozen_ablation.ROWS.items():
        add(f"Table 13 {label}, trainable parameters", table13[label]["Trainable params"]["value"],
            count(run_frozen_ablation.build(regime), True), 0, where("supp_table_13_frozen_ablation"))
    for arm, expected in (("pyramid", 5813), ("ehrlich", 5829)):
        add(f"Table 12 {arm} arm, parameters", expected, count(run_gate_ablation.build(arm)), 0, f"{SI} 1091")
    for model, point in run_pareto.grid(["gcn", "qgnn"]):
        label = run_pareto.record_label(model, point)
        expected = next(r for r in load_record(run_pareto.RECORD)["rows"] if r["label"] == label)
        add(f"GCN comparison {model} {point}, parameters", expected["cells"]["Params"]["value"],
            count(run_pareto.build(model, point)), 0, f"research record (paper_results/tables/{run_pareto.RECORD})")
    for j in (1, 2, 3):
        p = QM9_PROTOCOL
        model = QM9QGNN(9, j, D=p["D"], k=p["k"], num_rounds=p["num_rounds"], encoder_hidden=p["encoder_hidden"],
                        readout_hidden=p["readout_hidden"], alpha_init_std=p["alpha_init_std"])
        expected = next(r for r in load_record("supp_table_03_qm9")["rows"] if r["label"] == f"QGNN, j = {j}")
        add(f"QM9 QGNN j = {j}, parameters", expected["cells"]["Params"]["value"], count(model, True), 0,
            where("supp_table_03_qm9"))


def check_gates():
    _, record = run("count_gates.py")
    blocks = {"Node register (prepare, reload)": lambda r: r["node_init"] + r["node_reload"],
              "Hierarchical loader V (controlled)": lambda r: r["loader_controlled"],
              "Equivariant adjacency A": lambda r: r["adjacency"],
              "Trainable evolution W (4 pyramids)": lambda r: r["evolution"],
              "Joint mixing M (once)": lambda r: r["final_pyramid"],
              "Total per forward pass": lambda r: r["givens"]}
    for row in load_record("supp_table_14_gate_counts")["rows"]:
        for column, n in (("N = 20, L = 1", "20"), ("N = 50, L = 2", "50")):
            add(f"Givens, {row['label']}, N = {n}", row["cells"][column]["value"], blocks[row["label"]](record["rows"][n]),
                0, where("supp_table_14_gate_counts"))
    for n, expected in (("20", 2700), ("50", 16000)):
        add(f"CNOT estimate, N = {n} ('about')", expected, record["rows"][n]["cnots"], 0.05 * expected, f"{SI} 1185")


def check_cfi():
    out, _ = run("build_cfi_gadgets.py")
    add("CFI pairs rebuilt from the construction", "equal", "equal" if "byte for byte" in out else "differ", 0,
        "data/cfi_gadgets.json (the pair of Supplementary Note 3)")
    out, _ = run("run_wl_ground_truth.py")
    k3 = re.search(r"CFI\(K3\).*set-(\d+)-WL", out)
    add("CFI(K3): first separating set-j-WL level", 3, int(k3.group(1)) if k3 else None, 0, f"{SI} 528")
    for name in ("prism vs K_{3,3}", "CFI(K4)"):
        line = next((l for l in out.splitlines() if l.startswith(name)), "")
        add(f"{name}: level the script expects", "ok", "ok" if line.endswith("[ok]") else line[-20:], 0,
            "run_wl_ground_truth.py (CFI construction; not a paper value)")
    _, record = run("run_cfi_climb.py")
    from_comparison(record, "CFI(K3) QGNN", where("supp_note_03_cfi"))
    spread = next(r for r in record["rows"] if r["j"] == 3)["invariance_spread_max"]
    add("CFI(K3) QGNN j = 3: output spread under relabelling, log10", -3,
        round(math.log10(spread)) if spread > 0 else None, 0, f"{SI} 553 ('of order 1e-3')")
    _, record = run("run_cfi_baselines.py")
    from_comparison(record, "CFI(K3) baselines", where("supp_note_03_cfi"))


def check_si():
    _, record = run("run_si_checks.py", "--only", "jacobian", "fwl", "ppgn_probe")
    rid = "supp_table_11_jacobian_rank"
    for row in load_record(rid)["rows"]:
        D, k = map(int, re.findall(r"\d+", row["label"]))
        cell = row["cells"]["rank"]
        source = where(rid) if cell.get("value") is not None else f"{SI} 1059-1074 (no research record; see gaps)"
        add(f"Jacobian rank, (D, k) = ({D}, {k})", int(cell["paper"]), max(record["jacobian"][f"({D},{k})"]["rank"]), 0,
            source)
    odd = sorted(key for key, v in record["jacobian"].items() if max(v["rank"]) != min(v["source"], v["target"]))
    add("Jacobian sweep D <= 10: cases below min(source, target)", "(6,3)", ",".join(odd), 0, f"{SI} 1076")
    fwl = record["fwl"]
    add("CFI(K3): set-3-WL separating round", 2, fwl["set_3_wl"], 0, f"{SI} 528")
    add("CFI(K3): folklore 2-WL separating round", 3, fwl["folklore_2_wl"], 0, f"{SI} 528")
    add("CFI(K3): 1-WL separates", "never", "never" if fwl["set_1_wl"] is None else fwl["set_1_wl"], 0, f"{SI} 528")
    probe = record["ppgn_probe"]
    add("PPGN probe, CFI(K3): networks that separate (of 81)", 0, probe["cfi_k3"]["separated"], 0, f"{SI} 553")
    add("PPGN probe, CFI(K3): largest relative output gap", 0.0, probe["cfi_k3"]["max_relative_gap"], 1e-15,
        f"{SI} 553 ('within 1e-15')")
    add("PPGN probe, C6 vs two triangles: separate (of 81)", 54, probe["c6_vs_2k3"]["separated"], 0, f"{SI} 553")


def readme_readout():
    text = (ROOT / "README.md").read_text().split("Expected output of <code>run_readout.py</code>")[1]
    block = text.split("```")[1]
    return {(int(r[0]), int(r[1]), int(r[2])): [float(x) for x in r[3:]]
            for r in (line.split() for line in block.strip().splitlines()[1:])}


def check_readout():
    _, record = run("run_readout.py")
    expected = readme_readout()
    keys = ("offdiag_floor_mean", "emb_zz_mean", "amplitude_mean", "hf_mean", "shadow_mean")
    worst, n = 0.0, 0
    for rec in record["records"]:
        want = expected.get((rec["D"], rec["k"], rec["n_shots"]))
        if want is None:
            continue
        n += 1
        worst = max(worst, max(abs(round(rec[key], 4) - w) for key, w in zip(keys, want)))
    add(f"Supp. Fig. 5 1-RDM errors, {n} x 5 values to 4 decimals: largest difference", 0.0, worst, 1e-9,
        "README.md expected output of run_readout.py")


def check_trainability():
    _, record = run("run_trainability.py", "--cells", "6,3,5", "6,3,10", "4,2,10")
    from_comparison(record, "Table 8", where("supp_table_08_gradient_variance"))
    _, record = run("run_gate_ablation.py", "--variance")
    from_comparison(record, "Table 12", where("supp_table_12_gate_ablation"))


def check_decoder():
    proc = subprocess.run([sys.executable, str(EXP / "tsp_decoder.py"), "verify-records"], cwd=ROOT,
                          capture_output=True, text=True)
    ok = proc.returncode == 0 and "agree" in proc.stdout
    add("TSP decoder records: hashes and seed summaries", "agree", "agree" if ok else "differ", 0,
        "paper_results/tsp_decoder (Supplementary Table 5 tour ratios)")


def check_brec(path):
    _, record = run("run_brec.py", "--brec-file", str(path))
    from_comparison(record, "BREC", where("supp_table_02_brec"))


def check_data():
    found = False
    for manifest in sorted((ROOT / "paper_results/tsp_decoder/manifests").glob("tsp*/seed*-*.json")):
        n, split = manifest.parent.name.removeprefix("tsp"), manifest.stem.split("-")[1]
        path = ROOT / "data" / "tsp" / f"tsp{n}_{split}.pkl"
        label = f"data/tsp/tsp{n}_{split}.pkl SHA-256"
        if any(r[1] == label for r in ROWS):
            continue
        if not path.exists():
            skip(label, f"not generated: python experiments/generate_tsp.py --n-cities {n}")
            continue
        found = True
        want = json.loads(manifest.read_text())["split_file_sha256"]
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        source = str(manifest.relative_to(ROOT))
        if got != want:
            # The manifest hashes the whole file the run read, so the split sizes must match too.
            source += (" (whole-file hash; the runs read 10,000 test instances, and 2,000 val"
                       " instances at N = 5, 10 or 5,000 above)")
        add(label, want[:12], got[:12], 0, source)
    return found


def check_qm9(root):
    extra = ["--qm9-root", str(root)] if root else []
    _, record = run("run_qm9.py", "--setting", "subset", "--seeds", "42", "--j", "1", *extra)
    from_comparison(record, "QM9 subset", where("supp_note_04_qm9_subset"))


CHECKS = {"records": check_records, "params": check_params, "gates": check_gates, "cfi": check_cfi,
          "si": check_si, "readout": check_readout, "trainability": check_trainability, "decoder": check_decoder}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", choices=list(CHECKS), default=list(CHECKS))
    ap.add_argument("--brec-file", type=Path, default=None, help="BREC's Non-GNNs/brec_nonGNN.npy")
    ap.add_argument("--with-data", action="store_true", help="hash the TSP splits in data/tsp/")
    ap.add_argument("--with-qm9", action="store_true", help="train j = 1, seed 42 of the QM9 subset run (~1 min)")
    ap.add_argument("--qm9-root", type=Path, default=None, help="QM9 folder for --with-qm9 (default data/QM9)")
    args = ap.parse_args()

    started = time.time()
    print(f"{'':<5} {'check':<52} {'expected':>12} {'this run':>12} {'tolerance':>9}  source")
    tasks = [(name, CHECKS[name]) for name in args.only]
    if args.brec_file:
        tasks.append(("brec", lambda: check_brec(args.brec_file)))
    else:
        tasks.append(("brec", lambda: skip("Supplementary Table 2 (BREC)", "needs --brec-file")))
    if args.with_data:
        tasks.append(("data", check_data))
    if args.with_qm9:
        tasks.append(("qm9", lambda: check_qm9(args.qm9_root)))
    for name, task in tasks:
        t0 = time.time()
        try:
            task()
        except Exception as err:  # a check that crashes is a failed check
            add(f"{name}: the check ran", "ran", f"error: {err}"[:60], 0, "")
        print(f"      ({name}: {time.time() - t0:.0f} s)")

    counts = {v: sum(r[0] == v for r in ROWS) for v in ("PASS", "FAIL", "INFO", "SKIP")}
    print(f"\n{counts['PASS']} pass, {counts['FAIL']} fail, {counts['INFO']} info, {counts['SKIP']} skipped "
          f"in {time.time() - started:.0f} s")
    for r in ROWS:
        if r[0] == "FAIL":
            print(f"FAIL  {r[1]}: expected {fmt(r[2])}, got {fmt(r[3])} ({r[5]})")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
