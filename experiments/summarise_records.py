"""Print the paper's tables from the records in paper_results/tables/ and check them.

    python experiments/summarise_records.py                       # every record
    python experiments/summarise_records.py supp_table_05_tsp     # one record
    python experiments/summarise_records.py --check               # hashes and printed values

Each record holds the values behind one table of the paper (or one result quoted
in the text), the value the paper prints in each cell, and the source of every
value: file, commit and SHA-256. A cell with per-seed values prints as mean +/- SD
with n and the divisor the paper states for that table (n - 1 or n). A cell with
one value prints that value.

--check verifies paper_results/tables/SHA256SUMS. It then rounds each value to
the precision of the paper's printed number and compares the two. A printed
'~x' agrees within 5 % of x; '<x' agrees below x; 'order 1eX' agrees if the value
rounds to 10^X. It exits with status 1 if a hash or a value disagrees.

The run scripts import load_record, paper_stats and print_comparison to print
the paper's value next to their own at the end of a run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "paper_results" / "tables"
NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?")


def load_record(rid: str) -> dict:
    return json.loads((TABLES / rid / "record.json").read_text())


def record_ids() -> list[str]:
    return sorted(p.parent.name for p in TABLES.glob("*/record.json"))


def find_cell(record: dict, row: str, column: str) -> dict:
    for r in record["rows"]:
        if r["label"] == row:
            return r["cells"][column]
    raise KeyError(f"{record['id']}: no row {row!r}")


def seed_sd(values, ddof: int) -> float:
    """Same rule as mp_qgnns.training.runs.seed_sd: divisor n - ddof, 0.0 for one value."""
    values = np.asarray(values, dtype=float)
    return 0.0 if len(values) <= max(ddof, 1) else float(values.std(ddof=ddof))


def cell_stats(cell: dict, ddof) -> dict:
    """mean, sd, n and the divisor of a per-seed cell; the value of a single-value cell."""
    if "per_seed" in cell:
        values = list(cell["per_seed"].values())
        ddof = 0 if ddof is None else ddof
        return {"mean": float(np.mean(values)), "sd": seed_sd(values, ddof), "n": len(values),
                "ddof": ddof, "per_seed": cell["per_seed"]}
    return {"value": cell.get("value")}


def paper_stats(rid: str, row: str, column: str) -> dict:
    """The paper's printed value of one cell and the statistics of its record."""
    record = load_record(rid)
    cell = find_cell(record, row, column)
    return {"paper": cell.get("paper"), **cell_stats(cell, record["ddof"])}


def _derived(record: dict, cell: dict, row: dict):
    op = cell.get("derived")
    if op is None:
        return None

    def mean(r, c):
        target = row if r is None else next(x for x in record["rows"] if x["label"] == r)
        s = cell_stats(target["cells"][c], record["ddof"])
        return s.get("mean", s.get("value"))

    if op == "reduction_percent":
        a, b = (mean(None, c) for c in cell["of"])
        return 100.0 * (a - b) / a
    a, b = (mean(*rc) for rc in cell["of"])
    if op in ("ratio", "ratio_approx"):
        return a / b
    if op == "gap_ratio":
        return (a - 1.0) / (b - 1.0)
    raise ValueError(f"unknown derived quantity {op}")


def _agrees_one(token: str, value: float, prefix: str) -> bool:
    t = float(token.replace(",", ""))
    if prefix == "~":
        return abs(value - t) <= 0.05 * abs(t)
    if prefix == "<":
        return value < t
    if "e" in token:
        digits = len(token.split("e")[0].split(".")[1]) if "." in token else 0
        return f"{value:.{digits}e}" == f"{t:.{digits}e}"
    decimals = len(token.split(".")[1]) if "." in token else 0
    return abs(value - t) <= 0.5 * 10 ** -decimals + 1e-12


def agrees(paper: str, values: list[float]) -> bool | None:
    """Whether ``values`` round to the numbers printed in ``paper``; None if not checkable."""
    if paper is None or not values or any(v is None for v in values):
        return None
    text = paper.strip()
    if text.startswith("order"):
        exponent = int(float(text.split()[-1].replace("1e", "")))
        return all(round(math.log10(abs(v))) == exponent for v in values)
    tokens = [m.group(0) for m in NUMBER.finditer(text)]
    if len(tokens) != len(values):
        return None
    prefixes = []
    for m in NUMBER.finditer(text):
        before = text[:m.start()].rstrip()
        prefixes.append(before[-1] if before and before[-1] in "~<" else "")
    return all(_agrees_one(tok, v, p) for tok, v, p in zip(tokens, values, prefixes))


def cell_values(record: dict, row: dict, cell: dict) -> list[float]:
    """The numbers to compare with the paper string of one cell, in print order."""
    if cell.get("derived"):
        return [_derived(record, cell, row)]
    s = cell_stats(cell, record["ddof"])
    if "mean" in s:
        show_sd = cell.get("show", "mean_sd") == "mean_sd" and "±" in (cell.get("paper") or "")
        return [s["mean"], s["sd"]] if show_sd else [s["mean"]]
    v = s["value"]
    if v is None:
        return []
    return [float(x) for x in v] if isinstance(v, list) else [float(v)]


def _fmt(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, (int, np.integer)) or (isinstance(x, float) and x.is_integer() and abs(x) >= 1):
        return f"{int(x):,}"
    return f"{x:.4g}" if abs(x) < 1e-3 or abs(x) >= 1e4 else f"{x:.5f}".rstrip("0").rstrip(".")


def check_hashes() -> list[str]:
    """Problems with paper_results/tables/SHA256SUMS: changed, missing or unlisted files."""
    problems, listed = [], set()
    for line in (TABLES / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        listed.add(rel)
        path = TABLES / rel
        if not path.exists():
            problems.append(f"missing: {rel}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"changed: {rel}")
    for path in sorted(TABLES.glob("*/record.json")):
        if str(path.relative_to(TABLES)) not in listed:
            problems.append(f"not in SHA256SUMS: {path.relative_to(TABLES)}")
    return problems


def summarise(record: dict) -> list[tuple[str, str, bool | None]]:
    """Print one record; return (row, column, agreement) for every cell with a paper value."""
    ddof = record["ddof"]
    print(f"\n{record['location']}: {record['title']}")
    print(f"  {record['statistic']}")
    results = []
    for row in record["rows"]:
        print(f"  {row['label']}")
        for name, cell in row["cells"].items():
            values = cell_values(record, row, cell)
            ok = agrees(cell.get("paper"), values)
            s = cell_stats(cell, ddof)
            if "mean" in s and not cell.get("derived"):
                shown = (f"{_fmt(s['mean'])} +/- {_fmt(s['sd'])} (n = {s['n']})"
                         if cell.get("show", "mean_sd") == "mean_sd" else f"{_fmt(s['mean'])} (n = {s['n']})")
            elif values:
                shown = ", ".join(_fmt(v) for v in values)
            else:
                shown = "no value: " + cell.get("gap", cell.get("note", cell.get("source") or "-"))
            mark = {True: "agrees", False: "DIFFERS", None: ""}[ok]
            paper = cell.get("paper")
            print(f"    {name:<34} {shown:<36} paper {paper if paper is not None else '-':<18} {mark}")
            if paper is not None:
                results.append((row["label"], name, ok))
    for t in record.get("text_values", []):
        if "derived" in t:
            value = _derived(record, {"derived": t["derived"], "of": t["of"]}, None)
            values = [value]
        elif "cell" in t:
            cell = find_cell(record, *t["cell"])
            values = [cell_stats(cell, ddof)["mean"]]
        else:
            values = t.get("values", [])
        ok = agrees(t["paper"], values) if values else None
        shown = ", ".join(_fmt(v) for v in values) if values else "-"
        print(f"  text, {t['location']}: {t['what']}: {shown}; paper {t['paper']} "
              f"{ {True: 'agrees', False: 'DIFFERS', None: ''}[ok]}")
        if values:
            results.append((t["location"], t["what"], ok))
    for gap in record.get("gaps", []):
        print(f"  gap: {gap}")
    return results


def print_comparison(title: str, rows: list[dict], tolerance: str) -> list[dict]:
    """Print 'paper / this run / difference / tolerance' rows; return them for the run's record.

    Each row has ``label``, ``paper`` (the dict of paper_stats, or None), ``ours``
    (a list of per-seed values or one number), ``ddof`` and optionally ``tol``.
    Without ``tol``, the tolerance is two paper seed SDs when the paper has more
    than one seed; otherwise the row gets no verdict.
    """
    print(f"\ncomparison with the paper: {title}")
    print(f"tolerance: {tolerance}")
    print(f"{'quantity':<40} {'paper':>22} {'this run':>22} {'difference':>11} {'tolerance':>10}  verdict")
    out = []
    for row in rows:
        paper, ours, ddof = row["paper"], row["ours"], row.get("ddof", 1)
        if paper is None:
            p_mean, p_sd, p_n = None, None, 0
        elif "mean" in paper:
            p_mean, p_sd, p_n = paper["mean"], paper["sd"], paper["n"]
        else:
            p_mean, p_sd, p_n = paper["value"], None, 1
        ours = list(ours) if isinstance(ours, (list, tuple)) else [ours]
        o_mean = float(np.mean(ours)) if ours else None
        o_sd = seed_sd(ours, ddof) if len(ours) > 1 else None
        diff = None if p_mean is None or o_mean is None else o_mean - p_mean
        tol = row.get("tol")
        if tol is None and p_sd is not None and p_n > 1:
            tol = 2 * p_sd
        verdict = "-" if diff is None or tol is None else ("within" if abs(diff) <= tol else "outside")

        def show(m, s, n):
            if m is None:
                return "-"
            return f"{_fmt(m)} +/- {_fmt(s)} (n={n})" if s is not None and n > 1 else _fmt(m)

        print(f"{row['label']:<40} {show(p_mean, p_sd, p_n):>22} {show(o_mean, o_sd, len(ours)):>22} "
              f"{(f'{diff:+.3g}' if diff is not None else '-'):>11} {(_fmt(tol) if tol is not None else '-'):>10}"
              f"  {verdict}")
        out.append({"label": row["label"], "paper_mean": p_mean, "paper_sd": p_sd, "paper_n": p_n,
                    "run_mean": o_mean, "run_sd": o_sd, "run_n": len(ours), "difference": diff,
                    "tolerance": tol, "verdict": verdict})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("records", nargs="*", help="record ids (default: all)")
    ap.add_argument("--check", action="store_true", help="exit 1 if a hash or a printed value disagrees")
    args = ap.parse_args()

    problems = check_hashes()
    for p in problems:
        print(f"SHA256SUMS: {p}")
    results = []
    for rid in args.records or record_ids():
        results += [(rid, *r) for r in summarise(load_record(rid))]
    checked = [r for r in results if r[3] is not None]
    differ = [r for r in checked if not r[3]]
    print(f"\n{len(checked)} printed values checked, {len(differ)} differ; "
          f"{len(results) - len(checked)} not checkable (gaps or non-numeric); "
          f"SHA256SUMS: {'ok' if not problems else f'{len(problems)} problems'}")
    for rid, row, col, _ in differ:
        print(f"  differs: {rid}: {row}: {col}")
    if args.check and (problems or differ):
        sys.exit(1)


if __name__ == "__main__":
    main()
