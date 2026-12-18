"""Check the paper's TSP splits against the result manifests and an exact solver.

    pip install elkai==2.0.1
    python experiments/check_tsp_splits.py                         # N = 5, 10, 20: about 6 min
    python experiments/check_tsp_splits.py --n-cities 30 50        # about 10 and 35 min more
    python experiments/check_tsp_splits.py --coordinates-only --n-cities 5 10 20 30 50   # seconds, no elkai
    python experiments/check_tsp_splits.py --split-dir data/tsp    # files of generate_tsp.py --paper-sizes

Each N gets up to three checks on its test split (seed 2042, 10,000 instances);
``--splits test val`` adds the val split. Each check prints PASS or FAIL.

1. coordinates: the script draws the coordinates and compares their SHA-256 with
   data_io.tsp.PAPER_SPLITS. This check needs no LKH solve.
2. file: the script regenerates the split with elkai, as generate_tsp.py
   --paper-sizes writes it, and compares the SHA-256 of the file bytes with the
   result manifests (paper_results/tsp_decoder/manifests). With --split-dir it
   hashes the file there instead, and unpickles it only if the hash matches.
3. Held-Karp, at N <= 10 and only after a file match: the script solves the
   instances exactly and compares each length with the stored LKH reference length.
   A reference length agrees if it is within a relative 1e-6 of the exact length;
   the stored lengths are float32 sums. The check also needs every stored tour to
   visit each city once and to be no longer, in float64, than the exact optimum
   (relative tolerance 1e-9). PASS or FAIL covers the instances that the paper
   scores: the first 2,000 of each file (the ``limit`` of the manifests). A note
   then gives the result for the whole file and lists each instance that fails.

The script exits with status 1 if a check fails. Writes results/check_tsp_splits.json.
"""
import argparse
import importlib.metadata
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

from common import ROOT, save
from mp_qgnns.configs import TSP_PROTOCOL
from mp_qgnns.data_io.tsp import (LENGTH_TOLERANCE, PAPER_SPLITS, TOUR_TOLERANCE,
                                  check_reference_tours, coordinates_sha256, make_coordinates,
                                  make_split, sha256, split_bytes)

HELD_KARP_MAX_N = 10
MANIFESTS = ROOT / "paper_results" / "tsp_decoder" / "manifests"


def scored_instances(n: int, split: str) -> int:
    """How many instances of a split the paper scores: the ``limit`` of its result manifests."""
    (limit,) = {json.loads(p.read_text())["limit"]
                for p in (MANIFESTS / f"tsp{n}").glob(f"seed*-{split}.json")}
    return limit


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-cities", type=int, nargs="+", default=[5, 10, 20],
                    choices=sorted(PAPER_SPLITS))
    ap.add_argument("--splits", nargs="+", choices=["test", "val"], default=["test"])
    ap.add_argument("--coordinates-only", action="store_true",
                    help="run check 1 only; needs no elkai")
    ap.add_argument("--split-dir", type=Path, default=None,
                    help="check the files tsp<N>_<split>.pkl here instead of regenerating them")
    args = ap.parse_args()

    regenerate = not args.coordinates_only and args.split_dir is None
    if regenerate and importlib.util.find_spec("elkai") is None:
        sys.exit("Checks 2 and 3 regenerate the splits with elkai: pip install elkai==2.0.1. "
                 "Run with --coordinates-only for the check that needs no elkai, or with "
                 "--split-dir for files that generate_tsp.py --paper-sizes wrote.")

    started = time.time()
    rows, checks, failures = [], 0, 0

    def report(row, check, ok, detail):
        nonlocal checks, failures
        row[check] = {"pass": bool(ok), "detail": detail}
        checks += 1
        failures += not ok
        print(f"  {check:<12} {'PASS' if ok else 'FAIL'}  {detail}", flush=True)

    for n in args.n_cities:
        for split in args.splits:
            entry, seed = PAPER_SPLITS[n][split], TSP_PROTOCOL["split_seeds"][split]
            row = {"n_cities": n, "split": split, "instances": entry["size"], "seed": seed}
            rows.append(row)
            print(f"TSP-{n} {split} ({entry['size']:,} instances, seed {seed})")
            coords = make_coordinates(n, entry["size"], seed)
            ok = coordinates_sha256(coords) == entry["coordinates_sha256"]
            report(row, "coordinates", ok, f"SHA-256 {'equals' if ok else 'differs from'} "
                   "data_io.tsp.PAPER_SPLITS")
            if args.coordinates_only:
                continue

            t = time.time()
            if args.split_dir is None:
                blob = split_bytes(make_split(n, entry["size"], seed, "elkai"))
                source = f"regenerated in {time.time() - t:.0f} s"
            else:
                path = args.split_dir / f"tsp{n}_{split}.pkl"
                if not path.exists():
                    report(row, "file", False, f"{path} not found")
                    continue
                blob, source = path.read_bytes(), str(path)
            found = sha256(blob)
            ok = found == entry["sha256"]
            report(row, "file", ok, f"SHA-256 {found[:12]}... {'equals' if ok else 'differs from'} "
                   f"the manifests ({entry['sha256'][:12]}...); {source}")
            if not ok or n > HELD_KARP_MAX_N:
                continue

            data, limit = pickle.loads(blob), scored_instances(n, split)
            hk = check_reference_tours({key: value[:limit] for key, value in data.items()})
            report(row, "held_karp", not hk["failed"],
                   f"first {limit:,} instances, which the paper scores: {hk['lengths_agree']:,} "
                   f"reference lengths agree with the exact length (largest relative difference "
                   f"{hk['max_relative_difference']:.1e}); {hk['valid_tours']:,} valid tours, "
                   f"{hk['tours_longer_than_optimum']} longer than the optimum")
            row["held_karp"].update(hk)
            if limit < len(data["coordinates"]):
                whole = check_reference_tours(data)
                row["held_karp_whole_file"] = whole
                failed = ", ".join(f"instance {f['instance']} (reference {f['relative_difference']:+.2e} "
                                   "relative to the exact length)" for f in whole["failed"])
                print(f"  {'':<12} note  all {whole['instances']:,} instances: "
                      f"{whole['lengths_agree']:,} reference lengths agree; "
                      f"{'failing: ' + failed if failed else 'none fails'}", flush=True)

    print(f"{'FAIL' if failures else 'PASS'}: {checks - failures} of {checks} checks pass")
    try:
        elkai_version = importlib.metadata.version("elkai")
    except importlib.metadata.PackageNotFoundError:
        elkai_version = None
    save("check_tsp_splits", {"elkai": elkai_version, "rows": rows,
                              "tolerances": {"length": LENGTH_TOLERANCE, "tour": TOUR_TOLERANCE}},
         started)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
