"""Generate the TSP splits of the paper's runs.

    pip install elkai==2.0.1
    python experiments/generate_tsp.py --n-cities 5              # data/tsp/tsp5_{train,val,test}.pkl
    python experiments/generate_tsp.py --n-cities 8 --solver exact --train 2000
    python experiments/generate_tsp.py --paper-sizes             # every paper split, hashes checked
    python experiments/generate_tsp.py --paper-sizes --n-cities 5 10 --splits val test

Seeds 42 (train), 1042 (val) and 2042 (test), and by default the split sizes the
runs read (``n_train`` of configs.TSP_CONFIGS, 2,000 val, 2,000 test). Instances
are drawn one at a time, so these files equal the first instances of the
producer's larger splits. ``--solver elkai`` (LKH, needs ``pip install elkai``)
reproduces the paper's tours; ``--solver exact`` is brute force and practical to
about n = 9 (400 instances take ~30 s at n = 8 and ~2 min at n = 9).

``--paper-sizes`` writes the val and test files at the producer's sizes
(data_io.tsp.PAPER_SPLITS: val 2,000 at N = 5 and 10, 5,000 at N = 20, 30 and 50;
test 10,000) and checks the SHA-256 of each file against the result manifests in
paper_results/tsp_decoder/manifests. A match means the file equals the paper's file
byte for byte. The train file gets the run's ``n_train``; no train hash is recorded.
The hash check needs elkai 2.0.1 and numpy 2. On one laptop core elkai takes about
1.5, 4, 18, 50 and 200 ms per instance at N = 5, 10, 20, 30 and 50, so the val and
test files of all five N take about an hour, most of it at N = 50.
"""
import argparse
import sys
import time
from pathlib import Path

from mp_qgnns.configs import TSP_CONFIGS, TSP_PROTOCOL
from mp_qgnns.data_io.tsp import PAPER_SPLITS, make_split, sha256, split_bytes

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-cities", type=int, nargs="+", default=None,
                    help="one or more N (with --paper-sizes, default: 5 10 20 30 50)")
    ap.add_argument("--paper-sizes", action="store_true",
                    help="the producer's val and test sizes, with the SHA-256 check")
    ap.add_argument("--splits", nargs="+", choices=["train", "val", "test"],
                    default=["train", "val", "test"])
    ap.add_argument("--solver", choices=["elkai", "exact"], default="elkai")
    ap.add_argument("--train", type=int, default=None, help="train size (default: the paper run's)")
    ap.add_argument("--val", type=int, default=None, help=f"default {TSP_PROTOCOL['n_val']}")
    ap.add_argument("--test", type=int, default=None, help=f"default {TSP_PROTOCOL['n_test']}")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "tsp")
    args = ap.parse_args()

    if args.paper_sizes:
        if args.val is not None or args.test is not None or args.solver != "elkai":
            ap.error("--paper-sizes sets the val and test sizes and needs --solver elkai")
        n_list = args.n_cities or sorted(PAPER_SPLITS)
        unknown = [n for n in n_list if n not in PAPER_SPLITS]
        if unknown:
            ap.error(f"no paper split for N = {unknown}; the paper uses N = {sorted(PAPER_SPLITS)}")
    elif args.n_cities:
        n_list = args.n_cities
    else:
        ap.error("give --n-cities, or --paper-sizes for every paper split")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checked, mismatches = 0, []
    for n in n_list:
        sizes = {"train": args.train or TSP_CONFIGS.get(n, {}).get("n_train", 5000),
                 "val": args.val or TSP_PROTOCOL["n_val"],
                 "test": args.test or TSP_PROTOCOL["n_test"]}
        if args.paper_sizes:
            sizes.update({split: PAPER_SPLITS[n][split]["size"] for split in ("val", "test")})
        for split in args.splits:
            start = time.time()
            data = make_split(n, sizes[split], TSP_PROTOCOL["split_seeds"][split], args.solver)
            blob = split_bytes(data)
            path = args.out_dir / f"tsp{n}_{split}.pkl"
            path.write_bytes(blob)
            line = f"wrote {path}: {sizes[split]} instances of TSP-{n} ({time.time() - start:.0f} s)"
            if args.paper_sizes and split in ("val", "test"):
                expected = PAPER_SPLITS[n][split]["sha256"]
                ok = sha256(blob) == expected
                checked += 1
                line += f"; SHA-256 {'equals' if ok else 'DIFFERS FROM'} the paper's file"
                if not ok:
                    mismatches.append(f"{path}: SHA-256 {sha256(blob)}, paper {expected}")
            print(line, flush=True)
    if mismatches:
        sys.exit("FAIL: these files differ from the paper's files:\n" + "\n".join(mismatches)
                 + "\nThe check needs elkai 2.0.1 and numpy 2.")
    if checked:
        print(f"PASS: all {checked} val and test files equal the paper's files byte for byte")


if __name__ == "__main__":
    main()
