"""Generate the TSP splits of the paper's runs.

    pip install elkai
    python experiments/generate_tsp.py --n-cities 5              # data/tsp/tsp5_{train,val,test}.pkl
    python experiments/generate_tsp.py --n-cities 8 --solver exact --train 2000

Seeds 42 (train), 1042 (val) and 2042 (test), and by default the split sizes the
runs read (``n_train`` of configs.TSP_CONFIGS, 2,000 val, 2,000 test). Instances
are drawn one at a time, so these files equal the first instances of the
producer's larger splits (50k/100k/200k/100k/50k train, 2k-5k val, 10k test).
``--solver elkai`` (LKH, needs ``pip install elkai``) reproduces the paper's tours;
``--solver exact`` is brute force and practical to about n = 9 (400 instances take
~30 s at n = 8 and ~2 min at n = 9). At n = 20 elkai takes ~40 ms per instance,
so the 200,000-instance train split takes about two hours.
"""
import argparse
import pickle
import time
from pathlib import Path

from mp_qgnns.configs import TSP_CONFIGS, TSP_PROTOCOL
from mp_qgnns.data_io.tsp import make_split

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-cities", type=int, required=True)
    ap.add_argument("--solver", choices=["elkai", "exact"], default="elkai")
    ap.add_argument("--train", type=int, default=None, help="train size (default: the paper run's)")
    ap.add_argument("--val", type=int, default=TSP_PROTOCOL["n_val"])
    ap.add_argument("--test", type=int, default=TSP_PROTOCOL["n_test"])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "tsp")
    args = ap.parse_args()

    n = args.n_cities
    n_train = args.train or TSP_CONFIGS.get(n, {}).get("n_train", 5000)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, size in (("train", n_train), ("val", args.val), ("test", args.test)):
        start = time.time()
        data = make_split(n, size, TSP_PROTOCOL["split_seeds"][split], args.solver)
        path = args.out_dir / f"tsp{n}_{split}.pkl"
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"wrote {path}: {size} instances of TSP-{n} ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
