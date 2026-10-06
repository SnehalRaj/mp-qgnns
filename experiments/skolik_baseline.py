"""Tour ratios of the equivariant quantum circuit (EQC) of Skolik et al. (Fig. 2c, grey bars).

    python experiments/skolik_baseline.py

The values are not computed here: they are the validation results Skolik et al.
published with their code (https://github.com/askolik/eqc_for_nco,
data/validation_performance/tsp{5,10,20}_eqc_validation100_10agents.pickle). Each file holds
1,000 tour ratios (10 trained agents x 100 validation instances, greedy decoding of a
Q-learning policy); the bar is their mean. The files are downloaded once to data/eqc/.
"""
import pickle
import time
import urllib.request
from pathlib import Path

import numpy as np

from common import ROOT, save

URL = "https://raw.githubusercontent.com/askolik/eqc_for_nco/main/data/validation_performance/{}"


def main():
    started = time.time()
    folder = ROOT / "data" / "eqc"
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    for n in (5, 10, 20):
        name = f"tsp{n}_eqc_validation100_10agents.pickle"
        path = folder / name
        if not path.exists():
            urllib.request.urlretrieve(URL.format(name), path)
        ratios = np.asarray(pickle.loads(path.read_bytes()), dtype=float)
        rows[n] = {"mean": float(ratios.mean()), "std": float(ratios.std()), "count": int(ratios.size)}
        print(f"N={n:>2}: mean tour ratio {ratios.mean():.4f} over {ratios.size} (agent, instance) pairs")
    save("skolik_baseline", {"source": URL.format(""), "rows": rows}, started)


if __name__ == "__main__":
    main()
