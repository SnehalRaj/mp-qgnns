"""Tour ratios of the equivariant quantum circuit (EQC) of Skolik et al. (Fig. 2c, grey bars).

    python experiments/skolik_baseline.py

The values are not computed here: they are the validation results Skolik et al.
published with their code (https://github.com/askolik/eqc_for_nco, commit 0b45732,
data/validation_performance/tsp{5,10,20}_eqc_validation100_10agents.pickle). Each file holds
1,000 tour ratios (10 trained agents x 100 validation instances, greedy decoding of a
Q-learning policy); the bar is their mean. The files are downloaded once to data/eqc/
and checked against the SHA-256 in mp_qgnns.data_io.downloads before they are unpickled.
"""
import time

from common import ROOT, save
from mp_qgnns.data_io.downloads import SOURCES, load_skolik_ratios


def main():
    started = time.time()
    folder = ROOT / "data" / "eqc"
    rows, sources = {}, {}
    for n in (5, 10, 20):
        ratios = load_skolik_ratios(n, folder)
        source = SOURCES[f"tsp{n}_eqc_validation100_10agents.pickle"]
        sources[n] = {"url": source["url"], "sha256": source["sha256"]}
        rows[n] = {"mean": float(ratios.mean()), "std": float(ratios.std()), "count": int(ratios.size)}
        print(f"N={n:>2}: mean tour ratio {ratios.mean():.4f} over {ratios.size} (agent, instance) pairs")
    save("skolik_baseline", {"source": sources, "rows": rows}, started)


if __name__ == "__main__":
    main()
