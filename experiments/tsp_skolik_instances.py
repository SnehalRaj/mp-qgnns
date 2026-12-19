"""Score the trained TSP-5 models on the TSP-5 instances of Skolik et al. (Supplementary Note 5).

    python experiments/tsp_skolik_instances.py                                  # the paper's ten TSP-5 models
    python experiments/tsp_skolik_instances.py --checkpoints results/checkpoints/tsp5_seed*.pt   # models you train

The paper's models are in paper_results/checkpoints/tsp_benchmark/; run_tsp.py --n-cities 5
writes newly trained ones to results/checkpoints/.

The instances come from another group's data set: the file data/tsp/tsp_5_train/
tsp_5_reduced_train.pickle of https://github.com/askolik/eqc_for_nco (commit 0b45732),
the TSP-5 data of Skolik et al. It holds 1,000 instances in the unit square with a
reference tour each. The file is downloaded once to data/eqc/ and checked against the
SHA-256 in mp_qgnns.data_io.downloads before it is unpickled. The script checks every
reference tour against the exact Held-Karp length, decodes each instance with the
paper's five-start beam search (width 2,000) and reports the tour ratio against the
exact length (a ratio within 1e-6 of 1 counts as optimal). Spreads over seeds use the divisor n - 1, as Supplementary Table 5.
Writes results/tsp5_skolik.json.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import RESULTS, ROOT, save
from mp_qgnns.configs import TSP_CONFIGS
from mp_qgnns.data_io.downloads import SOURCES, file_sha256, load_skolik_instances
from mp_qgnns.data_io.tsp import LENGTH_TOLERANCE, TOUR_TOLERANCE, held_karp_lengths, tour_length
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.runs import seed_sd
from mp_qgnns.tsp_decoder import BATCH_SIZE, headline_tour_ratios


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoints", type=Path, nargs="+", default=None,
                    help="default: the paper's models, paper_results/checkpoints/tsp_benchmark/tsp5_bench_seed<s>.pt")
    args = ap.parse_args()
    started = time.time()
    cfg = TSP_CONFIGS[5]
    paths = args.checkpoints or [ROOT / "paper_results" / "checkpoints" / "tsp_benchmark" / f"tsp5_bench_seed{s}.pt"
                                 for s in cfg["seeds"]]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing checkpoints {missing}")

    coords, tours = load_skolik_instances(ROOT / "data" / "eqc")
    exact = held_karp_lengths(coords)
    given = np.array([tour_length(c, t) for c, t in zip(coords, tours)])
    n_optimal = int(np.sum(given <= exact * (1 + TOUR_TOLERANCE)))
    # the model reads float32 coordinates; score against the exact length of those coordinates
    x32 = coords.astype(np.float32)
    exact32 = held_karp_lengths(x32)
    print(f"{len(coords)} instances of TSP-{coords.shape[1]}; {n_optimal} reference tours are optimal "
          f"(largest gap {np.max(given / exact - 1):.2e})")

    x = torch.tensor(x32)
    rows = []
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = build_tsp_model(5, cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        r = headline_tour_ratios(model, x, exact32, cfg["beam_width"], BATCH_SIZE, "cpu")
        rows.append({"checkpoint": path.name, "sha256": file_sha256(path), "seed": ckpt.get("seed"),
                     "tour_mean": float(r.mean()), "tour_std": float(r.std()),
                     "optimal_share": float(np.mean(r <= 1 + LENGTH_TOLERANCE)), "worst": float(r.max())})
        print(f"{path.name}: tour ratio {r.mean():.5f} +/- {r.std():.4f}, "
              f"optimal on {100 * rows[-1]['optimal_share']:.1f}% of instances")
    m = [row["tour_mean"] for row in rows]
    print(f"\nmean over {len(m)} seeds: tour ratio {np.mean(m):.5f} +/- {seed_sd(m, 1):.5f} "
          f"(SD divisor n - 1); paper test split: {cfg['paper']['tour_ratio']:.5f} +/- {cfg['paper']['seed_sd']:.5f}")
    name = "tsp_5_reduced_train.pickle"
    save("tsp5_skolik",
         {"source": {"url": SOURCES[name]["url"], "sha256": SOURCES[name]["sha256"]},
          "n_instances": len(coords), "reference_tours_optimal": n_optimal,
          "beam_width": cfg["beam_width"], "sd_ddof": 1,
          "tour_mean": float(np.mean(m)), "tour_std": seed_sd(m, 1), "per_seed": rows}, started)


if __name__ == "__main__":
    main()
