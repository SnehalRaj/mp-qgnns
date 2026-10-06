"""Gradient variance under four initialisations (Fig. 4b, Supplementary Figs. 2-4).

    python experiments/generate_tsp.py --n-cities 5          # once; also 10, 20, 30, 50 for those N
    python experiments/run_transfer.py --quick               # N = 5, 6, three-epoch training
    python experiments/run_transfer.py --seeds 42 --ns 5 6   # the record's first two points
    python experiments/run_transfer.py                       # seeds 42, 43 at every N of the record

For each seed a TSP-5 model is trained first (the source: up to 300 epochs,
patience 50, on 5,000 instances). Then at each N, 1,000 gradient instances
are drawn and four models are built:

    random    the seed's random initialisation
    from5     the source weights; the new city-city gates start at zero
    chain     the weights trained at the previous N, new gates at zero
    identity  random initialisation with quantum angles of std 0.01

For each model, trainability.batch_variance records the per-group variance of
the training-loss gradient over 32 mini-batches of 32 instances, at those fixed
weights. The chain model is then trained at N (up to 200 epochs, patience 50)
to start the chain at the next N. configs.TRANSFER_PROTOCOL has the settings.

Real splits exist at N = 5, 10, 20, 30, 50. At every other N the producer
drew random coordinates and labelled each instance with a random tour, not
the optimal one, and so does this script. At those N all four arms take
gradients against random labels, and the chain trains on them.

The chained arm does not give a reproducible number. Trained on random
tours, the chain cannot fit: its validation BCE in the record is 0.80 at
N = 6 and rises to 1.30 at N = 40. Its variance is then the variance of a
failed fit, and the two recorded seeds differ by up to 3.9e6 times at the
same N. The figures draw it without a fit. The other three arms do not
depend on the chain.

Writes results/transfer.json after every N, one list of entries per seed with
the producer's keys (curve_a_random, curve_b_from5, curve_c_chain,
curve_d_identity), and the source and chain weights to results/checkpoints/.
--resume continues from them.
"""
import argparse
import json
import sys
import time
from math import comb

import numpy as np
import torch

from common import RESULTS, ROOT, save
from mp_qgnns.configs import TRANSFER_PROTOCOL, TSP_CONFIGS
from mp_qgnns.data_io.tsp import load_split
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.trainability import a_gates, batch_variance, transfer_weights
from mp_qgnns.training.tsp import fit

REGIMES = ("curve_a_random", "curve_b_from5", "curve_c_chain", "curve_d_identity")


def build(n, init_std=None):
    cfg = dict(TSP_CONFIGS[5])
    if init_std is not None:
        cfg["init_std"] = init_std
    return build_tsp_model(n, cfg)


def random_tours(n, m):
    """m instances in the unit square, each labelled with a random tour (global RNG)."""
    coords = torch.rand(m, n, 2)
    heat = torch.zeros(m, n, n)
    for i in range(m):
        perm = torch.randperm(n)
        heat[i, perm, perm.roll(-1)] = 1.0
        heat[i, perm.roll(-1), perm] = 1.0
    return coords, heat


def get_data(n, split, size, proto):
    if n not in proto["real_data"]:
        return random_tours(n, size)
    path = ROOT / "data" / "tsp" / f"tsp{n}_{split}.pkl"
    if not path.exists():
        sys.exit(f"{path} not found: run python experiments/generate_tsp.py --n-cities {n}")
    coords, heat, _ = load_split(path, size)
    if len(coords) < size:
        sys.exit(f"{path} has {len(coords)} instances, the run needs {size}")
    return coords, heat


def train_at(model, n, epochs, proto):
    """Train at n cities with early stopping; data drawn after the model, as in the producer."""
    train = get_data(n, "train", proto["n_train"], proto)
    val = get_data(n, "val", proto["n_val"], proto)
    return fit(model, train, val, {**proto, "epochs": epochs}, patience=proto["patience"])


def run_seed(seed, ns, proto, entries, prefix, record):
    src = proto["source_n"]
    ckpt = RESULTS / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    source_path = ckpt / f"{prefix}_source_tsp{src}_s{seed}.pt"
    if source_path.exists():
        source = torch.load(source_path, weights_only=True)
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        t0 = time.time()
        res = train_at(build(src), src, proto["source_epochs"], proto)
        source = res["best_state"]
        torch.save(source, source_path)
        print(f"seed {seed}: source TSP-{src} val BCE {res['best_val_bce']:.4f} after "
              f"{res['epochs_run']} epochs, {time.time() - t0:.0f} s")

    chain, chain_n = source, src
    done = {e["N"] for e in entries}
    var = {"n_batches": proto["grad_batches"], "batch_size": proto["batch_size"]}
    for i, n in enumerate(ns):
        chain_path = ckpt / f"{prefix}_chain_tsp{n}_s{seed}.pt"
        if n in done:
            if chain_path.exists():
                chain, chain_n = torch.load(chain_path, weights_only=True), n
            continue
        t0 = time.time()
        torch.manual_seed(seed + n * 100000)
        grad_data = get_data(n, "train", proto["n_grad"], proto)
        stats = {}

        torch.manual_seed(seed + n * 1000)
        stats["curve_a_random"] = batch_variance(build(n), *grad_data, **var)

        torch.manual_seed(seed + n * 1000)
        model = build(n)
        if n == src:
            model.load_state_dict(source)
        else:
            transfer_weights(source, model, src)
        stats["curve_b_from5"] = batch_variance(model, *grad_data, **var)

        if n == ns[0] and chain_n == src:
            stats["curve_c_chain"], chain_info = stats["curve_b_from5"], {"from": src, "type": "source"}
        else:
            torch.manual_seed(seed + n * 1000)
            model = build(n)
            transfer_weights(chain, model, chain_n)
            stats["curve_c_chain"] = batch_variance(model, *grad_data, **var)
            chain_info = {"from": chain_n, "a_mapped": len(a_gates(chain_n)),
                          "a_new": len(a_gates(n)) - len(a_gates(chain_n))}

        torch.manual_seed(seed + n * 1000)
        stats["curve_d_identity"] = batch_variance(build(n, proto["identity_init_std"]),
                                                   *grad_data, **var)

        chain_bce = chain_curve = None
        if i < len(ns) - 1:
            torch.manual_seed(seed)
            model = build(n)
            if n == chain_n:
                model.load_state_dict(chain)
            else:
                transfer_weights(chain, model, chain_n)
            res = train_at(model, n, proto["chain_epochs"], proto)
            chain, chain_n = res["best_state"], n
            torch.save(chain, chain_path)
            chain_bce, chain_curve = res["best_val_bce"], res["curve"]

        model = build(n)
        entries.append({
            "N": n, "seed": seed, "hilbert_dim": comb(n + 6, 4), "n_a_gates": len(a_gates(n)),
            "n_params": sum(p.numel() for p in model.parameters()),
            "n_quantum_params": sum(p.numel() for name, p in model.named_parameters()
                                    if "trainable_layers" in name or "final_pyramid" in name),
            **stats, "chain_info": chain_info, "chain_train_bce": chain_bce,
            "chain_history": chain_curve, "elapsed_s": round(time.time() - t0, 1)})
        print(f"seed {seed} N={n:<3} " + "  ".join(
            f"{key.split('_')[2]} {stats[key]['_global']['var_mean']:.3e}" for key in REGIMES)
            + (f"  chain val BCE {chain_bce:.3f}" if chain_bce is not None else "")
            + f"  {entries[-1]['elapsed_s']:.0f} s")
        record()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(TRANSFER_PROTOCOL["seeds"]))
    ap.add_argument("--ns", type=int, nargs="+", default=list(TRANSFER_PROTOCOL["ns"]))
    ap.add_argument("--quick", action="store_true", help="seed 42, N = 5, 6, three epochs of training")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    started = time.time()
    proto, name = dict(TRANSFER_PROTOCOL), "transfer"
    if args.quick:
        proto.update(source_epochs=3, chain_epochs=3)
        args.seeds, args.ns, name = [42], [5, 6], "transfer_quick"
    ns = sorted(args.ns)
    path = RESULTS / f"{name}.json"
    results = json.loads(path.read_text())["results"] if args.resume and path.exists() else {}

    def record():
        save(name, {"protocol": proto, "ns": ns, "results": results}, started)

    for seed in args.seeds:
        entries = results.setdefault(str(seed), [])
        run_seed(seed, ns, proto, entries, name, record)


if __name__ == "__main__":
    main()
