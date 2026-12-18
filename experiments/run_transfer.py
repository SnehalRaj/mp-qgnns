"""Gradient variance under four initialisations (Fig. 4b, Supplementary Figs. 2-4).

    python experiments/generate_tsp.py --n-cities 5          # once; also 10, 20, 30, 50 for those N
    python experiments/run_transfer.py --quick               # N = 5, 6, three-epoch training
    python experiments/run_transfer.py --seeds 42 --ns 5 6   # the record's first two points
    python experiments/run_transfer.py                       # seeds 42, 43 at every N of the record
    python experiments/run_transfer.py --paper               # the paper's run: 42 at every N, 43 to N = 25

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

Writes results/transfer.json (--paper: transfer_paper.json) after every N, one
list of entries per seed with the producer's keys (curve_a_random,
curve_b_from5, curve_c_chain, curve_d_identity), and the source and chain
weights to results/checkpoints/. --resume continues from them. A run of other
seeds or N, or a run while that record exists, writes
results/transfer-<UTC time>.json instead, unless it resumes or has --overwrite.
Each source and chain fit records its epochs and why it ended. At the end the
script prints the quantum variance of Fig. 4(b) next to the paper's record for
the same seed and N.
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
from mp_qgnns.training.runs import MANUAL_STOP, record_name, set_deterministic
from mp_qgnns.training.tsp import fit
from summarise_records import load_record, print_comparison

REGIMES = ("curve_a_random", "curve_b_from5", "curve_c_chain", "curve_d_identity")
QUANTUM_GROUPS = ("trainable_layers", "pyramid_a", "pyramid_b", "pyramid_c")
TOLERANCE = """expected agreement with the paper (Supplementary Note 6, Fig. 4b):
  The check compares the quantum variance (the Fig. 4b metric) per seed and N.
  random, identity: no training is involved; with the paper's TSP splits a CPU
    run gives the record up to a relative difference of 1e-3.
  from5: depends on the trained TSP-5 source, so it changes with the hardware
    and library versions; the script prints the difference without a verdict.
  chain: does not reproduce (see above); no verdict."""
RELATIVE = {"curve_a_random": 1e-3, "curve_d_identity": 1e-3}


def quantum_variance(stats):
    """The Fig. 4(b) metric: var_mean of the quantum groups, weighted by their parameter counts."""
    groups = [stats[g] for g in QUANTUM_GROUPS if stats.get(g, {}).get("n_params")]
    total = sum(g["n_params"] for g in groups)
    return sum(g["var_mean"] * g["n_params"] for g in groups) / total


def paper_plan(ns):
    """The paper's run: seed 42 at every N, seed 43 at N <= 25."""
    return {42: list(ns), 43: [n for n in ns if n <= 25]}


def compare(results, regimes=REGIMES):
    record = load_record("supp_note_06_transfer")
    rows = {r["key"]["N"]: r["cells"] for r in record["rows"]}
    out = []
    for seed, entries in results.items():
        for e in entries:
            for regime in regimes:
                cell = rows.get(e["N"], {}).get(f"{regime} quantum", {})
                paper = cell.get("per_seed", {}).get(seed)
                if paper is None:
                    continue
                rel = RELATIVE.get(regime)
                out.append({"label": f"seed {seed}, N = {e['N']}, {regime.split('_')[2]}",
                            "paper": {"value": paper}, "ours": quantum_variance(e[regime]),
                            "tol": None if rel is None else rel * paper})
    if out:
        return print_comparison("Fig. 4(b) quantum gradient variance, per seed", out,
                                "relative difference 1e-3 for random and identity; none for from5 and chain")
    return None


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


def run_seed(seed, ns, proto, entries, prefix, record, sources):
    """Run one seed over ns; return False if a fit ended by a manual stop."""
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
        print(f"seed {seed}: source TSP-{src} val BCE {res['best_val_bce']:.4f} after "
              f"{res['epochs_run']} epochs ({res['end_reason']}), {time.time() - t0:.0f} s")
        if res["end_reason"] == MANUAL_STOP:
            return False
        source = res["best_state"]
        torch.save(source, source_path)
        sources[str(seed)] = {"val_bce": res["best_val_bce"], "epochs_run": res["epochs_run"],
                              "best_epoch": res["best_epoch"], "end_reason": res["end_reason"]}
        record()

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

        chain_bce = chain_curve = chain_end = None
        if i < len(ns) - 1:
            torch.manual_seed(seed)
            model = build(n)
            if n == chain_n:
                model.load_state_dict(chain)
            else:
                transfer_weights(chain, model, chain_n)
            res = train_at(model, n, proto["chain_epochs"], proto)
            if res["end_reason"] == MANUAL_STOP:
                print(f"seed {seed} N={n}: chain training stopped by hand; N = {n} is not recorded")
                return False
            chain, chain_n = res["best_state"], n
            torch.save(chain, chain_path)
            chain_bce, chain_curve = res["best_val_bce"], res["curve"]
            chain_end = {"epochs_run": res["epochs_run"], "best_epoch": res["best_epoch"],
                         "end_reason": res["end_reason"]}

        model = build(n)
        entries.append({
            "N": n, "seed": seed, "hilbert_dim": comb(n + 6, 4), "n_a_gates": len(a_gates(n)),
            "n_params": sum(p.numel() for p in model.parameters()),
            "n_quantum_params": sum(p.numel() for name, p in model.named_parameters()
                                    if "trainable_layers" in name or "final_pyramid" in name),
            **stats, "chain_info": chain_info, "chain_train_bce": chain_bce,
            "chain_history": chain_curve, "chain_end": chain_end,
            "elapsed_s": round(time.time() - t0, 1)})
        print(f"seed {seed} N={n:<3} " + "  ".join(
            f"{key.split('_')[2]} {stats[key]['_global']['var_mean']:.3e}" for key in REGIMES)
            + (f"  chain val BCE {chain_bce:.3f}" if chain_bce is not None else "")
            + f"  {entries[-1]['elapsed_s']:.0f} s")
        record()
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=TOLERANCE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(TRANSFER_PROTOCOL["seeds"]))
    ap.add_argument("--ns", type=int, nargs="+", default=list(TRANSFER_PROTOCOL["ns"]))
    ap.add_argument("--paper", action="store_true",
                    help="the paper's run: seed 42 at every N, seed 43 at N <= 25 (overrides --seeds, --ns)")
    ap.add_argument("--quick", action="store_true", help="seed 42, N = 5, 6, three epochs of training")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing record of the same name")
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch kernels, no TF32, one CPU thread")
    args = ap.parse_args()

    started = time.time()
    determinism = set_deterministic() if args.deterministic else None
    proto, name = dict(TRANSFER_PROTOCOL), "transfer"
    full = {s: sorted(TRANSFER_PROTOCOL["ns"]) for s in TRANSFER_PROTOCOL["seeds"]}
    if args.quick:
        proto.update(source_epochs=3, chain_epochs=3)
        plan, name = {42: [5, 6]}, "transfer_quick"
    elif args.paper:
        plan, name = paper_plan(sorted(TRANSFER_PROTOCOL["ns"])), "transfer_paper"
        full = plan
    else:
        plan = {s: sorted(args.ns) for s in args.seeds}
    name = record_name(RESULTS, name, partial=not args.quick and plan != full,
                       resume=args.resume, overwrite=args.overwrite or args.quick)
    path = RESULTS / f"{name}.json"
    old = json.loads(path.read_text()) if args.resume and path.exists() else {}
    results, sources = old.get("results", {}), old.get("sources", {})
    seed_ns = {str(s): ns for s, ns in plan.items()}

    def record(comparison=None):
        payload = {"protocol": proto, "seed_ns": seed_ns, "determinism": determinism,
                   "sources": sources, "results": results}
        if comparison is not None:
            payload["paper_comparison"] = comparison
        save(name, payload, started)

    for seed, ns in plan.items():
        entries = results.setdefault(str(seed), [])
        if not run_seed(seed, ns, proto, entries, name, record, sources):
            print("stopped by hand; the record holds every N finished so far")
            break
    # A --quick run trains for three epochs, so only the untrained arms compare.
    record(compare(results, tuple(RELATIVE) if args.quick else REGIMES))


if __name__ == "__main__":
    main()
