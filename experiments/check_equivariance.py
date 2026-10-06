"""Measure how far the TSP model is from permutation equivariance.

    python experiments/check_equivariance.py                     # TSP-5, seed-0 initialisation
    python experiments/check_equivariance.py --n-cities 5 10 20
    python experiments/check_equivariance.py --n-cities 5 --checkpoint results/checkpoints/tsp5_seed42.pt

An equivariant model satisfies logits(coords[:, p]) = logits(coords)[:, p][:, :, p]
for every relabelling p of the cities. The script prints the largest violation
over a batch of random instances and random relabellings. The paper's model does
not satisfy it (see models/tsp.py); the edge mixing alone does, to rounding.
"""
import argparse
from pathlib import Path

import torch

from mp_qgnns.configs import TSP_CONFIGS
from mp_qgnns.models.tsp import build_tsp_model


def logit_gap(model, coords, perm) -> float:
    with torch.no_grad():
        base = model(coords)
        moved = model(coords[:, perm])
    return (moved - base[:, perm][:, :, perm]).abs().max().item()


def mixing_gap(model, coords, perm) -> float:
    """The same test for the edge-mixing layer alone, on a random node-register state."""
    x = torch.randn(coords.shape[0], coords.shape[1], 20, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        base = model.adjacency(x, coords)
        moved = model.adjacency(x[:, perm], coords[:, perm])
    return (moved - base[:, perm]).abs().max().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-cities", type=int, nargs="+", default=[5])
    ap.add_argument("--seed", type=int, default=0, help="initialisation seed")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--instances", type=int, default=8)
    ap.add_argument("--perms", type=int, default=10)
    args = ap.parse_args()

    print(f"{'N':>3} {'weights':>12} {'max |logit gap|':>16} {'max |logit|':>12} {'edge mixing gap':>16}")
    for n in args.n_cities:
        torch.manual_seed(args.seed)
        model = build_tsp_model(n, TSP_CONFIGS[n]).eval()
        weights = f"seed {args.seed}"
        if args.checkpoint:
            model.load_state_dict(torch.load(args.checkpoint, weights_only=False)["state_dict"])
            weights = args.checkpoint.stem
        gen = torch.Generator().manual_seed(123)
        coords = torch.rand(args.instances, n, 2, generator=gen)
        perms = [torch.randperm(n, generator=gen) for _ in range(args.perms)]
        with torch.no_grad():
            logits = model(coords)
        off = ~torch.eye(n, dtype=torch.bool)
        gap = max(logit_gap(model, coords, p) for p in perms)
        mix = max(mixing_gap(model, coords, p) for p in perms)
        print(f"{n:>3} {weights:>12} {gap:>16.4g} {logits[:, off].abs().max().item():>12.4g} {mix:>16.2g}")


if __name__ == "__main__":
    main()
