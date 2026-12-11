"""Three pre-registered real MP-QGNN MVPs for 11 December 2026.

Run one project at a time; every run writes exact configuration, seeds, traces,
raw per-instance metrics, elapsed time, and the git commit to JSON.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from mp_qgnns.data_io.tsp import random_instances, tour_length
from mp_qgnns.models.tsp import EdgeHead, TSPQGNN
from mp_qgnns.training.tsp import balanced_bce, greedy_tour

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)


def git_sha():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["git_sha"] = git_sha()
    payload["elapsed_seconds"] = time.time() - payload.pop("_started")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def optimal_lengths(coords, tours):
    xy = coords.detach().cpu().numpy()
    tt = tours.detach().cpu().numpy()
    return np.asarray([tour_length(xy[i], tt[i]) for i in range(len(xy))])


def instance_ratios(model, coords, optimum):
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(coords)).cpu().numpy()
    xy = coords.detach().cpu().numpy()
    return np.asarray([tour_length(xy[i], greedy_tour(probs[i])) / float(optimum[i])
                       for i in range(len(xy))])


def train(model, coords, labels, *, epochs=600, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    trace = []
    marks = {0, epochs // 4, epochs // 2, 3 * epochs // 4, epochs - 1}
    for epoch in range(epochs):
        model.train(); opt.zero_grad(set_to_none=True)
        loss = balanced_bce(model(coords), labels)
        loss.backward(); opt.step()
        if epoch in marks:
            trace.append({"epoch": epoch + 1, "loss": float(loss.detach())})
    return trace


def transfer(model, n):
    if isinstance(model, ObservableTSPQGNN):
        out = ObservableTSPQGNN(n, D=model.D, k=model.k, num_layers=model.num_layers,
                                observable_mode=model.observable_mode)
    elif isinstance(model, BoundaryTSPQGNN):
        out = BoundaryTSPQGNN(n, D=model.layers[0].D, k=model.layers[0].k,
                              num_layers=model.num_layers, boundary=model.boundary)
    else:
        out = TSPQGNN(n, D=model.layers[0].D, k=model.layers[0].k,
                      num_layers=model.num_layers)
    state = {k: v for k, v in model.state_dict().items() if "edge_pairs" not in k}
    out.load_state_dict(state, strict=False)
    return out


def edge_coloring_groups(edges, D):
    """Round-robin grouping of two-qubit coherences on disjoint pairs.

    This is an optimal edge coloring of the complete graph: D-1 groups for even
    D and D groups for odd D.  A requested subset simply drops unused pairs.
    """
    requested = {tuple(sorted(e)) for e in edges}
    if not requested:
        return []
    vertices = list(range(D))
    if D % 2:
        vertices.append(None)
    n = len(vertices)
    groups = []
    for _ in range(n - 1):
        group = []
        for i in range(n // 2):
            a, b = vertices[i], vertices[n - 1 - i]
            if a is not None and b is not None and tuple(sorted((a, b))) in requested:
                group.append(tuple(sorted((a, b))))
        if group:
            groups.append(group)
        vertices = [vertices[0], vertices[-1], *vertices[1:-1]]
    return groups


class OneRDMReadout(nn.Module):
    """Turn real weight-k amplitudes into measurable one-body observables."""

    def __init__(self, D, k, mode):
        super().__init__()
        self.D, self.k, self.mode = D, k, mode
        basis = list(combinations(range(D), k))
        occ = torch.zeros(D, len(basis))
        for s, subset in enumerate(basis):
            occ[list(subset), s] = 1.0
        self.register_buffer("occ", occ)
        if mode == "z":
            pairs = []
        elif mode == "z_ring":
            pairs = [(i, (i + 1) % D) for i in range(D)]
            pairs = sorted({tuple(sorted(p)) for p in pairs})
        elif mode == "z_all":
            pairs = list(combinations(range(D), 2))
        else:
            raise ValueError(mode)
        self.pairs = pairs
        index = {s: i for i, s in enumerate(basis)}
        coh = torch.zeros(len(pairs), len(basis), len(basis))
        for p, (i, j) in enumerate(pairs):
            rest = [q for q in range(D) if q not in (i, j)]
            for tail in combinations(rest, k - 1):
                a = index[tuple(sorted((*tail, i)))]
                b = index[tuple(sorted((*tail, j)))]
                coh[p, a, b] = coh[p, b, a] = 1.0
        self.register_buffer("coh", coh)

    @property
    def output_dim(self):
        return self.D + len(self.pairs)

    @property
    def settings(self):
        return 1 + len(edge_coloring_groups(self.pairs, self.D))

    def forward(self, x):
        probs = x.square()
        z = torch.einsum("...s,ds->...d", probs, self.occ)
        if not self.pairs:
            return z
        h = torch.einsum("...s,pst,...t->...p", x, self.coh, x)
        return torch.cat([z, h], dim=-1)


class ObservableTSPQGNN(TSPQGNN):
    def __init__(self, n_cities, D=6, k=3, num_layers=2, observable_mode="z"):
        super().__init__(n_cities, D=D, k=k, num_layers=num_layers)
        self.D, self.k, self.observable_mode = D, k, observable_mode
        self.readout = OneRDMReadout(D, k, observable_mode)
        self.head = EdgeHead(self.readout.output_dim, 64)

    def forward(self, coords):
        return self.head(self.readout(self.node_embeddings(coords)))


def run_readout(out):
    payload = {
        "_started": time.time(), "project": "physical_observable_readout",
        "command": f"python experiments/radar_2026_12_11.py readout --out {out}",
        "pre_registered_plan": "experiments/radar_2026_12_11_plan.md",
        "seeds": list(range(10)), "primary_seeds": list(range(5)),
        "confirmation_seeds": list(range(5, 10)),
        "train": {"n": 6, "samples": 128, "epochs": 800},
        "test": {"n6": 160, "transfer_n7": 160},
        "methods": ["amplitude", "z", "z_ring", "z_all"], "records": [],
    }
    tr, _, ytr = random_instances(6, 128, seed=12110)
    te6, tours6, _ = random_instances(6, 160, seed=12111); opt6 = optimal_lengths(te6, tours6)
    te7, tours7, _ = random_instances(7, 160, seed=12112); opt7 = optimal_lengths(te7, tours7)
    for seed in payload["seeds"]:
        torch.manual_seed(seed)
        initial = TSPQGNN(6)
        base_state = copy.deepcopy(initial.state_dict())
        for method in payload["methods"]:
            if method == "amplitude":
                model = TSPQGNN(6); model.load_state_dict(base_state)
                settings, obs = None, 20
            else:
                model = ObservableTSPQGNN(6, observable_mode=method)
                # quantum body starts identically; readout is necessarily new
                body = {k: v for k, v in base_state.items() if not k.startswith("head.")}
                model.load_state_dict(body, strict=False)
                settings, obs = model.readout.settings, model.readout.output_dim
            trace = train(model, tr, ytr, epochs=800)
            r6 = instance_ratios(model, te6, opt6)
            r7 = instance_ratios(transfer(model, 7), te7, opt7)
            payload["records"].append({
                "seed": seed, "method": method, "measurement_settings": settings,
                "observable_count": obs, "gap_n6_percent": 100 * (float(r6.mean()) - 1),
                "gap_transfer_n7_percent": 100 * (float(r7.mean()) - 1),
                "per_instance_ratio_n6": r6.tolist(), "loss_trace": trace,
            })
    med_all = {m: float(np.median([r["gap_n6_percent"] for r in payload["records"] if r["method"] == m]))
           for m in payload["methods"]}
    med = {m: float(np.median([r["gap_n6_percent"] for r in payload["records"]
                               if r["method"] == m and r["seed"] in payload["primary_seeds"]]))
           for m in payload["methods"]}
    base = med["amplitude"]
    best = min((m for m in payload["methods"] if m != "amplitude"), key=lambda m: med[m])
    within = sum(next(r["gap_n6_percent"] for r in payload["records"] if r["seed"] == s and r["method"] == best)
                 <= next(r["gap_n6_percent"] for r in payload["records"] if r["seed"] == s and r["method"] == "amplitude") + 3
                 for s in payload["primary_seeds"])
    settings = next(r["measurement_settings"] for r in payload["records"] if r["method"] == best)
    go = med[best] <= base + 3 and within >= 3 and settings <= 6
    stop = med["z_all"] > base + 8 or within < 2
    payload["summary"] = {"primary_median_gap_percent": med,
                          "all_10_seed_median_gap_percent": med_all, "best_physical": best,
                          "best_minus_amplitude_points": med[best] - base,
                          "paired_within_3_points": within, "settings": settings,
                          "revision": "Z-only -> ring coherences -> all one-body coherences",
                          "confirmation_best_method": min((m for m in payload["methods"] if m != "amplitude"),
                              key=lambda m: np.median([r["gap_n6_percent"] for r in payload["records"]
                                                       if r["method"] == m and r["seed"] in payload["confirmation_seeds"]])),
                          "confirmation_ring_minus_amplitude_points": float(
                              np.median([r["gap_n6_percent"] for r in payload["records"] if r["method"] == "z_ring" and r["seed"] in payload["confirmation_seeds"]]) -
                              np.median([r["gap_n6_percent"] for r in payload["records"] if r["method"] == "amplitude" and r["seed"] in payload["confirmation_seeds"]])),
                          "decision": "PASS" if go else ("STOP" if stop else "PIVOT")}
    payload["caveat"] = "Settings use disjoint-pair grouping; no device compilation or readout error model is included."
    save(out, payload)


class BoundaryTSPQGNN(TSPQGNN):
    def __init__(self, *args, boundary="coherent", **kwargs):
        super().__init__(*args, **kwargs)
        self.boundary = boundary

    def node_embeddings(self, coords):
        x = None
        for r in range(self.num_layers):
            z = self.embed[r](coords)
            z = z / (torch.linalg.vector_norm(z, dim=-1, keepdim=True) + 1e-12)
            if x is not None:
                if self.boundary == "magnitude":
                    x = x.abs()
                elif self.boundary == "magnitude_detached":
                    x = x.abs().detach()
                elif self.boundary == "partial":
                    x = 0.5 * x + 0.5 * x.abs()
                    x = x / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-12)
                elif self.boundary != "coherent":
                    raise ValueError(self.boundary)
            x = z if x is None else x + z
            x = self.adjacency[r](x, coords)
            x = self.layers[r](x)
        return x


def run_boundary(out):
    payload = {
        "_started": time.time(), "project": "coherent_interlayer_boundary",
        "command": f"python experiments/radar_2026_12_11.py boundary --out {out}",
        "pre_registered_plan": "experiments/radar_2026_12_11_plan.md",
        "seeds": list(range(5)), "train": {"n": 6, "samples": 128, "epochs": 1800},
        "test": {"n6": 160, "transfer_n7": 160},
        "methods": ["coherent", "magnitude", "partial", "magnitude_detached"], "records": [],
    }
    tr, _, ytr = random_instances(6, 128, seed=12210)
    te6, tours6, _ = random_instances(6, 160, seed=12211); opt6 = optimal_lengths(te6, tours6)
    te7, tours7, _ = random_instances(7, 160, seed=12212); opt7 = optimal_lengths(te7, tours7)
    for seed in payload["seeds"]:
        torch.manual_seed(seed)
        initial = BoundaryTSPQGNN(6, boundary="coherent")
        state = copy.deepcopy(initial.state_dict())
        for method in payload["methods"]:
            model = BoundaryTSPQGNN(6, boundary=method); model.load_state_dict(state)
            trace = train(model, tr, ytr, epochs=1800)
            r6 = instance_ratios(model, te6, opt6)
            r7 = instance_ratios(transfer(model, 7), te7, opt7)
            payload["records"].append({"seed": seed, "method": method,
                "gap_n6_percent": 100 * (float(r6.mean()) - 1),
                "gap_transfer_n7_percent": 100 * (float(r7.mean()) - 1),
                "per_instance_ratio_n6": r6.tolist(), "loss_trace": trace})
    med = {m: float(np.median([r["gap_n6_percent"] for r in payload["records"] if r["method"] == m]))
           for m in payload["methods"]}
    adv = med["magnitude"] - med["coherent"]
    wins = sum(next(r["gap_n6_percent"] for r in payload["records"] if r["seed"] == s and r["method"] == "coherent")
               < next(r["gap_n6_percent"] for r in payload["records"] if r["seed"] == s and r["method"] == "magnitude")
               for s in payload["seeds"])
    between = min(med["coherent"], med["magnitude"]) <= med["partial"] <= max(med["coherent"], med["magnitude"])
    go = adv >= 2 and wins >= 4 and between
    stop = adv < .5 or wins < 3
    payload["summary"] = {"median_gap_percent": med, "coherent_advantage_points": adv,
                          "coherent_paired_wins": wins, "partial_between_endpoints": between,
                          "detached_minus_magnitude_points": med["magnitude_detached"] - med["magnitude"],
                          "revision": "hard magnitude boundary -> 50:50 partial boundary -> identical-forward detached-gradient control",
                          "decision": "PASS" if go else ("STOP" if stop else "PIVOT")}
    payload["caveat"] = "Magnitude re-encoding assumes noiseless computational-basis probabilities and state preparation; it is a controlled information ablation, not a hardware runtime estimate."
    save(out, payload)


def symmetric_sample(probs, shots, rng):
    n = probs.shape[0]
    out = np.zeros_like(probs)
    for i in range(n):
        for j in range(i + 1, n):
            s = int(shots[i, j])
            v = rng.binomial(s, probs[i, j]) / s
            out[i, j] = out[j, i] = v
    return out


def allocate_threshold(probs, total, min_shots=4):
    n = probs.shape[0]; edges = list(combinations(range(n), 2))
    alloc = {e: min_shots for e in edges}; left = total - min_shots * len(edges)
    weights = np.asarray([1 / (abs(probs[e] - .5) + .05) for e in edges])
    raw = left * weights / weights.sum()
    for e, extra in zip(edges, np.floor(raw).astype(int)): alloc[e] += int(extra)
    for e in sorted(edges, key=lambda e: -(raw[edges.index(e)] % 1))[:total-sum(alloc.values())]: alloc[e] += 1
    out = np.zeros((n, n), dtype=int)
    for (i,j), s in alloc.items(): out[i,j]=out[j,i]=s
    return out


def allocate_rank(probs, total, min_shots=4):
    """Target close outgoing-edge rankings, the decisions used by greedy decode."""
    n = probs.shape[0]; edges = list(combinations(range(n), 2))
    scores = np.zeros((n, n))
    for i in range(n):
        vals = np.delete(probs[i], i)
        scale = max(float(vals.max() - vals.min()), 1e-6)
        for j in range(n):
            if i != j:
                competitors = [abs(probs[i,j]-probs[i,k]) for k in range(n) if k not in (i,j)]
                scores[i,j] = 1 / (min(competitors) / scale + .05)
    weights = np.asarray([scores[i,j] + scores[j,i] for i,j in edges])
    alloc = {e: min_shots for e in edges}; left = total - min_shots * len(edges)
    raw = left * weights / weights.sum()
    for e, extra in zip(edges, np.floor(raw).astype(int)): alloc[e] += int(extra)
    order = np.argsort(-(raw - np.floor(raw)))[:total-sum(alloc.values())]
    for idx in order: alloc[edges[int(idx)]] += 1
    out = np.zeros((n, n), dtype=int)
    for (i,j), s in alloc.items(): out[i,j]=out[j,i]=s
    return out


def shot_ratios(probs, coords, optimum, policy, shots_per_edge, repeats, seed):
    rng = np.random.default_rng(seed); n = probs.shape[1]; E = n*(n-1)//2; total = shots_per_edge*E
    ratios = []
    for rep in range(repeats):
        for b in range(len(coords)):
            if policy == "uniform":
                shots = np.full((n,n), shots_per_edge, dtype=int)
            elif policy == "threshold":
                shots = allocate_threshold(probs[b], total)
            elif policy == "rank":
                shots = allocate_rank(probs[b], total)
            else: raise ValueError(policy)
            noisy = symmetric_sample(probs[b], shots, rng)
            length = tour_length(coords[b], greedy_tour(noisy))
            ratios.append(length / float(optimum[b]))
    return np.asarray(ratios)


def run_shots(out):
    payload = {
        "_started": time.time(), "project": "adaptive_shot_allocation",
        "command": f"python experiments/radar_2026_12_11.py shots --out {out}",
        "pre_registered_plan": "experiments/radar_2026_12_11_plan.md",
        "seeds": list(range(10)), "primary_seeds": list(range(5)),
        "confirmation_seeds": list(range(5, 10)),
        "train": {"n": 6, "samples": 160, "epochs": 3300},
        "test": {"samples": 120, "shot_repeats": 12, "shots_per_edge": 16},
        "methods": ["exact", "uniform", "threshold", "rank"], "records": [],
    }
    tr, _, ytr = random_instances(6, 160, seed=12310)
    te, tours, _ = random_instances(6, 120, seed=12311); opt = optimal_lengths(te, tours)
    xy = te.detach().cpu().numpy()
    for seed in payload["seeds"]:
        torch.manual_seed(seed); model = TSPQGNN(6)
        trace = train(model, tr, ytr, epochs=3300)
        model.eval()
        with torch.no_grad(): probs = torch.sigmoid(model(te)).cpu().numpy()
        exact = np.asarray([tour_length(xy[i], greedy_tour(probs[i])) / opt[i] for i in range(len(xy))])
        payload["records"].append({"seed": seed, "method": "exact", "gap_percent": 100*(float(exact.mean())-1),
                                   "per_instance_ratio": exact.tolist(), "loss_trace": trace})
        for method in ["uniform", "threshold", "rank"]:
            rr = shot_ratios(probs, xy, opt, method, 16, 12, 90000 + 1000*seed)
            payload["records"].append({"seed": seed, "method": method,
                "gap_percent": 100*(float(rr.mean())-1), "per_instance_repeat_ratio": rr.tolist(),
                "total_shots_per_instance": 16*15})
    med_all = {m: float(np.median([r["gap_percent"] for r in payload["records"] if r["method"] == m]))
           for m in payload["methods"]}
    med = {m: float(np.median([r["gap_percent"] for r in payload["records"]
                               if r["method"] == m and r["seed"] in payload["primary_seeds"]]))
           for m in payload["methods"]}
    excess = med["uniform"] - med["exact"]
    gain = med["uniform"] - med["rank"]
    recovered = 100 * gain / max(excess, 1e-12)
    wins = sum(next(r["gap_percent"] for r in payload["records"] if r["seed"] == s and r["method"] == "rank")
               < next(r["gap_percent"] for r in payload["records"] if r["seed"] == s and r["method"] == "uniform")
               for s in payload["primary_seeds"])
    go = recovered >= 50 and wins >= 4 and med["rank"] <= med["exact"] + 1
    stop = recovered < 15 or wins < 3
    payload["summary"] = {"primary_median_gap_percent": med,
                          "all_10_seed_median_gap_percent": med_all,
                          "uniform_excess_points": excess,
                          "rank_gain_points": gain, "excess_gap_recovered_percent": recovered,
                          "rank_paired_wins": wins,
                          "revision": "threshold uncertainty -> decoder-aware rank margins",
                          "confirmation_rank_minus_uniform_points": float(
                              np.median([r["gap_percent"] for r in payload["records"] if r["method"] == "rank" and r["seed"] in payload["confirmation_seeds"]]) -
                              np.median([r["gap_percent"] for r in payload["records"] if r["method"] == "uniform" and r["seed"] in payload["confirmation_seeds"]])),
                          "decision": "PASS" if go else ("STOP" if stop else "PIVOT")}
    payload["caveat"] = "Bernoulli sampling is an idealized readout model without correlated device noise; allocation is computed from exact probabilities and therefore measures potential, not an online estimator's overhead."
    save(out, payload)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("project", choices=["readout", "boundary", "shots"])
    ap.add_argument("--out", required=True); args = ap.parse_args()
    {"readout": run_readout, "boundary": run_boundary, "shots": run_shots}[args.project](args.out)


if __name__ == "__main__": main()

