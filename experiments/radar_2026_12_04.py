"""Three pre-registered real MP-QGNN radar MVPs for 4 December 2026."""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from math import comb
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


def gap(model, coords, optimum):
    return 100.0 * (float(instance_ratios(model, coords, optimum).mean()) - 1.0)


def train(model, coords, labels, *, epochs=140, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    trace = []
    for epoch in range(epochs):
        model.train(); opt.zero_grad(set_to_none=True)
        loss = balanced_bce(model(coords), labels)
        loss.backward(); opt.step()
        if epoch in {0, epochs // 2, epochs - 1}:
            trace.append({"epoch": epoch + 1, "loss": float(loss.detach())})
    return trace


# ---------------------------------------------------------------------------
# A. Measurement normalization


class NormalizedTSPQGNN(TSPQGNN):
    def __init__(self, *args, norm_mode="raw", **kwargs):
        super().__init__(*args, **kwargs)
        self.norm_mode = norm_mode

    def node_embeddings(self, coords):
        x = super().node_embeddings(coords)
        if self.norm_mode == "raw":
            return x
        if self.norm_mode in {"l2", "detached_l2"}:
            denom = torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-12
        elif self.norm_mode == "linf":
            denom = x.abs().amax(dim=-1, keepdim=True) + 1e-12
        else:
            raise ValueError(self.norm_mode)
        if self.norm_mode == "detached_l2":
            denom = denom.detach()
        return x / denom


def transfer(model, n):
    if isinstance(model, NormalizedTSPQGNN):
        out = NormalizedTSPQGNN(n, D=model.layers[0].D, k=model.layers[0].k,
                                num_layers=model.num_layers, norm_mode=model.norm_mode)
    else:
        out = TSPQGNN(n, D=model.layers[0].D, k=model.layers[0].k,
                      num_layers=model.num_layers)
    state = {k: v for k, v in model.state_dict().items() if "edge_pairs" not in k}
    out.load_state_dict(state, strict=False)
    return out


def total_grad_norm(model, coords, labels):
    model.zero_grad(set_to_none=True)
    loss = balanced_bce(model(coords), labels)
    loss.backward()
    sq = sum(float((p.grad.detach() ** 2).sum()) for p in model.parameters() if p.grad is not None)
    return sq ** 0.5


def run_normalization(out):
    payload = {
        "_started": time.time(), "project": "measurement_normalization",
        "command": f"python experiments/radar_2026_12_04.py normalization --out {out}",
        "seeds": list(range(10)), "train": {"n": 6, "samples": 120, "epochs": 700},
        "test": {"n6": 200, "transfer_n7": 200}, "gradient_sizes": list(range(4, 11)),
        "methods": ["raw", "l2", "detached_l2"], "records": [], "gradient_records": [],
    }
    tr, _, ytr = random_instances(6, payload["train"]["samples"], seed=4100)
    te6, tours6, _ = random_instances(6, payload["test"]["n6"], seed=4101); opt6 = optimal_lengths(te6, tours6)
    te7, tours7, _ = random_instances(7, payload["test"]["transfer_n7"], seed=4102); opt7 = optimal_lengths(te7, tours7)

    # Scaling audit at identical initial weights. The detached-norm revision has
    # the exact same forward values as L2 but a different normalization gradient.
    for seed in payload["seeds"]:
        for n in payload["gradient_sizes"]:
            x, _, y = random_instances(n, 64, seed=4200 + 10 * seed + n)
            torch.manual_seed(seed)
            base = NormalizedTSPQGNN(n, D=6, k=3, num_layers=2, norm_mode="raw")
            for mode in payload["methods"]:
                m = NormalizedTSPQGNN(n, D=6, k=3, num_layers=2, norm_mode=mode)
                m.load_state_dict(base.state_dict())
                payload["gradient_records"].append({
                    "seed": seed, "n": n, "method": mode,
                    "gradient_l2_norm": total_grad_norm(m, x, y),
                })

    for seed in payload["seeds"]:
        torch.manual_seed(seed)
        base = NormalizedTSPQGNN(6, D=6, k=3, num_layers=2, norm_mode="raw")
        for mode in payload["methods"]:
            model = NormalizedTSPQGNN(6, D=6, k=3, num_layers=2, norm_mode=mode)
            model.load_state_dict(base.state_dict())
            trace = train(model, tr, ytr, epochs=payload["train"]["epochs"])
            payload["records"].append({
                "seed": seed, "method": mode,
                "gap_n6_percent": gap(model, te6, opt6),
                "gap_transfer_n7_percent": gap(transfer(model, 7), te7, opt7),
                "trainable_parameters": sum(p.numel() for p in model.parameters()),
                "loss_trace": trace,
            })

    slopes = {}
    for mode in payload["methods"]:
        med = []
        for n in payload["gradient_sizes"]:
            vals = [r["gradient_l2_norm"] for r in payload["gradient_records"]
                    if r["method"] == mode and r["n"] == n]
            med.append(float(np.median(vals)))
        slopes[mode] = {"median_by_n": med,
                        "log_gradient_slope_per_node": float(np.polyfit(payload["gradient_sizes"], np.log(np.maximum(med, 1e-30)), 1)[0])}
    medians = {m: {k: float(np.median([r[k] for r in payload["records"] if r["method"] == m]))
                   for k in ["gap_n6_percent", "gap_transfer_n7_percent"]}
               for m in payload["methods"]}
    base = medians["raw"]["gap_transfer_n7_percent"]
    new = medians["l2"]["gap_transfer_n7_percent"]
    gain = base - new
    relative = 100 * gain / max(abs(base), 1e-12)
    wins = sum(next(r["gap_transfer_n7_percent"] for r in payload["records"] if r["seed"] == s and r["method"] == "l2")
               < next(r["gap_transfer_n7_percent"] for r in payload["records"] if r["seed"] == s and r["method"] == "raw")
               for s in payload["seeds"])
    slope_raw = slopes["raw"]["log_gradient_slope_per_node"]
    slope_l2 = slopes["l2"]["log_gradient_slope_per_node"]
    slope_reduction = 100 * (abs(slope_raw) - abs(slope_l2)) / max(abs(slope_raw), 1e-12)
    detached_delta = medians["detached_l2"]["gap_transfer_n7_percent"] - new
    go = slope_reduction >= 30 and relative >= 10 and wins >= 4 and medians["l2"]["gap_n6_percent"] <= medians["raw"]["gap_n6_percent"] + .5
    stop = wins < 3 or gain < .25 or abs(detached_delta) < .1
    payload["summary"] = {
        "median": medians, "gradient_scaling": slopes,
        "l2_transfer_gain_points": gain, "l2_relative_transfer_gain_percent": relative,
        "l2_paired_wins": wins, "gradient_slope_reduction_percent": slope_reduction,
        "detached_minus_full_l2_transfer_gap_points": detached_delta,
        "revision": "L2 normalization -> identical-forward detached-norm causal control",
        "decision": "PASS" if go else ("STOP" if stop else "PIVOT"),
    }
    payload["caveat"] = "The repository exposes embedding amplitudes to the edge head, not finite-shot Pauli expectation estimates; hardware shot-noise amplification is not tested."
    save(out, payload)


# ---------------------------------------------------------------------------
# B. Gate-budgeted structure search


def gate_proxy(n, D, layers):
    return layers * (n * (n - 1) // 2 + D * (D - 1) // 2)


def train_config(seed, cfg, x, y, epochs):
    torch.manual_seed(seed)
    m = TSPQGNN(x.shape[1], D=cfg[0], k=cfg[1], num_layers=cfg[2])
    trace = train(m, x, y, epochs=epochs)
    return m, trace


def run_search(out):
    candidates = [(4,2,1), (4,2,2), (5,2,1), (5,2,2), (6,3,1), (6,3,2), (6,3,3)]
    payload = {
        "_started": time.time(), "project": "gate_budgeted_structure_search",
        "command": f"python experiments/radar_2026_12_04.py search --out {out}",
        "seeds": list(range(8)), "data": {"n6_train": 120, "n6_validation": 80, "n7_validation": 80, "n6_test": 200, "transfer_n7": 200},
        "search_epochs": 180, "retrain_epochs": 350,
        "baseline_config": [6,3,2], "candidates": [list(c) for c in candidates],
        "search_records": [], "records": [],
    }
    tr, _, ytr = random_instances(6, payload["data"]["n6_train"], seed=4300)
    va, toursv, yva = random_instances(6, payload["data"]["n6_validation"], seed=4301); optv = optimal_lengths(va, toursv)
    va7, toursv7, _ = random_instances(7, payload["data"]["n7_validation"], seed=4311); optv7 = optimal_lengths(va7, toursv7)
    te, tourst, _ = random_instances(6, payload["data"]["n6_test"], seed=4302); optt = optimal_lengths(te, tourst)
    te7, tours7, _ = random_instances(7, payload["data"]["transfer_n7"], seed=4303); opt7 = optimal_lengths(te7, tours7)
    allx = torch.cat([tr, va]); ally = torch.cat([ytr, yva])

    for seed in payload["seeds"]:
        seed_rows = []
        for cfg in candidates:
            m, trace = train_config(seed, cfg, tr, ytr, payload["search_epochs"])
            ratios = instance_ratios(m, va, optv)
            m7 = TSPQGNN(7, D=cfg[0], k=cfg[1], num_layers=cfg[2])
            state = {k: v for k, v in m.state_dict().items() if "edge_pairs" not in k}
            m7.load_state_dict(state, strict=False)
            ratios7 = instance_ratios(m7, va7, optv7)
            row = {"seed": seed, "config": list(cfg), "validation_gap_percent": 100*(float(ratios.mean())-1),
                   "validation_gap_se_points": 100*float(ratios.std(ddof=1)/np.sqrt(len(ratios))),
                   "validation_transfer_gap_percent": 100*(float(ratios7.mean())-1),
                   "gate_proxy_n6": gate_proxy(6, cfg[0], cfg[2]), "loss_trace": trace}
            payload["search_records"].append(row); seed_rows.append(row)
        naive = min(seed_rows, key=lambda r: r["validation_gap_percent"])
        threshold = naive["validation_gap_percent"] + naive["validation_gap_se_points"]
        replay_top = [r for r in seed_rows if r["validation_gap_percent"] <= threshold]
        revised = min(replay_top, key=lambda r: (r["gate_proxy_n6"], r["validation_gap_percent"]))
        # Evidence-driven second revision: the first extended pass improved TSP-6
        # while worsening TSP-7, so use the held-out larger size inside the replay top set.
        transfer_aware = min(replay_top, key=lambda r: (r["validation_transfer_gap_percent"], r["gate_proxy_n6"]))

        for label, cfg in [("baseline", (6,3,2)), ("naive_best", tuple(naive["config"])),
                           ("one_se_compact", tuple(revised["config"])),
                           ("transfer_aware", tuple(transfer_aware["config"]))]:
            m, trace = train_config(100 + seed, cfg, allx, ally, payload["retrain_epochs"])
            m7 = TSPQGNN(7, D=cfg[0], k=cfg[1], num_layers=cfg[2])
            state = {k: v for k, v in m.state_dict().items() if "edge_pairs" not in k}
            m7.load_state_dict(state, strict=False)
            payload["records"].append({
                "seed": seed, "method": label, "config": list(cfg),
                "gap_n6_percent": gap(m, te, optt), "gap_transfer_n7_percent": gap(m7, te7, opt7),
                "gate_proxy_n6": gate_proxy(6, cfg[0], cfg[2]),
                "gate_proxy_n7": gate_proxy(7, cfg[0], cfg[2]),
                "trainable_parameters": sum(p.numel() for p in m.parameters()), "loss_trace": trace,
            })

    med = {m: {k: float(np.median([r[k] for r in payload["records"] if r["method"] == m]))
               for k in ["gap_n6_percent", "gap_transfer_n7_percent", "gate_proxy_n6"]}
           for m in ["baseline", "naive_best", "one_se_compact", "transfer_aware"]}
    chosen = "transfer_aware"
    ratios = [r["gate_proxy_n6"] / next(x["gate_proxy_n6"] for x in payload["records"] if x["seed"] == r["seed"] and x["method"] == "baseline")
              for r in payload["records"] if r["method"] == chosen]
    wins = sum(next(r["gap_transfer_n7_percent"] for r in payload["records"] if r["seed"] == s and r["method"] == chosen)
               <= next(r["gap_transfer_n7_percent"] for r in payload["records"] if r["seed"] == s and r["method"] == "baseline")
               for s in payload["seeds"])
    unstable = len({tuple(r["config"]) for r in payload["records"] if r["method"] == chosen})
    compact_fraction = float(np.median(ratios))
    transfer_delta = med[chosen]["gap_transfer_n7_percent"] - med["baseline"]["gap_transfer_n7_percent"]
    in_delta = med[chosen]["gap_n6_percent"] - med["baseline"]["gap_n6_percent"]
    go = compact_fraction <= .70 and in_delta <= .5 and wins >= 4
    stop = transfer_delta > 1 or unstable > 3 or all(tuple(r["config"]) == (6,3,2) for r in payload["records"] if r["method"] == chosen)
    payload["summary"] = {
        "median": med, "median_compact_gate_fraction": compact_fraction,
        "selected_transfer_delta_points": transfer_delta, "selected_in_size_delta_points": in_delta,
        "paired_transfer_nonlosses": wins, "distinct_selected_structures": unstable,
        "selected_configs": [r["config"] for r in payload["records"] if r["method"] == chosen],
        "revision": "naive validation winner -> one-standard-error cheapest replay top -> transfer-aware selection after the first extended pass improved TSP-6 but worsened TSP-7",
        "decision": "PASS" if go else ("STOP" if stop else "PIVOT"),
    }
    payload["caveat"] = "This is a faithful discrete structure-search MVP, not a reproduction of the paper's transformer policy; the gate count is an RBS-operation proxy, not transpiled hardware depth."
    save(out, payload)


# ---------------------------------------------------------------------------
# C. Wall-clock audit


class ClassicalEdgeMPNN(nn.Module):
    """Permutation-equivariant classical control with shared node/message maps."""
    def __init__(self, hidden):
        super().__init__()
        self.hidden = hidden
        self.node = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.update = nn.Sequential(nn.Linear(2*hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.head = EdgeHead(hidden, hidden)

    def node_embeddings(self, coords):
        h = self.node(coords)
        g = h.mean(dim=1, keepdim=True).expand_as(h)
        return self.update(torch.cat([h, g], dim=-1))

    def forward(self, coords):
        return self.head(self.node_embeddings(coords))


def params(model):
    return sum(p.numel() for p in model.parameters())


def timed(fn, repeats, warmup=0, inner=1):
    for _ in range(warmup): fn()
    vals = []
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(inner):
            fn()
        vals.append(1000*(time.perf_counter()-t)/inner)
    return {"samples_ms": vals, "median_ms": float(np.median(vals)),
            "mean_ms": float(np.mean(vals)), "cv": float(np.std(vals, ddof=1)/max(np.mean(vals), 1e-15)) if len(vals)>1 else 0.0,
            "inner_calls_per_sample": inner}


def run_runtime(out):
    payload = {
        "_started": time.time(), "project": "wall_clock_audit",
        "command": f"python experiments/radar_2026_12_04.py runtime --out {out}",
        "sizes": [5,6,7,8,9,10], "batch": 64, "dtype": "float64", "threads": 1,
        "naive_repeats": 5, "robust_repeats": 80, "robust_inner_calls": 50,
        "component_inner_calls": 100, "warmup": 12, "records": [],
    }
    torch.set_num_threads(1)
    q_probe = TSPQGNN(6, D=6, k=3, num_layers=2)
    target = params(q_probe)
    controls = [(h, params(ClassicalEdgeMPNN(h))) for h in range(8, 65)]
    hidden, cp = min(controls, key=lambda z: abs(z[1]-target))
    payload["parameter_match"] = {"mp_qgnn": target, "classical": cp, "classical_hidden": hidden,
                                  "relative_difference": abs(cp-target)/target}

    for n in payload["sizes"]:
        x, _, y = random_instances(n, payload["batch"], seed=4400+n)
        torch.manual_seed(0); q = TSPQGNN(n, D=6, k=3, num_layers=2)
        torch.manual_seed(0); c = ClassicalEdgeMPNN(hidden)
        for name, model in [("mp_qgnn", q), ("classical_control", c)]:
            def forward():
                with torch.inference_mode():
                    model(x)
            def step():
                model.zero_grad(set_to_none=True)
                loss = balanced_bce(model(x), y); loss.backward()
            naive_f = timed(forward, payload["naive_repeats"])
            naive_b = timed(step, payload["naive_repeats"])
            robust_f = timed(forward, payload["robust_repeats"], payload["warmup"], payload["robust_inner_calls"])
            robust_b = timed(step, payload["robust_repeats"], payload["warmup"], payload["robust_inner_calls"])
            # Component attribution is part of the evidence-driven revision.
            def features():
                with torch.inference_mode(): model.node_embeddings(x)
            z = model.node_embeddings(x).detach()
            def head():
                with torch.inference_mode(): model.head(z)
            payload["records"].append({
                "n": n, "model": name, "parameters": params(model),
                "naive_forward": naive_f, "naive_forward_backward": naive_b,
                "robust_forward": robust_f, "robust_forward_backward": robust_b,
                "robust_feature_forward": timed(features, payload["robust_repeats"], payload["warmup"], payload["component_inner_calls"]),
                "robust_head_forward": timed(head, payload["robust_repeats"], payload["warmup"], payload["component_inner_calls"]),
            })

    ratios = {}
    max_cv = 0.0
    for stage in ["robust_forward", "robust_forward_backward"]:
        ratios[stage] = []
        for n in payload["sizes"]:
            q = next(r[stage]["median_ms"] for r in payload["records"] if r["n"] == n and r["model"] == "mp_qgnn")
            c = next(r[stage]["median_ms"] for r in payload["records"] if r["n"] == n and r["model"] == "classical_control")
            ratios[stage].append(q/c)
        max_cv = max(max_cv, max(r[stage]["cv"] for r in payload["records"]))
    fits = {}
    for model in ["mp_qgnn", "classical_control"]:
        ys = [next(r["robust_forward_backward"]["median_ms"] for r in payload["records"] if r["n"] == n and r["model"] == model) for n in payload["sizes"]]
        coef = np.polyfit(np.log(payload["sizes"][:3]), np.log(ys[:3]), 1)
        pred = float(np.exp(np.polyval(coef, np.log(payload["sizes"][-1]))))
        fits[model] = {"power_law_exponent_first_three": float(coef[0]), "predicted_heldout_ms": pred,
                       "actual_heldout_ms": ys[-1], "heldout_relative_residual": abs(pred-ys[-1])/ys[-1],
                       "heldout_size": payload["sizes"][-1]}
    stable = max_cv < .10
    extreme = sum(r > 3 or r < .5 for r in ratios["robust_forward_backward"]) >= 3
    fit_ok = fits["mp_qgnn"]["heldout_relative_residual"] < .20
    stop = max_cv > .20 or payload["parameter_match"]["relative_difference"] > .20
    payload["summary"] = {
        "ratios_mpqgnn_over_classical": ratios, "max_robust_cv": max_cv,
        "scaling_fits": fits,
        "revision": "naive single-call timing -> warm-up and repeated-call blocks after a 114% CV outlier; inference/training and component separation",
        "decision": "PASS" if stable and extreme and fit_ok else ("STOP" if stop else "PIVOT"),
    }
    payload["caveat"] = "CPU reduced-basis simulation timings do not predict QPU latency; they quantify the present repository's classical execution path and its matched classical control."
    save(out, payload)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("project", choices=["normalization", "search", "runtime"])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"normalization": run_normalization, "search": run_search, "runtime": run_runtime}[a.project](a.out)


if __name__ == "__main__":
    main()
