"""Gradient variance of the TSP model (Fig. 4, Supplementary Note 6).

``gradient_variance`` is the protocol of Fig. 4a, Supplementary Fig. 1 and
Supplementary Table 8 (the producer's run_trainability_extended.py). The
variance is taken over random initialisations, for one fixed instance.

``batch_variance`` and ``transfer_weights`` serve Fig. 4b and Supplementary
Figs. 2-4 (the producer's run_dense_transfer.py). There the variance is taken
over 32-instance mini-batches of the training loss, at one set of weights.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from .configs import TRAINABILITY_CONFIG
from .models.tsp import D, build_tsp_model
from .training.tsp import balanced_bce, make_loader

QUANTUM = ("trainable_layers", "final_pyramid")
# Parameter groups of the Fig. 4b records, first match wins; the rest is "other"
# (the embedding batch norm and the scaling). "readout" also matches the layer norm.
GROUPS = (("final_pyramid.angles_a", "pyramid_a"), ("final_pyramid.angles_b", "pyramid_b"),
          ("final_pyramid.angles_c", "pyramid_c"), ("trainable_layers", "trainable_layers"),
          ("embed_layer", "embedding"), ("readout", "readout"), ("adjacency", "adjacency"))


def gradient_variance(N: int, D: int, k: int, n_inits: int = 200, seed_base: int = 0,
                      input_seed: int = 42, progress=None, **options) -> dict:
    """Variance over initialisations of the gradient of the mean edge logit.

    One instance is drawn from a generator seeded with ``input_seed``.
    Initialisation i seeds torch with ``seed_base + i`` and builds the model of
    configs.TRAINABILITY_CONFIG at (D, k). The cost is the mean of the [N, N]
    logits, diagonal included. Each quantum parameter tensor (the compound
    layers and the final pyramid's three angle groups) gets the mean over its
    entries of the variance over initialisations. ``quantum_mean_var`` is the
    plain mean over those seven tensors, not weighted by their sizes. Keyword
    ``options`` are added to the model configuration (``ansatz="ehrlich"`` for
    Supplementary Table 12).
    """
    coords = torch.rand(1, N, 2, generator=torch.Generator().manual_seed(input_seed))
    grads = defaultdict(list)
    for i in range(n_inits):
        torch.manual_seed(seed_base + i)
        model = build_tsp_model(N, {**TRAINABILITY_CONFIG, "D": D, "k": k, **options}).eval()
        model(coords).mean().backward()
        for name, p in model.named_parameters():
            if name.startswith(QUANTUM):
                grads[name].append(p.grad.detach().flatten().clone())
        if progress is not None:
            progress(i + 1, n_inits)
    per_param = {name: torch.stack(g).var(dim=0).mean().item() for name, g in grads.items()}
    v = list(per_param.values())
    n_quantum = sum(p.numel() for name, p in model.named_parameters() if name.startswith(QUANTUM))
    return {"N": N, "D": D, "k": k, "NpD": N + D, "n_inits": n_inits,
            "n_quantum_params": n_quantum,
            "n_classical_params": sum(p.numel() for p in model.parameters()) - n_quantum,
            "quantum_mean_var": float(np.mean(v)), "quantum_median_var": float(np.median(v)),
            "quantum_min_var": float(np.min(v)), "quantum_max_var": float(np.max(v)),
            "per_param_var": per_param}


def parameter_group(name: str) -> str:
    return next((group for key, group in GROUPS if key in name), "other")


def batch_variance(model, coords, heatmaps, n_batches: int = 50, batch_size: int = 32) -> dict:
    """Per-group statistics of the variance over mini-batches of the balanced-BCE gradient.

    The model stays in training mode (batch statistics). The loader shuffles
    with the global RNG and stops after ``n_batches`` batches or one pass.
    Each group gets the mean, median, max and smallest positive per-parameter
    variance and the gradient norms; ``_global`` pools every parameter.
    """
    model.train()
    names = defaultdict(list)
    for name, p in model.named_parameters():
        names[parameter_group(name)].append(name)
    params = dict(model.named_parameters())
    grads, losses = defaultdict(list), []
    loader = make_loader(coords, heatmaps, batch_size, shuffle=True)
    for i, (c, t) in enumerate(loader):
        if i >= min(n_batches, len(loader)):
            break
        model.zero_grad()
        loss = balanced_bce(model(c), t)
        loss.backward()
        losses.append(loss.item())
        for group, members in names.items():
            g = [params[m].grad.detach().flatten().clone() for m in members
                 if params[m].grad is not None]
            if g:
                grads[group].append(torch.cat(g))

    stats, pooled = {}, []
    for group in names:
        if not grads[group]:
            stats[group] = {"var_mean": 0.0, "n_params": 0, "n_batches": 0}
            continue
        stacked = torch.stack(grads[group])
        var, mean = stacked.var(dim=0), stacked.mean(dim=0)
        norms = stacked.norm(dim=1)
        stats[group] = {
            "var_mean": var.mean().item(), "var_median": var.median().item(),
            "var_max": var.max().item(),
            "var_min": var[var > 0].min().item() if (var > 0).any() else 0.0,
            "grad_mean_norm": mean.norm().item(), "grad_norm_mean": norms.mean().item(),
            "grad_norm_max": norms.max().item(), "mean_loss": float(np.mean(losses)),
            "n_params": stacked.shape[1], "n_batches": stacked.shape[0],
            "param_names": names[group],
            "top5_var": var.topk(min(5, len(var))).values.tolist(),
        }
        pooled.append(var)
    var = torch.cat(pooled)
    stats["_global"] = {"var_max": var.max().item(),
                        "var_min": var[var > 0].min().item() if (var > 0).any() else 0.0,
                        "var_mean": var.mean().item(), "var_median": var.median().item(),
                        "n_total_params": len(var), "top5_var": var.topk(min(5, len(var))).values.tolist()}
    return stats


def a_gates(n_cities: int) -> list[tuple[int, int]]:
    """(wire, pyramid row) of each city-city gate of the final pyramid, in gate order."""
    return [(p, top) for top in range(1, n_cities + D) for p in range(top - 1, -1, -1)
            if p + 1 < n_cities]


def transfer_weights(source: dict, model, source_n: int) -> None:
    """Load a state_dict trained at ``source_n`` cities into a larger model.

    Every tensor of matching name and shape is copied. A city-city gate of the
    final pyramid keeps its angle if the same gate (wire and pyramid row) exists
    at ``source_n``; the new gates start at zero, the identity.
    """
    state = model.state_dict()
    index = {g: i for i, g in enumerate(a_gates(model.n_cities))}
    for key in state:
        if key == "final_pyramid.angles_a":
            angles = torch.zeros_like(state[key])
            for i, g in enumerate(a_gates(source_n)):
                angles[index[g]] = source[key][i]
            state[key] = angles
        elif key in source and source[key].shape == state[key].shape:
            state[key] = source[key].clone()
    model.load_state_dict(state)
