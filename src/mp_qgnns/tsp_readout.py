"""Task-level readout of the trained TSP model (Supplementary Table 10).

The features are read from the sector state after the final pyramid
(``TSPQGNN.final_state``) and fed to a fresh classical head:

  amplitude     the city's C(D, k) amplitudes, normalised (the model's own features).
  node_zz       <Z_i Z_j> on the city wires over the whole sector state; city i
                gets row i of the n x n matrix, zero on the diagonal.
  embedding_zz  <Z_p> and <Z_p Z_q> (p < q) of the city's embedding block.
  rdm           the D x D one-body matrix of the city's embedding block.

Two conventions follow the run behind the table. Post-quantum scaling leaves the
state unnormalised, and ``node_zz`` uses it as it is. ``embedding_zz`` and
``rdm`` read the block, stored in Ehrlich order, as if it were in increasing
integer order (``readout.hw_basis``). No relabelling of the modes maps one order
to the other, so these are the Z correlators and the 1-RDM of a reordered state.
``physical=True`` puts the block in increasing integer order first (mode p =
qubit p) and gives the true ones.

Finite-shot features add Gaussian noise with the estimator variance: (1 - c^2) /
shots for a correlator c, (D // 2 + 1) / shots per 1-RDM entry for the
Hartree-Fock measurement, (2D - 1) / shots for matchgate shadows. No measurement
is simulated.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .models.tsp import ehrlich_basis
from .readout import OneRDM, hw_basis
from .training.tsp import balanced_bce, beam_search


def sector_states(model, coords: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Sector states [M, dim] in evaluation mode, in batches of ``batch_size`` (the batch norms see them).

    The batches come from a DataLoader, which draws one seed from the global RNG.
    """
    model.eval()
    with torch.no_grad():
        return torch.cat([model.final_state(c) for c, in DataLoader(TensorDataset(coords), batch_size)])


def features(model, psi: torch.Tensor, physical: bool = False) -> dict:
    """The four feature sets [M, n, d] of sector states ``psi`` [M, dim]."""
    fp, n, D, k = model.final_pyramid, model.n_cities, model.D, model.k
    blocks = psi[:, fp.block.view(-1)].view(len(psi), *fp.block.shape)
    out = {"amplitude": blocks / (blocks.norm(dim=-1, keepdim=True) + 1e-10)}

    wires = n + D
    bits = [((fp.basis >> (wires - 1 - c)) & 1) for c in range(n)]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    parity = torch.stack([1.0 - 2.0 * ((bits[i] + bits[j]) % 2).to(psi.dtype) for i, j in pairs], dim=1)
    zz = psi ** 2 @ parity
    out["node_zz"] = psi.new_zeros(len(psi), n, n)
    for p, (i, j) in enumerate(pairs):
        out["node_zz"][:, i, j] = out["node_zz"][:, j, i] = zz[:, p]

    if physical:
        index = {int(e[::-1], 2): g for g, e in enumerate(ehrlich_basis(D, k))}
        blocks = blocks[..., [index[b] for b in hw_basis(D, k)]]
    phi = blocks / torch.sqrt((blocks ** 2).sum(dim=-1, keepdim=True) + 1e-12)
    probs = phi ** 2
    signs = 1.0 - 2.0 * torch.tensor([[(b >> p) & 1 for b in hw_basis(D, k)] for p in range(D)],
                                     dtype=psi.dtype)
    out["embedding_zz"] = torch.stack([
        torch.cat([pc @ signs.T] + [(pc @ (signs[p] * signs[q])).unsqueeze(-1)
                                    for p in range(D) for q in range(p + 1, D)], dim=-1)
        for pc in (probs[:, c].contiguous() for c in range(n))], dim=1)
    out["rdm"] = one_rdm(phi, D, k).flatten(-2)
    return out


def one_rdm(phi: torch.Tensor, D: int, k: int) -> torch.Tensor:
    """``readout.OneRDM`` in torch, entry by entry: [..., C(D, k)] -> [..., D, D]."""
    rdm = OneRDM(D, k)
    gamma = phi.new_zeros(*phi.shape[:-1], D, D)
    for i in range(D):
        gamma[..., i, i] = (phi[..., np.flatnonzero(rdm.occupation[:, i])] ** 2).sum(dim=-1)
    for i in range(D):
        for j in range(D):
            sel = (rdm._rows == i) & (rdm._cols == j)
            if i != j and sel.any():
                sign = torch.tensor(rdm._sign[sel], dtype=phi.dtype)
                gamma[..., i, j] = (sign * phi[..., rdm._tgt[sel]] * phi[..., rdm._src[sel]]).sum(dim=-1)
    return gamma


def shot_noise(kind: str, x: torch.Tensor, shots: int, D: int) -> torch.Tensor:
    """Gaussian shot noise for a feature set: "correlator", "hf" or "shadow"."""
    if kind == "correlator":
        c = x.clamp(-1 + 1e-6, 1 - 1e-6)
        return (x + torch.randn_like(x) * torch.sqrt((1 - c ** 2) / shots)).clamp(-1, 1)
    var = {"hf": D // 2 + 1, "shadow": 2 * D - 1}[kind] / shots
    return x + torch.randn_like(x) * np.sqrt(var)


class FeatureHead(nn.Module):
    """Edge logits from ordered city pairs [a, b, a - b, a * b], diagonal set to -1e9."""

    def __init__(self, feature_dim: int, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4 * feature_dim, hidden), nn.BatchNorm1d(hidden),
                                 nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        B, n, _ = f.shape
        fi, fj = f.unsqueeze(2).expand(-1, -1, n, -1), f.unsqueeze(1).expand(-1, n, -1, -1)
        logits = self.mlp(torch.cat([fi, fj, fi - fj, fi * fj], dim=-1).reshape(B * n * n, -1))
        diag = torch.eye(n, dtype=torch.bool, device=f.device).unsqueeze(0)
        return logits.reshape(B, n, n).masked_fill(diag, -1e9)


def matched_hidden(feature_dim: int, n_params: int) -> int:
    """Hidden width whose head has the parameter count closest to ``n_params``."""
    return max(round((n_params - 1) / (4 * feature_dim + 4)), 1)


def train_head(head, f, targets, cfg: dict) -> float:
    """Adam with cosine annealing; keeps the epoch of lowest mean training loss (there is no validation)."""
    opt = torch.optim.Adam(head.parameters(), lr=cfg["head_lr"], weight_decay=cfg["head_weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["head_epochs"], eta_min=cfg["eta_min"])
    bs, steps = cfg["head_batch_size"], -(-len(f) // cfg["head_batch_size"])
    best, best_state = float("inf"), None
    for _ in range(cfg["head_epochs"]):
        head.train()
        perm, total = torch.randperm(len(f)), 0.0
        for b in range(steps):
            idx = perm[b * bs:(b + 1) * bs]
            opt.zero_grad()
            loss = balanced_bce(head(f[idx]), targets[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=cfg["grad_clip"])
            opt.step()
            total += loss.item()
        sched.step()
        if total / steps < best:
            best, best_state = total / steps, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return best


def evaluate_head(head, f, targets, coords, lengths, beam_width: int) -> tuple[float, float, float]:
    """Test BCE over the whole split, and the mean and s.d. of the tour ratio."""
    head.eval()
    with torch.no_grad():
        logits = head(f)
        bce = balanced_bce(logits, targets).item()
        tours = beam_search(torch.log(torch.sigmoid(logits).clamp(min=1e-10)), beam_width)
    pts = coords.gather(1, tours.unsqueeze(-1).expand(*tours.shape, 2)).numpy()
    ratios = np.linalg.norm(pts - np.roll(pts, -1, axis=1), axis=-1).sum(axis=1) / np.asarray(lengths)
    return bce, float(ratios.mean()), float(ratios.std())


NOISE = {"node_zz": "correlator", "shadow": "shadow", "hf": "hf", "embedding_zz": "correlator"}


def compare_readouts(train: dict, test: dict, train_targets, test_targets, test_coords, test_lengths,
                     cfg: dict, D: int, log=print) -> dict:
    """Fit one head per feature set and sweep the shot budget, in the producer's order.

    The heads draw their weights, shuffles and noise from the global RNG, so the
    caller's seed and this order fix every number. The amplitude head sets the
    parameter budget; the other heads get the matched width. The shadow and HF
    rows share the 1-RDM head and differ only in the noise.
    """
    widths = {"amplitude": cfg["head_hidden"]}
    heads = {"amplitude": FeatureHead(train["amplitude"].shape[-1], cfg["head_hidden"])}
    budget = sum(p.numel() for p in heads["amplitude"].parameters())
    for name in ("node_zz", "rdm", "embedding_zz"):
        widths[name] = matched_hidden(train[name].shape[-1], budget)
        heads[name] = FeatureHead(train[name].shape[-1], widths[name])

    out = {}
    for name in ("amplitude", "node_zz", "embedding_zz", "rdm"):
        train_head(heads[name], train[name], train_targets, cfg)
        bce, tour, std = evaluate_head(heads[name], test[name], test_targets, test_coords, test_lengths,
                                       cfg["beam_width"])
        out[name] = {"bce": bce, "tour_ratio": tour, "tour_std": std, "feature_dim": train[name].shape[-1],
                     "head_params": sum(p.numel() for p in heads[name].parameters()), "hidden": widths[name]}
        log(f"  {name:>13}: BCE {bce:.4f}  tour {tour:.4f} +/- {std:.4f}  ({out[name]['head_params']} params)")
    rdm = out.pop("rdm")
    out["shadow"], out["hf"] = rdm, dict(rdm)

    for name, kind in NOISE.items():
        feature = "rdm" if name in ("shadow", "hf") else name
        head = heads[feature]
        out[name]["shots"] = {}
        for shots in cfg["shots"]:
            runs = [evaluate_head(head, shot_noise(kind, test[feature].clone(), shots, D), test_targets,
                                  test_coords, test_lengths, cfg["beam_width"])
                    for _ in range(cfg["noise_trials"])]
            bces, tours = [r[0] for r in runs], [r[1] for r in runs]
            out[name]["shots"][shots] = {"bce_mean": float(np.mean(bces)), "bce_std": float(np.std(bces)),
                                         "tour_ratio_mean": float(np.mean(tours)),
                                         "tour_ratio_std": float(np.std(tours))}
        log(f"  {name:>13}: " + "  ".join(f"{s}: {v['bce_mean']:.3f}/{v['tour_ratio_mean']:.3f}"
                                         for s, v in out[name]["shots"].items()))
    return out
