"""Five-start beam search for the TSP benchmark (Supplementary Note 5).

The beam ranks partial paths by edge log-probability. Final selection includes
one closing edge and compares scores across starts. Coordinates only measure
the length of the selected tour.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

BATCH_SIZE = 128
BEAM_WIDTH = 2000
_NEG_LARGE = -1e30


def beam_candidates(edge_log_probs, beam_width, start=0):
    """Beam search from `start`, returning every final beam.

    Returns tours (B, K, n) and open-path scores (B, K) over the n-1 path edges.
    With start=0, tours[b, scores[b].argmax()] equals training.tsp.beam_search.
    """
    B, n, _ = edge_log_probs.shape
    device = edge_log_probs.device
    K = beam_width
    tours = torch.full((B, K, 1), start, dtype=torch.long, device=device)
    visited = torch.zeros((B, K, n), dtype=torch.bool, device=device)
    visited[..., start] = True
    scores = torch.full((B, K), _NEG_LARGE, device=device)
    scores[:, 0] = 0.0
    for _ in range(n - 1):
        current = tours[..., -1]
        cur_lp = edge_log_probs.gather(1, current.unsqueeze(-1).expand(B, K, n))
        cur_lp = cur_lp.masked_fill(visited, _NEG_LARGE)
        cand = scores.unsqueeze(-1) + cur_lp
        top_scores, top_idx = cand.view(B, K * n).topk(K, dim=-1)
        beam_idx = top_idx // n
        next_node = top_idx % n
        tours = tours.gather(1, beam_idx.unsqueeze(-1).expand(B, K, tours.size(-1)))
        tours = torch.cat([tours, next_node.unsqueeze(-1)], dim=-1)
        visited = visited.gather(1, beam_idx.unsqueeze(-1).expand(B, K, n))
        visited.scatter_(2, next_node.unsqueeze(-1), True)
        scores = top_scores
    return tours, scores


def closing_edge(edge_log_probs, tours):
    """log-prob of the edge last -> first for each candidate tour (B, K)."""
    B = tours.shape[0]
    b = torch.arange(B, device=tours.device).unsqueeze(-1)
    return edge_log_probs[b, tours[..., -1], tours[..., 0]]


def tour_lengths(coords, tours):
    """coords (B, n, 2), tours (B, n) -> closed tour lengths (B,)."""
    B, n = tours.shape
    tc = coords.gather(1, tours.unsqueeze(-1).expand(B, n, 2))
    return (tc - tc.roll(-1, dims=1)).norm(dim=-1).sum(dim=-1)


def valid_tours(tours):
    n = tours.shape[-1]
    return bool((tours.sort(dim=-1).values == torch.arange(n, device=tours.device)).all())


def five_starts(n: int) -> tuple[int, ...]:
    """The fixed start cities of the reported benchmark."""
    if n < 5:
        raise ValueError("The five-start benchmark requires at least five cities")
    return tuple(round(i * n / 5) for i in range(5))


def closed_cycle(log_probs: torch.Tensor, beam_width: int = BEAM_WIDTH,
                 starts=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the highest closed-tour score; ties keep the earlier start."""
    if log_probs.ndim != 3 or log_probs.shape[1] != log_probs.shape[2]:
        raise ValueError("Expected edge scores with shape [batch, cities, cities]")
    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    n = log_probs.shape[1]
    starts = five_starts(n) if starts is None else tuple(starts)
    if not starts or any(s < 0 or s >= n for s in starts):
        raise ValueError("Provide at least one valid start city")
    best_tours, best_scores = None, None
    ar = torch.arange(len(log_probs), device=log_probs.device)
    for start in starts:
        candidates, open_scores = beam_candidates(log_probs, beam_width, start)
        scores = open_scores + closing_edge(log_probs, candidates)
        k = scores.argmax(dim=-1)
        tours, score = candidates[ar, k], scores[ar, k]
        if best_tours is None:
            best_tours, best_scores = tours, score
        else:
            win = score > best_scores
            best_tours = torch.where(win[:, None], tours, best_tours)
            best_scores = torch.where(win, score, best_scores)
    if not valid_tours(best_tours):
        raise ValueError("The decoder returned an invalid tour; check the edge scores")
    return best_tours, best_scores


def batch_bounds(n: int, batch_size: int = BATCH_SIZE):
    """Consecutive, unshuffled evaluation batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return [(s, min(s + batch_size, n)) for s in range(0, n, batch_size)]


def collect_predictions(model, coords: torch.Tensor, device="cpu") -> dict:
    """Run the model in stored order, in fixed batches of 128."""
    if len(coords) == 0:
        raise ValueError("The split contains no graphs")
    model.eval()
    logits, log_probs = [], []
    with torch.no_grad():
        for start, end in batch_bounds(len(coords)):
            z = model(coords[start:end].to(device))
            logits.append(z.float().cpu().numpy())
            log_probs.append(torch.log(torch.sigmoid(z).clamp(min=1e-10)).cpu().numpy())
    return {"logits": np.concatenate(logits).astype(np.float32),
            "legacy_log_probs": np.concatenate(log_probs).astype(np.float32)}


def evaluate_predictions(log_probs, coords, lengths, *, device="cpu", chunk=64,
                         beam_width=BEAM_WIDTH) -> dict:
    """Decode cached scores. Decoder chunks do not change model batches."""
    if chunk < 1 or len(log_probs) == 0:
        raise ValueError("Provide a positive chunk size and a nonempty cache")
    if len(coords) != len(log_probs) or len(lengths) != len(log_probs):
        raise ValueError("Scores, coordinates and reference lengths must have equal counts")
    lengths = np.asarray(lengths, dtype=np.float64)
    if np.any(lengths <= 0) or not np.isfinite(lengths).all():
        raise ValueError("Reference lengths must be finite and positive")
    all_tours, all_scores, all_lengths = [], [], []
    with torch.no_grad():
        for start, end in batch_bounds(len(log_probs), chunk):
            lp = torch.as_tensor(log_probs[start:end], device=device)
            c = torch.as_tensor(coords[start:end], device=device)
            tours, scores = closed_cycle(lp, beam_width)
            all_tours.append(tours.cpu().numpy())
            all_scores.append(scores.cpu().numpy())
            all_lengths.append(tour_lengths(c, tours).cpu().numpy())
    ratios = np.concatenate(all_lengths) / lengths
    return {"tours": np.concatenate(all_tours), "scores": np.concatenate(all_scores),
            "ratios": ratios, "mean_ratio": float(ratios.mean())}


def legacy_ratios(log_probs, coords, lengths, beam_width=500, device="cpu"):
    """Cache parity against the existing single-start evaluator."""
    from mp_qgnns.training.tsp import beam_search

    ratios = []
    with torch.no_grad():
        for start, end in batch_bounds(len(coords)):
            lp = torch.as_tensor(log_probs[start:end], device=device)
            c = torch.as_tensor(coords[start:end], device=device)
            tours = beam_search(lp, beam_width)
            dist = tour_lengths(c, tours).cpu().numpy()
            ratios.extend(float(d) / float(ref) for d, ref in zip(dist, lengths[start:end]))
    return np.asarray(ratios)


def headline_tour_ratios(model, coords, lengths, beam_width=BEAM_WIDTH,
                         batch_size=BATCH_SIZE, device="cpu"):
    """The benchmark evaluator, with the fixed model batch size."""
    if batch_size != BATCH_SIZE:
        raise ValueError("The headline protocol requires ordered batches of 128")
    cache = collect_predictions(model, coords, device)
    return evaluate_predictions(cache["legacy_log_probs"], coords.cpu().numpy(), lengths,
                                device=device, beam_width=beam_width)["ratios"]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
