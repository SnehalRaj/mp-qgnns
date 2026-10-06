"""TSP instances and tour utilities.

A split is a pickle with ``coordinates`` [M, n, 2] (float32), ``optimal_tours``
[M, n] and ``optimal_lengths`` [M]. ``make_split`` draws the instances one at a
time from ``numpy.random.default_rng(seed)``, so the first m instances of a split
do not depend on its size. The paper's splits were solved with LKH through the
``elkai`` package; the exact brute-force solver needs no extra package but is
practical only to about n = 9.
"""
from __future__ import annotations

import pickle
from itertools import permutations
from pathlib import Path

import numpy as np
import torch


def tour_length(coords: np.ndarray, tour: np.ndarray) -> float:
    pts = coords[tour]
    return float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).sum())


def optimal_tour(coords: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact shortest tour by brute force (fix city 0; n <= 9)."""
    n = len(coords)
    best, best_len = None, np.inf
    for rest in permutations(range(1, n)):
        tour = np.array((0,) + rest)
        length = tour_length(coords, tour)
        if length < best_len:
            best, best_len = tour, length
    return best, best_len


def elkai_tour(coords: np.ndarray) -> np.ndarray:
    """LKH tour on the distances scaled by 1e6 and truncated to integers."""
    import elkai

    n = len(coords)
    dist = [[int(np.linalg.norm(coords[i] - coords[j]) * 1_000_000) for j in range(n)]
            for i in range(n)]
    return np.array(elkai.solve_int_matrix(dist))


def make_split(n_cities: int, n_samples: int, seed: int, solver: str = "elkai") -> dict:
    """Random instances in the unit square with their optimal tours, as the paper's generator."""
    rng = np.random.default_rng(seed)
    coords, tours, lengths = [], [], []
    for _ in range(n_samples):
        c = rng.random((n_cities, 2)).astype(np.float32)
        tour = elkai_tour(c) if solver == "elkai" else optimal_tour(c)[0]
        coords.append(c)
        tours.append(tour.astype(np.int32))
        # summed one edge at a time in float32, as the paper's generator did
        lengths.append(float(sum(np.linalg.norm(c[tour[i]] - c[tour[(i + 1) % n_cities]])
                                 for i in range(n_cities))))
    return {"coordinates": np.stack(coords), "optimal_tours": np.stack(tours),
            "optimal_lengths": np.array(lengths)}


def tour_heatmap(tour: np.ndarray, n: int) -> torch.Tensor:
    """Symmetric 0/1 edge matrix of the tour."""
    h = torch.zeros(n, n)
    for i in range(n):
        u, v = int(tour[i]), int(tour[(i + 1) % n])
        h[u, v] = h[v, u] = 1.0
    return h


def load_split(path: str | Path, limit: int | None = None):
    """First ``limit`` instances of a split: (coords float32 [M, n, 2], heatmaps [M, n, n], lengths [M])."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    m = limit or len(data["coordinates"])
    coords = torch.tensor(data["coordinates"][:m], dtype=torch.float32)
    n = coords.shape[1]
    heatmaps = torch.stack([tour_heatmap(t, n) for t in data["optimal_tours"][:m]])
    return coords, heatmaps, np.asarray(data["optimal_lengths"][:m])
