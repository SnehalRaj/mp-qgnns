"""TSP instances and tour utilities.

A split is a pickle with ``coordinates`` [M, n, 2] (float32), ``optimal_tours``
[M, n] and ``optimal_lengths`` [M]. ``make_split`` draws the instances one at a
time from ``numpy.random.default_rng(seed)``, so the first m instances of a split
do not depend on its size. The paper's splits were solved with LKH through the
``elkai`` package; the exact brute-force solver needs no extra package but is
practical only to about n = 9.

``PAPER_SPLITS`` gives the size and the SHA-256 hashes of the val and test files
that the paper's runs read. ``split_bytes`` gives the bytes of a split file. With
elkai 2.0.1 and numpy 2, the val and test splits of ``make_split`` at these sizes
give the paper's files byte for byte.
"""
from __future__ import annotations

import hashlib
import pickle
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

# The paper's files are pickles of protocol 4. Python 3.14 changes the default to 5.
PICKLE_PROTOCOL = 4

# The val and test files of the paper's runs. ``sha256`` is the hash of the file: the
# ``split_file_sha256`` entry of paper_results/tsp_decoder/manifests/tsp<N>/seed*-<split>.json
# (every seed of one N records the same value). ``coordinates_sha256`` is the hash of the
# float32 coordinate array of that file; it needs no LKH solve to check.
PAPER_SPLITS = {
    5: {"val": {"size": 2000,
                "sha256": "84454863d7bca607a354ff1426c600548362030829cf1a067ef9a34749b89ddf",
                "coordinates_sha256": "c4123eccfed766f26165913fb05ec0e848bde1c791e397ac40a052bbfd1c64ec"},
        "test": {"size": 10000,
                 "sha256": "a9ffa66f4a2fdde1c2af2ed592d6e297f6f0c0a442419b089cb85c4e3b917655",
                 "coordinates_sha256": "49aaa408b61239c7dc089449fe7fca39e0fae266e9a252e2e69b5cf2097a9e12"}},
    10: {"val": {"size": 2000,
                 "sha256": "305d7c3b37cdb545bb43ea174f165e2ac7a0e1861865f8f4d603935f2e724391",
                 "coordinates_sha256": "3a206784e426db0291141f3c6ef6dfffd6047c9fd44d41131bbe06f8b4b47ab3"},
         "test": {"size": 10000,
                  "sha256": "9cf4f0f3d2815abd2bb30e60247db33743544a4b8f693f3b152e12846da5d1c1",
                  "coordinates_sha256": "4bd8e9d5813a6930d39a6777c7625b043823b56f668e545145d42035d3ccd04b"}},
    20: {"val": {"size": 5000,
                 "sha256": "4117f45202beb693ada40a590c14691d702b27b81059098337f64f20de941f7c",
                 "coordinates_sha256": "023fa47e84a34d702467876d354693ab631d530d91fd97b2096888e83d4de553"},
         "test": {"size": 10000,
                  "sha256": "6755190e5cd982721e9a2aa317031ffaf9d6fd499c0d585915e008ac3af2389b",
                  "coordinates_sha256": "3e7eae58e92c27f86932cb6da7751c88ec44a2f79e6774b09ec198a25a0cea8a"}},
    30: {"val": {"size": 5000,
                 "sha256": "8a16c1ca49299f1350fe9afaf755de1f9e69c22613a0605b47df761b74eee3ad",
                 "coordinates_sha256": "9b5321d55bff2a74a0e184a225682224442b86728db610d8a8ab83f2922c48f3"},
         "test": {"size": 10000,
                  "sha256": "28307ca9b0a6b998427ba858c9bcf6a37266588c4e370db7ca73541a4ff326c6",
                  "coordinates_sha256": "29191113768eeceedac5acbfb5cb816b66dc17c9b911f124c62eb21ee4ee7284"}},
    50: {"val": {"size": 5000,
                 "sha256": "403f2c915a4c16229a3010ea53b69bd365556d2257bd8a159128f424bc2e96d3",
                 "coordinates_sha256": "3ea9ee1de51ace691114c610475ae9986df944535a1392773be33087053490e1"},
         "test": {"size": 10000,
                  "sha256": "335f7313c7242791b854b240e78dd04683c6a10f8f1545bfb074c3accd98ba70",
                  "coordinates_sha256": "0a56b7994bbbfd3c4fcf23adcc33d058c9d7203f1d2e53ebad310bf3d4d40255"}},
}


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


def held_karp_lengths(coords: np.ndarray) -> np.ndarray:
    """Exact shortest tour length of each instance in ``coords`` [B, n, 2], by Held-Karp.

    The distances are float64 Euclidean distances of the given coordinates. The table
    holds B * 2^(n-1) * (n-1) float64 values, so pass batches of about 1,000 at n = 10.
    """
    xy = np.asarray(coords, dtype=np.float64)
    b, n, _ = xy.shape
    dist = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
    m, full = n - 1, 1 << (n - 1)
    d = dist[:, 1:, 1:]
    # cost[:, s, j]: shortest path that starts at city 0, visits the cities of subset s
    # of {1, ..., n-1} (bit j stands for city j + 1) and ends at city j + 1
    cost = np.full((b, full, m), np.inf)
    for j in range(m):
        cost[:, 1 << j, j] = dist[:, 0, j + 1]
    for s in range(1, full):
        members = [j for j in range(m) if s >> j & 1]
        if len(members) < 2:
            continue
        for j in members:
            others = [k for k in members if k != j]
            cost[:, s, j] = np.min(cost[:, s ^ (1 << j), others] + d[:, others, j], axis=1)
    return np.min(cost[:, full - 1, :] + dist[:, 1:, 0], axis=1)


# A stored reference length agrees with the exact length within LENGTH_TOLERANCE (relative):
# the reference lengths are float32 sums. A stored tour is optimal if its float64 length is
# within TOUR_TOLERANCE (relative) of the exact length.
LENGTH_TOLERANCE = 1e-6
TOUR_TOLERANCE = 1e-9


def check_reference_tours(data: dict, batch: int = 1000) -> dict:
    """Compare the stored tours and reference lengths of a split with exact Held-Karp lengths.

    Returns the instance count, the number of reference lengths that agree, the largest
    relative difference, the number of valid tours (each city once), the number of stored
    tours longer than the optimum, and the instances that fail any of these tests with
    their signed relative difference (reference minus exact, over exact).
    """
    coords = np.asarray(data["coordinates"])
    tours = np.asarray(data["optimal_tours"]).astype(np.int64)
    reference = np.asarray(data["optimal_lengths"], dtype=np.float64)
    exact = np.concatenate([held_karp_lengths(coords[i:i + batch])
                            for i in range(0, len(coords), batch)])
    n = coords.shape[1]
    valid = (np.sort(tours, axis=1) == np.arange(n)).all(axis=1)
    points = np.take_along_axis(coords.astype(np.float64), np.clip(tours, 0, n - 1)[..., None], axis=1)
    tour_length = np.linalg.norm(points - np.roll(points, -1, axis=1), axis=-1).sum(axis=1)
    diff = (reference - exact) / exact
    agree = np.abs(diff) <= LENGTH_TOLERANCE
    longer = (tour_length - exact) / exact > TOUR_TOLERANCE
    failed = np.flatnonzero(~agree | ~valid | longer)
    return {"instances": len(exact),
            "lengths_agree": int(agree.sum()),
            "max_relative_difference": float(np.abs(diff).max()),
            "valid_tours": int(valid.sum()),
            "tours_longer_than_optimum": int(longer.sum()),
            "failed": [{"instance": int(i), "relative_difference": float(diff[i])} for i in failed]}


def elkai_tour(coords: np.ndarray) -> np.ndarray:
    """LKH tour on the distances scaled by 1e6 and truncated to integers."""
    import elkai

    n = len(coords)
    dist = [[int(np.linalg.norm(coords[i] - coords[j]) * 1_000_000) for j in range(n)]
            for i in range(n)]
    return np.array(elkai.solve_int_matrix(dist))


def make_coordinates(n_cities: int, n_samples: int, seed: int) -> np.ndarray:
    """The coordinates of ``make_split``: one float32 [n, 2] draw per instance, uniform in the unit square."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.random((n_cities, 2)).astype(np.float32) for _ in range(n_samples)])


def make_split(n_cities: int, n_samples: int, seed: int, solver: str = "elkai") -> dict:
    """Random instances in the unit square with their optimal tours, as the paper's generator."""
    coords = make_coordinates(n_cities, n_samples, seed)
    tours, lengths = [], []
    for c in coords:
        tour = elkai_tour(c) if solver == "elkai" else optimal_tour(c)[0]
        tours.append(tour.astype(np.int32))
        # summed one edge at a time in float32, as the paper's generator did
        lengths.append(float(sum(np.linalg.norm(c[tour[i]] - c[tour[(i + 1) % n_cities]])
                                 for i in range(n_cities))))
    return {"coordinates": coords, "optimal_tours": np.stack(tours),
            "optimal_lengths": np.array(lengths)}


def split_bytes(data: dict) -> bytes:
    """The bytes of a split file, as ``experiments/generate_tsp.py`` writes it.

    numpy 2 pickles arrays through ``numpy._core``, as the paper's files do; numpy 1
    gives other bytes and so another file hash.
    """
    return pickle.dumps(data, protocol=PICKLE_PROTOCOL)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def coordinates_sha256(coords: np.ndarray) -> str:
    """SHA-256 of a coordinate array as little-endian float32 in C order."""
    return sha256(np.ascontiguousarray(coords, dtype="<f4").tobytes())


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
