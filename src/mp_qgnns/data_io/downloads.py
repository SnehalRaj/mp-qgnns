"""Third-party files, pinned by URL and SHA-256.

The BREC pairs, the Skolik et al. validation results and TSP-5 instances and PyTorch
Geometric's QM9 file are pickles, and loading a pickle can run code. Each file is checked against the
SHA-256 below before any code reads it. The GitHub URLs name a commit, so they do not
change when the upstream branch moves. The QM9 URL names no version; its hash pins it.

The hashes are those of downloads made on 18 and 19 December 2026. The BREC and Skolik et al.
files equal the copies that the authors' research code read.
"""
from __future__ import annotations

import hashlib
import io
import pickle
import urllib.request
from pathlib import Path

import numpy as np

_BREC = "https://raw.githubusercontent.com/GraphPKU/BREC/d09e8c349a8bbc0882d2932f7b37b2726f576ce9"
_SKOLIK_REPO = ("https://raw.githubusercontent.com/askolik/eqc_for_nco/"
                "0b4573260e269721ffbd9771cba952bec7f9af68/data")
_SKOLIK = f"{_SKOLIK_REPO}/validation_performance"

SOURCES = {
    "tsp_5_reduced_train.pickle": {
        "url": f"{_SKOLIK_REPO}/tsp/tsp_5_train/tsp_5_reduced_train.pickle",
        "sha256": "fe447d5826c16ec370e4fede75347db0f81b4cbd2759ffcb6ca0e5d8a586b237"},
    "brec_nonGNN.npy": {
        "url": f"{_BREC}/Non-GNNs/brec_nonGNN.npy",
        "sha256": "f552abf6460408144a537d069c6c44ae9e0005959a93ffd255d375783dc1e208"},
    "tsp5_eqc_validation100_10agents.pickle": {
        "url": f"{_SKOLIK}/tsp5_eqc_validation100_10agents.pickle",
        "sha256": "2cdf37ce9a741a4aa6902e30462ee24796e2a2c77f38bb28cc0d6fb7ab3bc98f"},
    "tsp10_eqc_validation100_10agents.pickle": {
        "url": f"{_SKOLIK}/tsp10_eqc_validation100_10agents.pickle",
        "sha256": "606f9f69227827be0b5e7814a68b164b0e09cb1e1ffa39c5c8c74470a520d57a"},
    "tsp20_eqc_validation100_10agents.pickle": {
        "url": f"{_SKOLIK}/tsp20_eqc_validation100_10agents.pickle",
        "sha256": "5667c87c490a2d79167f84230a94bcd037282c8c57abb9ccbb0ec2a30bbc7888"},
    # PyTorch Geometric's pre-processed QM9, read by torch_geometric.datasets.QM9 when
    # rdkit is not installed. The zip holds the one file qm9_v3.pt.
    "qm9_v3.zip": {
        "url": "https://data.pyg.org/datasets/qm9_v3.zip",
        "sha256": "21feb47bd6bd8fb4afb8644a354a983f5c4ed25a0cdc79781da2f82c7026bc07"},
    "qm9_v3.pt": {
        "url": "https://data.pyg.org/datasets/qm9_v3.zip",
        "sha256": "90052e9288b669cc41ecf4899b28ff99e1082e47f2c05eccfb1899572524d721"},
}


class HashMismatch(RuntimeError):
    """A file differs from the pinned file."""


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _compare(path: Path, name: str, found: str) -> None:
    expected = SOURCES[name]["sha256"]
    if found != expected:
        raise HashMismatch(
            f"{path} is not the pinned {name}: its SHA-256 is {found}, the pinned file has "
            f"{expected} ({SOURCES[name]['url']}). The file was not loaded. Delete it and "
            f"download it again, or check where it came from.")


def check_sha256(path: str | Path, name: str) -> Path:
    """Return ``path`` if its SHA-256 equals the pinned hash of ``name``; raise HashMismatch if not."""
    path = Path(path)
    _compare(path, name, file_sha256(path))
    return path


def read_verified(path: str | Path, name: str) -> bytes:
    """The bytes of ``path``, read once and checked against the pinned hash of ``name``."""
    path = Path(path)
    data = path.read_bytes()
    _compare(path, name, hashlib.sha256(data).hexdigest())
    return data


def fetch(name: str, folder: str | Path) -> Path:
    """Download ``name`` into ``folder`` once and return its path, after the hash check."""
    path = Path(folder) / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(SOURCES[name]["url"], part)
        try:
            check_sha256(part, name)
        except HashMismatch:
            part.unlink()
            raise
        part.rename(path)
    return check_sha256(path, name)


def load_brec_pairs(path: str | Path) -> np.ndarray:
    """The pairs of BREC's ``Non-GNNs/brec_nonGNN.npy`` (networkx graphs), after the hash check."""
    return np.load(io.BytesIO(read_verified(path, "brec_nonGNN.npy")), allow_pickle=True)


def load_skolik_ratios(n_cities: int, folder: str | Path) -> np.ndarray:
    """The 1,000 tour ratios that Skolik et al. published for TSP-``n_cities`` (5, 10 or 20).

    The file is downloaded into ``folder`` once and checked before it is unpickled.
    """
    name = f"tsp{n_cities}_eqc_validation100_10agents.pickle"
    path = fetch(name, folder)
    return np.asarray(pickle.loads(read_verified(path, name)), dtype=float)


def load_skolik_instances(folder: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The 1,000 TSP-5 instances that Skolik et al. publish, with their tours.

    Returns coordinates [1000, 5, 2] (float64, unit square) and tours [1000, 5]
    (0-indexed, the closing city dropped). The file is downloaded into ``folder``
    once and checked before it is unpickled.
    """
    name = "tsp_5_reduced_train.pickle"
    path = fetch(name, folder)
    data = pickle.loads(read_verified(path, name))
    coords = np.asarray(data["x_train"], dtype=np.float64)
    tours = np.asarray([[int(c) - 1 for c in t[:-1]] for t in data["y_train"]], dtype=np.int64)
    return coords, tours
