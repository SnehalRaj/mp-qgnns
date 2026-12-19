"""Pinned third-party files: each file is checked before it is loaded."""
import hashlib
import importlib.util
import pickle
import re
import zipfile

import numpy as np
import pytest

from mp_qgnns.data_io import qm9
from mp_qgnns.data_io.downloads import (SOURCES, HashMismatch, fetch, file_sha256, load_brec_pairs,
                                        load_skolik_instances, load_skolik_ratios)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_sources_pin_a_commit_and_a_hash():
    for name, source in SOURCES.items():
        assert re.fullmatch(r"[0-9a-f]{64}", source["sha256"]), name
        if "github" in source["url"]:
            assert re.search(r"/[0-9a-f]{40}/", source["url"]), name


def test_fetch_downloads_once(tmp_path, monkeypatch):
    remote = tmp_path / "remote.bin"
    remote.write_bytes(b"pinned")
    monkeypatch.setitem(SOURCES, "file.bin", {"url": remote.as_uri(), "sha256": sha(b"pinned")})
    path = fetch("file.bin", tmp_path / "local")
    assert path.read_bytes() == b"pinned"
    remote.unlink()
    assert fetch("file.bin", tmp_path / "local") == path


def test_fetch_removes_a_download_with_another_hash(tmp_path, monkeypatch):
    remote = tmp_path / "remote.bin"
    remote.write_bytes(b"changed upstream")
    monkeypatch.setitem(SOURCES, "file.bin", {"url": remote.as_uri(), "sha256": sha(b"pinned")})
    with pytest.raises(HashMismatch, match="not the pinned file.bin"):
        fetch("file.bin", tmp_path / "local")
    assert list((tmp_path / "local").iterdir()) == []


def test_brec_pairs_load_only_after_a_match(tmp_path, monkeypatch):
    path = tmp_path / "brec_nonGNN.npy"
    pairs = np.empty(1, dtype=object)
    pairs[0] = ("graph 0", "graph 1")
    np.save(path, pairs, allow_pickle=True)
    with pytest.raises(HashMismatch):
        load_brec_pairs(path)
    monkeypatch.setitem(SOURCES, "brec_nonGNN.npy", {"url": "", "sha256": file_sha256(path)})
    assert load_brec_pairs(path)[0] == ("graph 0", "graph 1")


def test_skolik_ratios_load_only_after_a_match(tmp_path, monkeypatch):
    name = "tsp5_eqc_validation100_10agents.pickle"
    blob = pickle.dumps([1.0, 1.5])
    (tmp_path / name).write_bytes(blob)
    monkeypatch.setitem(SOURCES, name, {"url": "", "sha256": sha(blob)})
    assert load_skolik_ratios(5, tmp_path).tolist() == [1.0, 1.5]
    (tmp_path / name).write_bytes(pickle.dumps([9.0]))
    with pytest.raises(HashMismatch):
        load_skolik_ratios(5, tmp_path)



def test_skolik_instances_load_only_after_a_match(tmp_path, monkeypatch):
    name = "tsp_5_reduced_train.pickle"
    square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5)]
    blob = pickle.dumps({"x_train": [square], "y_train": [[1, 2, 3, 4, 5, 1]]})
    (tmp_path / name).write_bytes(blob)
    monkeypatch.setitem(SOURCES, name, {"url": "", "sha256": sha(blob)})
    coords, tours = load_skolik_instances(tmp_path)
    assert coords.shape == (1, 5, 2) and tours.tolist() == [[0, 1, 2, 3, 4]]
    (tmp_path / name).write_bytes(pickle.dumps({"x_train": [], "y_train": []}))
    with pytest.raises(HashMismatch):
        load_skolik_instances(tmp_path)

def test_fetch_qm9_extracts_and_checks_the_file(tmp_path, monkeypatch):
    if importlib.util.find_spec("rdkit") is not None:
        pytest.skip("with rdkit, PyTorch Geometric reads other raw files")
    content = b"stand-in for qm9_v3.pt"
    archive = tmp_path / "remote.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("qm9_v3.pt", content)
    monkeypatch.setitem(SOURCES, "qm9_v3.zip", {"url": archive.as_uri(), "sha256": file_sha256(archive)})
    monkeypatch.setitem(SOURCES, "qm9_v3.pt", {"url": archive.as_uri(), "sha256": sha(content)})
    root = tmp_path / "QM9"
    qm9.fetch_qm9(root)
    assert sorted(p.name for p in (root / "raw").iterdir()) == ["qm9_v3.pt"]
    assert (root / "raw" / "qm9_v3.pt").read_bytes() == content
    (root / "raw" / "qm9_v3.pt").write_bytes(b"another file")
    with pytest.raises(HashMismatch):
        qm9.fetch_qm9(root)
