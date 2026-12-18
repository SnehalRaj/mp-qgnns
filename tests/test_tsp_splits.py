"""The table of the paper's TSP splits, the split generator and the Held-Karp check."""
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from mp_qgnns.configs import TSP_PROTOCOL
from mp_qgnns.data_io.tsp import (PAPER_SPLITS, check_reference_tours, coordinates_sha256,
                                  held_karp_lengths, make_coordinates, make_split, optimal_tour,
                                  sha256, split_bytes)

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "paper_results" / "tsp_decoder" / "manifests"
spec = importlib.util.spec_from_file_location("generate_tsp", ROOT / "experiments/generate_tsp.py")
generate_tsp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generate_tsp)


def run_generate(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["generate_tsp.py", *argv])
    generate_tsp.main()


def test_split_hashes_are_the_manifest_hashes():
    recorded = {}
    for path in MANIFESTS.glob("tsp*/seed*-*.json"):
        manifest = json.loads(path.read_text())
        key = (manifest["n_cities"], manifest["split"])
        recorded.setdefault(key, set()).add(manifest["split_file_sha256"])
    assert set(recorded) == {(n, split) for n in PAPER_SPLITS for split in ("val", "test")}
    for (n, split), hashes in recorded.items():
        assert hashes == {PAPER_SPLITS[n][split]["sha256"]}


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("n", sorted(PAPER_SPLITS))
def test_coordinates_are_the_paper_coordinates(n, split):
    entry = PAPER_SPLITS[n][split]
    coords = make_coordinates(n, entry["size"], TSP_PROTOCOL["split_seeds"][split])
    assert coordinates_sha256(coords) == entry["coordinates_sha256"]


def test_first_instances_do_not_depend_on_the_split_size():
    assert np.array_equal(make_coordinates(7, 40, 3)[:15], make_coordinates(7, 15, 3))


def test_split_holds_the_drawn_coordinates():
    data = make_split(5, 12, 3, "exact")
    assert np.array_equal(data["coordinates"], make_coordinates(5, 12, 3))
    assert split_bytes(data)[:2] == b"\x80\x04"   # pickle protocol 4, as the paper's files


@pytest.mark.parametrize("n", [3, 5, 7, 8])
def test_held_karp_equals_brute_force(n):
    coords = make_coordinates(n, 20, n)
    brute = np.array([optimal_tour(c.astype(np.float64))[1] for c in coords])
    assert np.allclose(held_karp_lengths(coords), brute, rtol=1e-12, atol=0)


def test_reference_check_accepts_exact_tours_and_finds_a_bad_one():
    data = make_split(6, 30, 1, "exact")
    result = check_reference_tours(data, batch=7)
    assert result["instances"] == result["lengths_agree"] == result["valid_tours"] == 30
    assert result["tours_longer_than_optimum"] == 0 and result["failed"] == []
    tours = data["optimal_tours"].copy()
    tours[4, [1, 2]] = tours[4, [2, 1]]        # swap two cities: a longer tour
    tours[9, 0] = tours[9, 1]                  # one city twice: not a tour
    lengths = data["optimal_lengths"].copy()
    lengths[17] *= 1 + 1e-4
    result = check_reference_tours({**data, "optimal_tours": tours, "optimal_lengths": lengths})
    assert result["lengths_agree"] == 29 and result["valid_tours"] == 29
    assert [f["instance"] for f in result["failed"]] == [4, 9, 17]
    assert result["failed"][2]["relative_difference"] == pytest.approx(1e-4, rel=1e-3)


def test_generate_writes_the_requested_sizes(tmp_path, monkeypatch):
    run_generate(monkeypatch, "--n-cities", "5", "--solver", "exact", "--train", "3", "--val", "2",
                 "--test", "4", "--out-dir", str(tmp_path))
    sizes = {split: len(pickle.loads((tmp_path / f"tsp5_{split}.pkl").read_bytes())["coordinates"])
             for split in ("train", "val", "test")}
    assert sizes == {"train": 3, "val": 2, "test": 4}


def test_paper_sizes_exist_only_for_the_paper_sizes_of_n(monkeypatch):
    with pytest.raises(SystemExit):
        run_generate(monkeypatch, "--paper-sizes", "--n-cities", "7")


def test_paper_sizes_rebuild_the_tsp5_val_file(tmp_path, monkeypatch, capsys):
    pytest.importorskip("elkai")
    run_generate(monkeypatch, "--paper-sizes", "--n-cities", "5", "--splits", "val",
                 "--out-dir", str(tmp_path))
    assert sha256((tmp_path / "tsp5_val.pkl").read_bytes()) == PAPER_SPLITS[5]["val"]["sha256"]
    assert "PASS: all 1 val and test files" in capsys.readouterr().out
    monkeypatch.setitem(PAPER_SPLITS[5]["val"], "sha256", "0" * 64)
    with pytest.raises(SystemExit, match="differ from the paper's files"):
        run_generate(monkeypatch, "--paper-sizes", "--n-cities", "5", "--splits", "val",
                     "--out-dir", str(tmp_path))
