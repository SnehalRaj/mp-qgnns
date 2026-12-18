"""The table records of paper_results/tables and the shared run helpers."""
import importlib.util
from pathlib import Path

import pytest

from mp_qgnns.training.runs import record_name, seed_sd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("summarise_records", ROOT / "experiments/summarise_records.py")
records = importlib.util.module_from_spec(spec)
spec.loader.exec_module(records)


def test_hashes_match():
    assert records.check_hashes() == []


@pytest.mark.parametrize("rid", records.record_ids())
def test_every_printed_value_agrees_with_its_record(rid, capsys):
    rec = records.load_record(rid)
    results = records.summarise(rec)
    assert [r for r in results if r[2] is False] == []


@pytest.mark.parametrize("rid", records.record_ids())
def test_every_value_names_its_source(rid):
    rec = records.load_record(rid)
    for row in rec["rows"]:
        for name, cell in row["cells"].items():
            has_value = "per_seed" in cell or cell.get("value") is not None
            if has_value:
                assert cell["source"] == "analytic" or cell["source"] in rec["sources"] \
                    or cell["source"].startswith("fixed"), (rid, row["label"], name)
            elif not cell.get("derived"):
                assert cell.get("gap") or cell.get("note") or cell.get("source") == "analytic", \
                    (rid, row["label"], name)
    for src in rec["sources"].values():
        assert len(src["sha256"]) == 64 and src["path"]


def test_every_supplementary_table_has_a_record():
    ids = records.record_ids()
    assert sorted(int(i.split("_")[2]) for i in ids if i.startswith("supp_table_")) == list(range(1, 15))


def test_paper_stats_use_the_stated_divisor():
    s = records.paper_stats("supp_table_01_equivariance", "n_train = 500", "Equivariant BCE")
    assert s["ddof"] == 1 and s["n"] == 3
    assert s["mean"] == pytest.approx(0.36408, abs=1e-5) and s["sd"] == pytest.approx(0.00426, abs=1e-5)
    s = records.paper_stats("supp_table_12_gate_ablation", "Nearest-neighbour pyramid", "Test BCE")
    assert s["ddof"] == 0 and s["sd"] == pytest.approx(0.00673, abs=1e-5)


@pytest.mark.parametrize("paper,values,expected", [
    ("0.364 ± 0.004", [0.36408, 0.00426], True),
    ("0.364 ± 0.004", [0.3646, 0.00426], False),
    ("7.47e-4", [7.4657e-4], True),
    ("7.47e-4", [7.4757e-4], False),
    ("5,813", [5813], True),
    ("31.9%", [31.885], True),
    ("~316", [315.7], True),
    ("<1", [0.9], True),
    ("order 1e-3", [7.6e-4], True),
    ("O(D^2/eps^2)", [], None),
])
def test_agrees(paper, values, expected):
    assert records.agrees(paper, values) is expected


def test_seed_sd_divisor_and_single_seed():
    assert seed_sd([1.0, 3.0], 1) == pytest.approx(2 ** 0.5)
    assert seed_sd([1.0, 3.0], 0) == pytest.approx(1.0)
    assert seed_sd([2.0], 1) == 0.0 and seed_sd([2.0], 0) == 0.0


def test_record_name_never_replaces_a_full_record(tmp_path):
    assert record_name(tmp_path, "x", partial=False) == "x"
    assert record_name(tmp_path, "x", partial=True).startswith("x-")
    (tmp_path / "x.json").write_text("{}")
    assert record_name(tmp_path, "x", partial=False).startswith("x-")
    assert record_name(tmp_path, "x", partial=True, resume=True) == "x"
    assert record_name(tmp_path, "x", partial=True, overwrite=True) == "x"
