"""The figure scripts in figures/ draw every figure from the paper's records."""
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script, args, outputs", [
    ("plot_fig2", [], ["fig2"]),
    ("plot_fig3", [], ["fig3"]),
    ("plot_fig3", ["--all-epochs"], ["fig3_all_epochs"]),
    ("plot_fig4", [], ["fig4"]),
    ("plot_fig4", ["--estimator-labels"], ["fig4_estimator_labels"]),
    ("plot_supp_fig1", [], ["supp_fig1"]),
    ("plot_supp_fig2", [], ["supp_fig2_mean", "supp_fig2_max"]),
    ("plot_supp_fig3", [], ["supp_fig3"]),
    ("plot_supp_fig4", [], ["supp_fig4"]),
    ("plot_supp_fig5", [], ["supp_fig5"]),
])
def test_figure_scripts(script, args, outputs, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(str(ROOT / "figures"))
    monkeypatch.setattr(sys, "argv", [script, "--out", str(tmp_path), *args])
    runpy.run_path(str(ROOT / "figures" / f"{script}.py"), run_name="__main__")
    for name in outputs:
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
        assert (tmp_path / f"{name}.png").stat().st_size > 0
