"""Paths, colours and the command line shared by the figure scripts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "paper_results" / "figures"
OUT = ROOT / "results" / "figures"

INK = "#3c3c46"
GREY = "#8c8c96"
BLUE = "#3c6ea0"
RED = "#cc4444"
GREEN = "#4b875f"
ORANGE = "#da913c"
PURPLE = "#8c64aa"

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.alpha": 0.25,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200,
})


def parser(doc: str, default_records: Path) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc.split("\n")[0])
    ap.add_argument("--records", type=Path, default=default_records,
                    help=f"folder with the input records (default: {default_records.relative_to(ROOT)})")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default: results/figures)")
    return ap


def load(folder: Path, name: str) -> dict:
    return json.loads((Path(folder) / name).read_text())


def save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(pdf.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {pdf}")
    return pdf
