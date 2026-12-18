"""Supplementary Fig. 5: Frobenius error of the estimated 1-RDM against the shot budget.

    python figures/plot_supp_fig5.py
    python figures/plot_supp_fig5.py --records results   # from your own run_readout.py record

Reads readout.json (run_readout.py; the paper's record is in
paper_results/figures/supp_fig5/). Z+ZZ and amplitude are sampled on 60
Haar-random states per (D, k): lines are means, bands +/- one SD. The HF and
shadow lines are analytic: sqrt(D(D+1)/2 v / N_shots) with v = floor(D/2) + 1
(HF) and v = 2D - 1 (shadow). The dashed line is the norm of the off-diagonal
part of the 1-RDM. The script prints where each analytic line falls below that
floor, and the floor itself, next to the paper's values. Writes supp_fig5.pdf and
supp_fig5.png.
"""
import numpy as np

from figstyle import BLUE, GREEN, RED, SHIPPED, load, parser, plt, save

OCHRE = "#c88c32"
PAPER_FLOOR = ("0.62", "0.48", "0.31")
PAPER_CROSSING = {"hf": ("2.2e2", "8.0e2", "3.3e3"), "shadow": ("6.0e2", "2.4e3", "1.1e4")}


def variances(D):
    return {"hf": D // 2 + 1, "shadow": 2 * D - 1}


def crossing(D, floor, v):
    """Shot budget where sqrt(D(D+1)/2 v / N) equals the floor."""
    return D * (D + 1) / 2 * v / floor ** 2


def main():
    args = parser(__doc__, SHIPPED / "supp_fig5").parse_args()
    records = load(args.records, "readout.json")["records"]
    pairs = sorted({(r["D"], r["k"]) for r in records})
    fig, axes = plt.subplots(1, len(pairs), figsize=(7.0, 3.0), gridspec_kw={"wspace": 0.38})
    print(f"{'D':>3} {'k':>2} {'floor':>7} {'(paper)':>8} {'amp at max shots':>17} {'HF crossing':>12} {'(paper)':>8} "
          f"{'shadow crossing':>16} {'(paper)':>8}")
    for i, (ax, (D, k)) in enumerate(zip(axes, pairs)):
        cells = sorted((r for r in records if (r["D"], r["k"]) == (D, k)), key=lambda r: r["n_shots"])
        shots = np.array([r["n_shots"] for r in cells])
        for key, colour, marker, label in (("amplitude", OCHRE, "s", "Amplitude"),
                                           ("emb_zz", BLUE, "o", "Embedding $Z+ZZ$")):
            mean = np.array([r[f"{key}_mean"] for r in cells])
            sd = np.array([r[f"{key}_std"] for r in cells])
            ax.semilogx(shots, mean, marker + "-", color=colour, lw=1.4, ms=4, label=label)
            ax.fill_between(shots, mean - sd, mean + sd, color=colour, alpha=0.15, lw=0)
        grid = np.geomspace(shots.min(), shots.max(), 80)
        for key, colour, label in (("hf", GREEN, "Deterministic HF (analytic)"),
                                   ("shadow", RED, "Matchgate shadow (analytic)")):
            ax.semilogx(grid, np.sqrt(D * (D + 1) / 2 * variances(D)[key] / grid), "-", color=colour,
                        lw=1.4, label=label)
        floor = cells[0]["offdiag_floor_mean"]
        ax.axhline(floor, color=BLUE, ls="--", lw=0.9, alpha=0.7, label=r"$\|\gamma_{\rm off}\|_F$ floor")
        ax.set(xlabel=r"Shots $N_{\rm shots}$", ylabel=r"$\|\hat\gamma-\gamma\|_F$", ylim=(0, None))
        ax.set_title(f"({'abc'[i]})", loc="left", fontweight="bold")
        ax.text(0.97, 0.97, f"$D={D},\\ k={k}$", transform=ax.transAxes, ha="right", va="top")
        cross = {key: crossing(D, floor, v) for key, v in variances(D).items()}
        print(f"{D:>3} {k:>2} {floor:>7.4f} {PAPER_FLOOR[i]:>8} {cells[-1]['amplitude_mean']:>17.4f} {cross['hf']:>12.2e} "
              f"{PAPER_CROSSING['hf'][i]:>8} {cross['shadow']:>16.2e} {PAPER_CROSSING['shadow'][i]:>8}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.2))
    save(fig, args.out, "supp_fig5")


if __name__ == "__main__":
    main()
