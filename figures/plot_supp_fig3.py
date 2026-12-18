"""Supplementary Fig. 3: gradient variance of the quantum and of the classical parameters.

    python figures/plot_supp_fig3.py
    python figures/plot_supp_fig3.py --records results   # from your own run_transfer.py record

Reads transfer.json, the record of Fig. 4b (paper_results/figures/fig4/). Panel
(a) is the mean variance over the quantum groups and panel (b) over the
classical groups (embedding, readout, adjacency), each weighted by the group
parameter counts. Points are seed means with +/- one population SD, which for
two seeds spans the two seed values. Dashed lines are power-law fits over every
N (none for chained transfer). Writes supp_fig3.pdf and supp_fig3.png.
"""
import sys

import numpy as np

from figstyle import BLUE, GREEN, ORANGE, RED, ROOT, SHIPPED, parser, plt, save

sys.path.insert(0, str(ROOT / "experiments"))
import fit_trainability as fit  # noqa: E402

REGIMES = (("random", "Random init", RED, "s"), ("transfer", "Transfer from TSP-5", GREEN, "v"),
           ("chain", r"Chain $(n-1\to n)$", BLUE, "o"), ("identity", r"Identity $(\theta=0)$", ORANGE, "^"))


def main():
    args = parser(__doc__, SHIPPED / "fig4").parse_args()
    transfer = fit.load("transfer", args.records)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"wspace": 0.35})
    for ax, groups, title in ((axes[0], fit.QUANTUM_GROUPS, "(a) Quantum parameters"),
                              (axes[1], fit.CLASSICAL_GROUPS, "(b) Classical parameters")):
        for regime, label, colour, marker in REGIMES:
            ns, mean, sd = fit.seed_mean(transfer, fit.quantum(regime, groups))
            npd = ns + fit.D_TSP
            if regime != "chain":
                slope, icpt, _ = fit.power_fit(npd, mean)
                dense = np.linspace(npd[0], npd[-1], 300)
                ax.semilogy(dense, np.exp(icpt + slope * np.log(dense)), "--", color=colour, lw=0.9,
                            alpha=0.65)
                print(f"{title[4:]:<22} {regime:<9} exponent {slope:.2f}")
            ax.errorbar(npd, mean, yerr=sd, color=colour, marker=marker, ms=4, lw=0, elinewidth=0.8,
                        capsize=2, label=label, zorder=3)
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_xlabel("Qubits $N+D$")
        ax.set_ylabel(r"Gradient variance $\mathrm{Var}_\theta[\partial_\theta\mathcal{L}]$")
        ax.set_xticks([11, 14, 16, 18, 21, 26, 31, 36, 46, 56])
        ax.tick_params(axis="x", labelsize=6.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    save(fig, args.out, "supp_fig3")


if __name__ == "__main__":
    main()
