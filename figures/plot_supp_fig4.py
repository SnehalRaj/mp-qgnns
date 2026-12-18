"""Supplementary Fig. 4: shots per parameter and per parameter-shift gradient step.

    python figures/plot_supp_fig4.py
    python figures/plot_supp_fig4.py --records results   # from your own run_transfer.py record

Reads transfer.json, the record of Fig. 4b (paper_results/figures/fig4/), and
converts the quantum-parameter variance to shots with the convention of
experiments/fit_trainability.py: 4 / (delta^2 Var) per parameter at relative
accuracy delta = 0.05, times the number of quantum parameters per step. Points
are seed means of the per-seed shot counts. Dashed lines are power-law fits,
extended to N + D = 100 (none for chained transfer). Writes supp_fig4.pdf and
supp_fig4.png.
"""
import sys

import numpy as np

from figstyle import GREEN, PURPLE, RED, ROOT, SHIPPED, parser, plt, save

sys.path.insert(0, str(ROOT / "experiments"))
import fit_trainability as fit  # noqa: E402

REGIMES = (("random", "Random init", RED, "s", 5), ("transfer", "Transfer from TSP-5", "#3c6ea0", "v", 0),
           ("chain", r"Chain $(n-1\to n)$, no fit", GREEN, "o", None),
           ("identity", r"Identity $(\theta=0)$", PURPLE, "^", -5))


def main():
    args = parser(__doc__, SHIPPED / "fig4").parse_args()
    transfer = fit.load("transfer", args.records)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"wspace": 0.35})
    for ax, per, label, tag in ((axes[0], "param", "Shots per parameter", "(a)"),
                                (axes[1], "step", "Total shots per gradient step", "(b)")):
        for regime, name, colour, marker, dy in REGIMES:
            ns, shots, _ = fit.seed_mean(transfer, fit.shots(regime, per))
            npd = ns + fit.D_TSP
            if dy is None:
                ax.semilogy(npd, shots, marker + ":", color=colour, ms=3.5, lw=0.8, label=name, zorder=3)
                continue
            slope, icpt, _ = fit.power_fit(npd, shots)
            far = np.linspace(npd[0], 100, 400)
            ax.semilogy(far, np.exp(icpt + slope * np.log(far)), "--", color=colour, lw=1.0, alpha=0.7)
            ax.semilogy(npd, shots, marker, color=colour, ms=4, label=name, zorder=3)
            ax.annotate(f"$\\propto (N+D)^{{{slope:.1f}}}$", (100, np.exp(icpt + slope * np.log(100))),
                        xytext=(2, dy), textcoords="offset points", va="center", color=colour, fontsize=6.5)
            print(f"{per:<5} {regime:<9} exponent {slope:.2f}; N+D={npd[0]}: {shots[0]:.2e}, "
                  f"N+D={npd[-1]}: {shots[-1]:.2e}")
        ax.set_title(tag, loc="left", fontweight="bold")
        ax.set(xlabel="Number of qubits $N+D$", ylabel=label, xlim=(0, 125), xticks=[0, 25, 50, 75, 100])
    axes[1].legend(loc="lower right", frameon=False)
    save(fig, args.out, "supp_fig4")


if __name__ == "__main__":
    main()
