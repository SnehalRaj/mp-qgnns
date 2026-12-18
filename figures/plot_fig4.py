"""Fig. 4: gradient variance against qubit count N + D.

    python figures/plot_fig4.py                       # the paper's panels
    python figures/plot_fig4.py --estimator-labels    # y-axis labels that name the two estimators
    python figures/plot_fig4.py --records results     # from your own full runs

Panel (a) reads trainability.json (run_trainability.py): the variance across 200
initialisations of the gradient of the mean edge logit, mean over the seven
quantum tensors, at (D, k) = (6, 3), (8, 4), (10, 5). The dotted lines are
binom(N+D, j+k)^-2 with j = 1, scaled to pass through the first point of each
curve. Panel (b) reads transfer.json (run_transfer.py): the variance across
mini-batches of the balanced-BCE gradient at the initial weights, mean over the
quantum groups weighted by their parameter counts, under four initialisations.
Points are seed means with +/- one population SD; the lines are the power-law
fits of experiments/fit_trainability.py (none for chained transfer). The paper's
records are in paper_results/figures/fig4/. Writes fig4.pdf and fig4.png
(fig4_estimator_labels.* with --estimator-labels).
"""
import sys

import numpy as np

from figstyle import BLUE, GREEN, ORANGE, RED, ROOT, SHIPPED, parser, plt, save

sys.path.insert(0, str(ROOT / "experiments"))
import fit_trainability as fit  # noqa: E402

FAMILIES = (((6, 3), BLUE, "o"), ((8, 4), GREEN, "s"), ((10, 5), ORANGE, "^"))
REGIMES = (("random", "Random init", RED, "s", 0), ("identity", r"Identity ($\theta=0$)", ORANGE, "^", 0),
           ("transfer", "Transfer from TSP-5", GREEN, "v", 1))
LABELS = {False: (r"Gradient variance $\mathrm{Var}_\theta[\partial_\theta\mathcal{L}]$",) * 2,
          True: ("Variance over 200 initialisations\nof the mean-logit gradient",
                 "Variance over 32 mini-batches\nof the BCE gradient")}


def panel_a(ax, trainability):
    grid = np.arange(11, 59)
    for (D, k), colour, marker in FAMILIES:
        cells = fit.cells(trainability, D, k)
        npd = np.array([c["N"] + D for c in cells])
        var = np.array([c["quantum_mean_var"] for c in cells])
        ax.semilogy(grid, fit.reference_curve(grid, npd[0], var[0], 1, k), ":", color=colour, lw=1.2)
        ax.semilogy(npd, var, marker + "-", color=colour, lw=1.4, ms=4, label=f"$(D,k)=({D},{k})$")
    ax.plot([], [], ":", color="grey", label=r"$\propto\binom{N+D}{j+k}^{-2}$")


def panel_b(ax, transfer):
    ns, _ = fit.per_size(transfer, lambda e: 0)
    npd = ns + fit.D_TSP
    dense = np.linspace(npd[0], npd[-1], 200)
    for regime, label, colour, marker, skip in REGIMES:
        _, mean, sd = fit.seed_mean(transfer, fit.quantum(regime))
        slope, icpt, r2 = fit.power_fit(npd[skip:], mean[skip:])
        ax.semilogy(dense, np.exp(icpt + slope * np.log(dense)), "-", color=colour, lw=1.2, alpha=0.7)
        ax.errorbar(npd, mean, yerr=sd, color=colour, marker=marker, ms=4, lw=0, elinewidth=0.8,
                    capsize=2, label=f"{label} ($R^2={r2:.2f}$)", zorder=3)
        print(f"(b) {regime}: slope {slope:.2f}, R^2 {r2:.2f}, fit from N = {ns[skip]}")
    _, mean, sd = fit.seed_mean(transfer, fit.quantum("chain"))
    ax.semilogy(npd, mean, "--", color=BLUE, lw=1.0, alpha=0.7)
    ax.errorbar(npd, mean, yerr=sd, color=BLUE, marker="o", ms=4, lw=0, elinewidth=0.8, capsize=2,
                label="Chained transfer (no fit)", zorder=3)
    ax.set_ylim(1e-16, 5e-1)


def main():
    ap = parser(__doc__, SHIPPED / "fig4")
    ap.add_argument("--estimator-labels", action="store_true",
                    help="label each y-axis with its own estimator")
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"wspace": 0.35})
    panel_a(axes[0], fit.load("trainability", args.records))
    panel_b(axes[1], fit.load("transfer", args.records))
    for ax, tag, label in zip(axes, "ab", LABELS[args.estimator_labels]):
        ax.set_title(f"({tag})", loc="left", fontweight="bold")
        ax.set_xlabel("Number of qubits $N+D$")
        ax.set_ylabel(label)
        ax.set_xlim(10, 60)
        ax.set_xticks([11, 16, 20, 30, 40, 50, 56])
        ax.legend(loc="lower left", frameon=False, labelspacing=0.35)
    save(fig, args.out, "fig4_estimator_labels" if args.estimator_labels else "fig4")


if __name__ == "__main__":
    main()
