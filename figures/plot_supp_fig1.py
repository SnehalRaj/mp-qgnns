"""Supplementary Fig. 1: gradient variance against N at (D, k) = (6, 3), and against D at N = 10.

    python figures/plot_supp_fig1.py
    python figures/plot_supp_fig1.py --records results   # from your own run_trainability.py record

Reads trainability.json, the record of Fig. 4a (paper_results/figures/fig4/):
the variance across 200 initialisations of the gradient of the mean edge logit,
mean over the seven quantum tensors. Bars span the smallest and largest tensor.
Panel (b) adds the Ragone-Larocca value 1/dim(g)^2, dim(g) = D(D-1)/2, and the
Monbroussou value 1/binom(D,k)^2. Writes supp_fig1.pdf and supp_fig1.png.
"""
import sys
from math import comb

import numpy as np

from figstyle import BLUE, GREEN, GREY, ORANGE, RED, ROOT, SHIPPED, parser, plt, save

sys.path.insert(0, str(ROOT / "experiments"))
import fit_trainability as fit  # noqa: E402


def bars(cells):
    v = np.array([c["quantum_mean_var"] for c in cells])
    return v, [v - [c["quantum_min_var"] for c in cells], np.array([c["quantum_max_var"] for c in cells]) - v]


def main():
    args = parser(__doc__, SHIPPED / "fig4").parse_args()
    tr = fit.load("trainability", args.records)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"wspace": 0.35})

    ax = axes[0]
    cells = fit.cells(tr, 6, 3)
    v, err = bars(cells)
    ax.errorbar([c["N"] for c in cells], v, yerr=err, fmt="o-", color=BLUE, lw=1.4, ms=4, capsize=2,
                elinewidth=0.8)
    ax.set_xlabel("Number of nodes $N$")
    ax.set_title("(a) $(D,k)=(6,3)$", loc="left", fontsize=8)

    ax = axes[1]
    cells = fit.cells(tr, None, None, N=10)
    dims = np.array([comb(c["D"], c["k"]) for c in cells], dtype=float)
    v, err = bars(cells)
    ax.plot(dims, [comb(c["D"], 2) ** -2.0 for c in cells], "s--", color=GREEN, lw=1.1, ms=3.5,
            label=r"Ragone-Larocca $1/\dim(\mathfrak{g})^2$")
    ax.plot(dims, dims ** -2.0, "^--", color=RED, lw=1.1, ms=3.5, label=r"Monbroussou $1/\binom{D}{k}^2$")
    ax.errorbar(dims, v, yerr=err, fmt="o-", color=ORANGE, lw=1.4, ms=4, capsize=2, elinewidth=0.8,
                label="measured", zorder=3)
    for c, x, y in zip(cells, dims, v):
        ax.annotate(f"$D={c['D']}$", (x, y), textcoords="offset points", xytext=(4, 5), fontsize=6.5,
                    color=GREY)
    ax.set(xscale="log", yscale="log", ylim=(1e-9, 6e-2), xlabel=r"Embedding dimension $\binom{D}{D/2}$")
    ax.set_title("(b) $N=10$, $k=D/2$", loc="left", fontsize=8)
    ax.legend(loc="lower left", frameon=False)
    for ax in axes:
        ax.set_ylabel(r"$\mathrm{Var}_\theta[\partial_{\theta_i}\mathcal{L}]$")
    for c in fit.cells(tr, 6, 3):
        print(f"(a) N={c['N']:<3} {c['quantum_mean_var']:.2e}")
    for c in cells:
        print(f"(b) D={c['D']:<3} {c['quantum_mean_var']:.2e}")
    save(fig, args.out, "supp_fig1")


if __name__ == "__main__":
    main()
