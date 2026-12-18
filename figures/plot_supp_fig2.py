"""Supplementary Fig. 2: gradient variance per parameter group under four initialisations.

    python figures/plot_supp_fig2.py
    python figures/plot_supp_fig2.py --records results   # from your own run_transfer.py record

Reads transfer.json, the record of Fig. 4b (paper_results/figures/fig4/): per
group, the mean (supp_fig2_mean) and the largest (supp_fig2_max) per-parameter
variance across mini-batches of the BCE gradient. Points are seed means.
Writes supp_fig2_mean.pdf, supp_fig2_max.pdf and their PNG copies.
"""
import sys

from figstyle import BLUE, GREEN, ORANGE, RED, ROOT, SHIPPED, parser, plt, save

sys.path.insert(0, str(ROOT / "experiments"))
import fit_trainability as fit  # noqa: E402

GROUPS = (("pyramid_a", "Final pyramid A\n(city-city)"), ("pyramid_b", "Final pyramid B\n(emb-emb)"),
          ("pyramid_c", "Final pyramid C\n(cross)"), ("trainable_layers", "Compound\nlayers"),
          ("embedding", "Embedding\nMLPs"), ("readout", "Readout\nhead"), ("adjacency", "Adjacency\nMLP"))
REGIMES = (("random", "Random init", RED, "s"), ("identity", "Identity", ORANGE, "^"),
           ("transfer", "Transfer from TSP-5", GREEN, "v"), ("chain", r"Chain $(n-1\to n)$", BLUE, "o"))


def draw(transfer, stat, label):
    fig = plt.figure(figsize=(7.0, 4.4))
    grid = fig.add_gridspec(2, 4, hspace=0.6, wspace=0.45, left=0.07, right=0.98, top=0.93, bottom=0.17)
    for i, (group, title) in enumerate(GROUPS):
        ax = fig.add_subplot(grid[divmod(i, 4)])
        for regime, name, colour, marker in REGIMES:
            ns, mean, _ = fit.seed_mean(transfer, fit.quantum(regime, (group,), stat))
            ax.semilogy(ns + fit.D_TSP, mean, marker + "-", color=colour, lw=1.0, ms=3, label=name)
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xlabel("Qubits $N+D$", labelpad=2)
        if i % 4 == 0:
            ax.set_ylabel(label)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    return fig


def main():
    args = parser(__doc__, SHIPPED / "fig4").parse_args()
    transfer = fit.load("transfer", args.records)
    save(draw(transfer, "var_mean", "Mean variance"), args.out, "supp_fig2_mean")
    save(draw(transfer, "var_max", "Largest variance"), args.out, "supp_fig2_max")


if __name__ == "__main__":
    main()
