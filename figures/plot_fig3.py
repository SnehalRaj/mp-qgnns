"""Fig. 3: validation BCE against epoch for the equivariant and fixed-order arms.

    python figures/plot_fig3.py                      # the paper's panels: epochs 0-25, 0-50, 0-100
    python figures/plot_fig3.py --all-epochs         # all 200 recorded epochs
    python figures/plot_fig3.py --records results    # from your own run_equivariance.py record

Reads equivariance.json (the paper's record is in paper_results/figures/fig3/).
Lines are seed means; bands are +/- one population SD (divisor n) across
seeds, as in the paper. The script also prints Supp. Table 1 (validation BCE at
the cap epochs, mean +/- sample SD, divisor n - 1), whether the equivariant
arm is lower at every recorded epoch, and the test metrics of the record.
With --all-epochs a dotted line marks the cap epoch of each size. Writes fig3.pdf
and fig3.png (fig3_all_epochs.* with --all-epochs).
"""
import numpy as np

from figstyle import BLUE, RED, SHIPPED, load, parser, plt, save

SIZES = (500, 1000, 2000)
X_MAX = {500: 25, 1000: 50, 2000: 100}   # the epoch range of each published panel
CAPS = {500: 20, 1000: 60, 2000: 100}    # the cap epochs of Supp. Table 1
ARMS = (("equivariant", BLUE, "Equivariant"), ("fixed_order", RED, "Non-equivariant"))


def curves(runs, arm, n):
    """Recorded epochs and the validation BCE per seed (rows sorted by seed)."""
    sel = sorted((r for r in runs if r["arm"] == arm and r["train_size"] == n), key=lambda r: r["seed"])
    epochs = np.array([p["epoch"] for p in sel[0]["learning_curve"]])
    vals = np.array([[p["val_bce"] for p in r["learning_curve"]] for r in sel])
    assert all([p["epoch"] for p in r["learning_curve"]] == epochs.tolist() for r in sel)
    return epochs, vals, [r["seed"] for r in sel]


def report(runs):
    print("Supp. Table 1: validation BCE at the cap epoch, mean +/- sample SD (n - 1)")
    for n in SIZES:
        means = {}
        cells = []
        for arm, _, _ in ARMS:
            epochs, vals, _ = curves(runs, arm, n)
            v = vals[:, list(epochs).index(CAPS[n])]
            means[arm] = v.mean()
            cells.append(f"{arm} {v.mean():.3f} +/- {v.std(ddof=1):.3f}")
        cut = 100 * (1 - means["equivariant"] / means["fixed_order"])
        print(f"  n={n:<5} epoch {CAPS[n]:<4} " + "   ".join(cells) + f"   reduction {cut:.1f}%")

    print("Equivariant below fixed order at every recorded epoch:")
    for n in SIZES:
        epochs, eq, seeds_eq = curves(runs, "equivariant", n)
        _, fo, seeds_fo = curves(runs, "fixed_order", n)
        assert seeds_eq == seeds_fo
        paired = bool((eq < fo).all())
        worst_best = bool((eq.max(axis=0) < fo.min(axis=0)).all())
        print(f"  n={n:<5} {len(epochs)} epochs ({epochs[0]}-{epochs[-1]}), {len(seeds_eq)} seeds: "
              f"same seed {paired}; worst equivariant seed below best fixed-order seed {worst_best}")

    print("Test metrics at the best-validation state (first 200 test instances), "
          "mean +/- sample SD (n - 1):")
    for n in SIZES:
        cells = []
        for arm, _, _ in ARMS:
            sel = [r for r in runs if r["arm"] == arm and r["train_size"] == n]
            bce = np.array([r["test_bce"] for r in sel])
            tour = np.array([r["tour_ratio_mean"] for r in sel])
            cells.append(f"{arm} BCE {bce.mean():.3f} +/- {bce.std(ddof=1):.3f}, tour {tour.mean():.3f}")
        tour = {arm: {r["seed"]: r["tour_ratio_mean"] for r in runs
                      if r["arm"] == arm and r["train_size"] == n} for arm, _, _ in ARMS}
        lower = all(tour["equivariant"][s] < tour["fixed_order"][s] for s in tour["equivariant"])
        print(f"  n={n:<5} " + "   ".join(cells) + f"   tour lower in every seed {lower}")


def main():
    ap = parser(__doc__, SHIPPED / "fig3")
    ap.add_argument("--all-epochs", action="store_true", help="draw all 200 recorded epochs")
    args = ap.parse_args()
    runs = load(args.records, "equivariance.json")["runs"]
    report(runs)

    fig, axes = plt.subplots(1, 3, figsize=(3.8, 2.0), sharey=True,
                             gridspec_kw={"wspace": 0.3})
    for ax, n, tag in zip(axes, SIZES, "abc"):
        for arm, colour, label in ARMS:
            epochs, vals, _ = curves(runs, arm, n)
            keep = epochs <= (epochs[-1] if args.all_epochs else X_MAX[n])
            mean, sd = vals.mean(axis=0)[keep], vals.std(axis=0)[keep]
            ax.plot(epochs[keep], mean, color=colour, lw=1.0, label=label)
            ax.fill_between(epochs[keep], mean - sd, mean + sd, color=colour, alpha=0.18, lw=0)
        if args.all_epochs:
            ax.axvline(CAPS[n], color="grey", ls=":", lw=0.8)
        right = 200 if args.all_epochs else X_MAX[n]
        ax.set_xlim(0, right)
        ax.set_xticks([0, right // 2, right])
        ax.set_title(f"({tag}) $n={n}$", loc="left", fontsize=7.5)
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel("Validation BCE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.22))
    save(fig, args.out, "fig3_all_epochs" if args.all_epochs else "fig3")


if __name__ == "__main__":
    main()
