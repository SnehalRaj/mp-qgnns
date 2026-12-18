"""Fig. 2: CFI(K3) accuracy against j, QM9 MAE against j, TSP tour ratio against N.

    python figures/plot_fig2.py                     # from the paper's records
    python figures/plot_fig2.py --records results   # CFI, QM9 and Skolik bars from your own runs

Panel (a) reads cfi_climb_k3.json (run_cfi_climb.py) and cfi_baselines.json
(run_cfi_baselines.py); panel (b) reads qm9_full.json (run_qm9.py --setting
full); panel (c) reads skolik_baseline.json (skolik_baseline.py) and always
takes the QGNN tour ratios and parameter counts from paper_results/tsp_decoder/.
The Morris et al. row of table (b) is configs.MORRIS_QM9["paper"]. The paper's
records are in paper_results/figures/fig2/. Writes fig2.pdf and fig2.png.
"""
import json

import numpy as np

from figstyle import BLUE, GREEN, GREY, INK, PURPLE, ROOT, SHIPPED, load, parser, plt, save
from mp_qgnns.configs import MORRIS_QM9

TSP = ROOT / "paper_results" / "tsp_decoder"
TSP_SIZES = (5, 10, 20, 30, 50)
TSP_BARS = (5, 10, 20)  # sizes with a published Skolik et al. value


def cfi_data(records):
    climb = load(records, "cfi_climb_k3.json")
    rows = {r["j"]: r for r in climb["rows"]}
    acc = {j: 100 * r["test_acc_mean"] for j, r in rows.items()}
    params = {j: r["n_params_model"] + r["n_params_trained"] for j, r in rows.items()}
    gin = 100 * load(records, "cfi_baselines.json")["summary"]["gin"]["mean"]
    return acc, params, gin


def qm9_data(records):
    runs = load(records, "qm9_full.json")["runs"]
    mae = {j: float(np.mean([r["test_mae"] for r in runs if r["j"] == j]))
           for j in sorted({r["j"] for r in runs})}
    params = {r["j"]: r["params"] for r in runs}
    return mae, params


def tsp_data(records):
    ratio, params = {}, {}
    for n in TSP_SIZES:
        rec = json.loads((TSP / f"tsp{n}-test.json").read_text())
        ratio[n] = rec["mean"]
        seeds = sorted(rec["per_seed"], key=int)
        manifest = json.loads((TSP / "manifests" / f"tsp{n}" / f"seed{seeds[0]}-test.json").read_text())
        params[n] = manifest["checkpoint"]["n_params"]
    rows = load(records, "skolik_baseline.json")["rows"]
    skolik = {n: round(rows[str(n)]["mean"], 3) for n in TSP_BARS}
    return ratio, params, skolik


def table(ax, header, rows, colour, widths):
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=header, colWidths=widths, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(7)
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor(GREY)
        cell.set_facecolor(colour if r == 0 else "white")


def main():
    args = parser(__doc__, SHIPPED / "fig2").parse_args()
    acc, cfi_params, gin = cfi_data(args.records)
    mae, qm9_params = qm9_data(args.records)
    ratio, tsp_params, skolik = tsp_data(args.records)

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), gridspec_kw={"height_ratios": [1.0, 0.8],
                                                                     "wspace": 0.45, "hspace": 0.35})
    js = sorted(acc)
    ax = axes[0, 0]
    ax.bar(js, [acc[j] for j in js], 0.56, color=PURPLE, label="QGNN, CFI($K_3$)", zorder=3)
    ax.axhline(gin, color=GREY, ls="--", lw=0.9, label="GIN (1-WL)")
    ax.set(xticks=js, ylim=(0, 112), xlabel="particle number $j$", ylabel="Test accuracy (%)")
    ax.set_title("(a) CFI", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False)
    table(axes[1, 0], ["$j$", "Params", "Acc. (%)"],
          [[j, f"{cfi_params[j]:,}", f"{acc[j]:.0f}"] for j in js], "#e9e2f4", [0.2, 0.4, 0.4])

    ax = axes[0, 1]
    ax.bar(sorted(mae), [mae[j] for j in sorted(mae)], 0.56, color=GREEN, zorder=3)
    ax.set(xticks=sorted(mae), ylim=(0, 0.5), xlabel="particle number $j$", ylabel="MAE (eV)")
    ax.set_title("(b) QM9", loc="left", fontweight="bold")
    morris = MORRIS_QM9["paper"]
    table(axes[1, 1], ["$j$", "Params", "MAE"],
          [[j, f"{qm9_params[j]:,}", f"{mae[j]:.3f}"] for j in sorted(mae)]
          + [["Classical GNN", f"{morris['params']:,}", f"{morris['test_mae'][42]:.3f}"]], "#ddf0e8",
          [0.46, 0.32, 0.22])

    ax = axes[0, 2]
    x, w = np.arange(len(TSP_BARS)), 0.36
    ax.bar(x - w / 2, [ratio[n] for n in TSP_BARS], w, color=BLUE, label="QGNN (ours)", zorder=3)
    ax.bar(x + w / 2, [skolik[n] for n in TSP_BARS], w, color="#b0b3bc", label="Prior QGNN", zorder=3)
    ax.axhline(1.0, color=INK, ls="--", lw=0.8)
    ax.set(xticks=x, xticklabels=TSP_BARS, ylim=(0.998, 1.16), xlabel="cities $N$", ylabel="Tour ratio")
    ax.set_title("(c) Euclidean TSP", loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False)
    table(axes[1, 2], ["$N$", "Params", "Tour ratio"],
          [[n, f"{tsp_params[n]:,}", f"{ratio[n]:.3f}"] for n in TSP_SIZES], "#dee8f4",
          [0.2, 0.38, 0.42])

    print("(a) CFI(K3) accuracy (%): " + ", ".join(f"j={j}: {acc[j]:.1f}" for j in js)
          + f"; GIN line {gin:.2f}; params " + ", ".join(f"{cfi_params[j]:,}" for j in js))
    print("(b) QM9 test MAE (eV): " + ", ".join(f"j={j}: {mae[j]:.5f}" for j in sorted(mae)))
    print("(c) tour ratio: " + ", ".join(f"N={n}: {ratio[n]:.4f}" for n in TSP_SIZES)
          + "; Skolik et al.: " + ", ".join(f"N={n}: {skolik[n]:.3f}" for n in TSP_BARS))
    save(fig, args.out, "fig2")


if __name__ == "__main__":
    main()
