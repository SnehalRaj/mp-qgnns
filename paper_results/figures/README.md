# Figure records

These files hold the data of Figs. 2-4 and Supplementary Figs. 1-5. Each one comes from a run record
of the authors' research code. Its `provenance` block names the source file, the SHA-256 of that
file and the commit, and says what the export changed. The export renames keys to the formats of the
scripts in `experiments/` and drops fields that no figure uses. It changes no value.
`SHA256SUMS.json` checks every file.

| File | Data of | Format of |
|---|---|---|
| `fig2/cfi_climb_k3.json` | Fig. 2(a) bars and table | `run_cfi_climb.py` |
| `fig2/cfi_baselines.json` | Fig. 2(a) GIN line | `run_cfi_baselines.py` |
| `fig2/qm9_full.json` | Fig. 2(b) | `run_qm9.py --setting full` |
| `fig2/skolik_baseline.json` | Fig. 2(c) grey bars | `skolik_baseline.py` |
| `../tsp_decoder/tsp{N}-test.json` | Fig. 2(c) QGNN bars and table | `tsp_decoder.py` |
| `fig3/equivariance.json` | Fig. 3, Supp. Table 1 | `run_equivariance.py` |
| `fig4/trainability.json` | Fig. 4(a), Supp. Fig. 1, Supp. Table 8 | `run_trainability.py` |
| `fig4/transfer.json` | Fig. 4(b), Supp. Figs. 2-4 | `run_transfer.py` |
| `supp_fig5/readout.json` | Supp. Fig. 5 | `run_readout.py` |

`python figures/plot_<figure>.py` draws a figure from these files and writes a PDF and a PNG to
`results/figures/`. With `--records results`, it draws the same figure from your own runs of the full
study.
`python experiments/fit_trainability.py` prints every fitted exponent, R² value and shot count of
Fig. 4 and Supplementary Note 6 next to the value in the paper.

Notes on the data:

- Fig. 2(a) gives the parameters of the model plus the two trained readout parameters:
  3,029, 3,157 and 3,285. The source record also counted an unused head of 163 parameters.
- Fig. 2(c) draws the Skolik et al. means rounded to three decimals.
- `fig3/equivariance.json` holds three arms. The figure draws `equivariant` and `fixed_order`.
  The job also ran `benchmark`, the TSP-5 model.
- `fig4/trainability.json` and `fig4/transfer.json` hold two different estimators. The first is the
  variance across 200 random initialisations of the gradient of the mean edge logit, for one fixed
  instance. The second is the variance across 32 mini-batches, which cover 1,000 training
  instances, of the balanced-BCE gradient at fixed weights.
- `fig4/transfer.json` has seeds 42 and 43 for N ≤ 25 and seed 42 alone for N ≥ 30.
