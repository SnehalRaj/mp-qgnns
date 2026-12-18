# Table records

Each folder holds `record.json`: the values behind one table of the Supplementary Information, or
behind one result that the paper quotes in its text. A record gives, for every cell:

- `paper`: the value as the paper prints it;
- `per_seed` (one value per seed) or `value` (one run, a count or a setting);
- `source`: a key into `sources`, which names the file, the branch and commit, and the SHA-256 of
  the file that holds the value.

`ddof` is the divisor the paper states for the table's standard deviations: 1 for n - 1, 0 for n.
`extra` holds per-seed values that the table does not print. `gaps` lists cells with no source.

Check the records and print every table as mean ± SD with n and the stated divisor:

```bash
python experiments/summarise_records.py --check
```

The command checks `SHA256SUMS`, rounds each value to the precision of the printed number, and
reports any cell that differs. Most sources are files of the authors' research repository, which is
not public; the records copy the values and give the file hashes.

| Folder | Paper | Script |
|---|---|---|
| `supp_table_01_equivariance` | Supp. Table 1 | `run_equivariance.py` |
| `supp_table_02_brec` | Supp. Table 2 | `run_brec.py` |
| `supp_table_03_qm9` | Supp. Table 3 | `run_qm9.py --setting full`, `run_qm9_morris.py` |
| `supp_table_04_tsp_hyperparameters` | Supp. Table 4 | none (`configs.TSP_CONFIGS`) |
| `supp_table_05_tsp` | Supp. Table 5 | `run_tsp.py`, `tsp_decoder.py verify-records` |
| `supp_table_06_simulation_cost` | Supp. Table 6 | none |
| `supp_table_07_simulation_cost_dk` | Supp. Table 7 | none |
| `supp_table_08_gradient_variance` | Supp. Table 8 | `run_trainability.py` |
| `supp_table_09_shot_complexity` | Supp. Table 9 | none (analytic) |
| `supp_table_10_readout_task` | Supp. Table 10 | `run_readout_task.py` |
| `supp_table_11_jacobian_rank` | Supp. Table 11 | `run_si_checks.py --only jacobian` |
| `supp_table_12_gate_ablation` | Supp. Table 12 | `run_gate_ablation.py` |
| `supp_table_13_frozen_ablation` | Supp. Table 13 | `run_frozen_ablation.py` |
| `supp_table_14_gate_counts` | Supp. Table 14 | `count_gates.py` |
| `supp_note_03_cfi` | Supp. Note 3 text, Fig. 2(a) | `run_cfi_climb.py`, `run_cfi_baselines.py` |
| `supp_note_04_qm9_subset` | Supp. Note 4 text | `run_qm9.py --setting subset` |
| `supp_note_06_transfer` | Fig. 4(b), Supp. Note 6 | `run_transfer.py --paper` |
| `main_text_gcn_comparison` | Main text, TSP section | `run_pareto.py` |

The long scripts read these records and print the paper's value, their own value and the
difference at the end of a run.
