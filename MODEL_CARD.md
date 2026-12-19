# Model card: message-passing quantum graph neural networks

This card covers the three models of the paper *Scalable Message-Passing Quantum Graph Neural
Networks in the Weisfeiler-Leman Hierarchy* (arXiv:2606.26873). Every number below comes from
the records in `paper_results/`; the source of each is in the record.

## Model details

- Developers: Snehal Raj, Brian Coyle, Léo Monbroussou, André J. Ferreira-Martins,
  Renato M. S. Farias, Elham Kashefi (`CITATION.cff`).
- Type: quantum graph neural networks, simulated classically in PyTorch in the fixed
  particle-number basis. A node register and an embedding register hold the graph. Layers of
  data loading, a permutation-equivariant adjacency unitary and a trainable evolution alternate;
  a mixing layer couples the registers; a classical head reads the output.
- Versions: the code of this repository. Each trained run in the paper used the configuration in
  `src/mp_qgnns/configs.py`.
- Trained weights: `paper_results/checkpoints/` holds the TSP models of the paper and the TSP-5
  models that the transfer and readout studies reuse, with SHA-256 hashes.

| Task | Model | Size | Output |
|---|---|---|---|
| CFI graph pairs | `EquivariantQGNN(n, j)`: j-subset register, three rounds of exp(i alpha A_J) with A_J the Johnson-graph adjacency | 3,029, 3,157 and 3,285 parameters at j = 1, 2, 3, of which 2 are trained | a graph embedding; a Fisher readout gives the class |
| QM9 HOMO-LUMO gap | `QM9QGNN(n, j)`, (D, k) = (6, 3), two rounds | 7,039, 7,135 and 7,231 trainable parameters at j = 1, 2, 3 | one value per molecule, in eV |
| Travelling salesperson | `build_tsp_model(n, TSP_CONFIGS[n])`, (D, k) = (6, 3) | 5,813 (N = 5) to 23,486 (N = 50) trainable parameters | edge logits; a beam search decodes a tour |

## Intended use

- Reproduce and check the paper's results.
- Study the expressivity and trainability of message-passing quantum graph neural networks in
  classical simulation.

The models are research code. Do not use them to solve routing problems or to predict molecular
properties. Classical methods do both better at these sizes: the tour ratio is measured against
the tours of LKH, a classical solver, and the Morris 1-GNN has the lower QM9 error (see Metrics).

## Training and evaluation data

| Task | Data | Split |
|---|---|---|
| CFI | the CFI(K3) pair on 18 vertices (`data/cfi_gadgets.json`), 100 random relabellings of each graph | 60/20/20 per seed |
| BREC (exact test, no training) | the 219 pairs with at most 25 vertices of BREC's `brec_nonGNN.npy` | none |
| QM9 | PyTorch Geometric QM9, target 4 (HOMO-LUMO gap); a sample of 130,000 molecules capped at 20 atoms; a five-seed run on 3,000 molecules capped at 18 atoms | 80/10/10 train/val/test per seed; the target standardised on the training split |
| TSP | uniform random cities in the unit square, tours from LKH (elkai), split seeds 42, 1042 and 2042; an independent test on the 1,000 TSP-5 instances of Skolik et al. (optimal tours) | train 5,000 to 200,000 instances per N (`configs.TSP_CONFIGS`); validation files of 2,000 instances at N = 5 and 10 and 5,000 at N ≥ 20, of which training reads the first 2,000; test files of 10,000 instances, of which the benchmark scores the first 2,000 |

`README.md` says how to obtain each data set; no data set is stored in this repository except the
CFI pairs.

## Metrics

Values are mean ± SD over seeds, with the divisor each table states.

| Result | Value | Record |
|---|---|---|
| CFI(K3), test accuracy at j = 1, 2, 3 (5 seeds, SD divisor n) | 0.47 ± 0.08, 0.47 ± 0.08, 1.00 ± 0.00 | `paper_results/tables/supp_note_03_cfi` |
| CFI(K3), GIN and PPGN (15 runs each) | 0.45 ± 0.07, 0.49 ± 0.08 | same |
| QM9 test MAE at j = 1, 2, 3 (one seed) | 0.460, 0.282, 0.236 eV | `paper_results/tables/supp_table_03_qm9` |
| QM9, Morris 1-GNN (one seed, 849,569 parameters) | 0.121 eV | same |
| QM9 subset, test MAE at j = 1, 2, 3 (5 seeds, SD divisor n - 1) | 0.611 ± 0.025, 0.469 ± 0.030, 0.448 ± 0.031 eV | `paper_results/tables/supp_note_04_qm9_subset` |
| TSP tour ratio, N = 5, 10, 20, 30, 50 (10, 10, 5, 5, 3 seeds; SD divisor n - 1) | 1.0040 ± 0.0005, 1.0201 ± 0.0007, 1.0330 ± 0.0016, 1.0523 ± 0.0014, 1.1405 ± 0.0168 | `paper_results/tables/supp_table_05_tsp`, `paper_results/tsp_decoder` |

`experiments/summarise_records.py` prints every table; `experiments/check_paper.py` reruns the
checks that fit on a laptop.

## Limitations

- All results come from classical simulation. No model ran on quantum hardware, and the runs use
  exact amplitudes. Supplementary Table 10 gives the task error under finite shots.
- The simulation cost grows with the size of the particle-number subspace. The TSP models at
  N = 30 and N = 50 trained on one NVIDIA A100 (or a slice of one).
- At matched parameter counts a classical graph convolutional network reaches a lower binary
  cross-entropy on TSP-5 (main text; `paper_results/tables/main_text_gcn_comparison`). The
  classical 1-GNN of Morris et al. reaches a lower QM9 error than the quantum model.
- The QM9 main-text values and the Morris baseline are single seeds. The QM9 subset run caps
  molecules at 18 atoms, which drops hydrogens from 45% of them.
- In the CFI study the message passing stays at its initialisation; only the two readout
  parameters are trained.
- The chained-transfer arm of Fig. 4(b) does not reproduce across seeds (`run_transfer.py`).
- Training on other hardware or library versions changes trained results. Each run script states
  the expected agreement in `--help`.

## Licence and citation

MIT licence (`LICENSE`). Cite the paper as given in `CITATION.cff`:
S. Raj, B. Coyle, L. Monbroussou, A. J. Ferreira-Martins, R. M. S. Farias and E. Kashefi,
*Scalable Message-Passing Quantum Graph Neural Networks in the Weisfeiler-Leman Hierarchy*,
arXiv:2606.26873 (2026).
