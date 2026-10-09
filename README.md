# Scalable Message-Passing Quantum Graph Neural Networks in the Weisfeiler–Leman Hierarchy

[![arXiv](https://img.shields.io/badge/arXiv-2606.26873-b31b1b.svg)](https://arxiv.org/abs/2606.26873)
[![tests](https://github.com/SnehalRaj/mp-qgnns/actions/workflows/tests.yml/badge.svg)](https://github.com/SnehalRaj/mp-qgnns/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

Code for the paper [*Scalable Message-Passing Quantum Graph Neural Networks in the Weisfeiler–Leman Hierarchy*](https://arxiv.org/abs/2606.26873).
It contains the models, training protocols and analysis behind every number in the paper and its
Supplementary Information, with the configuration of each reported run, and a script per result.

The quantum models are simulated in PyTorch in the reduced (fixed particle-number) basis. Every
quantum operation is checked against its PennyLane circuit. Every model and protocol was ported
from the research code that produced the paper's numbers and checked against it: at the same seed
the two give the same parameters, the same outputs and the same training losses.

![Framework](figures/fig1_framework.png)

*The graph-learning properties (message passing, permutation equivariance, Weisfeiler-Leman
expressivity) and the two-register model: a loader encodes the graph, an equivariant adjacency on
the node register and a trainable evolution on the embedding register alternate over L layers, a
mixing layer couples the registers, and a readout returns node and edge features.*

## System requirements

- Python 3.11 or 3.12. Tested on macOS 15.6 (Apple M2, arm64); the test suite also runs on Linux
  (Ubuntu, x86-64) in continuous integration.
- The versions in `requirements.txt`: numpy 2.3.1, scipy 1.16.0, torch 2.8.0, pennylane 0.44.0,
  pennylane-lightning 0.44.0, networkx 3.6.1, pytest 8.4.1. `pyproject.toml` gives lower bounds; CI
  also tests the newest releases.
- Optional: `torch-geometric` 2.7.0 for the QM9 dataset, `elkai` 2.0.1 for TSP splits with LKH tours.
- No special hardware. Everything in the demo and most scripts run on a laptop CPU. The large TSP
  and QM9 trainings of the paper ran on one NVIDIA A100 (or a MIG slice of one); the table below
  says which.

## Installation

```bash
git clone https://github.com/SnehalRaj/mp-qgnns
cd mp-qgnns
pip install -r requirements.txt
pip install -e . --no-deps
```

A fresh virtual environment installs in about a minute (32 s with cached wheels on the test
machine). `pip install -e .` alone also works and pulls the newest compatible releases.

## Demo

```bash
pytest                                    # 85 tests, ~40 s
python experiments/run_cfi_climb.py       # CFI(K3) separation, ~25 s
python experiments/run_readout.py         # 1-RDM recovery against shots, <1 s
```

`run_cfi_climb.py` reproduces the quantum bars of Fig. 2(a). With the pinned environment it prints
the per-seed accuracies of the paper's run:

```
family=k3 (n=18, WL threshold j=3)  seeds=5
  j   params         test acc  invariance
  1    3,027   0.470 +/- 0.078     0.0e+00   per seed [0.425, 0.45, 0.625, 0.425, 0.425]
  2    3,155   0.470 +/- 0.078     0.0e+00   per seed [0.425, 0.45, 0.625, 0.425, 0.425]
  3    3,283   1.000 +/- 0.000     1.6e-03   per seed [1.0, 1.0, 1.0, 1.0, 1.0]
params: model parameters, all frozen at initialisation; 2 readout parameters are trained
```

Below the separating level the readout returns a constant, so the accuracy is the share of one
class in each seed's test split; which class wins is a near tie and can change with the library
version. The separation at j = 3 does not. Every script writes a record to `results/<name>.json`
with its output, the package versions, the git commit and the wall time.

![Benchmark results](figures/fig2_results.png)

## Reproducing the paper

"Laptop" means minutes to a few hours on one CPU; "GPU" means the run needs the cluster hardware of
the paper. Times are from the paper's run records or from runs of these scripts on the test machine.

| Result | Command | Where, time |
|---|---|---|
| Fig. 2(a), Supp. Note 3: CFI(K3) climb | `run_cfi_climb.py` | laptop, 25 s |
| Fig. 2(a) GIN line, Supp. Note 3 PPGN | `run_cfi_baselines.py` | laptop, 1 min |
| Supp. Table 2: BREC | `run_brec.py --brec-file <BREC>/Non-GNNs/brec_nonGNN.npy --max-j 4` | laptop, 30 s |
| Supp. Note 3: exact WL rounds, PPGN probe | `run_si_checks.py --only fwl ppgn_probe` | laptop, 15 s |
| Fig. 2(b), Supp. Table 3: QM9, five-seed subset | `run_qm9.py --setting subset` | laptop, 7-8 h (A100: 7 min) |
| Fig. 2(b), Supp. Table 3: QM9, full sample | `run_qm9.py --setting full` | GPU, 3.6 h on an A100 |
| Fig. 2(c), Supp. Table 5: TSP | `generate_tsp.py --n-cities N`, then `run_tsp.py --n-cities N` | N = 5 laptop, 2 h for 10 seeds; N = 10 laptop, ~6 h per seed; N >= 20 GPU, 2-4 days per seed |
| Fig. 2(c) grey bars (Skolik et al.) | `skolik_baseline.py` | laptop, 1 s |
| Fig. 3, Supp. Table 1: equivariance ablation | `run_equivariance.py` | laptop, 3-4 h |
| Fig. 4(a), Supp. Fig. 1, Supp. Table 8 | `run_trainability.py` | laptop, ~18 h for all 30 cells |
| Fig. 4(b), Supp. Figs. 2-4 | `run_transfer.py` | laptop to N = 20; GPU beyond (one seed: 9 h to N = 20, ~75 h to N = 50) |
| Supp. Notes 2, 6, 8 and Table 11: numerical checks | `run_si_checks.py` | laptop, 1 min |
| Supp. Fig. 5: 1-RDM recovery | `run_readout.py` | laptop, <1 s |
| Supp. Table 10: readout on the task | `run_readout_task.py --checkpoints <dir>` | laptop, 25 min from checkpoints; 3.7 h with training |
| Supp. Table 12: gate families | `run_gate_ablation.py` (`--variance`: 4 s) | laptop, 1.8 h |
| Supp. Table 13: frozen parameters | `run_frozen_ablation.py` | laptop, 27 h |
| Main text: GCN at matched parameters | `run_pareto.py` | laptop, 51 h |
| Methods M3, Supp. Table 14: gate counts | `count_gates.py` | laptop, <1 s |

Supp. Tables 6 and 7 are measured run times on the paper's hardware and Supp. Table 9 is analytic;
they have no script. All commands are `python experiments/<script>`. Each script takes `--help`; most take `--seeds`,
and the long ones `--quick` (seconds) and `--resume`.

Run against the research code on the same machine, the ports give identical results: the CFI climb
and its baselines per seed, the 21 cells of Supp. Fig. 5, the QM9 subset runs (best epoch,
validation and test MAE), the Fig. 3 learning curves over 200 epochs, the gradient variances of
Fig. 4(a) and Table 12, and two-epoch versions of every other study. Between machines, float32
rounding in long trainings moves results within the seed spread.

### Notes on the studies

**CFI.** The model (`models/cfi.py`) simulates the node register in its weight-j subspace: a small
MLP embeds each j-subset from the isomorphism type of its induced subgraph, and three rounds apply
`exp(i alpha_r A_J)`, with `A_J` the Johnson-graph adjacency, re-upload the features and
renormalise. `A_J` commutes with vertex relabelling, so the model is permutation invariant at every
parameter value. The message passing stays at its initialisation; a Fisher readout is fitted on top.
`data/cfi_gadgets.json` holds the CFI(K3) pair (two 9-cycles against an 18-cycle) and, for
`run_wl_ground_truth.py`, a CFI(K4) pair that the paper does not use.

**TSP.** `models/tsp.py` is the model behind the paper's TSP numbers, with the configuration of each
run in `configs.TSP_CONFIGS`; a research checkpoint loads as it is. The splits are uniform random
instances in the unit square with LKH tours, drawn with seeds 42 (train), 1042 (validation) and
2042 (test); `generate_tsp.py` writes the seeded coordinate sequence to `data/tsp/`.
See the [asset notes](paper_results/tsp_decoder/README.md#assets) for exact source files and hashes.
Two of the model's parts depend on the city labels (the node gates before each reload and the final
pyramid over labelled wires), and the edge features are ordered; `check_equivariance.py` prints how
far the logits move under a relabelling. `run_tsp.py --eval-checkpoint` scores saved models.
The benchmark uses beam width 2,000 from five fixed starts, `round(i*N/5)` for `i = 0,...,4`.
Final selection adds the closing-edge score and chooses the highest model score across starts.
Coordinates measure the selected tour's length. The model processes graphs in stored order, in
batches of 128, because its BatchNorm layers use batch statistics (Supplementary Note 5).
The separate readout and ablation studies retain their own single-start decoder.

| Cities | Mean tour ratio | SD across seeds | Seeds |
|---|---:|---:|---:|
| 5 | 1.0040 | 0.0005 | 10 |
| 10 | 1.0201 | 0.0007 | 10 |
| 20 | 1.0330 | 0.0016 | 5 |
| 30 | 1.0523 | 0.0014 | 5 |
| 50 | 1.1405 | 0.0168 | 3 |

[Result records](paper_results/tsp_decoder/README.md) contain the per-instance ratios,
seed summaries, cache manifests and source hashes. Each seed uses 2,000 test graphs.
Check those records without a model checkpoint:

```bash
python experiments/tsp_decoder.py verify-records
```

To replay an existing checkpoint, first cache its predictions, then decode the cache:

```bash
python experiments/tsp_decoder.py cache --n-cities 50 --split test --final-evaluation \
  --checkpoint results/checkpoints/tsp50_bench_seed43.pt --data data/tsp/tsp50_test.pkl \
  --output results/tsp50-seed43-test.npz
python experiments/tsp_decoder.py evaluate --cache results/tsp50-seed43-test.npz \
  --final-evaluation --verify-paper --output results/tsp50-seed43-decoded.json
```

The cache command checks parity with the single-start evaluator. `--verify-paper` compares
all decoded ratios with the stored paper record. The recorded TSP-50 seed-43 mean is 1.13125419.
See the [asset notes](paper_results/tsp_decoder/README.md#assets) for checkpoint and dataset availability.

**QM9.** `run_qm9.py` downloads QM9 through PyTorch Geometric on first use. The `full` setting
samples 130,000 of the 130,831 molecules (seed 0) and keeps at most 20 atoms per molecule; the
`subset` setting samples 3,000 and keeps at most 18. Both split 80/10/10 with the run seed and
standardise the target on the training split. `--synthetic` runs the pipeline without the dataset.

**Fig. 3 and Fig. 4.** `run_equivariance.py` trains the arms of `configs.EQUIVARIANCE_ARMS`; the
paper plots `equivariant` and `fixed_order`. `run_trainability.py` measures, at each (D, k, N), the
variance over 200 initialisations of the gradient of the mean edge logit for one fixed instance.
`run_transfer.py` measures the gradient variance over mini-batches for four initialisations; only
N = 5, 10, 20, 30, 50 have LKH splits, and at the other N the instances carry random tours, as in
the paper's run. The chained-transfer arm does not reproduce across seeds.

**Supplementary Tables 10, 12, 13 and the GCN comparison** use an earlier TSP-5 protocol
(`configs.EARLY_TSP5_PROTOCOL`) with larger splits:
`generate_tsp.py --n-cities 5 --train 50000 --test 10000` (2 min). The finite-shot columns of
Table 10 add Gaussian noise of the analytic estimator variance to exact features; `--physical`
computes the 1-RDM and Z correlators in the physical basis order.

## Data

Nothing large is stored here. The scripts generate or download what they need into `data/`, which
git ignores except for `data/cfi_gadgets.json` (12 KB).

| Data | Source | How |
|---|---|---|
| CFI(K3) and CFI(K4) pairs | Cai-Fürer-Immerman construction | included, `data/cfi_gadgets.json` |
| TSP instances and tours | uniform random, LKH tours | `generate_tsp.py --n-cities N` (`pip install elkai`); brute force with `--solver exact` up to N = 9 |
| QM9 | PyTorch Geometric | downloaded by `run_qm9.py` to `data/QM9/` |
| BREC pairs | [GraphPKU/BREC](https://github.com/GraphPKU/BREC) | clone it and pass `Non-GNNs/brec_nonGNN.npy` to `run_brec.py` |
| EQC tour ratios of Skolik et al. | [askolik/eqc_for_nco](https://github.com/askolik/eqc_for_nco) | downloaded by `skolik_baseline.py` to `data/eqc/` |

## Repository structure

```
src/mp_qgnns/
  core/         subsets and iso-type features, exact set-j-WL, compound and adjacency layers, PennyLane circuits
  models/       cfi, classical (GIN, PPGN), tsp, gcn, qm9
  data_io/      CFI pairs, TSP instances, QM9 molecules
  training/     CFI readout, TSP and QM9 training and evaluation
  configs.py    the configuration of every reported run
  readout.py    the 1-RDM and its estimators
  tsp_decoder.py   five-start decoder and prediction-cache helpers
  tsp_readout.py    readout features and heads for Supp. Table 10
  trainability.py   gradient-variance protocols
experiments/    one script per result (table above); common.py writes the result records
tests/          85 tests: circuits against PennyLane, invariance, the climb, parameter counts, pinned outputs
data/           cfi_gadgets.json
paper_results/  reported TSP ratios, settings and asset hashes
```

## Citation

Please cite the paper (also in `CITATION.cff`):

```bibtex
@article{raj2026scalable,
  title={Scalable Message-Passing Quantum Graph Neural Networks in the Weisfeiler--Leman Hierarchy},
  author={Raj, Snehal and Coyle, Brian and Monbroussou, L{\'e}o and Ferreira-Martins, Andr{\'e} J. and Farias, Renato M. S. and Kashefi, Elham},
  journal={arXiv preprint arXiv:2606.26873},
  year={2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
