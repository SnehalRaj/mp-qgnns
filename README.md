# Scalable Message-Passing Quantum Graph Neural Networks in the Weisfeiler–Leman Hierarchy

[![arXiv](https://img.shields.io/badge/arXiv-2606.26873-b31b1b.svg)](https://arxiv.org/abs/2606.26873)
[![tests](https://github.com/SnehalRaj/mp-qgnns/actions/workflows/tests.yml/badge.svg)](https://github.com/SnehalRaj/mp-qgnns/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

Code for the paper [*Scalable Message-Passing Quantum Graph Neural Networks in the Weisfeiler–Leman Hierarchy*](https://arxiv.org/abs/2606.26873).
It contains the models, training protocols and analysis behind every number in the paper and its
Supplementary Information, with the configuration of each reported run, and a script per result.

The quantum models are simulated in PyTorch in the reduced (fixed particle-number) basis. The tests
check these circuit parts against PennyLane: the Johnson mixing exp(i alpha A_J) of the CFI and QM9
models (`test_backend_equiv.py`, `test_qm9.py`), the compound-matrix action of an RBS pyramid on the
weight-k subspace, which the TSP evolution layers use (`test_compound_backend.py`), and the TSP
edge mixing and final pyramid (`test_tsp.py`). The TSP coordinate loader, the fixed node cascade
and the Ehrlich chain of Supp. Table 12 have no PennyLane test. Every model and protocol was ported
from the research code that produced the paper's numbers and checked against it: at the same seed
the two give the same parameters, the same outputs and the same training losses.

![Framework](figures/fig1_framework.png)

*The graph-learning properties (message passing, permutation equivariance, Weisfeiler-Leman
expressivity) and the two-register model: a loader encodes the graph, an equivariant adjacency on
the node register and a trainable evolution on the embedding register alternate over L layers, a
mixing layer couples the registers, and a readout returns node and edge features.*

## System requirements

- Python 3.11 or 3.12. Tested on macOS 15.6 (Apple M2, arm64); the test suite also runs on Linux
  (Ubuntu 26.04, x86-64) in continuous integration.
- The versions in `requirements.txt`: numpy 2.3.1, scipy 1.16.0, torch 2.8.0, pennylane 0.44.1,
  pennylane-lightning 0.44.0, networkx 3.6.1, pytest 8.4.1, diastatic-malt 2.15.2 and gast 0.7.0,
  which PennyLane imports, and matplotlib 3.11.2 for the figure scripts. `pyproject.toml` gives
  lower bounds; CI also tests the newest releases.
- `requirements-lock-py311.txt` and `requirements-lock-py312.txt` pin every package (45 and 46) of
  an environment that passed the test suite on 18 December 2026.
- Optional: `torch-geometric` 2.7.0 for the QM9 dataset and the Morris baseline, `elkai` 2.0.1 for
  TSP splits with LKH tours.
- The pins above are the tested versions. The paper's runs used the versions below, as far as
  the run records show:

  | Runs | Versions on record |
  |---|---|
  | TSP decoder caches behind Fig. 2(c) and Supp. Table 5 | Python 3.12.11, torch 2.6.0+cu124, numpy 2.4.4 (in each file of `paper_results/tsp_decoder/manifests/`) |
  | GPU cluster environment, recorded in October 2026 | Python 3.12.11, torch 2.6.0+cu124, numpy 2.4.4, scipy 1.17.1, pennylane 0.44.1, pennylane-lightning 0.44.0, networkx 3.6.1, torch-geometric 2.7.0 |
  | TSP and QM9 trainings (July 2026) | torch 2.6.0+cu124; the other versions were not recorded |
  | CFI(K3) climb behind Fig. 2(a) | torch 2.6.0+cu124 on CPU, float64; the other versions were not recorded |
  | Morris baseline, Fig. 4(b) data, Supp. Tables 10, 12 and 13, GCN comparison | not recorded |
  | BREC table (Supp. Table 2) | Python 3.12.8, torch 2.8.0, numpy 2.3.1, scipy 1.16.0 |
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

A fresh virtual environment installs in about a minute (30-40 s with cached wheels on the test
machine). `pip install -e .` alone also works and pulls the newest compatible releases.

To reproduce the tested environment exactly, install from the lock file of your Python version
instead of `requirements.txt`:

```bash
pip install -r requirements-lock-py312.txt     # or requirements-lock-py311.txt
pip install -e . --no-deps
```

The lock files were made on macOS (arm64). On Linux, first install the CPU build of torch:
`pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`.

## Demo

```bash
pytest                                    # 221 tests (one skips without elkai), ~1.5 min
python experiments/check_paper.py         # 81 checks against the paper, ~3 min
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

`run_readout.py` reproduces Supp. Fig. 5. Each row gives the Frobenius error of the estimated
1-RDM. `floor` is the norm of its off-diagonal part, which Z and ZZ shots cannot recover. `Z+ZZ`
and `amp` are simulated shots; `HF` and `shadow` are the analytic shot-noise errors of Hartree-Fock
measurement and matchgate shadows. It prints:

<details>
<summary>Expected output of <code>run_readout.py</code></summary>

```
  D  k   shots    floor     Z+ZZ      amp       HF   shadow
  6  3     100   0.6213   0.6329   0.9230   0.9165   1.5199
  6  3     300   0.6213   0.6251   0.9443   0.5292   0.8775
  6  3    1000   0.6213   0.6224   0.9467   0.2898   0.4806
  6  3    3000   0.6213   0.6217   0.9536   0.1673   0.2775
  6  3   10000   0.6213   0.6214   0.9538   0.0917   0.1520
  6  3   30000   0.6213   0.6213   0.9546   0.0529   0.0877
  6  3  100000   0.6213   0.6213   0.9547   0.0290   0.0481
  8  4     100   0.4759   0.4925   0.8137   1.3416   2.3238
  8  4     300   0.4759   0.4833   0.8751   0.7746   1.3416
  8  4    1000   0.4759   0.4780   0.9179   0.4243   0.7348
  8  4    3000   0.4759   0.4766   0.9352   0.2449   0.4243
  8  4   10000   0.4759   0.4761   0.9442   0.1342   0.2324
  8  4   30000   0.4759   0.4760   0.9461   0.0775   0.1342
  8  4  100000   0.4759   0.4759   0.9467   0.0424   0.0735
 10  5     100   0.3149   0.3515   0.5420   1.8166   3.2326
 10  5     300   0.3149   0.3280   0.6515   1.0488   1.8664
 10  5    1000   0.3149   0.3190   0.7784   0.5745   1.0223
 10  5    3000   0.3149   0.3162   0.8424   0.3317   0.5902
 10  5   10000   0.3149   0.3153   0.8716   0.1817   0.3233
 10  5   30000   0.3149   0.3151   0.8826   0.1049   0.1866
 10  5  100000   0.3149   0.3150   0.8866   0.0574   0.1022
```

</details>

![Benchmark results](figures/fig2_results.png)

### Check the paper

`check_paper.py` reruns every check that fits on a laptop: parameter and gate counts, the CFI(K3)
climb and its baselines, the rank, WL and PPGN checks of the Supplementary Information, the
gradient variances of Supp. Tables 8 and 12, the 1-RDM errors of Supp. Fig. 5, the TSP decoder
records and the table records. Each line gives PASS or FAIL, the expected value, this run's value,
the tolerance and the source of the expected value. The script exits with status 1 if a check
fails. `--brec-file`, `--with-data` and `--with-qm9` add the checks that need BREC, the TSP splits
or QM9.

`paper_results/tables/` holds one record per Supplementary table: the printed values, the
per-seed values, and the research file and commit behind each value, with `SHA256SUMS`.
`python experiments/summarise_records.py --check` prints every table as mean ± SD with n and the
divisor the paper uses, and checks each printed value against its record.
`paper_results/figures/` holds the records behind each data figure, and the scripts in `figures/`
redraw the figures from them.

`MODEL_CARD.md` states the models' intended use, data, metrics and limitations.

## Use on your own graphs

The three models take dense PyTorch tensors, one graph per batch row.

| Model | Input | Output |
|---|---|---|
| CFI: `EquivariantQGNN(n, j)` | adjacency `[B, n, n]`, float64, symmetric, 0/1 | `.embed(adj)`: graph embeddings, `[B, 160]` at the default settings |
| QM9: `QM9QGNN(n, j)` | adjacency `[B, n, n]`, float64; atom types `[B, n]`, long, 0-4 for H, C, N, O, F; bond types `[B, n, n]`, long, 0 for no bond and 1-4 for single, double, triple, aromatic; node mask `[B, n]`, bool, false on padding | one value per graph, `[B]` |
| TSP: `build_tsp_model(n, TSP_CONFIGS[5])` | city coordinates `[B, n, 2]`, float32, in the unit square | edge logits `[B, n, n]` |

The CFI model computes its features from the adjacency alone. It has no padding mask, so every
graph in a batch must have n vertices. The QM9 model takes no node features other than the five
atom types, and pads smaller molecules with the mask. The TSP model reads only the coordinates.

CFI: `evaluate` runs the paper's protocol on any pair of graphs. It trains the readout on
relabelled copies of the two graphs and reports the test accuracy. This pair separates at j = 3:

```python
import numpy as np
import torch
from mp_qgnns import EquivariantQGNN, evaluate

def adjacency(n, edges):
    a = np.zeros((n, n))
    for u, v in edges:
        a[u, v] = a[v, u] = 1.0
    return a

g0 = adjacency(6, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3), (1, 4), (2, 5)])  # prism
g1 = adjacency(6, [(a, b) for a in (0, 1, 2) for b in (3, 4, 5)])                            # K_{3,3}

emb = EquivariantQGNN(6, 3).embed(torch.tensor(np.stack([g0, g1])))   # [2, 160] graph embeddings
for j in (2, 3):
    res = evaluate(lambda j=j: EquivariantQGNN(6, j), g0, g1, 6, j, seeds=(0, 1))
    print(f"j={j}: test accuracy {res['test_acc_mean']:.3f}")       # j=2: chance (0.438); j=3: 1.000
```

`evaluate_baseline("gin", BASELINE_CONFIGS["gin"][0], g0, g1)` runs a classical baseline on the
same pair.

QM9: two molecules without hydrogens, padded to four atoms:

```python
import torch
from mp_qgnns import QM9QGNN

n = 4                                             # atoms per molecule after padding
molecules = [([1, 1, 3], [(0, 1), (1, 2)]),       # ethanol without hydrogens: C-C-O
             ([1, 2], [(0, 1)])]                  # methylamine without hydrogens: C-N
adj = torch.zeros(len(molecules), n, n, dtype=torch.float64)
bonds = torch.zeros(len(molecules), n, n, dtype=torch.long)
atoms = torch.zeros(len(molecules), n, dtype=torch.long)
mask = torch.zeros(len(molecules), n, dtype=torch.bool)
for b, (types, edges) in enumerate(molecules):
    atoms[b, :len(types)] = torch.tensor(types)
    mask[b, :len(types)] = True
    for u, v in edges:
        adj[b, u, v] = adj[b, v, u] = 1.0
        bonds[b, u, v] = bonds[b, v, u] = 1       # single bonds
model = QM9QGNN(n, j=2)
print(model(adj, atoms, bonds, mask))             # one value per molecule, shape [2]
```

To train it, stack your molecules and targets into `(adj, atoms, bonds, mask, y)` tuples and call
`training.qm9.train(model, train_set, val_set, {**QM9_PROTOCOL, "epochs": 100})`.

TSP: the TSP-5 settings at seven cities, decoded with the paper's five-start beam search:

```python
import torch
from mp_qgnns.configs import TSP_CONFIGS
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.tsp_decoder import closed_cycle

coords = torch.rand(16, 7, 2)                     # 16 instances of 7 cities in the unit square
model = build_tsp_model(7, TSP_CONFIGS[5]).eval() # the TSP-5 settings, at 7 cities
with torch.no_grad():
    log_probs = torch.log(torch.sigmoid(model(coords)).clamp(min=1e-10))   # [16, 7, 7]
tours, scores = closed_cycle(log_probs, beam_width=100)                    # [16, 7]
```

To train it, turn each optimal tour into a 0/1 edge target with `data_io.tsp.tour_heatmap(tour, n)`
and call `training.tsp.fit(model, (coords, targets), (val_coords, val_targets), {**TSP_PROTOCOL,
**TSP_CONFIGS[5]})`. `data_io.tsp.optimal_tour` solves instances of up to nine cities exactly.

## Reproducing the paper

"Laptop" means minutes to a few hours on one CPU; "GPU" means the run needs the cluster hardware of
the paper. Times are from the paper's run records or from runs of these scripts on the test machine.

| Result | Command | Where, time |
|---|---|---|
| Every laptop check against the paper | `check_paper.py` | laptop, 3 min |
| Every Supplementary table from its record | `summarise_records.py --check` | laptop, 1 s |
| Figs. 2-4, Supp. Figs. 1-5: redraw from the paper's records | `python figures/plot_fig2.py` (also `plot_fig3.py`, `plot_fig4.py`, `plot_supp_fig1.py` to `plot_supp_fig5.py`) | laptop, seconds each |
| Supp. Note 3: the CFI(K3) and CFI(K4) pairs | `build_cfi_gadgets.py` | laptop, <1 s |
| Fig. 2(a), Supp. Note 3: CFI(K3) climb | `run_cfi_climb.py` | laptop, 25 s |
| Fig. 2(a) GIN line, Supp. Note 3 PPGN | `run_cfi_baselines.py` | laptop, 1 min |
| Supp. Table 2: BREC | `run_brec.py --brec-file <BREC>/Non-GNNs/brec_nonGNN.npy --max-j 4` | laptop, 30 s |
| Supp. Note 3: exact WL rounds, PPGN probe | `run_si_checks.py --only fwl ppgn_probe` | laptop, 15 s |
| Fig. 2(b), Supp. Table 3: QM9, five-seed subset | `run_qm9.py --setting subset` (`--j 1 2` for the first two rows only) | laptop, about 4 h for five seeds: j = 1 in 2-3 min, j = 2 in about 30 min, j = 3 in about 40 min per seed (A100: 7 min for all) |
| Fig. 2(b), Supp. Table 3: QM9, 130,000 of the 130,831 molecules | `run_qm9.py --setting full` | GPU, 3.6 h on an A100 |
| Fig. 2(b), Supp. Table 3: Morris 1-GNN baseline | `run_qm9_morris.py` (needs `torch-geometric`; `--quick`: 15 s, 50 s with the first QM9 download) | GPU, 82 min on an A100 for one seed |
| Supp. Table 4: TSP hyperparameters | none: `configs.TSP_CONFIGS` holds them | - |
| Fig. 2(c), Supp. Table 5: TSP | `generate_tsp.py --n-cities N`, then `run_tsp.py --n-cities N` | N = 5 laptop, 2 h for 10 seeds; N = 10 laptop, ~6 h per seed; N >= 20 GPU, 11 to 96 h per seed on one A100 or a MIG slice of one (job records) |
| TSP splits of the paper | `generate_tsp.py --paper-sizes --splits val test`; `check_tsp_splits.py` | laptop, about 1 h for all files; the check about 6 min at N = 5, 10, 20 |
| Fig. 2(c) grey bars (Skolik et al.) | `skolik_baseline.py` | laptop, 1 s |
| Supp. Note 5: TSP-5 models on the instances of Skolik et al. | `tsp_skolik_instances.py` | laptop, 1 min |
| Fig. 3, Supp. Table 1: equivariance ablation | `run_equivariance.py` | laptop, 3-4 h |
| Fig. 4(a), Supp. Fig. 1, Supp. Table 8 | `run_trainability.py` | laptop, ~18 h for all 30 cells |
| Fig. 4(b), Supp. Figs. 2-4 | `run_transfer.py --paper` | laptop to N = 20; GPU beyond (one seed: 9 h to N = 20, ~75 h to N = 50) |
| Fig. 4 and Supp. Note 6: fitted exponents, R² values, shot counts | `fit_trainability.py` | laptop, 1 s |
| Supp. Tables 6 and 7: build + forward + backward time per initialisation | `time_forward.py` (times this repository's model; see below) | laptop, 1 min |
| Supp. Notes 2, 6, 8 and Table 11: numerical checks | `run_si_checks.py` | laptop, 1 min |
| Supp. Fig. 5: 1-RDM recovery | `run_readout.py` | laptop, <1 s |
| Supp. Table 10: readout on the task | `run_readout_task.py --checkpoints <dir>` | laptop, 25 min from checkpoints; 3.7 h with training |
| Supp. Table 12: gate families | `run_gate_ablation.py` (`--variance`: 4 s) | laptop, 1.8 h |
| Supp. Table 13: frozen parameters | `run_frozen_ablation.py` | laptop, 27 h |
| Main text: GCN at matched parameters | `run_pareto.py` | laptop, 51 h |
| Methods M3, Supp. Table 14: gate counts | `count_gates.py` | laptop, <1 s |

Supp. Table 9 is analytic and has no script. The build + forward + backward column of Supp.
Tables 6 and 7 is the wall time of one initialisation of the gradient-variance study in the
authors' research code: it builds the model and runs one forward and backward pass, on one CPU
core. `time_forward.py` times the same steps with the model of this repository. That model caches
its index tables; the research model rebuilds them at every initialisation. So the script's times
are shorter: on an Apple M2 they were about 3 to 33 times shorter than the paper's column. The
GPU-hour column of Supp. Table 6 comes from the cluster job records. The figure scripts run as
`python figures/<script>`; all other commands are `python experiments/<script>`.

Each script takes `--help`, which ends with how closely a rerun should agree with the paper.
Scripts with seeds take `--seeds` as a list: `--seeds 0 1 2` runs seeds 0, 1 and 2. In
`run_cfi_climb.py` and `run_cfi_baselines.py`, `--seeds` was a count before; `--seeds 2` now runs
seed 2 only. The run scripts take `--deterministic` (deterministic PyTorch kernels, no TF32, one
CPU thread) and `--overwrite`; the long ones take `--quick` (seconds) and `--resume`. A run with
fewer seeds or other settings than the paper's, or a run while the full record exists, writes
`results/<name>-<UTC time>.json` and leaves the full record alone. Each run script ends by printing
its values next to the paper's, with the difference and the tolerance, and stores this comparison
in its record. Training runs record the epochs run and why they ended: early stop, epoch budget,
time limit or manual stop (Ctrl-C keeps the best state).

Run against the research code on the same machine, the ports give identical results: the CFI climb
and its baselines per seed, the 21 cells of Supp. Fig. 5, the QM9 subset runs (best epoch,
validation and test MAE), the Fig. 3 learning curves over 200 epochs, the gradient variances of
Fig. 4(a) and Table 12, the Morris baseline (8 epochs on 2,000 molecules, two seeds), and
two-epoch versions of every other study. Between machines, float32
rounding in long trainings moves results within the seed spread.

### Notes on the studies

**CFI.** The model (`models/cfi.py`) simulates the node register in its weight-j subspace: a small
MLP embeds each j-subset from the isomorphism type of its induced subgraph, and three rounds apply
`exp(i alpha_r A_J)`, with `A_J` the Johnson-graph adjacency, re-upload the features and
renormalise. `A_J` commutes with vertex relabelling, so the model is permutation invariant at every
parameter value. The message passing stays at its initialisation; a Fisher readout is fitted on top.
`data/cfi_gadgets.json` holds the CFI(K3) pair (two 9-cycles against an 18-cycle) and, for
`run_wl_ground_truth.py`, a CFI(K4) pair that the paper does not use. `build_cfi_gadgets.py`
builds both pairs from the Cai-Fürer-Immerman construction and checks that the result equals the
shipped file byte for byte, with the same vertex labels.

**TSP.** `models/tsp.py` is the model behind the paper's TSP numbers, with the configuration of each
run in `configs.TSP_CONFIGS`; a research checkpoint loads as it is. The splits are uniform random
instances in the unit square with LKH tours, drawn with seeds 42 (train), 1042 (validation) and
2042 (test). `generate_tsp.py` writes the splits to `data/tsp/`. With `--paper-sizes` it rebuilds
the paper's val and test files at all five N byte for byte and checks each against the SHA-256 in
the result manifests. `check_tsp_splits.py` repeats the check for the test files and, at N ≤ 10,
compares the reference lengths with an exact Held-Karp solver.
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
The trained checkpoints are in `paper_results/checkpoints/` (see its README). The replay above
reads them from there; copy one to `results/checkpoints/` or pass its path. It also needs the original test file, which
`generate_tsp.py --paper-sizes --n-cities 50 --splits test` rebuilds byte for byte (about 35
minutes on one core). The `--checkpoints` and `--eval-checkpoint` options of the other scripts also
take checkpoints; the [asset notes](paper_results/tsp_decoder/README.md#assets) list each command
and the file hashes. Every other command runs without them.

**QM9.** `run_qm9.py` downloads QM9 through PyTorch Geometric on first use. The `full` setting
samples 130,000 of the 130,831 molecules (seed 0) and keeps at most 20 atoms per molecule; the
`subset` setting samples 3,000 and keeps at most 18. Both split 80/10/10 with the run seed and
standardise the target on the training split. `--synthetic` runs the pipeline without the dataset.
With RDKit installed, PyTorch Geometric builds QM9 from the raw files instead of downloading its
processed copy, and with RDKit 2025.09 that build failed in our tests. If the first download fails,
uninstall RDKit or use an environment without it. Without RDKit, `run_qm9.py` checks the SHA-256
of the downloaded file; with RDKit, PyTorch Geometric reads other files, which the check does not
cover.
Each run also reports the test MAE of a predictor that returns the training mean, and
`--mean-predictor-only` scores that predictor without training: 1.074 eV on the full sample
(seed 42) and 1.071 ± 0.026 eV over the five subset splits.

`run_qm9_morris.py` is the classical 1-GNN of Morris et al. (AAAI 2019) with its own protocol
(`configs.MORRIS_QM9`): every molecule with more than six atoms (130,808 in PyTorch Geometric
2.7.0), bond lengths added to the edge features, a 10/10/80 test/validation/train split and 300
epochs. The paper's value (0.121 eV, 849,569 parameters) is one seed.

**Fig. 3 and Fig. 4.** `run_equivariance.py` trains the arms of `configs.EQUIVARIANCE_ARMS`; the
paper plots `equivariant` and `fixed_order`. `run_trainability.py` measures, at each (D, k, N), the
variance over 200 initialisations of the gradient of the mean edge logit for one fixed instance.
`run_transfer.py` measures the gradient variance over mini-batches for four initialisations; only
N = 5, 10, 20, 30, 50 have LKH splits, and at the other N the instances carry random tours, as in
the paper's run. The chained-transfer arm does not reproduce across seeds.
`run_transfer.py --paper` runs the paper's protocol: seed 42 at every N and seed 43 at N ≤ 25.
`run_trainability.py --seed-base --input-seed` set the initialisation and input seeds (0 and 42 in
the paper).

**Figures.** `figures/plot_<figure>.py` draws each data figure of the paper from the records in
`paper_results/figures/` ([notes](paper_results/figures/README.md)) and writes a PDF and a PNG to
`results/figures/`. With `--records results` it draws the figure from your own runs of the full
study. `experiments/fit_trainability.py` prints every fitted exponent, R² value and shot count of
Fig. 4 and Supplementary Note 6 next to the paper's value.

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
| CFI(K3) and CFI(K4) pairs | Cai-Fürer-Immerman construction | included, `data/cfi_gadgets.json`; `build_cfi_gadgets.py` rebuilds it |
| TSP instances and tours | uniform random, LKH tours | `generate_tsp.py --n-cities N` (`pip install elkai==2.0.1`); `--paper-sizes` rebuilds the paper's val and test files and checks their SHA-256; brute force with `--solver exact` up to N = 9 |
| QM9 | PyTorch Geometric | downloaded by `run_qm9.py` or `run_qm9_morris.py` to `data/QM9/`; the SHA-256 of `qm9_v3.zip` and `qm9_v3.pt` is checked before PyTorch Geometric reads them (without RDKit) |
| Trained checkpoints | this repository | `paper_results/checkpoints/`: the TSP benchmark models and the TSP-5 models that the transfer and readout studies reuse, with SHA-256 |
| TSP-5 instances of Skolik et al. | [askolik/eqc_for_nco](https://github.com/askolik/eqc_for_nco), commit `0b45732` | downloaded by `tsp_skolik_instances.py` to `data/eqc/`; SHA-256 checked before loading |
| BREC pairs | [GraphPKU/BREC](https://github.com/GraphPKU/BREC), commit `d09e8c3` | clone it at that commit and pass `Non-GNNs/brec_nonGNN.npy` to `run_brec.py`, which checks its SHA-256 before loading |
| EQC tour ratios of Skolik et al. | [askolik/eqc_for_nco](https://github.com/askolik/eqc_for_nco), commit `0b45732` | downloaded by `skolik_baseline.py` to `data/eqc/`; SHA-256 checked before loading |

## Repository structure

```
src/mp_qgnns/
  core/         subsets and iso-type features, exact set-j-WL, compound and adjacency layers, PennyLane circuits
  models/       cfi, classical (GIN, PPGN), tsp, gcn, qm9
  data_io/      CFI pairs, TSP instances, QM9 molecules, pinned downloads
  training/     CFI readout, TSP and QM9 training and evaluation, end reasons of runs
  configs.py    the configuration of every reported run
  readout.py    the 1-RDM and its estimators
  tsp_decoder.py   five-start decoder and prediction-cache helpers
  tsp_readout.py    readout features and heads for Supp. Table 10
  trainability.py   gradient-variance protocols
experiments/    one script per result (table above); common.py writes the result records
figures/        plot_<figure>.py for Figs. 2-4 and Supp. Figs. 1-5; the two README images
tests/          221 tests: circuits against PennyLane, invariance, the climb, parameter counts, pinned outputs, records, figures
data/           cfi_gadgets.json
paper_results/  reported TSP ratios, settings and asset hashes; tables/ and figures/: the records behind each table and figure
MODEL_CARD.md   intended use, data, metrics and limitations of the models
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
