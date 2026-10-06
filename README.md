# Scalable Message-Passing Quantum Graph Neural Networks in the Weisfeiler–Leman Hierarchy

[![arXiv](https://img.shields.io/badge/arXiv-2606.26873-b31b1b.svg)](https://arxiv.org/abs/2606.26873)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![PennyLane](https://img.shields.io/badge/PennyLane-0.34+-2a6fdb.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Tests](https://img.shields.io/badge/tests-65%20passing-brightgreen.svg)

Code for the paper [*Scalable Message-Passing Quantum Graph Neural Networks in the Weisfeiler–Leman Hierarchy*](https://arxiv.org/abs/2606.26873).
The model performs message passing, is permutation equivariant, and sits at a chosen level of the
Weisfeiler-Leman hierarchy. Both a PyTorch reduced-basis backend and a PennyLane circuit backend are
included and checked against each other to machine precision.

## Overview

Graphs are a natural language for relational data in chemistry, biology, and optimisation, and graph
neural networks learn from them through message passing, a single primitive that generalises
convolution and attention. Quantum counterparts have been proposed, but with limited connection to
message passing and few guarantees on performance or scalability. This work builds a quantum graph
neural network that performs message passing, is permutation equivariant, and sits at a chosen level
of the Weisfeiler-Leman hierarchy, the standard measure of how finely a model can tell graphs apart.
As for classical GNNs, training can be done first on small graph instances, which serves as a
pre-training that mitigates the usual trainability issues, and the output is read out at a cost that
stays low as the graph grows. The paper validates the framework in simulations of up to 56 qubits
across three datasets: synthetic graphs that ordinary message passing cannot separate, molecular
property prediction, and the travelling salesman problem.

## Method

The models share one Hamming-weight-preserving operation. A register of D qubits restricted to the
weight-k subspace carries C(D, k) amplitudes; a pyramid of two-qubit RBS gates acts on it as the
k-th compound of an orthogonal matrix. Working with that compound matrix lets the PyTorch model
evolve the C(D, k)-dimensional state directly, while the PennyLane circuit realises the same map on
qubits. For graph separation the node register is the weight-j subspace over the n vertices, and the
mixing is `exp(i * alpha * A_J)` with `A_J` the symmetric Johnson adjacency, which is the weight-j
block of the hopping Hamiltonian `H = sum_{a<b} (X_a X_b + Y_a Y_b) / 2`. Because `A_J` commutes with
vertex relabelling, the model is S_N-equivariant at every parameter value, and the node-register
particle number j sets the Weisfeiler-Leman level it reaches.

![Framework](figures/fig1_framework.png)

*Graph-learning properties (message passing, permutation equivariance, Weisfeiler-Leman expressivity)
and the two-register quantum model. A loader encodes the graph; a trainable evolution on the
embedding register and an equivariant adjacency on the node register alternate over L layers; a
mixing layer couples the registers and a readout returns node and edge features.*

## Installation

```bash
git clone https://github.com/SnehalRaj/mp-qgnns
cd mp-qgnns
pip install -e .
pytest
```

PyTorch Geometric is required only for the real QM9 dataset; everything else runs on numpy, scipy,
torch, and pennylane.

## Reproducing the figures

Commands are indicative: they run the experiment behind each figure on a configuration that finishes
on a laptop. The large-N and full-dataset runs in the paper use the same scripts with larger sizes,
more seeds, and benchmark splits.

![Results](figures/fig2_results.png)

*Numerical validation across three tasks. (a) CFI separation: accuracy rises with the particle number
j and is perfect at the predicted level. (b) QM9 HOMO-LUMO gap error falls with j. (c) Euclidean TSP
tour ratio versus the number of cities.*

| Figure | What it shows | Reproduce |
|---|---|---|
| **Fig 1** | Framework: message passing, permutation equivariance, WL expressivity, and the two-register architecture | schematic (see Methods) |
| **Fig 2a** | CFI separation: accuracy rises with j and is perfect at the predicted level (j=3 for CFI(K3), j=4 for CFI(K4)); a 1-WL GIN stays at chance | `python experiments/run_cfi_climb.py --family k3 --model qgnn` |
| **Fig 2b** | QM9 HOMO-LUMO gap error falls monotonically with j | `python experiments/run_qm9.py --setting subset --seeds 42` (one seed of the five-seed subset run; `--setting full` gives the main-text numbers, see QM9 below) |
| **Fig 2c** | Euclidean TSP tour ratio versus number of cities | `python experiments/generate_tsp.py --n-cities 5`, then `python experiments/run_tsp.py --n-cities 5` (paper configuration and seeds; see TSP below) |
| **Fig 3** | Equivariance improves data efficiency on TSP-5 | `python experiments/run_equivariance.py --sizes 500 --seeds 42` (one run per arm; see below) |
| **Fig 4a** | Polynomial gradient variance: no barren plateau | `python experiments/run_trainability.py --cells 6,3,5 6,3,10` |
| **Fig 4b** | Gradient variance under four initialisations | `python experiments/run_transfer.py --quick` |
| **Fig 5** | Measurement-shot cost of each readout strategy | analysis (see Methods) |

Supporting checks:

```bash
python experiments/run_wl_ground_truth.py        # exact set-j-WL thresholds (K3 -> 3, K4 -> 4)
pytest tests/test_backend_equiv.py tests/test_compound_backend.py \
       tests/test_qm9.py tests/test_tsp.py            # PennyLane == PyTorch
```

Every quantum operation in the package is pinned to its circuit form: the Johnson mixing against
`exp(i*alpha*H)` built from the PennyLane Hamiltonian (1e-12) and against the CFI model's
reduced-basis mixing (1e-10); the RBS pyramid's weight-k block against the k-th compound of its
single-particle block (1e-10); the QM9 mixing at j = 1, 2, 3 (1e-10); the TSP node mixing
against its `SingleExcitation` circuit on the unary subspace at n = 4, 5, 6 (1e-10); and the TSP
final pyramid against its circuit on 2 + 6 wires (1e-12).

The quantum model is simulated in the weight-j subspace, so CFI(K3) (n=18, 816 subsets) runs on a
laptop. At n=40 the subspace has C(40, 4) = 91,390 states; CFI(K4) is reported with the classical
Johnson-GIN, which has the same set-j-WL distinguishing power. Representative CFI(K3) output (five
seeds, `--model qgnn`):

```
  j       test acc   invariance
  1   0.465 +/- 0.073      0.0e+00
  2   0.465 +/- 0.073      0.0e+00
  3   1.000 +/- 0.000      5.6e-03
```

## Data

The certified CFI gadgets (`data/cfi_gadgets.json`) and the synthetic graph pairs and molecules are
included or generated in code. Larger sets are produced or downloaded rather than shipped:
`experiments/generate_tsp.py` writes the TSP splits to `data/tsp/`, and `run_qm9.py` downloads
QM9 through PyTorch Geometric to `data/QM9/` (or `--qm9-root`) on first use. `run_qm9.py` accepts
`--synthetic` so that pipeline runs without any download.

## TSP

`models/tsp.py` is the model that produced the paper's TSP numbers, ported from the research code
with the options the paper's runs used. At the same seed the port and the research code give
identical initial weights, logits and training losses (float32, CPU), and a research checkpoint
loads as it is. `configs.py` holds the configuration of each run as the cluster jobs ran it.

The splits are uniform random instances with LKH tours (`pip install elkai`), drawn with seeds 42
(train), 1042 (val) and 2042 (test). `generate_tsp.py` reproduces the paper's coordinates and tours
exactly (checked at N = 5, 10, 20). `--solver exact` uses brute force instead, which is practical
to about n = 9.

The model is not exactly permutation equivariant: the reload's node-register gates, the final
pyramid over labelled wires and the ordered edge features depend on the city labels.
`check_equivariance.py` prints the gap: 1.70 for TSP-5 at initialisation, on logits no larger
than 1.22. The edge mixing alone is exact.

The cost grows steeply with N. Per-epoch times on a laptop CPU (Apple M2) and, from the paper's
run logs, on a cluster A100 (a MIG slice of one at N = 5, 10, 30):

| N | Train set | Batch | Epochs (max) | Laptop CPU | A100 |
|---|---|---|---|---|---|
| 5 | 5,000 | 64 | 300 | 3 s | ~11 s |
| 10 | 10,000 | 64 | 500 | ~45 s | ~28 s |
| 20 | 200,000 | 64 | 800 | 2.5-5 h | ~25 min |
| 30 | 10,000 | 256 | 1,000 | 40-50 min | ~3 min |
| 50 | 10,000 | 128 | 1,200 | ~8 h (needs ~40 GB) | ~18 min |

Laptop times above TSP-5 are approximate. TSP-5 runs on a laptop (one seed in 8 to 15 minutes),
TSP-10 takes about six hours per seed, and N >= 20 needs a GPU and days per seed. Each run keeps
its best state in `results/checkpoints/`; `run_tsp.py --eval-checkpoint` scores a checkpoint on
the test split, which is how the paper's N >= 20 numbers were obtained (beam width 500).

## Equivariance ablation and trainability

The scripts behind Fig. 3, Fig. 4 and Supplementary Figs. 1-4 are ports of the research drivers
`run_equivariance_validation.py`, `run_trainability_extended.py` and `run_dense_transfer.py`.
Each port was run next to its driver on one machine. The Fig. 3 learning curves agree to the last
bit over 200 epochs, the gradient variances are identical, and every number in the Fig. 4b records
is identical for a three-epoch version of the protocol. Float32 rounding differs between machines.
Against the cluster records, variances at random weights agree to within 1e-5, but training
amplifies the rounding: the Fig. 3 cap values move by 0.3 to 0.4 %, the Fig. 4b transfer arms by
up to 40 %.

**Fig. 3.** `run_equivariance.py` trains three variants of the TSP-5 model
(`configs.EQUIVARIANCE_ARMS`). `equivariant` (5,773 parameters) has no node cascade on reload, a
final pyramid on the embedding wires only, and symmetric edge features with readout width 84.
`fixed_order` (5,813) is the TSP-5 model with its edge gates applied in label order. `benchmark`
(5,813) is the TSP-5 model itself. The paper plots the first two. Under a relabelling of the
cities the logits of `equivariant` move by 1.4e-6, those of the other two by 1.8 and 1.6. Each run
trains for 200 epochs with no early stopping. On a laptop CPU one run at n = 500 takes 4 to 10
minutes; the 18 runs of the figure take 3 to 4 hours and all 27 about 5.

**Fig. 4a, Supplementary Fig. 1 and Table 8.** `run_trainability.py` measures, at each (D, k, N),
the variance over 200 initialisations of the gradient of the mean edge logit for one fixed
instance. The model is the TSP model without edge mixing, norms or scaling, at readout width 32.
Time per initialisation on the laptop (two threads) runs from 0.03 s at (6, 3, 5) to 11 s at
(6, 3, 50), 12 s at (10, 5, 25), 106 s at (8, 4, 50) and 141 s at (14, 7, 10); the last two peak
at 4 GB and 9.5 GB of memory. All 30 recorded cells take about 18 hours, 14 of them for
(8, 4, 50) and (14, 7, 10). The research driver rebuilt the sector indices in Python for every
initialisation (10 to 18 s at (8, 4, 20) and (10, 5, 15), against about 1 s of computation); the
port builds them once per cell.

**Fig. 4b and Supplementary Figs. 2-4.** `run_transfer.py` measures, at fixed weights, the
variance of the training-loss gradient over 32 mini-batches, for four initialisations: random,
the TSP-5 model (single-step transfer), the model trained at the previous N (chained transfer),
and quantum angles of standard deviation 0.01. Only N = 5, 10, 20, 30, 50 have real splits; at
the other N the instances carry random tours as labels, as in the research run. The chained arm
is not reproducible: on random tours the chain does not fit, and the two recorded seeds differ
by up to 3.9e6 times. Training dominates the cost: on the laptop, seed 42 at N = 5 and 6 takes
an hour, most of it for the source model and the chain at N = 5. On the paper's cluster node one
seed took 9 hours to N = 20, then 7, 12 and 45 more for N = 25, 30 and 40.

## QM9

`models/qm9.py` is the model that produced the paper's QM9 numbers, and `data_io/qm9.py` and
`training/qm9.py` follow the research driver that trained it. At the same seed the port and the
research code give identical initial weights, molecule samples, splits and training losses
(float64, CPU), and a research checkpoint loads as it is.

Each round applies exp(i alpha_r A_J) to the subset amplitudes, with one angle per round, and then
re-uploads the subset features. The model has 7,039 / 7,135 / 7,231 parameters at j = 1, 2, 3.
Two of them are the mixing angles; the rest belong to the subset encoders and the head. The count
grows with j because each subset feature carries the j sorted internal degrees.

`configs.py` holds the two settings as the cluster jobs ran them:

| Setting | Molecules | Atom cap | Epochs | Seeds | Test MAE (eV), j = 1 / 2 / 3 |
|---|---|---|---|---|---|
| `full` | 130,000 of 130,831 | 20 | 300 | 42 | 0.460 / 0.282 / 0.236 |
| `subset` | 3,000 | 18 | 100 | 42-46 | 0.611 / 0.469 / 0.448 (mean) |

Both settings draw the molecules with seed 0 and split them 80/10/10 with the run seed. A molecule
above the cap keeps its first atoms. PyG lists the hydrogens last, so 21% of the full sample and
45% of the subset lose between one and nine hydrogens.

The cost is set by the C(n, j) subsets: 18, 153 and 816 in the subset setting, 20, 190 and 1,140 in
the full one. Times on a laptop CPU (Apple M2, three threads, other jobs running) and, from the
paper's run records, on a cluster A100:

| Setting | j | Laptop CPU | A100 |
|---|---|---|---|
| `subset`, one seed | 1 / 2 / 3 | ~1 min / 10-15 min / ~75 min | 25-34 s each |
| `full`, one seed | 1 / 2 / 3 | ~6 h / ~2.5 days / 11-24 days | 51 min / 53 min / 1 h 53 min |

The five-seed subset run takes seven to eight hours on the laptop. In five laptop runs (seed 42 at
j = 1, 2, 3 and seed 43 at j = 1, 2) the best epoch and the validation and test MAE equal the
cluster records to every recorded digit. The full run needs a GPU. Each run keeps its best state in `results/checkpoints/`, and `run_qm9.py --eval-checkpoint`
scores a saved state on the test split of its seed.

## TSP-5 ablations and the readout study

Supplementary Tables 10, 12 and 13 and the main-text GCN comparison come from an earlier TSP-5
protocol: weight decay 1e-4, batch 32, patience 30, the 50,000-instance train split and the
10,000-instance test split (`configs.EARLY_TSP5_PROTOCOL`). Generate the larger splits once:

```bash
python experiments/generate_tsp.py --n-cities 5 --train 50000 --test 10000   # ~2 min, the producer's splits exactly
```

| Result | Command | Recorded cost |
|---|---|---|
| Supp. Table 10, task-level readout | `python experiments/run_readout_task.py --checkpoints DIR` | ~25 min on a laptop from the three checkpoints; 3.7 h with training in the research record |
| Supp. Table 12, variance column | `python experiments/run_gate_ablation.py --variance` | 4 s |
| Supp. Table 12, training | `python experiments/run_gate_ablation.py` | 15 runs, 1.8 h in the research record |
| Supp. Table 13 | `python experiments/run_frozen_ablation.py` | 15 runs, 27 h in the research record |
| Main text, GCN at matched parameters | `python experiments/run_pareto.py` | 45 runs, 51 h in the research record |

Each script takes `--quick` (a few seconds) and `--seeds`. `run_pareto.py --params` prints the
parameter count of every grid point. The Ehrlich arm of Table 12 is `ansatz="ehrlich"` of the TSP
model, a trainable RBS chain along the Ehrlich order; the classical baseline is `models.gcn.TSPGCN`.

Each port was run next to its research driver on one machine, with `torch.compile` off in the
research code. Two epochs on 256 instances give the same validation and test BCE to the last bit for
every arm of Tables 12 and 13 and all 15 grid points of the GCN comparison; tour ratios agree to
1.5e-7, the float32 rounding of the tour lengths. The three research checkpoints of Table 10 load
into `TSPQGNN` as they are, give bit-identical features, and two head epochs give all 33 cells per
seed to the last bit. The variance column comes out at 9.9e-4 and 1.9e-5 (ratio 52.6), equal to the
record. With `torch.compile` on, as in the research runs, outputs move by about 1e-6.

From the checkpoints the heads of Table 10 do not see the random state of the run that wrote them,
which trained the QGNN first, so the cells agree up to the spread of the head training. In that run
the Z+ZZ and 1-RDM features read the Ehrlich-ordered block as if it were in increasing integer order,
and the node correlators use the state after post-quantum scaling, which is not normalised.
`--physical` computes the true 1-RDM and Z correlators.

## Repository structure

```
src/mp_qgnns/
  core/        subsets and iso-type features, exact set-j-WL, compound-pyramid and node-mixing layers, PennyLane circuits
  models/      cfi (EquivariantQGNN, JohnsonGIN, GIN), tsp, qm9
  data_io/     CFI gadgets and synthetic pairs, TSP instances, QM9 molecules
  training/    CFI readout and evaluation, TSP training and decoding, QM9 regression
  configs.py   the paper's TSP and QM9 configurations
  trainability.py   the gradient-variance protocols of Fig. 4
experiments/   one script per figure, plus generate_tsp.py and check_equivariance.py
tests/         exact-WL, invariance, the climb, TSP, QM9, trainability, backend equivalence
data/          cfi_gadgets.json
```

## Citation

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
