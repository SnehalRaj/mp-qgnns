# Scalable Message-Passing Quantum Graph Neural Networks in the Weisfeiler–Leman Hierarchy

[![arXiv](https://img.shields.io/badge/arXiv-2606.26873-b31b1b.svg)](https://arxiv.org/abs/2606.26873)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![PennyLane](https://img.shields.io/badge/PennyLane-0.34+-2a6fdb.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Tests](https://img.shields.io/badge/tests-49%20passing-brightgreen.svg)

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
pytest            # 58 tests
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
| **Fig 3** | Equivariance improves data efficiency on TSP-5 | `pytest tests/test_invariance.py` (graph models); for TSP, `python experiments/check_equivariance.py` measures how far the paper's TSP model is from equivariance (its edge mixing is exact; the model as a whole is not) |
| **Fig 4** | Polynomial gradient variance: no barren plateau | `python experiments/run_trainability.py` |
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
with only the options the five runs used. At the same seed the port and the research code give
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

## Repository structure

```
src/mp_qgnns/
  core/        subsets and iso-type features, exact set-j-WL, compound-pyramid and node-mixing layers, PennyLane circuits
  models/      cfi (EquivariantQGNN, JohnsonGIN, GIN), tsp, qm9
  data_io/     CFI gadgets and synthetic pairs, TSP instances, QM9 molecules
  training/    CFI readout and evaluation, TSP training and decoding, QM9 regression
  configs.py   the paper's TSP and QM9 configurations
  trainability.py   gradient-variance probe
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
