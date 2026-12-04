# MP-QGNN radar MVP results - 4 December 2026

Branch: `radar/2026-12-04-mvps` from `851537589d61bcce96130b055e5724291e7ea318`. Main was not changed.

All task metrics use the repository's real `TSPQGNN` reduced-basis implementation and greedy tour decoding. A tour gap of 4% means the decoded tour is 4% longer than the known optimum on average; lower is better. Full per-seed and per-timing-block records are in the JSON files under `results/radar_2026_12_04/`.

## A. Measurement-normalized MP-QGNN readout - STOP

- Mechanism: L2-normalize each final node embedding before the edge head. The evidence-driven revision is `detached_l2`: identical forward values, but no derivative through the norm.
- Go metric: at least 30% better gradient-size slope, at least 10% relative TSP-7 transfer improvement, 4/5 paired wins, and at most 0.5 TSP-6 points lost.
- Stop metric: fewer than 3/5 transfer wins, less than 0.25 points gained, or disappearance under the scalar-norm control.
- Extended protocol: seeds 0-9; 120 TSP-6 training graphs; 700 epochs; 200 TSP-6 and 200 TSP-7 test graphs; gradient audit on TSP-4 through TSP-10 with 64 graphs per size.
- Result: raw median gaps were 2.54% (TSP-6) and 4.05% (TSP-7). L2 produced 3.12% and 4.39%, a -0.34 point transfer gain (worse), -8.28% relative gain, and 3/10 paired wins. The log-gradient slope increased from 0.1337 to 0.1469, so the requested reduction was -9.88% (worse). Detached L2 was worse again at 7.05% TSP-7 gap.
- Caveat: this repository exposes exact reduced-basis embedding amplitudes to the edge head; it is not a finite-shot Pauli-measurement experiment. This is an architecture-specific boundary, not a refutation of the paper's simplified Haar theorem.
- Runtime: 3,335.3 seconds.
- Paper / novelty / likely-impact scores: 3/10, 4/10, 5/10.

## B. Gate-budgeted structure search - STOP

- Mechanism: search over `(D, k, layers)`, keep a replay top set, and choose a cheaper structure rather than tuning only angles.
- Go metric: at most 70% of the baseline gate proxy, at most 0.5 TSP-6 points lost, and at least 4/5 larger-graph transfer non-losses.
- Stop metric: more than 1 TSP-7 point lost, more than three distinct selections across seeds, or repeated selection of baseline/larger structures.
- Extended protocol: eight seeds; 120 TSP-6 training, 80 TSP-6 validation, 80 TSP-7 validation, 200 TSP-6 test and 200 TSP-7 test graphs; seven real MP-QGNN structures; 180 search and 350 retraining epochs.
- First revision: replace the naive validation winner with the cheapest replay-top model within one standard error. It improved TSP-6 slightly but worsened TSP-7 and used 83% of the gate proxy.
- Second revision: choose within the replay top set using a separate TSP-7 validation split, leaving the final TSP-7 test untouched.
- Result: the transfer-aware selection improved median TSP-6 gap from 1.76% to 1.61%, but worsened TSP-7 from 3.04% to 3.53%, used 91.7% of the baseline gate proxy, produced only 3/8 transfer non-losses, and selected four distinct structures.
- Caveat: this is a faithful discrete MP-QGNN search MVP, not a reproduction of the paper's transformer policy. The resource count is an RBS-operation proxy, not transpiled hardware depth.
- Runtime: 385.1 seconds for the first extended pass plus 463.7 seconds for the transfer-aware pass.
- Paper / novelty / likely-impact scores: 5/10, 6/10, 6/10.

## C. Honest wall-clock crossover audit - STOP

- Mechanism: compare real MP-QGNN forward and forward+backward execution with a permutation-equivariant classical edge model matched within 20% of its parameter count.
- Go metric: block CV below 10%, a stable ratio above 3x or below 0.5x at three or more sizes, and an MP-QGNN held-out scaling residual below 20%.
- Stop metric: CV remains above 20% after robust measurement, parameter mismatch exceeds 20%, or the conclusion reverses after warm-up/blocking.
- Extended protocol: TSP-5 through TSP-10; batch 64; float64; one CPU thread; 80 blocks of 50 calls after 12 warm-ups; inference, training-step, feature and head timings. MP-QGNN has 7,145 parameters and the classical control 6,976 (2.37% mismatch).
- Revision: naive single-call timing had a 114% CV outlier. Replaced it with repeated-call blocks, warm-up, medians, separate inference/training stages, and component timing.
- Result: the MP-QGNN training step remained 4.38x to 5.99x slower across all six sizes, and its TSP-10 held-out power-law residual was 14.4%. Maximum block CV was still 22.4%, so the strict stability criterion failed and the decision remains STOP.
- Caveat: this is the repository's CPU reduced-basis simulation path. It does not predict QPU latency, shots, queue time, error mitigation or monetary cost.
- Runtime: 1,453.7 seconds.
- Paper / novelty / likely-impact scores: 6/10, 4/10, 7/10.

## Commands

```bash
PYTHONPATH=/workspace/scratch/ac214be1b191/pydeps-2026-11-20:$PWD/src python -m pytest -q
PYTHONPATH=/workspace/scratch/ac214be1b191/pydeps-2026-11-20:$PWD/src python experiments/radar_2026_12_04.py normalization --out results/radar_2026_12_04/normalization.json
PYTHONPATH=/workspace/scratch/ac214be1b191/pydeps-2026-11-20:$PWD/src python experiments/radar_2026_12_04.py search --out results/radar_2026_12_04/search.json
PYTHONPATH=/workspace/scratch/ac214be1b191/pydeps-2026-11-20:$PWD/src python experiments/radar_2026_12_04.py runtime --out results/radar_2026_12_04/runtime.json
PYTHONPATH=/workspace/scratch/ac214be1b191/pydeps-2026-11-20:$PWD/src python experiments/render_radar_2026_12_04.py
```

## Collaborator questions - not sent

- Giulio Crognaletti and Zoë Holmes: can the low-order-moment spoofer ingest trained cardinality/SNV samples, and which higher-order features should remain hard while coverage and unseen-support mass remain measurable?
- Yuma Nakamura or Varinia Bernales: how would they encode graph-size transfer in the G-QCBM token reward, given that a held-out-size selector still failed on this MP-QGNN test?
- Shabnam Jabeen and Leyan Lyu: can we align timing protocols and parameter-matched controls before extending the CPU audit to simulator/QPU execution accounting?

No email was sent.
