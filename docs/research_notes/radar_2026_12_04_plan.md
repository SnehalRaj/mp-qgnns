# Pre-registered MP-QGNN radar MVPs — 4 December 2026

All experiments use the repository's real `TSPQGNN` path. Lower TSP optimality gap is better. Main remains unchanged; work is isolated on `radar/2026-12-04-mvps`.

## A. Measurement-normalized MP-QGNN readout

- **Source mechanism:** normalize the vector of quantum measurements before the classical loss/head so its shrinking raw scale does not suppress gradients.
- **Smallest faithful adaptation:** apply per-node L2 normalization to the final MP-QGNN embedding/readout vector; compare raw, L2, and a detached-L2 causal control with identical initialization and training. The extended pass uses 10 seeds, 120 TSP-6 training graphs, 700 epochs, 200 held-out graphs at each size, and initial gradients from TSP-4 through TSP-10.
- **Go metric:** L2 reduces the log-gradient slope versus graph size by at least 30%, improves median TSP-7 transfer gap by at least 10% relative, and wins in at least 4/5 paired seeds without worsening TSP-6 by more than 0.5 points.
- **Stop metric:** fewer than 3/5 transfer wins, or median transfer gain below 0.25 points, or any gain disappears under a scalar-norm control.
- **Revision rule:** if raw L2 normalization only changes scale, add a detached-norm control. This preserves the forward pass but removes the normalization derivative, testing whether geometry rather than rescaling caused the result.
- **Paper case:** a positive result would connect a Brookhaven/NTU barren-plateau proposal to fixed-particle equivariant graph circuits and cross-size transfer; a negative result would delimit the claim when local/unitary structure already protects gradients.

## B. Gate-budgeted structure search for MP-QGNNs

- **Source mechanism:** search over discrete circuit structures rather than fixing the circuit and tuning angles only; retain high-performing structures in a replay buffer.
- **Smallest faithful adaptation:** search real MP-QGNN depth and compound-sector choices `(D,k)` using 120 TSP-6 training and 80 validation graphs, rank a replay top set, then retrain the winner and compare with fixed `(D=6,k=3,L=2)`. The extended pass uses eight seeds, 180 search epochs, 350 retraining epochs, and 200 held-out graphs at TSP-6 and TSP-7.
- **Go metric:** selected structure uses at most 70% of the baseline two-register RBS-gate proxy, stays within 0.5 TSP-6 gap points, and improves or matches TSP-7 in at least 4/5 paired seeds.
- **Stop metric:** the search repeatedly selects the baseline/larger models, or compact winners lose more than 1 point on TSP-7, or selection is unstable in more than 2/5 seeds.
- **Revision rule:** if validation-only selection chooses high-variance shallow models, use a one-standard-error rule over the replay top set, selecting the cheapest model statistically indistinguishable from the best validation score. If that larger pass improves TSP-6 but worsens TSP-7, select within the same replay top set using a separate TSP-7 validation split and keep the final TSP-7 test untouched.
- **Paper case:** a positive result would turn the WL/order architecture dial into a resource-aware search problem; a negative result would support the G-QCBM paper's warning that structured discrete targets resist generic circuit search.

## C. Honest MP-QGNN wall-clock crossover audit

- **Source mechanism:** parameter count is not an efficiency measure; time each cumulative training stage and compare against size-matched classical controls.
- **Smallest faithful adaptation:** benchmark real MP-QGNN forward and forward+backward stages for TSP-5 through TSP-10 against a permutation-equivariant classical edge model with parameter count matched within 20%, using 64-graph batches and float64 on one CPU thread. The extended pass uses 80 blocks of 50 calls after 12 warm-ups, plus component timings.
- **Go metric:** obtain stable timing (median coefficient of variation below 10%) and identify either a reproducible >3x overhead or <0.5x speed ratio across at least three sizes, together with a scaling fit whose held-out residual is below 20%.
- **Stop metric:** timing CV remains above 20% after robust measurement, or parameter matching fails by more than 20%, or conclusions reverse under warm-up/batched measurement.
- **Revision rule:** replace naive single-call timing with warm-up plus blocked medians and separately report inference-mode forward and training-step timing; include component timings if the aggregate ratio is misleading.
- **Paper case:** a robust crossover curve would directly strengthen the resource-accounting story of MP-QGNNs and prevent parameter-efficiency claims from being mistaken for practical speedups.

