# MP-QGNN radar experiment plan - 11 December 2026

All thresholds below were fixed before looking at experiment results.  The base
implementation is `SnehalRaj/mp-qgnns` at commit `8515375`.  Each experiment
uses exact TSP labels from the repository's real data path; no synthetic oracle
or surrogate model is used.

## A. Physical observable readout

- **Mechanism.** Replace the current amplitude-level edge head (which assumes
  access to all weight-k amplitudes) by features obtainable from the embedding
  register's one-particle reduced density matrix: all Z occupations, then Z plus
  ring hopping coherences, then Z plus all hopping coherences.  The latter two
  are the evidence-driven revision if Z-only discards too much information.
- **GO.** On held-out TSP-6, the best physical readout has median greedy tour gap
  no more than 3.0 percentage points above the amplitude head, wins or ties on
  at least 3/5 seeds, and uses at most 6 measurement settings.
- **STOP.** Even the full one-body readout is more than 8.0 gap points worse than
  the amplitude head, or fewer than 2/5 seeds are within 3.0 points.
- **Paper case.** A positive result removes an unphysical tomography assumption
  from MP-QGNN while producing an explicit accuracy-versus-settings curve.

## B. Coherent inter-layer state

- **Mechanism.** Compare the existing coherent two-layer MP-QGNN against an
  ideal measurement/re-encoding boundary that maps amplitudes to their absolute
  values between layers (computational-basis probabilities followed by
  square-root state preparation).  If the hard boundary is destructive, revise
  to a 50:50 coherent/magnitude boundary to measure the transition.
- **GO.** The coherent model improves the median held-out TSP-6 gap by at least
  2.0 points over the hard boundary, wins on at least 4/5 paired seeds, and the
  partial-boundary result lies between them.
- **STOP.** The coherent advantage is below 0.5 point or appears in fewer than
  3/5 seeds.
- **Paper case.** This is a direct ablation of whether coherent information
  between message-passing rounds matters, rather than a generic QNN benchmark.

## C. Adaptive finite-shot allocation

- **Mechanism.** Deploy trained MP-QGNN edge probabilities with Bernoulli shot
  sampling.  Compare uniform allocation with two sequential policies at the
  same per-instance budget: first threshold uncertainty around 0.5; after
  inspecting failure modes, revise to rank-margin allocation, which targets the
  close edge rankings used by greedy TSP decoding.
- **GO.** At a fixed 16-shots-per-undirected-edge budget, the revised policy
  recovers at least 50% of the excess tour gap between the uniform finite-shot
  decoder and exact probabilities, improves at least 4/5 seeds, and has no more
  than 1.0 point degradation from exact decoding.
- **STOP.** It improves fewer than 3/5 seeds or recovers less than 15% of the
  excess gap.
- **Paper case.** A positive result connects shot scheduling to the downstream
  combinatorial decoder, showing why generic confidence targets can be wrong.

## Evidence-driven revisions after the first pass

- **Physical readout:** Z occupations alone lost signal, so the pre-registered
  one-body coherence variants were run.  Ring-local coherences met the GO rule;
  five untouched confirmation seeds were then added without changing the rule.
- **Inter-layer boundary:** the magnitude boundary unexpectedly beat the
  coherent baseline, while the 50:50 interpolation was worse than both.  A
  causal control retained the same forward magnitude values but detached the
  boundary gradient; its performance fell back to the interpolation range,
  identifying an optimization-gradient confound rather than a representation
  benefit from discarding signs.
- **Shot allocation:** threshold uncertainty failed because greedy decoding is
  rank-based.  The planned rank-margin revision also failed at the identical
  240-shot budget, including on five untouched confirmation seeds.

