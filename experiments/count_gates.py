"""Gate count of one forward pass of the TSP model as a circuit (Supplementary Note 11).

    python experiments/count_gates.py

Counts two-qubit Givens (RBS) rotations block by block for the configuration of
every reported TSP run (configs.TSP_CONFIGS), following models/tsp.py:

  node init      N - 1 Givens prepare the uniform one-city state (first layer)
  node reload    N - 1 Givens re-prepare it before every later load
  loader         19 Givens per city per layer, each controlled on that city's qubit
  adjacency      C(N, 2) Givens per layer
  evolution      15 Givens per pyramid (D = 6), P pyramids per layer
  final pyramid  C(N + 6, 2) Givens over all wires, once

CNOTs use 2 per Givens and 4 per controlled Givens, before routing. The learnable
scaling between the last layer and the final pyramid has no circuit form and is
not counted. Writes results/gate_counts.json.
"""
import time
from math import comb

from common import save
from mp_qgnns.configs import TSP_CONFIGS

D, EMB = 6, 20


def count(n, layers, pyramids):
    blocks = {"node_init": n - 1, "node_reload": (layers - 1) * (n - 1),
              "loader_controlled": layers * n * (EMB - 1), "adjacency": layers * comb(n, 2),
              "evolution": layers * pyramids * comb(D, 2), "final_pyramid": comb(n + D, 2)}
    givens = sum(blocks.values())
    cnots = 2 * (givens - blocks["loader_controlled"]) + 4 * blocks["loader_controlled"]
    return blocks, givens, cnots


def main():
    started = time.time()
    rows = {}
    print(f"{'N':>3} {'L':>2} {'P':>2} {'qubits':>6} {'init':>5} {'reload':>6} {'loader':>7} "
          f"{'adjacency':>9} {'evolution':>9} {'final':>6} {'Givens':>7} {'CNOTs':>7}")
    for n, cfg in TSP_CONFIGS.items():
        blocks, givens, cnots = count(n, cfg["num_layers"], cfg["num_pyramids"])
        rows[n] = {"layers": cfg["num_layers"], "pyramids": cfg["num_pyramids"], "qubits": n + D,
                   **blocks, "givens": givens, "cnots": cnots}
        print(f"{n:>3} {cfg['num_layers']:>2} {cfg['num_pyramids']:>2} {n + D:>6} {blocks['node_init']:>5} "
              f"{blocks['node_reload']:>6} {blocks['loader_controlled']:>7} {blocks['adjacency']:>9} "
              f"{blocks['evolution']:>9} {blocks['final_pyramid']:>6} {givens:>7,} {cnots:>7,}")
    save("gate_counts", {"rows": rows}, started)


if __name__ == "__main__":
    main()
