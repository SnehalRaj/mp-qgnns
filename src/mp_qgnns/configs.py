"""Configurations of the paper's TSP and QM9 runs.

TSP_CONFIGS has one entry per number of cities, copied from the producer runs:
scripts/cluster/run_benchmark_scaled.py (DEFAULT_CONFIGS for N = 5, 10; the HPO
configs results/hpo/tsp20_hpo_20260414_015248.json, tsp30_gold.json and
tsp50_gold.json for N = 20, 30, 50), with the batch sizes the cluster jobs passed
on the command line (256 at N = 30, 128 at N = 50). The ``paper`` entries are the
reported tour ratio and parameter count.

Every TSP run shares TSP_PROTOCOL: Adam on all parameters with cosine annealing to
eta_min over ``epochs``, gradient norm clipped to 1, early stopping on the
validation BCE with ``patience``, the best state restored before testing.
"""

TSP_PROTOCOL = {
    "patience": 50,
    "eta_min": 1e-5,
    "grad_clip": 1.0,
    "n_val": 2000,
    "n_test": 2000,
    "val_batch_size": 64,
    "test_batch_size": 128,
    # data seeds of the train, val and test splits (experiments/generate_tsp.py)
    "split_seeds": {"train": 42, "val": 1042, "test": 2042},
}

TSP_CONFIGS = {
    5: {"num_layers": 2, "num_pyramids": 2, "readout_hidden": 64, "init_std": 0.3,
        "lr": 0.005, "weight_decay": 0.0, "batch_size": 64, "epochs": 300,
        "n_train": 5000, "seeds": tuple(range(42, 52)), "beam_width": 2000,
        "paper": {"tour_ratio": 1.0040281834903162, "seed_sd": 0.000460471575681906, "params": 5813}},
    10: {"num_layers": 1, "num_pyramids": 1, "readout_hidden": 128, "init_std": 0.12,
         "lr": 0.00095, "weight_decay": 3.8e-05, "batch_size": 64, "epochs": 500,
         "n_train": 10000, "seeds": tuple(range(42, 52)), "beam_width": 2000,
         "paper": {"tour_ratio": 1.0201055687163496, "seed_sd": 0.0007391330263176037, "params": 11149}},
    20: {"num_layers": 1, "num_pyramids": 4, "readout_hidden": 128,
         "init_std": 0.2065658372538762, "lr": 0.002318805386664753,
         "weight_decay": 4.575187589479754e-05, "batch_size": 64, "epochs": 800,
         "n_train": 200000, "seeds": tuple(range(42, 47)), "beam_width": 2000,
         "paper": {"tour_ratio": 1.0330439794116597, "seed_sd": 0.0015541218431387122, "params": 11399}},
    30: {"num_layers": 1, "num_pyramids": 4, "readout_hidden": 128,
         "init_std": 0.2065658372538762, "lr": 0.002318805386664753,
         "weight_decay": 4.575187589479754e-05, "batch_size": 256, "epochs": 1000,
         "n_train": 10000, "seeds": tuple(range(42, 47)), "beam_width": 2000,
         "paper": {"tour_ratio": 1.0522582322317275, "seed_sd": 0.0013786790750595862, "params": 11704}},
    50: {"num_layers": 2, "num_pyramids": 4, "readout_hidden": 256,
         "init_std": 0.11475305673608792, "lr": 0.004166486589824649,
         "weight_decay": 8.561905892072425e-05, "batch_size": 128, "epochs": 1200,
         "n_train": 10000, "seeds": (43, 44, 45), "beam_width": 2000,
         "paper": {"tour_ratio": 1.1405458945275233, "seed_sd": 0.016781684604633782, "params": 23486}},
}

# Fig. 3 and Supplementary Table 1: the equivariance ablation on TSP-5, from
# scripts/experiments/run_equivariance_validation.py (learning curves, job 106426).
# Each arm is the TSP-5 model of TSP_CONFIGS with these options. The producer
# called the arms r7_equivariant, symmetry_broken and symmetry_aware; the paper
# plots the first two.
EQUIVARIANCE_ARMS = {
    "equivariant": {"equivariant": True, "readout_hidden": 84},
    "fixed_order": {"adjacency": "fixed"},
    "benchmark": {},
}
EQUIVARIANCE_PROTOCOL = {
    "train_sizes": (500, 1000, 2000),
    "seeds": (42, 43, 44),
    "epochs": 200,
    "lr": 0.005,
    "weight_decay": 1e-4,
    "eta_min": 1e-5,
    "grad_clip": 1.0,
    "batch_size": 32,
    "val_batch_size": 32,
    "n_val": 2000,
    "n_test": 200,
    "test_batch_size": 32,
    "beam_width": 100,
    "record_every": 5,
    # the validation BCE is read at these epochs (0-based), per training-set size
    "caps": {500: 20, 1000: 60, 2000: 100},
}

# Fig. 4a, Supplementary Fig. 1 and Supplementary Table 8: gradient variance at
# random initialisation, from scripts/experiments/run_trainability_extended.py
# (measure_gradient_variance, called by run_fig5a_dk_curves.py and
# run_fig06b_d_scaling.py). The model is the TSP model without edge mixing,
# norms or scaling, with these settings at every (D, k, N).
TRAINABILITY_CONFIG = {
    "num_layers": 2, "num_pyramids": 2, "readout_hidden": 32, "init_std": 0.3,
    "adjacency": None, "batch_norm": False, "layer_norm": False, "post_scaling": False,
}
TRAINABILITY_PROTOCOL = {"n_inits": 200, "seed_base": 0, "input_seed": 42}
# (D, k) -> the N of each recorded cell: 27 cells for Fig. 4a and the N sweep,
# and the D sweep at N = 10.
TRAINABILITY_CELLS = {
    (6, 3): (5, 8, 10, 12, 15, 20, 25, 30, 40, 50),
    (8, 4): (5, 8, 10, 12, 15, 20, 25, 30, 40, 50),
    (10, 5): (5, 8, 10, 12, 15, 20, 25),
    (4, 2): (10,),
    (12, 6): (10,),
    (14, 7): (10,),
}

# Fig. 4b and Supplementary Figs. 2-4: gradient variance over mini-batches under
# four initialisations, from scripts/experiments/run_dense_transfer.py. The
# model is the TSP-5 model of TSP_CONFIGS at every N. Real splits exist for
# ``real_data``; at every other N the producer drew random coordinates with
# random tours as labels, and so does the port.
TRANSFER_PROTOCOL = {
    "ns": (5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50),
    "seeds": (42, 43),
    "source_n": 5,
    "identity_init_std": 0.01,
    "lr": 0.005,
    "weight_decay": 0.0,
    "eta_min": 1e-5,
    "grad_clip": 1.0,
    "batch_size": 32,
    "val_batch_size": 32,
    "patience": 50,
    "source_epochs": 300,
    "chain_epochs": 200,
    "n_train": 5000,
    "n_val": 500,
    "n_grad": 1000,
    "grad_batches": 50,
    "real_data": (5, 10, 20, 30, 50),
}

# QM9: the producer is scripts/cluster/run_qm9_clean_jsweep.py with the arguments of
# slurm/qm9_clean_full130k.sh (job 91554, the main-text numbers) and
# slurm/qm9_clean_gap_5seed.sh (job 91422, the five-seed subset). The ``paper``
# entries are the recorded test MAE in eV per (j, seed) and the parameter counts.
QM9_PROTOCOL = {
    "target": 4,            # HOMO-LUMO gap, eV
    "subset_seed": 0,       # seed of the uniform molecule sample
    "D": 6, "k": 3, "num_rounds": 2, "encoder_hidden": 32, "readout_hidden": 32,
    "alpha_init_std": 0.3,
    "lr": 1e-3, "weight_decay": 1e-4, "eta_min": 1e-5, "batch_size": 64,
}

QM9_CONFIGS = {
    "full": {"n_subset": 130000, "max_nodes_cap": 20, "epochs": 300, "seeds": (42,),
             "paper": {"params": {1: 7039, 2: 7135, 3: 7231},
                       "test_mae": {1: {42: 0.45998}, 2: {42: 0.28238}, 3: {42: 0.2356}}}},
    "subset": {"n_subset": 3000, "max_nodes_cap": 18, "epochs": 100, "seeds": tuple(range(42, 47)),
               "paper": {"params": {1: 7039, 2: 7135, 3: 7231},
                         "test_mae": {
                             1: {42: 0.63529, 43: 0.61822, 44: 0.58753, 45: 0.63234, 46: 0.58189},
                             2: {42: 0.47463, 43: 0.42084, 44: 0.46082, 45: 0.48771, 46: 0.49915},
                             3: {42: 0.46518, 43: 0.40569, 44: 0.42396, 45: 0.47554, 46: 0.47073}}}},
}

# Supplementary Tables 10, 12 and 13 and the main-text GCN comparison: the earlier
# TSP-5 protocol of the producer's drivers run_measurement_comparison.py,
# run_ablation_experiment.py, run_pyramid_isolation.py and run_pareto_experiment.py.
# The model is the TSP-5 model of TSP_CONFIGS; the training differs from
# TSP_PROTOCOL: weight decay 1e-4, batch 32 throughout, patience 30, the
# 50,000-instance train split and the 10,000-instance test split.
EARLY_TSP5_PROTOCOL = {
    "epochs": 300, "lr": 0.005, "weight_decay": 1e-4, "eta_min": 1e-5, "grad_clip": 1.0,
    "batch_size": 32, "val_batch_size": 32, "test_batch_size": 32, "patience": 30,
    "n_train": 50000, "n_val": 2000, "n_test": 10000, "beam_width": 100,
}

# Supplementary Table 10 (results/measurement_comparison/comparison_20260426_141003.json).
# The QGNN trains for all 300 epochs (no early stopping) and keeps its best
# validation state; each head then trains on the exact features of the train split.
READOUT_TASK_PROTOCOL = {
    "seeds": (42, 456, 1024), "head_hidden": 64, "head_epochs": 100, "head_lr": 1e-3,
    "head_weight_decay": 1e-4, "head_batch_size": 64, "noise_trials": 5,
    "shots": (100, 500, 1000, 5000, 10000, 50000, 100000),
}

# Supplementary Table 12. Training arms (results/ablation_20260312_192307.json);
# "identity" sets every quantum angle to zero and freezes it. The variance column
# (results/trainability_scaling/20260331_165902/sweep3_layer_comparison.json,
# run_trainability_scaling.py) is trainability.gradient_variance at one cell,
# averaged over the trainable-layer tensors only.
GATE_ABLATION_SEEDS = (42, 123, 456, 789, 1024)
GATE_ABLATION_ARMS = {"pyramid": {}, "ehrlich": {"ansatz": "ehrlich"}, "identity": {}}
GATE_VARIANCE_CELL = {"N": 10, "D": 6, "k": 3, "n_inits": 100}

# Supplementary Table 13 (results/pyramid_isolation_20260411_215619.json).
# "freeze_quantum" fixes the trainable layers and the final pyramid at their
# initial values (the table's classical-only row); "freeze_classical" fixes
# everything else (quantum-only).
FROZEN_SEEDS = (42, 123, 456, 789, 1024)
FROZEN_REGIMES = ("full", "freeze_quantum", "freeze_classical")

# Main text, TSP section: the GCN against the QGNN on TSP-5
# (results/pareto_tsp5_20260411_222639.json). Epochs and learning rate follow
# the parameter count: (bound, epochs, lr), first bound above the count wins.
PARETO_SEEDS = (42, 123, 456)
PARETO_SCHEDULE = ((2000, 200, 0.01), (20000, 300, 0.005), (float("inf"), 500, 0.003))
PARETO_GCN_GRID = ((8, 1), (16, 1), (24, 2), (32, 2), (48, 2), (64, 2), (64, 3))  # (hidden, depth)
PARETO_QGNN_GRID = ((1, 1), (1, 2), (1, 3), (2, 1), (3, 1), (2, 2), (2, 3), (3, 2))  # (layers, pyramids)
PARETO_QGNN = {"readout_hidden": 32, "init_std": 0.3}
