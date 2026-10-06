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
        "n_train": 5000, "seeds": tuple(range(42, 52)), "beam_width": 100,
        "paper": {"tour_ratio": 1.00628, "params": 5813}},
    10: {"num_layers": 1, "num_pyramids": 1, "readout_hidden": 128, "init_std": 0.12,
         "lr": 0.00095, "weight_decay": 3.8e-05, "batch_size": 64, "epochs": 500,
         "n_train": 10000, "seeds": tuple(range(42, 52)), "beam_width": 100,
         "paper": {"tour_ratio": 1.03735, "params": 11149}},
    20: {"num_layers": 1, "num_pyramids": 4, "readout_hidden": 128,
         "init_std": 0.2065658372538762, "lr": 0.002318805386664753,
         "weight_decay": 4.575187589479754e-05, "batch_size": 64, "epochs": 800,
         "n_train": 200000, "seeds": tuple(range(42, 47)), "beam_width": 500,
         "paper": {"tour_ratio": 1.07299, "params": 11399}},
    30: {"num_layers": 1, "num_pyramids": 4, "readout_hidden": 128,
         "init_std": 0.2065658372538762, "lr": 0.002318805386664753,
         "weight_decay": 4.575187589479754e-05, "batch_size": 256, "epochs": 1000,
         "n_train": 10000, "seeds": tuple(range(42, 47)), "beam_width": 500,
         "paper": {"tour_ratio": 1.13043, "params": 11704}},
    50: {"num_layers": 2, "num_pyramids": 4, "readout_hidden": 256,
         "init_std": 0.11475305673608792, "lr": 0.004166486589824649,
         "weight_decay": 8.561905892072425e-05, "batch_size": 128, "epochs": 1200,
         "n_train": 10000, "seeds": (43, 44, 45), "beam_width": 500,
         "paper": {"tour_ratio": 1.21528, "params": 23486}},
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
