"""The TSP-5 studies of Supplementary Tables 10, 12, 13 and the GCN comparison, against the producer (f099de03)."""
import numpy as np
import pytest
import torch

from mp_qgnns.configs import (EARLY_TSP5_PROTOCOL, PARETO_GCN_GRID, PARETO_QGNN, PARETO_QGNN_GRID,
                              TSP_CONFIGS)
from mp_qgnns.models.gcn import TSPGCN
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.readout import OneRDM
from mp_qgnns.trainability import gradient_variance
from mp_qgnns.training.tsp import fit, freeze
from mp_qgnns.tsp_readout import FeatureHead, features, one_rdm, sector_states, train_head

COORDS = torch.tensor([[[0.10, 0.20], [0.80, 0.30], [0.45, 0.90], [0.25, 0.65], [0.70, 0.75]],
                       [[0.05, 0.95], [0.60, 0.10], [0.35, 0.40], [0.90, 0.85], [0.15, 0.55]]])
IU = torch.triu_indices(5, 5, offset=1)


def count(model, trainable=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable)


def random_tours(n_instances, gen):
    heat = torch.zeros(n_instances, 5, 5)
    for i in range(n_instances):
        perm = torch.randperm(5, generator=gen)
        heat[i, perm, perm.roll(-1)] = heat[i, perm.roll(-1), perm] = 1.0
    return heat


@pytest.mark.parametrize("options, total, trainable", [
    ({}, 5813, 5813), ({"ansatz": "ehrlich"}, 5829, 5829),
    ({"freeze": "quantum"}, 5813, 5698), ({"freeze": "classical"}, 5813, 115),
])
def test_ablation_parameter_counts(options, total, trainable):
    model = build_tsp_model(5, {**TSP_CONFIGS[5], **options})
    if "freeze" in options:
        freeze(model, options["freeze"])
    assert (count(model), count(model, trainable=True)) == (total, trainable)


def test_pareto_parameter_counts():
    """The grid of results/pareto_tsp5_20260411_222639.csv."""
    gcn = [count(TSPGCN(h, d)) for h, d in PARETO_GCN_GRID]
    qgnn = [count(build_tsp_model(5, {**TSP_CONFIGS[5], **PARETO_QGNN, "num_layers": L, "num_pyramids": P}))
            for L, P in PARETO_QGNN_GRID]
    assert gcn == [305, 993, 3433, 5857, 12625, 21953, 30721]
    assert qgnn == [3020, 3035, 3050, 3095, 3170, 3125, 3155, 3215]


def test_ehrlich_model_matches_producer():
    """Seed-0 logits of the producer's pyramid_type="hwk" model."""
    torch.manual_seed(0)
    model = build_tsp_model(5, {**TSP_CONFIGS[5], "ansatz": "ehrlich"}).eval()
    with torch.no_grad():
        logits = model(COORDS)
    expected = [[0.158809, 0.386081, 0.256813, 0.415432, -0.371395,
                 0.663674, -0.353117, 0.843088, -0.083775, -0.069985],
                [-0.021766, 0.066848, 0.033742, 0.059783, 0.392178,
                 -0.181118, -0.115705, -0.026593, -0.228671, -0.181388]]
    assert torch.allclose(logits[:, IU[0], IU[1]], torch.tensor(expected), atol=1e-5)


def test_ehrlich_layer_is_orthogonal():
    torch.manual_seed(0)
    layer = build_tsp_model(5, {**TSP_CONFIGS[5], "ansatz": "ehrlich"}).trainable_layers[0][0].double()
    u = layer(torch.eye(20, dtype=torch.float64)).detach()
    assert torch.allclose(u.T @ u, torch.eye(20, dtype=torch.float64), atol=1e-12)


def test_ehrlich_gradient_variance_matches_producer():
    """(N, D, k) = (6, 6, 3), 10 initialisations, the producer's measure_gradient_variance(pyramid_type="hwk")."""
    row = gradient_variance(6, 6, 3, n_inits=10, ansatz="ehrlich")
    expected = {
        "trainable_layers.0.0.angles": 1.3068600310361944e-05,
        "trainable_layers.0.1.angles": 1.1484889000712428e-05,
        "trainable_layers.1.0.angles": 1.9761486328206956e-05,
        "trainable_layers.1.1.angles": 1.963333306775894e-05,
        "final_pyramid.angles_a": 0.0001585735153639689,
        "final_pyramid.angles_b": 0.00011732845450751483,
        "final_pyramid.angles_c": 3.940604528906988e-06,
    }
    assert row["per_param_var"] == pytest.approx(expected, rel=1e-4)
    assert (row["n_quantum_params"], row["n_classical_params"]) == (142, 2745)


def test_gcn_matches_producer():
    """Seed-0 logits of the producer's ConfigurableGCN(16, 2) with the Pareto options."""
    torch.manual_seed(0)
    model = TSPGCN(16, 2).eval()
    with torch.no_grad():
        logits = model(COORDS)
    expected = [[-0.575261, -0.389449, -0.352849, -0.411342, -0.32461,
                 -0.243279, -0.343355, -0.088508, -0.217343, -0.078058],
                [-0.450766, -0.300628, -0.415401, -0.353071, -0.252442,
                 -0.321993, -0.29431, -0.111488, -0.141123, -0.161689]]
    assert torch.allclose(logits[:, IU[0], IU[1]], torch.tensor(expected), atol=1e-5)
    assert (logits.diagonal(dim1=1, dim2=2) == -1e9).all()


def test_readout_features_match_producer():
    """Features of a seed-0 TSP-5 model, from the producer's run_measurement_comparison.py."""
    torch.manual_seed(0)
    model = build_tsp_model(5, TSP_CONFIGS[5])
    f = features(model, sector_states(model, COORDS, 32))
    assert {k: tuple(v.shape) for k, v in f.items()} == {
        "amplitude": (2, 5, 20), "node_zz": (2, 5, 5), "embedding_zz": (2, 5, 21), "rdm": (2, 5, 36)}
    node_zz = [[0.0, 0.155673, 0.863209, 0.681526, -0.008356],
               [0.155673, 0.0, 0.220261, 0.046652, -0.550111],
               [0.863209, 0.220261, 0.0, 0.745102, 0.044633],
               [0.681526, 0.046652, 0.745102, 0.0, -0.136826],
               [-0.008356, -0.550111, 0.044633, -0.136826, 0.0]]
    emb_zz = [0.277674, -0.23368, -0.394001, -0.063272, 0.060784, 0.352495, -0.239225,
              -0.657147, -0.544833, 0.151451, 0.289754, -0.05002, -0.070142, -0.670558,
              0.029945, 0.32567, -0.201165, -0.417338, -0.044031, -0.666664, -0.235698]
    rdm = [0.361163, -0.116479, 0.198817, 0.142669, 0.05297, 0.006654, -0.116479, 0.61684,
           -0.139434, -0.030606, -0.297602, -0.021129, 0.198817, -0.139434, 0.697001,
           -0.010073, -0.076214, 0.079805, 0.142669, -0.030606, -0.010073, 0.531636,
           -0.088387, -0.268285, 0.05297, -0.297602, -0.076214, -0.088387, 0.469608,
           -0.065368, 0.006654, -0.021129, 0.079805, -0.268285, -0.065368, 0.323753]
    assert torch.allclose(f["node_zz"][0], torch.tensor(node_zz), atol=1e-5)
    assert torch.allclose(f["embedding_zz"][0, 0], torch.tensor(emb_zz), atol=1e-5)
    assert torch.allclose(f["rdm"][0, 0], torch.tensor(rdm), atol=1e-5)


def test_physical_rdm_is_the_one_rdm():
    """With ``physical`` the features are the 1-RDM of each city's normalised block."""
    torch.manual_seed(0)
    model = build_tsp_model(5, TSP_CONFIGS[5]).double()
    psi = sector_states(model, COORDS.double(), 32)
    gamma = features(model, psi, physical=True)["rdm"].view(2, 5, 6, 6).numpy()
    assert np.allclose(np.trace(gamma, axis1=2, axis2=3), 3)
    phi = torch.randn(4, 20, dtype=torch.float64)
    phi = phi / phi.norm(dim=-1, keepdim=True)
    assert np.allclose(one_rdm(phi, 6, 3).numpy(), OneRDM(6, 3)(phi.numpy()), atol=1e-14)


def test_head_training_matches_producer():
    """Two epochs of the producer's train_mlp_head on 64 random instances."""
    gen = torch.Generator().manual_seed(0)
    f = torch.randn(64, 5, 21, generator=gen)
    heat = random_tours(64, gen)
    torch.manual_seed(0)
    head = FeatureHead(21, 61)
    cfg = {"head_lr": 1e-3, "head_weight_decay": 1e-4, "head_epochs": 2, "eta_min": 1e-5,
           "head_batch_size": 64, "grad_clip": 1.0}
    assert train_head(head, f, heat, cfg) == pytest.approx(0.6893290877342224, rel=1e-6)


@pytest.mark.parametrize("arm, expected", [("ehrlich", 0.6899821758270264), ("identity", 0.6826553344726562)])
def test_ablation_training_matches_producer(arm, expected):
    """Best validation BCE after two epochs, from the producer's run_ablation_experiment.train_model."""
    gen = torch.Generator().manual_seed(0)
    torch.randn(64, 5, 21, generator=gen)
    heat = random_tours(64, gen)
    coords = torch.rand(96, 5, 2, generator=gen)
    heat = torch.cat([heat, heat[:32]])
    torch.manual_seed(42)
    np.random.seed(42)
    model = build_tsp_model(5, {**TSP_CONFIGS[5], "ansatz": "ehrlich" if arm == "ehrlich" else "pyramid"})
    if arm == "identity":
        freeze(model, "quantum", zero=True)
    res = fit(model, (coords[:64], heat[:64]), (coords[64:], heat[64:]), {**EARLY_TSP5_PROTOCOL, "epochs": 2},
              patience=EARLY_TSP5_PROTOCOL["patience"])
    assert res["best_val_bce"] == pytest.approx(expected, rel=1e-6)
