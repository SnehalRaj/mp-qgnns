import pytest
import torch

from mp_qgnns.configs import TSP_CONFIGS
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.trainability import a_gates, batch_variance, gradient_variance, transfer_weights


def test_gradient_variance_matches_producer():
    """(D, k, N) = (6, 3, 5), 10 initialisations, from the producer's measure_gradient_variance (f099de03)."""
    row = gradient_variance(5, 6, 3, n_inits=10)
    expected = {
        "trainable_layers.0.0.skew_params": 0.0010641134576871991,
        "trainable_layers.0.1.skew_params": 0.0009585124789737165,
        "trainable_layers.1.0.skew_params": 0.0009026747429743409,
        "trainable_layers.1.1.skew_params": 0.00094668532256037,
        "final_pyramid.angles_a": 0.0001866104721557349,
        "final_pyramid.angles_b": 8.677979349158704e-05,
        "final_pyramid.angles_c": 3.307569159005652e-06,
    }
    assert row["per_param_var"] == pytest.approx(expected, rel=1e-4)
    assert row["quantum_mean_var"] == pytest.approx(0.0005926691195717078, rel=1e-4)
    assert (row["n_quantum_params"], row["n_classical_params"]) == (115, 2745)


def test_gradient_variance_other_register_size():
    row = gradient_variance(6, 4, 2, n_inits=10)
    assert row["quantum_mean_var"] == pytest.approx(0.003937903442679921, rel=1e-4)


def test_batch_variance_matches_producer():
    """Two batches of 32 random-tour instances at a seed-0 TSP-5 model (producer's compute_gradient_variance)."""
    gen = torch.Generator().manual_seed(0)
    coords = torch.rand(64, 5, 2, generator=gen)
    heat = torch.zeros(64, 5, 5)
    for i in range(64):
        perm = torch.randperm(5, generator=gen)
        heat[i, perm, perm.roll(-1)] = 1.0
        heat[i, perm.roll(-1), perm] = 1.0
    torch.manual_seed(0)
    model = build_tsp_model(5, TSP_CONFIGS[5])
    torch.manual_seed(1)
    stats = batch_variance(model, coords, heat, n_batches=2, batch_size=32)
    expected = {"embedding": 5.829984729643911e-06, "other": 0.0007736011175438762,
                "adjacency": 4.172358239884488e-05, "trainable_layers": 0.0002695770235732198,
                "pyramid_a": 0.00013734083040617406, "pyramid_b": 2.9487046049325727e-05,
                "pyramid_c": 4.4670051124739985e-07, "readout": 7.900019227236044e-06,
                "_global": 2.2372420062310994e-05}
    assert list(stats) == list(expected)
    assert {g: s["var_mean"] for g, s in stats.items()} == pytest.approx(expected, rel=1e-4)
    assert sum(s["n_params"] for g, s in stats.items() if g != "_global") == 5813


def test_transfer_keeps_each_gate_and_zeros_the_new_ones():
    torch.manual_seed(0)
    source = build_tsp_model(5, TSP_CONFIGS[5])
    torch.manual_seed(1)
    target = build_tsp_model(7, TSP_CONFIGS[5])
    transfer_weights(source.state_dict(), target, 5)
    old, new = a_gates(5), a_gates(7)
    angles = dict(zip(new, target.final_pyramid.angles_a.tolist()))
    assert all(angles[g] == a for g, a in zip(old, source.final_pyramid.angles_a.tolist()))
    assert all(angles[g] == 0.0 for g in set(new) - set(old))
    assert torch.equal(target.trainable_layers[1][0].skew_params,
                       source.trainable_layers[1][0].skew_params)
    assert torch.equal(target.readout.linear1.weight, source.readout.linear1.weight)
