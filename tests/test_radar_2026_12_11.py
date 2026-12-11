import importlib.util
from pathlib import Path

import torch


SPEC = importlib.util.spec_from_file_location("radar", Path(__file__).parents[1] / "experiments" / "radar_2026_12_11.py")
radar = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(radar)


def test_one_rdm_occupations_sum_to_particle_number():
    readout = radar.OneRDMReadout(6, 3, "z_all")
    x = torch.randn(4, 5, 20, dtype=torch.float64)
    x = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    obs = readout(x)
    assert obs.shape == (4, 5, 21)
    assert torch.allclose(obs[..., :6].sum(-1), torch.full((4, 5), 3.0), atol=1e-10)
    assert readout.settings <= 7


def test_boundary_modes_have_same_shapes_and_different_values():
    torch.manual_seed(0)
    coords = torch.rand(2, 6, 2, dtype=torch.float64)
    a = radar.BoundaryTSPQGNN(6, boundary="coherent")
    b = radar.BoundaryTSPQGNN(6, boundary="magnitude"); b.load_state_dict(a.state_dict())
    assert a(coords).shape == b(coords).shape == (2, 6, 6)
    assert not torch.allclose(a(coords), b(coords))


def test_allocators_preserve_budget():
    rng = torch.Generator().manual_seed(0)
    p = torch.rand(6, 6, generator=rng, dtype=torch.float64).numpy()
    p = (p + p.T) / 2
    for fn in (radar.allocate_threshold, radar.allocate_rank):
        shots = fn(p, 240)
        assert int(shots[torch.triu_indices(6, 6, 1).numpy()[0], torch.triu_indices(6, 6, 1).numpy()[1]].sum()) == 240

