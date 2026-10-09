"""Tests for the reported decoder and the ordered prediction cache."""
from itertools import permutations
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mp_qgnns.configs import TSP_CONFIGS
from mp_qgnns.models.tsp import build_tsp_model
from mp_qgnns.training.tsp import beam_search, tour_ratios
from mp_qgnns.tsp_decoder import (batch_bounds, beam_candidates, closed_cycle, collect_predictions,
                                  evaluate_predictions, five_starts, headline_tour_ratios,
                                  legacy_ratios, sha256_file)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("decoder_cli", ROOT / "experiments/tsp_decoder.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


@pytest.mark.parametrize("n,starts", [(5,(0,1,2,3,4)), (10,(0,2,4,6,8)),
                                      (20,(0,4,8,12,16)), (30,(0,6,12,18,24)),
                                      (50,(0,10,20,30,40))])
def test_fixed_starts(n, starts):
    assert five_starts(n) == starts


@pytest.mark.parametrize("n,width", [(5,2000), (6,1), (6,20), (6,500)])
def test_start_zero_candidates_preserve_original_decoder(n, width):
    logp = torch.rand(3,n,n, generator=torch.Generator().manual_seed(72)).log()
    tours, scores = beam_candidates(logp, width, 0)
    best = tours[torch.arange(3), scores.argmax(dim=-1)]
    assert torch.equal(best, beam_search(logp, width))


def test_exhaustive_closed_tour_oracle():
    logp = torch.rand(3,6,6, generator=torch.Generator().manual_seed(18)).log()
    tours, scores = closed_cycle(logp, beam_width=120)
    for b in range(3):
        possible = [(0,) + p for p in permutations(range(1,6))]
        oracle = max(sum(logp[b,t[i],t[(i+1)%6]].item() for i in range(6)) for t in possible)
        assert scores[b].item() == pytest.approx(oracle, abs=1e-6)
        actual = sum(logp[b,tours[b,i],tours[b,(i+1)%6]].item() for i in range(6))
        assert actual == pytest.approx(oracle, abs=1e-6)


def test_closing_edge_changes_selection():
    logp = torch.full((1,5,5), -5.0)
    for a,b in zip([0,1,2,3], [1,2,3,4]):
        logp[0,a,b] = -0.1
    for a,b in zip([0,4,3,2,1], [4,3,2,1,0]):
        logp[0,a,b] = -0.2
    candidates, _ = beam_candidates(logp, 24, 0)
    legacy = beam_search(logp,24)
    best,_ = closed_cycle(logp,24,starts=(0,))
    assert not torch.equal(best,legacy)
    assert any(torch.equal(best[0],tour) for tour in candidates[0])


def test_selection_ignores_coordinates_and_chunk_size():
    gen = torch.Generator().manual_seed(21)
    logp = torch.rand(7,5,5,generator=gen).log().numpy()
    coords = torch.rand(7,5,2,generator=gen).numpy()
    one = evaluate_predictions(logp,coords,np.ones(7),chunk=2)
    two = evaluate_predictions(logp,100*coords,np.ones(7),chunk=7)
    assert np.array_equal(one['tours'],two['tours'])
    assert np.array_equal(one['scores'],two['scores'])
    assert np.allclose(two['ratios'],100*one['ratios'])


def test_first_start_wins_ties():
    logp = torch.zeros(2,5,5)
    tours, scores = closed_cycle(logp,24,starts=(2,0))
    assert (tours[:,0] == 2).all()
    assert (scores == 0).all()


def test_forward_preserves_batch_boundaries_and_order():
    class BatchProbe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = []
        def forward(self,coords):
            ids = coords[:,0,0]
            self.seen.append(ids.tolist())
            return (ids + ids.mean())[:,None,None].expand(-1,5,5) / 300
    coords = torch.zeros(257,5,2)
    coords[:,0,0] = torch.arange(257)
    model = BatchProbe()
    cache = collect_predictions(model,coords)
    assert model.seen == [list(range(128)),list(range(128,256)),[256]]
    assert batch_bounds(257) == [(0,128),(128,256),(256,257)]
    assert cache['logits'][128,0,0] == pytest.approx((128+191.5)/300)
    expected = torch.log(torch.sigmoid(torch.from_numpy(cache['logits'])).clamp(min=1e-10)).numpy()
    assert np.array_equal(cache['legacy_log_probs'],expected)


def test_real_model_cache_matches_existing_evaluator():
    torch.manual_seed(23)
    model = build_tsp_model(5,TSP_CONFIGS[5])
    coords = torch.rand(129,5,2)
    lengths = np.ones(129)
    cache = collect_predictions(model,coords)
    expected = tour_ratios(model,coords,lengths,500)
    actual = legacy_ratios(cache['legacy_log_probs'],coords.numpy(),lengths)
    assert np.array_equal(actual,expected)
    direct = headline_tour_ratios(model,coords,lengths)
    cached = evaluate_predictions(cache['legacy_log_probs'],coords.numpy(),lengths)['ratios']
    assert np.array_equal(direct,cached)
    with pytest.raises(ValueError,match='128'):
        headline_tour_ratios(model,coords,lengths,batch_size=64)


def test_record_hashes_and_seed_statistics():
    cli.verify_records(None)
    for n,cfg in TSP_CONFIGS.items():
        record = json.loads((cli.RECORDS/f'tsp{n}-test.json').read_text())
        assert cfg['paper']['tour_ratio'] == record['mean']
        assert cfg['paper']['seed_sd'] == record['sd_over_seeds']
        assert cfg['beam_width'] == 2000


@pytest.mark.parametrize("checkpoint_format", ["public", "cluster"])
def test_cache_cli_and_hash_guard(tmp_path, checkpoint_format):
    import pickle
    torch.manual_seed(7)
    model = build_tsp_model(5,TSP_CONFIGS[5])
    ckpt = tmp_path/'checkpoint.pt'
    checkpoint = {'state_dict':model.state_dict(),'seed':7}
    if checkpoint_format == "cluster":
        # Field names and values from the cluster TSP-5 benchmark configuration.
        checkpoint['config'] = {
            'pyramid_type': 'pyramid', 'hidden_dim': 64, 'num_layers': 2,
            'num_pyramids': 2, 'init_std': 0.3, 'lr': 0.005, 'weight_decay': 0.0,
        }
    torch.save(checkpoint,ckpt)
    coords = torch.rand(8,5,2).numpy()
    data = tmp_path/'split.pkl'
    with data.open('wb') as f:
        pickle.dump({'coordinates':coords,'optimal_tours':np.tile(np.arange(5),(8,1)),
                     'optimal_lengths':np.ones(8)},f)
    cache = tmp_path/'predictions.npz'
    cli.main(['cache','--checkpoint',str(ckpt),'--data',str(data),'--n-cities','5',
              '--split','val','--output',str(cache),'--limit','8','--device','cpu'])
    output = tmp_path/'decoded.json'
    cli.main(['evaluate','--cache',str(cache),'--output',str(output),'--device','cpu'])
    result = json.loads(output.read_text())
    assert len(result['ratios']) == 8
    assert result['starts'] == [0,1,2,3,4]
    assert result['cache_sha256'] == sha256_file(cache)
    with cache.open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError,match='hash'):
        cli.main(['evaluate','--cache',str(cache),'--output',str(tmp_path/'bad.json')])


def test_test_cache_requires_explicit_final_evaluation(tmp_path):
    manifest = {'split':'test'}
    path = tmp_path/'test.npz'
    path.with_suffix('.json').write_text(json.dumps(manifest))
    with pytest.raises(PermissionError):
        cli.main(['evaluate','--cache',str(path),'--output',str(tmp_path/'out.json')])


def test_cache_rejects_unsupported_checkpoint_ansatz(tmp_path):
    ckpt = tmp_path/'unsupported.pt'
    torch.save({'config': {'pyramid_type': 'hwk'}},ckpt)
    with pytest.raises(ValueError, match='compound-pyramid'):
        cli.main(['cache','--checkpoint',str(ckpt),'--data',str(tmp_path/'unused.pkl'),
                  '--n-cities','5','--split','val','--output',str(tmp_path/'unused.npz')])
