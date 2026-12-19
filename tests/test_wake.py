"""glacierfno.wake: window placement (with its fallbacks), the float16 path, causal batches."""

import h5py
import numpy as np
import pytest
import torch

from glacierfno.wake.data import (causal_batch, channel_rms, read_normalized, stream_rms,
                                  val_cache_index)
from glacierfno.wake.model import build_wake_model, eval_dir, in_channels, load_wake_run, run_name
from glacierfno.wake.window import crop_window, droplet_window_origins, resolve_hdf5_files

GRID = {'tau_min': 0.5, 'dtau': 0.1, 'x_min': -10.0, 'dx': 0.3125, 'y_min': -10.0,
        'dy': 0.3125, 'eta_min': -5.0, 'deta': 0.3125}
FULL = (64, 64, 32)


def _bank_file(path, events):
    """A FastHydro-like file with only what window placement reads: per event a
    list of droplets (x, y, eta, E) and the initiator's start point (x, y)."""
    rows, offs, inits = [], [0], []
    for drops, start in events:
        for x, y, eta, E in drops:
            rows.append([1.0, x, y, eta, E, 0.0, 0.0, 0.0])
        offs.append(len(rows))
        inits.append([0, 21, 0, 20.0, 0.0, 0.0, 20.0, start[0], start[1], 0.0, 0.0])
    with h5py.File(path, 'w') as f:
        f['source/droplets'] = np.array(rows, dtype=np.float64).reshape(-1, 8)
        f['source/offsets'] = np.array(offs)
        f['shower/initiators'] = np.array(inits)
        f['shower/initiator_offsets'] = np.arange(len(events) + 1)


def _center_cell(c, lo, d):
    return int(round((c - lo) / d))


def test_window_positive_sum_is_energy_weighted(tmp_path):
    # two droplets, E = 3 and 1: the centroid sits 1/4 of the way from the first
    _bank_file(tmp_path / 'b.h5', [([(0.0, 0.0, 0.0, 3.0), (4.0, 0.0, 0.0, 1.0)], (9.0, 9.0))])
    with h5py.File(tmp_path / 'b.h5') as f:
        o = droplet_window_origins(f, 1, GRID, FULL, (16, 16, 8))[0]
    assert o[0] == _center_cell(1.0, GRID['x_min'], GRID['dx']) - 8
    assert o[1] == _center_cell(0.0, GRID['y_min'], GRID['dy']) - 8


def test_window_negative_sum_uses_abs_energy(tmp_path):
    # holes outweigh the deposit (sum E < 0): weights |E|, not the signed sum
    _bank_file(tmp_path / 'b.h5', [([(0.0, 0.0, 0.0, -3.0), (4.0, 0.0, 0.0, 1.0)], (9.0, 9.0))])
    with h5py.File(tmp_path / 'b.h5') as f:
        o = droplet_window_origins(f, 1, GRID, FULL, (16, 16, 8))[0]
    assert o[0] == _center_cell(1.0, GRID['x_min'], GRID['dx']) - 8


def test_window_without_droplets_centers_on_the_jet_start(tmp_path):
    # a jet that leaves without depositing: the window goes to its start point, eta 0
    _bank_file(tmp_path / 'b.h5', [([], (2.5, -1.25))])
    with h5py.File(tmp_path / 'b.h5') as f:
        o = droplet_window_origins(f, 1, GRID, FULL, (16, 16, 8))[0]
    assert o[0] == _center_cell(2.5, GRID['x_min'], GRID['dx']) - 8
    assert o[1] == _center_cell(-1.25, GRID['y_min'], GRID['dy']) - 8
    assert o[2] == _center_cell(0.0, GRID['eta_min'], GRID['deta']) - 4


def test_window_is_clamped_inside_the_grid(tmp_path):
    _bank_file(tmp_path / 'b.h5', [([(9.9, -9.9, 4.9, 1.0)], (0.0, 0.0))])
    with h5py.File(tmp_path / 'b.h5') as f:
        o = droplet_window_origins(f, 1, GRID, FULL, (48, 48, 16))[0]
    assert tuple(o) == (64 - 48, 0, 32 - 16)
    arr = np.zeros((4, *FULL, 3))
    assert crop_window(arr, o, (48, 48, 16)).shape == (4, 48, 48, 16, 3)


def test_resolve_hdf5_files_skips_partial_shards(tmp_path):
    for n in ('wake_bank_pt20_shard01.h5', 'wake_bank_pt20_randpos_shard003.h5',
              'wake_bank_pt20_randpos_shard004.partial.h5', 'other.h5'):
        (tmp_path / n).touch()
    assert resolve_hdf5_files(tmp_path, 'all') == ['wake_bank_pt20_randpos_shard003.h5',
                                                   'wake_bank_pt20_shard01.h5']
    assert resolve_hdf5_files(tmp_path, ['x.h5']) == ['x.h5']


def _events(n=5, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 0.02, (n, 4, 3, 3, 2, 6)).astype(np.float32)
    a[:, 0] *= 50                          # channels on very different scales
    return a


def test_stream_rms_matches_channel_rms():
    a = _events()
    np.testing.assert_allclose(stream_rms(a, 5, chunk=2), channel_rms(a, range(5)), rtol=1e-10)
    np.testing.assert_allclose(stream_rms(a, 3, chunk=2), channel_rms(a, range(3)), rtol=1e-10)


def test_read_normalized_float16_matches_float32():
    train, val = _events(5, 0), _events(3, 1)
    scale = stream_rms(train, 5).astype(np.float32)
    out = np.empty((8,) + train.shape[1:], np.float16)
    amax = read_normalized([(train, 5, 0), (val, 3, 5)], scale, out, chunk=2)
    ref = np.concatenate([train, val]) / scale[None, :, None, None, None, None]
    np.testing.assert_allclose(out.astype(np.float32), ref, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(amax, np.abs(ref).max(axis=(0, 2, 3, 4, 5)), rtol=1e-6)


@pytest.mark.filterwarnings('ignore:overflow encountered in cast:RuntimeWarning')
def test_read_normalized_refuses_float16_overflow():
    a = _events(2)
    a[0, 0, 0, 0, 0, 0] = 1e3              # 1e3 / 1e-3 = 1e6 > float16's 65504
    out = np.empty(a.shape, np.float16)
    with pytest.raises(OverflowError):
        read_normalized([(a, 2, 0)], np.full(4, 1e-3, np.float32), out)


def test_causal_batch_zeroes_after_cutoff_and_masks():
    S = torch.ones(2, 4, 3, 3, 2, 6, dtype=torch.float16)
    bg = 2 * torch.ones(2, 4, 3, 3, 2, 6, dtype=torch.float16)
    wake = torch.ones(2, 4, 3, 3, 2, 6, dtype=torch.float16)
    x, y, mask = causal_batch(S, wake, 1, 2, 'cpu', bg)
    assert x.dtype == torch.float32 and y.dtype == torch.float32
    assert x.shape == (1, 8, 3, 3, 2, 6)
    assert (x[..., :3] > 0).all() and (x[..., 3:] == 0).all()
    assert (x[:, 4:, ..., :3] == 2).all()
    assert mask.flatten().tolist() == [1, 1, 1, 0, 0, 0]
    assert (S == 1).all()                   # the data in RAM is not modified


def test_val_cache_index():
    win = {'val_idx': np.arange(400, 405)}
    assert val_cache_index({'cache_file': 'a', 'val_cache_file': 'v'}, win)[1].tolist() == [0, 1, 2, 3, 4]
    p, i = val_cache_index({'cache_file': 'a'}, win)
    assert p == 'a' and i.tolist() == [400, 401, 402, 403, 404]


def test_model_channels_and_shape(tmp_path, monkeypatch):
    cfg = {'n_modes': [2, 2, 1, 2], 'hidden_channels': 4, 'bg_input': True,
           'domain_padding': [0, 0, 0, 0.25], 'odir': './out_x_y'}
    assert in_channels(cfg) == 8 and in_channels({}) == 4
    model = build_wake_model(cfg)
    assert model(torch.zeros(1, 8, 4, 4, 2, 6)).shape == (1, 4, 4, 4, 2, 6)
    monkeypatch.chdir(tmp_path)
    assert run_name(cfg) == 'x_y' and eval_dir(cfg, 'onset').name == 'onset_x_y'
    assert (tmp_path / 'onset_x_y').is_dir()


def test_load_wake_run_picks_the_checkpoint(tmp_path):
    cfg = {'n_modes': [2, 2, 1, 2], 'hidden_channels': 4, 'model_dir': str(tmp_path)}
    np.savez(tmp_path / 'window_origins.npz', window=np.array([4, 4, 2]))
    for name, v in [('last_model_state_dict.pt', 1.0), ('checkpoint_epoch5_state_dict.pt', 5.0)]:
        m = build_wake_model(cfg)
        for p in m.parameters():
            torch.nn.init.constant_(p, v)
        torch.save(m.state_dict(), tmp_path / name)
    first = lambda m: next(m.parameters()).flatten()[0].item()
    assert first(load_wake_run(cfg, 'cpu')[0]) == 1.0
    model, win = load_wake_run({**cfg, 'checkpoint': 'checkpoint_epoch5_state_dict.pt'}, 'cpu')
    assert first(model) == 5.0 and not model.training
    assert win['window'].tolist() == [4, 4, 2]
