"""normalization.event_scale: the per-event energy scale (log s as a fifth input channel)."""

import numpy as np
import pytest
import torch

from glacierfno.data.collate import make_collate
from glacierfno.inference import physical_prediction
from glacierfno.model_builder import build_model
from glacierfno.norm_utils import (Normalizer, extra_input_channels, parse_event_scale,
                                   normalizer_is_active)
from glacierfno.vacuum_mask import VacuumMaskedLoss

GRID = {'tau_min': 0.5, 'dtau': 0.1, 'eta_min': -2.0, 'deta': 0.5}
NETA, T = 9, 7


def _batch(seed=0, scale=(1.0, 1.0)):
    rng = np.random.default_rng(seed)
    b = np.zeros((2, 4, 5, 5, NETA, T), np.float32)
    b[:, 0] = 10 ** rng.uniform(-3, 1, b[:, 0].shape)        # e over four decades
    b[:, 1:] = rng.uniform(-0.6, 0.6, b[:, 1:].shape)
    for i, c in enumerate(scale):
        b[i, 0] *= c
    return b


def _nz(**extra):
    return Normalizer('etau75_3d', GRID, dict({'event_scale': 'input_mean'}, **extra))


def test_parse():
    assert parse_event_scale(None) is None and parse_event_scale({}) is None
    assert parse_event_scale({'event_scale': None}) is None
    assert parse_event_scale({'event_scale': 'none'}) is None
    assert parse_event_scale({'event_scale': 'input_mean'}) == 'input_mean'
    assert extra_input_channels({'event_scale': 'input_mean'}) == 1
    assert extra_input_channels({'name': 'etau75_3d'}) == 0
    with pytest.raises(ValueError):
        parse_event_scale({'event_scale': 'total_energy'})


def test_off_is_unchanged():
    b = _batch()
    a = Normalizer('etau75_3d', GRID, {}).transform(b.copy())
    c = Normalizer('etau75_3d', GRID, {'event_scale': None}).transform(b.copy())
    assert a.shape[1] == 4 and np.array_equal(a, c)


def test_forward_shape_and_scale():
    nz = _nz()
    assert normalizer_is_active(nz) and nz.extra_input_channels == 1
    b = _batch()
    out = nz.transform(b.copy())
    assert out.shape == (2, 5) + b.shape[2:] and out.dtype == np.float32
    ref = Normalizer('etau75_3d', GRID, {}).transform(b.copy())
    s = ref[:, 0, ..., 0].reshape(2, -1).mean(axis=1)
    for i in range(2):
        np.testing.assert_allclose(out[i, 0], ref[i, 0] / s[i], rtol=1e-6)
        np.testing.assert_allclose(out[i, 4], np.log(s[i]), rtol=1e-6)
        np.testing.assert_array_equal(out[i, 1:4], ref[i, 1:4])
    # 4 channels when the per-event step is skipped (e.g. the vacuum threshold)
    assert nz.transform(b.copy(), apply_event_scale=False).shape[1] == 4


def test_scaled_energy_is_scale_free():
    """Two events that differ only by an overall energy factor c: the same scaled energy
    channel; log s differs by 0.75 log c (etau75: e^0.75)."""
    b = _batch(scale=(1.0, 1.0))
    b[1] = b[0]
    b[1, 0] *= 3.0
    out = _nz().transform(b)
    np.testing.assert_allclose(out[1, 0], out[0, 0], rtol=1e-5)
    np.testing.assert_allclose(out[1, 4] - out[0, 4], 0.75 * np.log(3.0), rtol=1e-5)


@pytest.mark.parametrize('extra', [{}, {'vz_target': 'minus_tanh_eta'}])
def test_round_trip(extra):
    nz = _nz(**extra)
    b = _batch(scale=(1.0, 4.0))
    back = nz.inverse(nz.transform(b.copy()))
    assert back.shape == b.shape
    np.testing.assert_allclose(back, b, rtol=2e-5, atol=2e-6)


def test_save_load(tmp_path):
    nz = _nz(vz_target='four_velocity')
    nz.save(tmp_path / 'normalizer.npz')
    nz2 = Normalizer.load(tmp_path / 'normalizer.npz')
    assert nz2.event_scale == 'input_mean' and nz2.vz_target == 'four_velocity'
    off = Normalizer('etau75_3d', GRID, {})
    off.save(tmp_path / 'off.npz')
    assert Normalizer.load(tmp_path / 'off.npz').event_scale is None


def test_physical_prediction():
    """As inference and evaluation do it: x0 has 5 channels, the output 4."""
    nz = _nz()
    b = _batch(scale=(1.0, 2.5))
    full = nz.transform(b.copy())
    x0, y = full[..., :1], full[:, :4, ..., 1:]
    pred = physical_prediction(nz, x0, y)
    assert pred.shape == (2, 4) + b.shape[2:-1] + (T - 1,)
    np.testing.assert_allclose(pred, b[..., 1:], rtol=2e-5, atol=2e-6)


def test_collate_shapes():
    nz = _nz()
    coll = make_collate(nz, T, 'torch')
    out = coll([ev for ev in _batch()])
    assert tuple(out['x'].shape) == (2, 5, 5, 5, NETA, T - 1)
    assert tuple(out['y'].shape) == (2, 4, 5, 5, NETA, T - 1)
    with pytest.raises(ValueError):
        make_collate(nz, T, 'torch', windowing={'mode': 'pair'})


def test_vacuum_mask_per_event():
    """The mask on the scaled target equals the physical cut e > e_min, per event."""
    nz = _nz()
    b = _batch(scale=(1.0, 10.0))
    coll = make_collate(nz, T, 'torch')
    batch = coll([ev for ev in b])
    loss = VacuumMaskedLoss(lambda p, y, **kw: torch.tensor(0.0), nz, 0.05)
    m = loss.mask(batch['y'], batch['x'])
    phys_keep = torch.from_numpy(b[:, 0, ..., 1:] > 0.05).float()
    assert torch.equal(m[:, 1], phys_keep)
    assert torch.equal(m[:, 0], torch.ones_like(phys_keep))
    with pytest.raises(ValueError):
        loss.mask(batch['y'])


def test_model_in_channels():
    m = build_model('fno', n_modes=[2, 2, 2, 2], hidden_channels=4, device='cpu',
                    in_channels=5, log=lambda *a: None)
    x = torch.zeros(1, 5, 5, 5, NETA, T - 1)
    assert tuple(m(x).shape) == (1, 4, 5, 5, NETA, T - 1)
    with pytest.raises(ValueError):
        build_model('causal_fno4d', n_modes=[2, 2, 2, 2], hidden_channels=4, device='cpu',
                    in_channels=5, log=lambda *a: None)
