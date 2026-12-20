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


def _nz(log_ref=0.0, **extra):
    """An event_scale normalizer with s_ref = exp(log_ref) (0: the channel is log s)."""
    nz = Normalizer('etau75_3d', GRID, dict({'event_scale': 'input_mean'}, **extra))
    nz.event_scale_log_ref = log_ref
    return nz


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
    nz = _nz(log_ref=-0.4, vz_target='four_velocity')
    nz.save(tmp_path / 'normalizer.npz')
    nz2 = Normalizer.load(tmp_path / 'normalizer.npz')
    assert nz2.event_scale == 'input_mean' and nz2.vz_target == 'four_velocity'
    assert nz2.event_scale_log_ref == pytest.approx(-0.4)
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


@pytest.mark.parametrize('extra', [{}, {'event_scale_channel': 'matter'}])
def test_collate_worker_batch_target_is_scaled(extra):
    """A DataLoader worker hands over FluidDataset's shared torch buffer (BatchRows.whole):
    the target must carry the per-event division too, as on the stacked path."""
    from glacierfno.data.dataset import BatchRows
    nz = _nz(log_ref=np.log(0.5), **extra)
    b = _batch(scale=(1.0, 8.0))
    ref = make_collate(nz, T, 'torch')([ev for ev in b.copy()])
    got = make_collate(nz, T, 'torch')(BatchRows(torch.from_numpy(b.copy())))
    np.testing.assert_array_equal(got['y'].numpy(), ref['y'].numpy())
    np.testing.assert_array_equal(got['x'].numpy(), ref['x'].numpy())
    expected = nz.transform(b.copy())[:, :4, ..., 1:]
    np.testing.assert_allclose(got['y'].numpy(), expected, rtol=1e-6)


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


def test_unfitted_refuses():
    nz = Normalizer('etau75_3d', GRID, {'event_scale': 'input_mean'})
    with pytest.raises(RuntimeError):
        nz.transform(_batch())


def test_centered_on_training_scale():
    """fit_transform sets log s_ref to the mean log s of the data; an event at exactly s_ref
    keeps the values it has without the option, with a fifth channel of 0."""
    b = _batch(scale=(1.0, 4.0))
    plain = Normalizer('etau75_3d', GRID, {}).transform(b.copy())
    log_s = np.log(plain[:, 0, ..., 0].reshape(2, -1).mean(axis=1, dtype=np.float64))
    nz = Normalizer('etau75_3d', GRID, {'event_scale': 'input_mean'})
    out = nz.fit_transform(b.copy())
    assert nz.event_scale_log_ref == pytest.approx(log_s.mean())
    np.testing.assert_allclose(out[:, 4, 0, 0, 0, 0], log_s - log_s.mean(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(out[0, 4] + out[1, 4], 0.0, atol=1e-5)  # two events, symmetric
    one = b[:1].copy()
    nz1 = Normalizer('etau75_3d', GRID, {'event_scale': 'input_mean'})
    o1 = nz1.fit_transform(one)
    np.testing.assert_allclose(o1[:, :4], plain[:1], rtol=1e-5)
    np.testing.assert_allclose(o1[:, 4], 0.0, atol=1e-6)


def test_fit_event_scale_lazy_matches_in_memory():
    """fit_event_scale on a lazy array (tau_0 frames only) gives fit_transform's s_ref."""
    b = _batch(scale=(0.5, 3.0))
    nz_mem = Normalizer('etau75_3d', GRID, {'event_scale': 'input_mean',
                                            'vz_target': 'four_velocity'})
    nz_mem.fit_transform(b.copy())
    nz_lazy = Normalizer('etau75_3d', GRID, {'event_scale': 'input_mean',
                                             'vz_target': 'four_velocity'})
    lr = nz_lazy.fit_event_scale(b, n_train=2)
    assert lr == pytest.approx(nz_mem.event_scale_log_ref, rel=1e-6)
    # only the training range counts
    lr1 = nz_lazy.fit_event_scale(b, n_train=1)
    assert lr1 != pytest.approx(lr)


# --- event_scale_channel: matter -------------------------------------------------------

def _nzm(log_ref=0.0, e_min=0.05, **extra):
    nz = Normalizer('etau75_3d', GRID, dict({'event_scale': 'input_mean',
                                              'event_scale_channel': 'matter',
                                              'event_scale_e_min': e_min}, **extra))
    nz.event_scale_log_ref = log_ref
    return nz


def test_channel_parse():
    from glacierfno.norm_utils import parse_event_scale_channel
    assert parse_event_scale_channel({}) == ('everywhere', 0.05)
    assert parse_event_scale_channel({'event_scale_channel': 'matter',
                                      'event_scale_e_min': 0.1}) == ('matter', 0.1)
    for bad in ({'event_scale_channel': 'fireball'}, {'event_scale_e_min': 0}):
        with pytest.raises(ValueError):
            parse_event_scale_channel(bad)


def test_matter_channel_only_in_matter():
    b = _batch(scale=(1.0, 3.0))
    nz = _nzm(log_ref=-0.3)
    out = nz.transform(b.copy())
    every = _nz(log_ref=-0.3).transform(b.copy())
    matter0 = b[:, 0, ..., 0] > 0.05                         # physical e at tau_0
    for i in range(2):
        rel = every[i, 4, 0, 0, 0, 0]
        ch = out[i, 4]                                        # (nx, ny, neta, T)
        np.testing.assert_allclose(ch[matter0[i]], rel, rtol=1e-6)
        assert np.all(ch[~matter0[i]] == 0)
        assert np.all(ch == ch[..., :1])                      # the same in every tau frame
    np.testing.assert_array_equal(out[:, :4], every[:, :4])   # the four fields as with everywhere


@pytest.mark.parametrize('extra', [{}, {'vz_target': 'four_velocity'}])
def test_matter_round_trip_and_prediction(extra):
    nz = _nzm(log_ref=0.4, **extra)
    b = _batch(scale=(0.5, 2.0))
    if extra:
        b[:, 1:] *= 0.5                                       # keep |v| < 1 for four_velocity
    full = nz.transform(b.copy())
    np.testing.assert_allclose(nz.inverse(full.copy()), b, rtol=2e-5, atol=2e-6)
    pred = physical_prediction(nz, full[..., :1], full[:, :4, ..., 1:])
    np.testing.assert_allclose(pred, b[..., 1:], rtol=2e-5, atol=2e-6)


def test_matter_vacuum_mask_per_event():
    nz = _nzm(log_ref=-0.2)
    b = _batch(scale=(1.0, 10.0))
    batch = make_collate(nz, T, 'torch')([ev for ev in b])
    loss = VacuumMaskedLoss(lambda p, y, **kw: torch.tensor(0.0), nz, 0.05)
    m = loss.mask(batch['y'], batch['x'])
    assert torch.equal(m[:, 1], torch.from_numpy(b[:, 0, ..., 1:] > 0.05).float())


def test_matter_save_load(tmp_path):
    nz = _nzm(log_ref=0.1, e_min=0.08)
    nz.save(tmp_path / 'n.npz')
    nz2 = Normalizer.load(tmp_path / 'n.npz')
    assert (nz2.event_scale_channel, nz2.event_scale_e_min) == ('matter', pytest.approx(0.08))
    old = _nz(log_ref=0.1)                                    # a normalizer saved by 1707a14
    old.save(tmp_path / 'o.npz')
    d = dict(np.load(tmp_path / 'o.npz'))
    d.pop('event_scale_channel'); d.pop('event_scale_e_min')
    np.savez(tmp_path / 'o_old.npz', **d)
    assert Normalizer.load(tmp_path / 'o_old.npz').event_scale_channel == 'everywhere'
