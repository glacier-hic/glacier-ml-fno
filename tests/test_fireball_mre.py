"""glacierfno.eval.FireballMRE (the fireball-weighted mean relative error, TC-QGP's metric) and
limit_speed_bjorken."""

import numpy as np
import pytest

from glacierfno.eval import FireballMRE, limit_speed_bjorken

ETA = np.linspace(-3.0, 3.0, 8)


class _Eos:                                  # a monotone toy EoS: T = e^0.25, P = e / 3
    path = 'toy'

    def T(self, e):
        return np.asarray(e) ** 0.25

    def P(self, e):
        return np.asarray(e) / 3.0


def _fields(rng, b=2, nx=5, ny=4, nt=6, speed=0.5):
    f = np.empty((b, 4, nx, ny, ETA.size, nt), dtype=np.float32)
    f[:, 0] = rng.uniform(0.0, 5.0, size=f[:, 0].shape)
    f[:, 0][f[:, 0] < 1.0] = 0.0                                  # some vacuum
    th = np.tanh(ETA)[:, None]
    w = rng.uniform(-speed, speed, size=(3,) + f[:, 0].shape) / np.sqrt(3)
    ch = np.cosh(ETA)[:, None]
    den = 1.0 + w[2] * th
    f[:, 1], f[:, 2], f[:, 3] = w[0] / (ch * den), w[1] / (ch * den), (w[2] + th) / den
    return f


def _reference(pred, true, cut, field, window=None):
    """A slow, frame-by-frame transcription of the definition."""
    out = []
    for b in range(pred.shape[0]):
        def derive(f):
            e, vx, vy, vz = (f[b, i].astype(np.float64) for i in range(4))
            g = 1 / np.sqrt(1 - (vx ** 2 + vy ** 2 + vz ** 2))
            ch, sh = np.cosh(ETA)[:, None], np.sinh(ETA)[:, None]
            return {'e': e, 'T': e ** 0.25, 'P': e / 3, 'ux': g * vx, 'uy': g * vy,
                    'tau_ueta': g * (vz * ch - sh)}[field]
        p, t = derive(pred), derive(true)
        r = []
        for k in range(pred.shape[-1]):
            m = true[b, 0, ..., k] > cut
            if window is not None:
                m &= ((np.abs(ETA) >= window[0]) & (np.abs(ETA) < window[1]))[None, None, :]
            if m.any() and np.abs(t[..., k][m]).sum() > 0:
                r.append(np.abs(p[..., k] - t[..., k])[m].sum() / np.abs(t[..., k])[m].sum())
        out.append(np.mean(r))
    return float(np.mean(out))


def test_matches_the_definition():
    rng = np.random.default_rng(0)
    true = _fields(rng)
    pred = true.copy()
    pred[:, 0] = np.clip(true[:, 0] + rng.normal(0, 0.05, size=true[:, 0].shape), 0, None)
    pred[:, 1:] *= rng.uniform(0.97, 1.0, size=true[:, 1:].shape).astype(np.float32)  # stays < c
    acc = FireballMRE(ETA, eos=_Eos(), e_cuts=(1e-3, 2.0), eta_windows=((0, 1), (1, 99)))
    acc.add(pred, true)
    res = acc.result()
    for cut in (1e-3, 2.0):
        for k in ('e', 'T', 'P', 'ux', 'uy', 'tau_ueta'):
            assert res[f'{cut:g}'][k] == pytest.approx(_reference(pred, true, cut, k), rel=1e-6)
        assert res[f'{cut:g}']['ux|eta 1-99'] == pytest.approx(
            _reference(pred, true, cut, 'ux', (1, 99)), rel=1e-6)
    assert res['n_events'] == 2 and res['superluminal_frac'] == 0.0


def test_perfect_prediction_is_zero_and_batches_add_up():
    rng = np.random.default_rng(1)
    true = _fields(rng, b=3)
    one = FireballMRE(ETA, eos=_Eos())
    one.add(true, true)
    assert all(v == 0.0 for k, v in one.result()['0.001'].items())
    split = FireballMRE(ETA, eos=_Eos())
    pred = true * np.float32(1.01)
    split.add(pred[:1], true[:1])
    split.add(pred[1:], true[1:])
    whole = FireballMRE(ETA, eos=_Eos())
    whole.add(pred, true)
    assert split.result()['0.05'] == pytest.approx(whole.result()['0.05'])


def test_empty_frames_do_not_count():
    rng = np.random.default_rng(2)
    true = _fields(rng, b=1)
    pred = true * np.float32(1.1)
    ref = FireballMRE(ETA, e_cuts=(1e-3,))
    ref.add(pred, true)
    pad_t = np.concatenate([true, np.zeros_like(true[..., :3])], axis=-1)   # 3 empty frames
    pad_p = np.concatenate([pred, np.zeros_like(pred[..., :3])], axis=-1)
    acc = FireballMRE(ETA, e_cuts=(1e-3,))
    acc.add(pad_p, pad_t)
    assert acc.result()['0.001']['e'] == pytest.approx(ref.result()['0.001']['e'])


def test_without_eos_skips_T_and_P():
    rng = np.random.default_rng(3)
    true = _fields(rng)
    acc = FireballMRE(ETA)
    acc.add(true, true)
    assert 'T' not in acc.result()['0.001'] and 'e' in acc.result()['0.001']


def test_superluminal_cells_are_counted_and_reined_in():
    rng = np.random.default_rng(4)
    true = _fields(rng, b=1)
    pred = true.copy()
    pred[0, 0, 0, 0, 4, 0] = 3.0
    pred[0, 1:, 0, 0, 4, 0] = (1.2, 0.0, 0.0)                # |v| = 1.2
    acc = FireballMRE(ETA, e_cuts=(1e-3,))
    acc.add(pred, true)
    assert acc.result()['superluminal_frac'] > 0
    assert np.isfinite(acc.result()['0.001']['ux'])
    f = pred.copy()
    before = f[:, 1:].copy()
    n = limit_speed_bjorken(f, ETA)
    assert n == 1
    v = np.sqrt((f[:, 1:].astype(np.float64) ** 2).sum(axis=1))
    assert v.max() < 1.0
    keep = np.ones(v.shape, bool)
    keep[0, 0, 0, 4, 0] = False
    keep = keep[:, None]                                       # over the 3 velocity channels
    assert np.array_equal(np.where(keep, f[:, 1:], 0), np.where(keep, before, 0))  # nothing else
