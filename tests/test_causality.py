"""Predicted |v| > 1: limit_speed rescales it, SpeedCheck counts it."""

import numpy as np

from glacierfno.eval import SpeedCheck, limit_speed


def _batch(seed=0):
    rng = np.random.default_rng(seed)
    f = np.zeros((2, 4, 6, 5, 4, 3), dtype=np.float32)
    f[:, 0] = rng.uniform(0, 1, f[:, 0].shape)
    f[:, 1:] = rng.uniform(-0.9, 0.9, f[:, 1:].shape)          # |v| up to ~1.56
    return f


def test_limit_speed_caps_and_keeps_direction():
    f = _batch()
    v0 = f[:, 1:].astype(np.float64).copy()
    s0 = np.sqrt((v0 ** 2).sum(axis=1))
    e0 = f[:, 0].copy()
    out = limit_speed(f, 0.999)
    assert out is f
    v1 = f[:, 1:].astype(np.float64)
    s1 = np.sqrt((v1 ** 2).sum(axis=1))
    assert s1.max() <= 0.999 + 1e-6
    np.testing.assert_array_equal(f[:, 0], e0)                    # e untouched
    slow = s0 <= 0.999
    np.testing.assert_allclose(np.where(slow[:, None], v1, 0), np.where(slow[:, None], v0, 0),
                               atol=1e-7)                         # below the limit: unchanged
    fast = ~slow
    assert fast.any()
    cos = (v0 * v1).sum(axis=1)[fast] / (s0[fast] * s1[fast])
    np.testing.assert_allclose(cos, 1.0, atol=1e-6)               # direction kept
    np.testing.assert_allclose(s1[fast], 0.999, rtol=1e-6)


def test_limit_speed_one_event():
    f = _batch()[0]
    limit_speed(f, 0.9)
    assert np.sqrt((f[1:].astype(np.float64) ** 2).sum(axis=0)).max() <= 0.9 + 1e-6


def test_speed_check_counts():
    p = _batch(1)
    t = _batch(2)
    t[:, 0] = 0.0
    t[0, 0, :3] = 1.0                                              # matter in half of event 0
    t[1, 0, :3] = 0.1                                              # neither matter nor vacuum
    sc = SpeedCheck(e_active=0.3, e_vacuum=0.05)
    sc.add(p[:1], t[:1])
    sc.add(p[1:], t[1:])
    r = sc.result()
    speed = np.sqrt((p[:, 1:].astype(np.float64) ** 2).sum(axis=1))
    over = speed > 1
    act, vac = t[:, 0] > 0.3, t[:, 0] < 0.05
    assert r['superluminal_frac_all'] == over.mean()
    assert r['superluminal_frac_active'] == over[act].mean()
    assert r['superluminal_frac_vacuum'] == over[vac].mean()
    assert np.isclose(r['v_max_active'], speed[act].max())
