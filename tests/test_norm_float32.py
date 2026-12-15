"""The normalisations compute in the data's own dtype, and can work in place.

float32 data used to be promoted to float64 inside NormFn3d (the tau grid was float64) and
cast back: a float64 temporary over the whole batch, and a copy. Now the grids and refs are
cast to the data's dtype and the arithmetic runs in place. The results must stay within a
few float32 ulps of the float64 computation, an in-place call must give exactly what a
copying call gives, and float64 data must compute as before.
"""

import os
import sys

import numpy as np
import pytest

from glacierfno.norm_utils import build_normalizer

GRID = {"tau_min": 0.6, "dtau": 0.1, "eta_min": -1.5, "deta": 0.5}
NAMES = ["etau75_3d", "etau75_eta_3d", "etau75_eta_shape_3d", "cosh_etau75_3d"]
EPS32 = np.finfo(np.float32).eps
_H5 = os.path.join(os.path.dirname(__file__), "..", "data", "dAu_25ev_mb.h5")


def _events(seed=3):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0.0, 1.5, size=(3, 4, 6, 5, 7, 9)).astype(np.float32)
    x[:, 1:] = rng.uniform(-0.9, 0.9, size=x[:, 1:].shape)      # velocities
    x[..., -2:] = 0.0                                             # after freeze-out
    return x


def _normalizer(name, x):
    n = build_normalizer({"name": name}, GRID)
    if n.name in ("etau75_eta_3d", "etau75_eta_shape_3d"):
        n.fit_transform(x.astype(np.float64))
    return n


def _close32(a, b64, ulps=4):
    """|a - b| <= ulps * eps32 * |b| (and exact where b is 0)."""
    b = b64.astype(np.float32)
    tol = ulps * EPS32 * np.abs(b64)
    assert a.dtype == np.float32
    assert np.all(np.abs(a.astype(np.float64) - b64) <= tol + 1e-30), \
        float(np.max(np.abs(a.astype(np.float64) - b64) / np.maximum(np.abs(b64), 1e-30)))
    assert np.array_equal(a == 0, b == 0)


@pytest.mark.parametrize("name", NAMES)
def test_float32_transform_is_within_ulps_of_float64(name):
    x = _events()
    n = _normalizer(name, x)
    _close32(n.transform(x), n.transform(x.astype(np.float64)))
    y = n.transform(x)
    _close32(n.inverse(y), n.inverse(y.astype(np.float64)))


@pytest.mark.parametrize("name", NAMES)
def test_in_place_equals_copying_and_reuses_the_array(name):
    x = _events()
    n = _normalizer(name, x)
    want = n.transform(x)
    buf = x.copy()
    got = n.transform(buf, inplace=True)
    assert got is buf and np.array_equal(got, want)
    assert np.array_equal(n.transform(x), want)          # the copying call left x alone
    inv_want = n.inverse(want)
    buf = want.copy()
    got = n.inverse(buf, inplace=True)
    assert got is buf and np.array_equal(got, inv_want)


@pytest.mark.parametrize("name", NAMES)
def test_round_trip(name):
    x = _events()
    n = _normalizer(name, x)
    back = n.inverse(n.transform(x))
    np.testing.assert_allclose(back[:, 0], x[:, 0], rtol=2e-5, atol=1e-6)
    np.testing.assert_array_equal(back[:, 1:], x[:, 1:])


@pytest.mark.skipif(not os.path.exists(_H5), reason="sample .h5 not present")
@pytest.mark.parametrize("name", NAMES)
def test_real_events_within_ulps(name):
    sys.path.insert(0, os.path.dirname(__file__))
    from _reference_reader import MultiH5Array          # the legacy reader, as a plain reader
    x = MultiH5Array([_H5], global_start=0, global_stop=3)[0:3]
    n = _normalizer(name, x)
    _close32(n.transform(x), n.transform(x.astype(np.float64)))
