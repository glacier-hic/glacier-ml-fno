"""Gates for the native-mode grid repair in read_3d_hdf5.apply_music_grid_fallback.

X-SCAPE's FastRootBulkWriter backfills the user grid from MUSIC in "grid" mode but
not in "native" mode, so a native file carries x_min/dx, y_min/dy and eta_min/deta
straight from the XML -- all 0 in the shipped config -- and the real grid only under
the *_MUSIC mirrors.  The plain keys must be repaired from the mirrors; the tau keys
must NOT be, because dtau there is already g.dtau * tau_stride.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "loc_libs"))

pytest.importorskip("uproot")
pytest.importorskip("awkward")

from read_3d_hdf5 import (_SCALAR_KEYS, apply_music_grid_fallback,  # noqa: E402
                          read_grid_params)

NX, NY, NETA = 65, 65, 33
DX = DY = DETA = 0.3125
X_MIN = Y_MIN = -10.0
ETA_MIN = -5.0

# What FastRootBulkWriter mirrors from MUSIC. Capital X/Y -- that is the real spelling.
MIRRORS = {
    "nX_MUSIC": NX, "dX_MUSIC": DX, "X_min_MUSIC": X_MIN,
    "nY_MUSIC": NY, "dY_MUSIC": DY, "Y_min_MUSIC": Y_MIN,
    "neta_MUSIC": NETA, "deta_MUSIC": DETA, "eta_min_MUSIC": ETA_MIN,
    "dtau_MUSIC": 0.1,
}


def _native_raw(**over):
    """A native-mode file: shapes and tau are right, the spatial grid is the dead XML."""
    raw = dict(
        nFeatures=4, nx=NX, ny=NY, neta=NETA,
        x_min=0.0, y_min=0.0, eta_min=0.0,
        dx=0.0, dy=0.0, deta=0.0,
        # fill_native sets these from MUSIC; dtau is g.dtau * tau_stride
        tau_min=0.58, dtau=0.1, tau_min_MUSIC=0.58,
        **MIRRORS,
    )
    raw.update(over)
    return raw


def _grid_raw(**over):
    """A grid-mode file: fill_grid already backfilled the plain keys."""
    raw = dict(
        nFeatures=4, nx=NX, ny=NY, neta=NETA,
        x_min=X_MIN, y_min=Y_MIN, eta_min=ETA_MIN,
        dx=DX, dy=DY, deta=DETA,
        tau_min=0.58, dtau=0.1, tau_min_MUSIC=0.48,
        **MIRRORS,
    )
    raw.update(over)
    return raw


def test_native_mode_takes_the_spatial_grid_from_the_mirrors():
    out = apply_music_grid_fallback(_native_raw())
    assert (out["dx"], out["dy"], out["deta"]) == (DX, DY, DETA)
    assert (out["x_min"], out["y_min"], out["eta_min"]) == (X_MIN, Y_MIN, ETA_MIN)


def test_native_mode_leaves_the_tau_keys_alone():
    """dtau is g.dtau * tau_stride; dtau_MUSIC is the unthinned step and is wrong."""
    raw = _native_raw(dtau=0.4, dtau_MUSIC=0.1)   # tau_stride = 4
    out = apply_music_grid_fallback(raw)
    assert out["dtau"] == 0.4
    assert out["tau_min"] == 0.58


def test_grid_mode_is_untouched():
    raw = _grid_raw()
    out = apply_music_grid_fallback(raw)
    for k in ("dx", "dy", "deta", "x_min", "y_min", "eta_min", "tau_min", "dtau"):
        assert out[k] == raw[k], k


def test_zero_origin_with_a_real_spacing_is_kept():
    """x_min == 0 can be legitimate; the spacing is what marks an axis as unfilled."""
    out = apply_music_grid_fallback(_grid_raw(x_min=0.0))
    assert out["x_min"] == 0.0
    assert out["dx"] == DX


def test_count_mismatch_refuses_the_mirror():
    """If the data is not on MUSIC's grid, MUSIC's spacing is the wrong answer."""
    out = apply_music_grid_fallback(_native_raw(nx=33))
    assert out["dx"] == 0.0 and out["x_min"] == 0.0     # left visibly broken
    assert out["deta"] == DETA                          # other axes still repaired


def test_legacy_file_without_mirrors_is_untouched():
    raw = {k: v for k, v in _grid_raw().items() if not k.endswith("_MUSIC")}
    raw["tau_min_MUSIC"] = 0.48
    out = apply_music_grid_fallback(raw)
    assert out["dx"] == DX and out["eta_min"] == ETA_MIN


def test_mirror_keys_do_not_leak_into_the_output():
    out = apply_music_grid_fallback(_native_raw())
    assert set(out) <= set(_SCALAR_KEYS)


def test_normalizer_rejects_a_collapsed_eta_grid():
    """An h5 converted before this fix must fail loudly, not degrade to etau75_3d."""
    from norm_utils import build_normalizer
    norm = build_normalizer(
        {"name": "cosh_etau75_3d", "alpha": 1.0},
        {"tau_min": 0.58, "dtau": 0.1, "eta_min": 0.0, "deta": 0.0},
    )
    np = pytest.importorskip("numpy")
    with pytest.raises(RuntimeError, match="no-op"):
        norm.transform(np.ones((1, 4, 2, 2, 3, 5), dtype=np.float32))


class _FakeParam:
    def __init__(self, value):
        self._value = value

    def member(self, name):
        assert name == "fVal"
        return self._value


class _FakeRootFile:
    """Just enough of an uproot file for read_grid_params: `in` and `[]`."""

    def __init__(self, raw):
        self._raw = raw
        self.requested = []

    def __contains__(self, key):
        self.requested.append(key)
        return key in self._raw

    def __getitem__(self, key):
        return _FakeParam(self._raw[key])


def test_read_grid_params_asks_for_the_mirror_keys():
    """The pure-dict tests cannot catch a mirror key missing from the read list."""
    f = _FakeRootFile(_native_raw())
    out = read_grid_params(f)
    for k in ("dX_MUSIC", "X_min_MUSIC", "dY_MUSIC", "Y_min_MUSIC",
              "deta_MUSIC", "eta_min_MUSIC"):
        assert k in f.requested, k
    assert (out["dx"], out["deta"], out["eta_min"]) == (DX, DETA, ETA_MIN)


def test_normalizer_allows_zero_deta_on_a_boost_invariant_grid():
    """neta == 1 has no spacing to speak of; the guard must not fire there."""
    np = pytest.importorskip("numpy")
    from norm_utils import build_normalizer
    norm = build_normalizer(
        {"name": "cosh_etau75_3d", "alpha": 1.0},
        {"tau_min": 0.58, "dtau": 0.1, "eta_min": 0.0, "deta": 0.0},
    )
    out = norm.transform(np.ones((1, 4, 2, 2, 1, 5), dtype=np.float32))
    assert out.shape == (1, 4, 2, 2, 1, 5)


def test_mirror_with_spacing_but_no_origin():
    raw = _native_raw()
    del raw["X_min_MUSIC"]
    out = apply_music_grid_fallback(raw)
    assert out["dx"] == DX          # spacing still recovered
    assert out["x_min"] == 0.0      # nothing to recover the origin from
