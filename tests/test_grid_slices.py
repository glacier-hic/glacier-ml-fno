"""The xy/eta/tau slices crop the data AND the grid: a crop not starting at index 0 must be
labelled with its own tau / eta_s (sliced_grid_params / effective_grid_params). Before,
the grid kept the uncropped origins, so the etau75 tau factor (and the tau/eta embedding)
saw the wrong coordinates under such a crop."""

import numpy as np
import pytest

from glacierfno.downsample import effective_grid_params, sliced_grid_params
from glacierfno.norm_utils import build_normalizer

GRID = {"tau_min": 0.5, "dtau": 0.1, "eta_min": -4.84375, "deta": 0.3125,
        "x_min": -12.20625, "dx": 0.3875, "y_min": -12.20625, "dy": 0.3875}
SHAPE = (4, 8, 8, 6, 30)                       # (F, nx, ny, neta, ntau)


def test_origins_move_to_the_first_cell_kept():
    g = effective_grid_params(GRID, SHAPE, xyslice=slice(2, 6), etaslice=slice(1, 5),
                              tauslice=slice(10, None))
    assert g["x_min"] == pytest.approx(GRID["x_min"] + 2 * GRID["dx"])
    assert g["eta_min"] == pytest.approx(GRID["eta_min"] + GRID["deta"])
    assert g["tau_min"] == pytest.approx(1.5)
    assert set(g) == set(GRID)
    assert effective_grid_params(GRID, SHAPE) == GRID          # no crop: unchanged
    neg = effective_grid_params(GRID, SHAPE, tauslice=slice(-5, None), etaslice=slice(None, -1))
    assert neg["tau_min"] == pytest.approx(0.5 + 25 * 0.1) and neg["eta_min"] == GRID["eta_min"]
    st = sliced_grid_params(GRID, tauslice=slice(0, None, 2))
    assert st["dtau"] == pytest.approx(0.2) and st["tau_min"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        sliced_grid_params(GRID, tauslice=slice(-3, None))    # no count to resolve it


@pytest.mark.parametrize("name", ["etau75_3d", "cosh_etau75_3d"])
def test_normalizing_a_crop_equals_cropping_the_normalized(name):
    rng = np.random.default_rng(0)
    full = rng.uniform(0.1, 20.0, size=(2,) + SHAPE).astype(np.float32)
    sl = (slice(None), slice(None), slice(2, 6), slice(2, 6), slice(1, 5), slice(10, 25))
    cfg = {"name": name}
    want = build_normalizer(cfg, GRID).transform(full.copy())[sl]
    g = effective_grid_params(GRID, SHAPE, xyslice=slice(2, 6), etaslice=slice(1, 5),
                              tauslice=slice(10, 25))
    got = build_normalizer(cfg, g).transform(np.ascontiguousarray(full[sl]))
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_build_dataloaders_normalizes_a_tau_crop_on_its_own_tau():
    from glacierfno.data import build_dataloaders
    rng = np.random.default_rng(1)
    src = rng.uniform(0.1, 20.0, size=(6,) + SHAPE).astype(np.float32)
    tr, _, norm = build_dataloaders(
        src, n_total=6, train_ratio=0.5, xyslice=slice(None), etaslice=slice(None),
        tauslice=slice(10, 25), norm_cfg={"name": "etau75_3d"}, grid_params=GRID,
        backend="torch", batch_size=3, test_batch_sizes=[3], num_workers=0)
    assert norm.tau_min == pytest.approx(1.5)
    full_norm = build_normalizer({"name": "etau75_3d"}, GRID).transform(src[:3].copy())
    batch = next(iter(tr))
    y = batch["y"].numpy()
    got = np.sort(y[:, 0].reshape(3, -1), axis=1)            # the loader shuffles events
    want = np.sort(full_norm[:, 0, ..., 11:25].reshape(3, -1), axis=1)
    np.testing.assert_allclose(np.sort(got, axis=0), np.sort(want, axis=0), rtol=1e-5)
