"""glacierfno.vacuum_mask: the normalized threshold is exact, and only velocities are masked."""

import numpy as np
import pytest
import torch

from glacierfno.norm_utils import Normalizer
from glacierfno.vacuum_mask import (VacuumMaskedLoss, normalized_threshold,
                                    parse_vacuum_mask)

GRID = {'tau_min': 0.5, 'dtau': 0.1, 'eta_min': -2.0, 'deta': 0.5}
NETA, T = 9, 7


def _batch(seed=0):
    rng = np.random.default_rng(seed)
    b = np.zeros((2, 4, 5, 5, NETA, T), np.float32)
    b[:, 0] = 10 ** rng.uniform(-3, 1, b[:, 0].shape)        # e over four decades
    b[:, 1:] = rng.uniform(-0.9, 0.9, b[:, 1:].shape)
    return b


def test_parse():
    assert parse_vacuum_mask(None) is None and parse_vacuum_mask(False) is None
    assert parse_vacuum_mask({'e_min': 0.05}) == 0.05 and parse_vacuum_mask(0.1) == 0.1
    for bad, err in (({'emin': 0.1}, ValueError), (0, ValueError), (-1, ValueError),
                     (True, TypeError), ('0.1', TypeError)):
        with pytest.raises(err):
            parse_vacuum_mask(bad)


@pytest.mark.parametrize('name, extra', [('none', {}), ('etau75_3d', {}),
                                         ('cosh_etau75_3d', {}),
                                         ('etau75_3d', {'vz_target': 'minus_tanh_eta'})])
def test_threshold_matches_physical_cut(name, extra):
    nz = Normalizer(name, GRID, extra)
    b = _batch()
    phys_keep = b[:, 0, :, :, :, 1:] > 0.05
    y = nz.transform(b.copy())[..., 1:]                      # as the trajectory collate
    thr = normalized_threshold(nz, 0.05, NETA, T)
    assert thr.shape == (NETA, T - 1)
    assert np.array_equal(y[:, 0] > thr, phys_keep)


def test_fitted_reference_normalizer():
    nz = Normalizer('etau75_eta_3d', GRID, {})
    b = _batch(1)
    nz.fit_transform(b.copy())
    y = nz.transform(b.copy())[..., 1:]
    thr = normalized_threshold(nz, 0.05, NETA, T)
    assert np.array_equal(y[:, 0] > thr, b[:, 0, :, :, :, 1:] > 0.05)


def test_only_velocities_of_cold_cells_are_masked():
    nz = Normalizer('etau75_3d', GRID, {})
    b = _batch(2)
    y = torch.from_numpy(nz.transform(b.copy())[..., 1:])
    cold = torch.from_numpy(b[:, 0, :, :, :, 1:] < 0.05)
    pred = y.clone()
    pred[:, 1:][cold.unsqueeze(1).expand(-1, 3, *cold.shape[1:])] += 0.5   # errors in cold cells only

    def mse(a, b_):
        return ((a - b_) ** 2).mean()

    masked = VacuumMaskedLoss(mse, nz, 0.05)
    assert float(mse(pred, y)) > 0
    assert float(masked(pred, y)) == pytest.approx(0.0, abs=1e-12)
    assert 0 < masked.last_kept_fraction < 1
    pred2 = y.clone()
    pred2[:, 0] += 0.1                                      # an energy error everywhere counts
    assert float(masked(pred2, y)) > 0
