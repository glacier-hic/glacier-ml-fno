"""glacierfno.field_diagnostics on synthetic fields with known answers."""

import json

import numpy as np
import pytest

from glacierfno.field_diagnostics import field_diagnostics, save_field_diagnostics

NETA, NTAU = 16, 6
ETA = -2.34375 + 0.3125 * np.arange(NETA)          # symmetric about 0
TAU = 0.6 + 0.1 * np.arange(NTAU)


def _fields(seed=0):
    rng = np.random.default_rng(seed)
    f = np.zeros((2, 4, 12, 12, NETA, NTAU), dtype=np.float32)
    x = np.linspace(-1, 1, 12)
    blob = np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / 0.2)
    f[:, 0] = 10 * blob[None, :, :, None, None] * np.exp(-ETA ** 2 / 8)[:, None] \
        * (1 + 0.3 * rng.standard_normal((2, 12, 12, NETA, NTAU)))
    f[:, 0] = np.clip(f[:, 0], 0, None)
    f[:, 1:3] = 0.1 * rng.standard_normal((2, 2, 12, 12, NETA, NTAU))
    f[:, 3] = np.tanh(ETA)[:, None]
    return f


def test_identical_fields_give_unit_ratios_and_zero_bias():
    t = _fields()
    arr, s = field_diagnostics(t.copy(), t, ETA, TAU)
    assert s['eta_symmetric']
    assert abs(s['vz_bias_rms']) < 1e-12
    assert abs(s['S_ratio_mean'] - 1) < 1e-12 and abs(s['E_ratio_mean'] - 1) < 1e-12
    assert abs(s['S0_ratio_mean'] - 1) < 1e-12
    assert abs(s['fo_ratio_mean'] - 1) < 1e-12
    assert all(abs(v - 1) < 1e-9 for v in s['power_ratio_high_k'].values())


def test_odd_and_even_vz_bias_are_separated():
    t = _fields()
    p = t.copy()
    p[:, 3] += 0.01 * np.sin(ETA)[:, None]           # odd in eta
    _, s = field_diagnostics(p, t, ETA, TAU, weight_threshold=0.0)
    assert s['vz_bias_odd_rms'] > 5e-3 and s['vz_bias_even_rms'] < 1e-6
    p = t.copy()
    p[:, 3] += 0.01                                  # even (constant) offset
    _, s = field_diagnostics(p, t, ETA, TAU, weight_threshold=0.0)
    assert s['vz_bias_even_rms'] > 9e-3 and s['vz_bias_odd_rms'] < 1e-6


def test_smoothing_raises_entropy_and_lowers_high_k_power():
    from scipy.ndimage import gaussian_filter
    t = _fields()
    p = t.copy()
    p[:, 0] = gaussian_filter(t[:, 0], sigma=(0, 1, 1, 0, 0), mode='wrap')
    _, s = field_diagnostics(p, t, ETA, TAU, power_tau_index=(0,))
    assert s['S_ratio_mean'] > 1.0                   # e^(3/4) is concave
    assert s['S0_ratio_mean'] > 1.0
    assert s['power_ratio_high_k'][0] < 0.5


def test_save(tmp_path):
    t = _fields()
    arr, s = field_diagnostics(t.copy(), t, ETA, TAU)
    save_field_diagnostics(arr, s, tmp_path, title='t')
    assert json.loads((tmp_path / 'field_diagnostics.json').read_text())['n_events'] == 2
    assert (tmp_path / 'field_diagnostics.png').exists()
    assert np.load(tmp_path / 'field_diagnostics.npz')['vz_bias'].shape == (NETA, NTAU)


def test_superluminal_prediction_keeps_u_tau_positive():
    t = _fields()
    p = t.copy()
    p[:, 3] = np.sign(ETA)[:, None] * 1.3            # |vz| > 1 everywhere
    arr, s = field_diagnostics(p, t, ETA, TAU, eta_window=10.0)
    assert np.all(arr['S_pred_eta_tau'] >= 0)
    assert s['S_ratio_mean'] > 0


def test_flow_peak_and_edge_metrics():
    """Known answers: radial flow scaled by 0.9, a uniform vx drift, e scaled by 1.1."""
    rng = np.random.default_rng(3)
    nx = 16
    xg = np.linspace(-4, 4, nx)
    r = np.sqrt(xg[:, None] ** 2 + xg[None, :] ** 2)
    t = np.zeros((2, 4, nx, nx, NETA, NTAU), dtype=np.float64)
    t[:, 0] = (5 * np.exp(-r ** 2 / 6))[None, :, :, None, None] \
        * (1 + 0.05 * rng.random((2, nx, nx, NETA, NTAU)))
    vr = 0.3 * np.tanh(r / 2)
    with np.errstate(invalid='ignore', divide='ignore'):
        ux, uy = np.where(r > 0, xg[:, None] / r, 0), np.where(r > 0, xg[None, :] / r, 0)
    t[:, 1] = (vr * ux)[None, :, :, None, None]
    t[:, 2] = (vr * uy)[None, :, :, None, None]
    t[:, 3] = np.tanh(ETA)[:, None]
    p = t.copy()
    p[:, 1:3] *= 0.9                                     # 10 % too little radial flow
    _, s = field_diagnostics(p, t, ETA, TAU, x=xg, y=xg)
    assert s['vr_rel_mid_mean'] == pytest.approx(-0.1, abs=0.01)
    assert s['drift_rms_mean'] < 1e-3                    # symmetric: no net drift
    p2 = t.copy()
    p2[:, 1] += 0.02
    p2[:, 0] *= 1.1
    a, s2 = field_diagnostics(p2, t, ETA, TAU, x=xg, y=xg, edge_eta=2.0)
    assert s2['drift_rms_mean'] == pytest.approx(0.02, rel=1e-6)
    assert s2['vel_err_ew_vx'] == pytest.approx(0.02, rel=1e-6) and s2['vel_err_ew_vz'] == 0
    assert s2['peak_ratio_mean'] == pytest.approx(1.1, rel=1e-9)
    assert s2['e_edge_ratio_mean'] == pytest.approx(1.1, rel=1e-9)
    assert a['vr_pred_eta_tau'].shape == (NETA, NTAU)
