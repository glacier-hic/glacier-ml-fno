"""normalization.vz_target: vz - tanh(eta_s) as the training target.

The Cartesian vz runs from -1 to +1 across the eta grid, so the periodic eta axis
of the spectral layers sees a jump where the edges meet; ``minus_tanh_eta``
removes it.  These tests pin the transform, its inverse, persistence, and that
every place that skipped an identity normalizer now applies a vz-only one.
"""

import numpy as np
import pytest

from glacierfno.norm_utils import (Normalizer, build_normalizer, normalizer_is_active,
                                   shifted_normalizer, VZ_INDEX)

GRID = {'tau_min': 0.5, 'dtau': 0.1, 'eta_min': -4.84375, 'deta': 0.3125}
NETA, NTAU = 32, 7


def _batch(n=2, seed=0):
    rng = np.random.default_rng(seed)
    b = np.empty((n, 4, 6, 5, NETA, NTAU), dtype=np.float32)
    b[:, 0] = rng.uniform(0.01, 20.0, size=b[:, 0].shape)
    b[:, 1:3] = rng.uniform(-0.6, 0.6, size=b[:, 1:3].shape)
    eta = GRID['eta_min'] + GRID['deta'] * np.arange(NETA)
    # Bjorken-like vz plus a small deviation, saturating at the edges as the data does
    vz = np.tanh(eta)[:, None] + rng.normal(0, 0.02, size=(n, 6, 5, NETA, NTAU))
    b[:, 3] = np.clip(vz, -1.0, 1.0)
    return b, eta


@pytest.mark.parametrize('name', ['none', 'etau75_3d', 'cosh_etau75_3d'])
@pytest.mark.parametrize('inplace', [False, True])
def test_round_trip(name, inplace):
    norm = build_normalizer({'name': name, 'vz_target': 'minus_tanh_eta'}, GRID)
    b, _ = _batch()
    ref = b.copy()
    out = norm.transform(b, inplace=inplace)
    if not inplace:
        np.testing.assert_array_equal(b, ref)          # input untouched
    back = norm.inverse(out.copy(), inplace=inplace)
    assert back.dtype == np.float32
    np.testing.assert_allclose(back[:, 1:], ref[:, 1:], atol=2e-6)
    np.testing.assert_allclose(back[:, 0], ref[:, 0], rtol=2e-5, atol=1e-6)


def test_forward_is_vz_minus_tanh_eta_and_leaves_other_features():
    norm = build_normalizer({'name': 'etau75_3d', 'vz_target': 'minus_tanh_eta'}, GRID)
    plain = build_normalizer({'name': 'etau75_3d'}, GRID)
    b, eta = _batch()
    out = norm.transform(b)
    ref = plain.transform(b)
    np.testing.assert_array_equal(out[:, :VZ_INDEX], ref[:, :VZ_INDEX])
    np.testing.assert_allclose(out[:, VZ_INDEX], b[:, VZ_INDEX] - np.tanh(eta)[:, None],
                               atol=1e-6)
    # the jump of ~2 across the periodic eta wrap is gone
    assert np.abs(b[:, VZ_INDEX, :, :, -1] - b[:, VZ_INDEX, :, :, 0]).mean() > 1.9
    assert np.abs(out[:, VZ_INDEX, :, :, -1] - out[:, VZ_INDEX, :, :, 0]).mean() < 0.1


def test_single_event_layout():
    norm = build_normalizer({'name': 'none', 'vz_target': 'minus_tanh_eta'}, GRID)
    b, _ = _batch(n=1)
    ev = b[0]                                           # (F, nx, ny, neta, ntau)
    np.testing.assert_allclose(norm.inverse(norm.transform(ev)), ev, atol=2e-6)


def test_inverse_clips_to_light_speed():
    norm = build_normalizer({'name': 'none', 'vz_target': 'minus_tanh_eta'}, GRID)
    b, _ = _batch()
    z = norm.transform(b)
    z[:, VZ_INDEX] += 0.5                               # a prediction overshooting c
    assert np.abs(norm.inverse(z)[:, VZ_INDEX]).max() <= 1.0


def test_raw_default_is_unchanged():
    norm = build_normalizer({'name': 'etau75_3d'}, GRID)
    assert norm.vz_target == 'raw'
    b, _ = _batch()
    np.testing.assert_array_equal(norm.transform(b)[:, VZ_INDEX], b[:, VZ_INDEX])


def test_active_flag():
    assert not normalizer_is_active(None)
    assert not normalizer_is_active(build_normalizer({'name': 'none'}, GRID))
    assert normalizer_is_active(build_normalizer({'name': 'none',
                                                  'vz_target': 'minus_tanh_eta'}, GRID))
    assert normalizer_is_active(build_normalizer({'name': 'etau75_3d'}, GRID))


def test_save_load(tmp_path):
    norm = build_normalizer({'name': 'etau75_3d', 'vz_target': 'minus_tanh_eta'}, GRID)
    norm.save(tmp_path / 'n.npz')
    back = Normalizer.load(str(tmp_path / 'n.npz'))
    assert back.vz_target == 'minus_tanh_eta'
    b, _ = _batch()
    np.testing.assert_array_equal(back.transform(b), norm.transform(b))


def test_load_old_file_defaults_to_raw(tmp_path):
    np.savez(tmp_path / 'old.npz', name=np.array('etau75_3d'), tau_min=np.array(0.5),
             dtau=np.array(0.1), alpha=np.array(1.0))
    assert Normalizer.load(str(tmp_path / 'old.npz')).vz_target == 'raw'


def test_shifted_normalizer_keeps_vz_target():
    norm = build_normalizer({'name': 'none', 'vz_target': 'minus_tanh_eta'}, GRID)
    sh = shifted_normalizer(norm, 3, 4)
    assert sh is not norm and sh.vz_target == 'minus_tanh_eta'
    b, _ = _batch()
    np.testing.assert_array_equal(sh.transform(b[..., 3:7]), norm.transform(b)[..., 3:7])


def test_validation():
    with pytest.raises(ValueError, match='vz_target'):
        build_normalizer({'name': 'none', 'vz_target': 'tanh'}, GRID)
    with pytest.raises(ValueError, match='eta_min'):
        build_normalizer({'name': 'none', 'vz_target': 'minus_tanh_eta'},
                         {'tau_min': 0.5, 'dtau': 0.1})


def test_collate_applies_vz_only_normalizer():
    from glacierfno.data.collate import make_collate
    norm = build_normalizer({'name': 'none', 'vz_target': 'minus_tanh_eta'}, GRID)
    b, eta = _batch()
    out = make_collate(norm, NTAU, 'torch')([e for e in b.copy()])
    y = out['y'].numpy()
    np.testing.assert_allclose(y[:, VZ_INDEX], b[:, VZ_INDEX, ..., 1:] - np.tanh(eta)[:, None],
                               atol=1e-6)
