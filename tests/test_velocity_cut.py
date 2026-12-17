"""The velocity cut of the viewer (EvalPredictions.v_cut) and fill_vacuum.

A model trained with vacuum_velocity_mask has unconstrained velocities where the true e is
below e_min; the viewer shows, profiles and scores velocities only above the cut, and the
figures say so.
"""

import matplotlib
import numpy as np
import pytest
import yaml

matplotlib.use('Agg')

from glacierfno import eval_plots  # noqa: E402
from glacierfno.eval import fill_vacuum  # noqa: E402
from glacierfno.eval_store import (EvalPredictions, ErrorSummaryAccumulator,  # noqa: E402
                                   abs_error_map, compute_error_summary, event_table,
                                   save_error_summary, save_predictions, worst_cells)

N, C, NX, NY, NE, NT = 3, 4, 10, 8, 6, 5


def _fields(seed=0):
    rng = np.random.default_rng(seed)
    t = rng.normal(0, 0.2, (N, C, NX, NY, NE, NT)).astype(np.float32)
    t[:, 0] = rng.uniform(0, 0.5, (N, NX, NY, NE, NT))           # e: part below 0.05
    p = (t + rng.normal(0, 0.01, t.shape)).astype(np.float32)
    vac = t[:, 0] < 0.05
    for c in (1, 2, 3):
        p[:, c][vac] = 5.0                                        # garbage where unconstrained
    return p, t


def _coords():
    return dict(x_coords=np.linspace(-5, 5, NX), y_coords=np.linspace(-4, 4, NY),
                eta_coords=np.linspace(-2, 2, NE), tau_out_coords=0.6 + 0.1 * np.arange(NT))


def _open(tmp_path, p, t, vacuum_mask, name='run'):
    odir = tmp_path / name / 'eval'
    cfg = {'model_type': 'fno'}
    if vacuum_mask:
        cfg['vacuum_velocity_mask'] = {'e_min': 0.05}
    save_predictions(odir / 'predictions.h5', p, t, _coords(),
                     train_config_yaml=yaml.safe_dump(cfg))
    save_error_summary(odir, *compute_error_summary(p, t, _coords(), k=5))   # no cut
    return EvalPredictions.open(odir)


def test_auto_cut_from_training_config(tmp_path):
    p, t = _fields()
    mv = _open(tmp_path, p, t, True, 'mv')
    b0 = _open(tmp_path, p, t, False, 'b0')
    assert mv.v_cut == pytest.approx(0.05) and b0.v_cut is None
    assert 'true e >= 0.05' in repr(mv)
    assert EvalPredictions.open(tmp_path / 'mv' / 'eval', v_cut=None).v_cut is None
    assert EvalPredictions.open(tmp_path / 'b0' / 'eval', v_cut=0.1).v_cut == 0.1


def test_plane_and_field_blank_velocities_below_the_cut(tmp_path):
    p, t = _fields()
    mv = _open(tmp_path, p, t, True)
    v = mv.plane('pred', 0, 'vx', ('x', 'y'), {'eta': 0.0, 'tau': 0.6})
    e = mv.plane('true', 0, 'ε', ('x', 'y'), {'eta': 0.0, 'tau': 0.6})
    assert np.all(np.isnan(v[e < 0.05])) and np.all(np.isfinite(v[e >= 0.05]))
    assert np.all(np.isfinite(e))                                 # e is never cut
    f = mv.field('diff', 1, 'vz')
    assert np.nanmax(np.abs(f)) < 1.0                             # the garbage is gone
    assert np.nanmax(np.abs(mv.field('diff', 1, 'vz', v_cut=0))) > 4.0


def test_error_map_worst_cells_and_table_ignore_cut_velocities(tmp_path):
    p, t = _fields()
    mv = _open(tmp_path, p, t, True)
    # the summary was made without the cut: the stored fields are used instead
    m, n = abs_error_map(mv, 'vx', ('eta', 'tau'), 'max', return_n=True)
    assert n == N and m.max() < 1.0
    assert all(r['error'] < 1.0 for r in worst_cells(mv, 'vy', k=5))
    assert all(r['max_error'] < 1.0 for r in event_table(mv, 'vz'))
    m0 = abs_error_map(mv, 'vx', ('eta', 'tau'), 'max', v_cut=0)
    assert m0.max() > 4.0                                         # without the cut
    assert abs_error_map(mv, 'ε', ('eta', 'tau'), 'max').max() < 1.0


def test_error_summary_with_cut_is_used(tmp_path):
    p, t = _fields()
    a, info = compute_error_summary(p, t, _coords(), k=5, v_cut=0.05)
    assert info['v_cut'] == 0.05 and a['max_eta_tau'][1:].max() < 1.0
    acc = ErrorSummaryAccumulator(_coords(), k=5, v_cut=0.05)
    acc.add(p[:2], t[:2]); acc.add(p[2:], t[2:])
    a2, _ = acc.result()
    np.testing.assert_array_equal(a2['max_eta_tau'], a['max_eta_tau'])
    mv = _open(tmp_path, p, t, True)
    save_error_summary(tmp_path / 'run' / 'eval', a, info)
    mv = EvalPredictions.open(tmp_path / 'run' / 'eval')
    m, n = abs_error_map(mv, 'vx', ('x', 'y'), 'max', return_n=True)
    np.testing.assert_array_equal(m, a['max_xy'][1])              # from the summary


def test_eta_profiles_use_only_cells_above_the_cut(tmp_path):
    p, t = _fields()
    mv = _open(tmp_path, p, t, True)
    _, prof = eval_plots.eta_profiles(mv, ('vx',), tau=0.6)
    _, raw = eval_plots.eta_profiles(mv, ('vx',), tau=0.6, v_cut=0)
    assert np.max(np.abs(prof['vx'][1] - prof['vx'][0])) < 0.05
    assert np.max(np.abs(raw['vx'][1] - raw['vx'][0])) > 0.05


def test_figures_name_the_cut_and_use_one_cut_for_all(tmp_path):
    p, t = _fields()
    mv = _open(tmp_path, p, t, True, 'mv')
    b0 = _open(tmp_path, p, t, False, 'b0')
    assert eval_plots.common_cut([b0, mv]) == pytest.approx(0.05)
    note = 'velocities only where true e ≥ 0.05'
    for fig in (eval_plots.plot_planes([b0, mv], channel='vx', sweep=('tau', [0.6, 0.8])),
                eval_plots.plot_contours([b0, mv], channel='vy', sweep=('tau', [0.6])),
                eval_plots.plot_error_map([b0, mv], channel='vz'),
                eval_plots.plot_eta_profile([b0, mv], channel='all', taus=[0.6])):
        assert note in fig._suptitle.get_text()
    fig = eval_plots.plot_planes([b0], channel='vx', sweep=('tau', [0.6]))
    assert note not in fig._suptitle.get_text()
    fig = eval_plots.plot_planes([b0, mv], channel='ε', sweep=('tau', [0.6]))
    assert note not in fig._suptitle.get_text()                   # e is never cut


def test_fill_vacuum():
    p, _ = _fields()
    eta = _coords()['eta_coords']
    vac = p[:, 0] < 0.05
    out = fill_vacuum(p.copy(), eta, 0.05)
    assert np.all(out[:, 1][vac] == 0) and np.all(out[:, 2][vac] == 0)
    tz = np.broadcast_to(np.tanh(eta)[:, None], out[:, 3].shape)
    np.testing.assert_allclose(out[:, 3][vac], tz[vac], rtol=1e-6)
    np.testing.assert_array_equal(out[:, 0], p[:, 0])               # e untouched
    keep = ~vac
    np.testing.assert_array_equal(out[:, 1][keep], p[:, 1][keep])
