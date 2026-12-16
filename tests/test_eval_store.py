"""glacierfno.eval_store and glacierfno.eval_plots on small synthetic evaluations."""

import json

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from glacierfno import eval_plots  # noqa: E402
from glacierfno.eval_store import (EvalPredictions, abs_error_map, same_events,  # noqa: E402
                                   save_predictions, worst_cells)

N, C, NX, NY, NETA, NT = 3, 4, 10, 8, 6, 5
COORDS = {'x_coords': -4.5 + np.arange(NX), 'y_coords': -3.5 + np.arange(NY),
          'eta_coords': -2.5 + np.arange(NETA), 'tau_out_coords': 0.6 + 0.1 * np.arange(NT)}


def _truth(seed=0):
    rng = np.random.default_rng(seed)
    x, y = COORDS['x_coords'], COORDS['y_coords']
    blob = np.exp(-(x[:, None] ** 2 + y[None, :] ** 2) / 8)
    t = np.zeros((N, C, NX, NY, NETA, NT), np.float32)
    t[:, 0] = 5 * blob[None, :, :, None, None] * (1 + 0.1 * rng.random((N, NX, NY, NETA, NT)))
    t[:, 1:3] = 0.1 * rng.standard_normal((N, 2, NX, NY, NETA, NT))
    t[:, 3] = np.tanh(COORDS['eta_coords'])[:, None]
    return t


@pytest.fixture
def stored(tmp_path):
    t = _truth()
    p = t.copy()
    p[1, 0, 2, 3, 5, 4] += 7.0            # one bad cell: event 1, eta edge, last tau
    p[0, 0] += 0.01
    path = save_predictions(tmp_path / 'eval' / 'predictions.h5', p, t, COORDS,
                            event_index=[32, 33, 34], meta={'model_dir': 'm'},
                            train_config_yaml='n_epochs: 1\n')
    (tmp_path / 'eval' / 'metrics_eval.json').write_text(json.dumps(
        {'nRMSE': 0.1, 'per_field': {'nRMSE': {'ε': 0.05, 'vx': 0.5, 'vy': 0.6, 'vz': 0.02}}}))
    return path, p, t


def test_round_trip_and_lazy_planes(stored, tmp_path):
    path, p, t = stored
    with EvalPredictions.open(tmp_path / 'eval') as ep:          # a directory works
        assert ep.label == tmp_path.name                         # <run>/eval -> <run>
        assert ep.shape == p.shape and list(ep.event_index) == [32, 33, 34]
        assert ep.channel_names == ['ε', 'vx', 'vy', 'vz']
        assert ep.meta['model_dir'] == 'm' and ep.train_config_yaml.startswith('n_epochs')
        assert ep.metrics['per_field']['nRMSE']['ε'] == 0.05 and ep.diag is None
        np.testing.assert_array_equal(ep.field('pred', 1, 'e'), p[1, 0])
        # x-eta plane at y nearest 0.4 (index 4: y=0.5) and tau 0.8 (index 2)
        got = ep.plane('true', 2, 'vx', ('x', 'eta'), at={'y': 0.4, 'tau': 0.8})
        np.testing.assert_array_equal(got, t[2, 1, :, 4, :, 2])
        # display order: (eta, x) is the transpose
        np.testing.assert_array_equal(ep.plane('true', 2, 1, ('eta', 'x'),
                                               at={'y': 0.4, 'tau': 0.8}), got.T)
        d = ep.plane('diff', 1, 0, ('eta', 'tau'), at={'x': -2.5, 'y': -0.5})
        assert d[5, 4] == pytest.approx(7.0, abs=1e-5)
        assert ep.fixed_values(('eta', 'tau'), {'x': -2.4, 'y': 9}) == {'x': -2.5, 'y': 3.5}


def test_from_arrays_matches_file(stored):
    path, p, t = stored
    mem = EvalPredictions.from_arrays(p, t, COORDS, event_index=[32, 33, 34])
    with EvalPredictions.open(path) as f:
        assert same_events([mem, f])
        for plane in (('x', 'y'), ('eta', 'tau'), ('y', 'tau')):
            np.testing.assert_array_equal(mem.plane('pred', 0, 0, plane),
                                          f.plane('pred', 0, 0, plane))


def test_n_events_and_bad_input(tmp_path):
    t = _truth()
    path = save_predictions(tmp_path / 'p.h5', t, t, COORDS, n_events=2)
    with EvalPredictions.open(path) as ep:
        assert ep.n_events == 2 and list(ep.event_index) == [0, 1]
    with pytest.raises(ValueError):
        save_predictions(tmp_path / 'q.h5', t, t[:, :2], COORDS)
    with pytest.raises(FileNotFoundError, match='save_predictions'):
        EvalPredictions.open(tmp_path / 'nothing_here')
    ep = EvalPredictions.from_arrays(t, t, COORDS)
    with pytest.raises(KeyError):
        ep.channel('T')
    with pytest.raises(ValueError):
        ep.plane('true', 0, 0, ('x', 'x'))


def test_worst_cells_and_error_map_find_the_bad_cell(stored):
    path, p, t = stored
    with EvalPredictions.open(path) as ep:
        w = worst_cells(ep, channel='ε', k=3)
        assert w[0]['event'] == 1 and w[0]['event_index'] == 33
        assert (w[0]['ix'], w[0]['iy'], w[0]['ieta'], w[0]['itau']) == (2, 3, 5, 4)
        assert w[0]['edge_eta'] == 0 and w[0]['edge_tau'] == 0 and w[0]['edge_x'] == 2
        assert w[0]['error'] == pytest.approx(7.0, abs=1e-5)
        assert w[1]['error'] < 0.02
        m = abs_error_map(ep, 0, keep=('eta', 'tau'), stat='max')
        assert m.shape == (NETA, NT) and np.unravel_index(m.argmax(), m.shape) == (5, 4)
        mean = abs_error_map(ep, 0, keep=('x', 'y'), stat='mean')
        assert mean.shape == (NX, NY) and mean.max() < m.max()


def test_cdf_level():
    e = np.array([10.0, 5.0, 3.0, 2.0, 0.0, -1.0])
    assert eval_plots.cdf_level(e, 0.5) == 10.0        # 10 of 20 is already 50 %
    assert eval_plots.cdf_level(e, 0.6) == 5.0
    assert eval_plots.cdf_level(e, 1.0) == 2.0
    assert np.isnan(eval_plots.cdf_level(np.zeros(4), 0.3))


def test_plots_return_figures(stored, tmp_path):
    path, p, t = stored
    a = EvalPredictions.open(path, label='A')
    b = EvalPredictions.from_arrays(t, t, COORDS, event_index=[32, 33, 34], label='B')
    try:
        f = eval_plots.plot_planes([a, b], event=1, channel='ε', plane=('x', 'eta'),
                                   at={'y': 0}, sweep=('tau', [0.6, 0.9]))
        assert len(f.axes) == 2 * 5 * 2            # 5 rows x 2 columns, each with a colorbar
        f2 = eval_plots.plot_contours([a, b], event=0, sweep=('tau', [0.6, 0.8, 1.0]))
        f3 = eval_plots.plot_contours(a, event=0, channel='vx')
        f4 = eval_plots.plot_error_map([a, b], channel=0, keep=('tau', 'eta'), log=True)
        for fig in (f, f2, f3, f4):
            fig.savefig(tmp_path / 'x.png')
            plt.close(fig)
        with pytest.raises(ValueError, match='no diagnostics'):
            eval_plots.plot_diag([a, b])
        rows = eval_plots.summary_rows([a, b])
        assert rows[0] == {'metric': 'events scored', 'A': 3, 'B': 3}
        assert rows[2] == {'metric': 'nRMSE ε', 'A': 0.05, 'B': None}
        other = EvalPredictions.from_arrays(t, t, COORDS, event_index=[0, 1, 2])
        with pytest.raises(ValueError, match='same events'):
            eval_plots.plot_planes([a, other])
    finally:
        a.close()


def test_diag_plots(tmp_path):
    from glacierfno.field_diagnostics import field_diagnostics, save_field_diagnostics
    t = _truth()
    p = t.copy()
    p[:, 3] += 0.01 * COORDS['eta_coords'][:, None]
    arr, s = field_diagnostics(p, t, COORDS['eta_coords'], COORDS['tau_out_coords'])
    save_field_diagnostics(arr, s, tmp_path / 'eval' / 'diag', figures=False)
    save_predictions(tmp_path / 'eval' / 'predictions.h5', p, t, COORDS)
    with EvalPredictions.open(tmp_path / 'eval') as ep:
        assert ep.diag is not None and 'summary' in ep.diag
        for fig in (eval_plots.plot_diag(ep), eval_plots.plot_vz_bias([ep, ep], 'odd')):
            fig.savefig(tmp_path / 'd.png')
            plt.close(fig)
        rows = {r['metric']: r[ep.label] for r in eval_plots.summary_rows(ep)}
        assert rows['vz_bias_odd_rms'] > 0.001


def test_sweep_values_and_default_cut():
    t = _truth()
    ep = EvalPredictions.from_arrays(t, t, COORDS)
    assert ep.default_cut('tau') == pytest.approx(0.6) and ep.default_cut('x') == -0.5
    assert eval_plots.sweep_values(ep, 'tau') == [pytest.approx(0.6), pytest.approx(1.0)]
    ax, vals = eval_plots.default_sweep(ep, ('eta', 'tau'))
    assert ax == 'y' and vals[0] == -0.5


def test_viewer_notebooks_compile():
    """The Jupyter and marimo viewers parse (their outputs are tested by hand)."""
    import ast
    from pathlib import Path
    nbdir = Path(__file__).resolve().parents[1] / 'notebooks'
    ast.parse((nbdir / 'eval_viewer.py').read_text())
    nb = json.loads((nbdir / 'eval_viewer.ipynb').read_text())
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            assert not cell.get('outputs'), 'commit the notebook without outputs'
            src = ''.join(cell['source'])
            ast.parse('\n'.join(l for l in src.splitlines() if not l.startswith('%')))


def test_save_predictions_count():
    from glacierfno.eval_store import save_predictions_count
    assert save_predictions_count(False, 50) == 0 and save_predictions_count(None, 50) == 0
    assert save_predictions_count(True, 50) == 10 and save_predictions_count(True, 4) == 4
    assert save_predictions_count('all', 50) == 50 and save_predictions_count(' ALL ', 3) == 3
    assert save_predictions_count(25, 50) == 25 and save_predictions_count(80, 50) == 50
    for bad in ('some', -1, 2.5):
        with pytest.raises(ValueError):
            save_predictions_count(bad, 50)


def test_error_summary_covers_unstored_events(tmp_path):
    from glacierfno.eval_store import (compute_error_summary, event_table,
                                       save_error_summary)
    t = _truth()
    p = t.copy()
    p[1, 0, 2, 3, 5, 4] += 7.0              # stored event
    p[2, 0, 9, 0, 1, 2] -= 9.0              # NOT stored: only the summary sees it
    p[:, 1] += 0.05
    odir = tmp_path / 'eval'
    save_predictions(odir / 'predictions.h5', p, t, COORDS, event_index=[32, 33, 34],
                     n_events=2)
    save_error_summary(odir, *compute_error_summary(p, t, COORDS, event_index=[32, 33, 34],
                                                    k=5))
    with EvalPredictions.open(odir) as ep:
        assert ep.has_fields and ep.n_events == 2 and ep.n_scored == 3
        w = worst_cells(ep, 'ε', k=2)                       # from the summary
        assert (w[0]['event'], w[0]['event_index'], w[0]['ix'], w[0]['iy']) == (2, 34, 9, 0)
        assert w[0]['edge_y'] == 0 and w[0]['error'] == pytest.approx(9.0, abs=1e-5)
        assert w[1]['event'] == 1
        wf = worst_cells(ep, 'ε', k=2, source='fields')     # stored events only
        assert wf[0]['event'] == 1
        assert worst_cells(ep, 'ε', k=8)[0]['event'] == 1   # k > kept: from the fields
        m, n = abs_error_map(ep, 0, ('eta', 'tau'), return_n=True)
        assert n == 3 and m[1, 2] == pytest.approx(9.0, abs=1e-5)
        mf, nf = abs_error_map(ep, 0, ('eta', 'tau'), source='fields', return_n=True)
        assert nf == 2 and mf.max() == pytest.approx(7.0, abs=1e-5)
        # the summary's maps equal the field reductions on the same events
        full = EvalPredictions.from_arrays(p, t, COORDS)
        for keep in (('eta', 'tau'), ('x', 'y')):
            for stat in ('max', 'mean'):
                np.testing.assert_allclose(abs_error_map(ep, 'vx', keep, stat),
                                           abs_error_map(full, 'vx', keep, stat), rtol=1e-5)
        rows = event_table(ep, 'ε')
        assert [r['event'] for r in rows][:2] == [2, 1]
        assert rows[0]['stored'] is False and rows[1]['stored'] is True
        assert rows[0]['true_max'] == pytest.approx(np.abs(t[2, 0]).max())

    (odir / 'predictions.h5').unlink()                      # summary only
    ep = EvalPredictions.open(odir)
    assert not ep.has_fields and ep.n_events == 0 and ep.n_scored == 3
    assert worst_cells(ep, 'ε', k=1)[0]['event'] == 2
    fig = eval_plots.plot_error_map(ep, channel='ε', keep=('x', 'y'))
    plt.close(fig)
    with pytest.raises(ValueError, match='no stored fields'):
        eval_plots.plot_planes(ep)
    with pytest.raises(ValueError, match='no stored fields'):
        eval_plots.plot_error_map(ep, keep=('x', 'eta'))     # not in the summary
    rows = {r['metric']: r[ep.label] for r in eval_plots.summary_rows(ep)}
    assert rows['events scored'] == 3 and rows['events stored'] == 0


def test_eta_profile(stored):
    path, p, t = stored
    with EvalPredictions.open(path, label='A') as a:
        eta, tr, pr = eval_plots.eta_profile(a, 'ε', tau=0.8)
        np.testing.assert_allclose(tr, t[:, 0, :, :, :, 2].mean(axis=(1, 2)).mean(axis=0), rtol=1e-6)
        np.testing.assert_allclose(pr, p[:, 0, :, :, :, 2].mean(axis=(1, 2)).mean(axis=0), rtol=1e-6)
        _, t1, _ = eval_plots.eta_profile(a, 0, tau=0.8, events=1)
        np.testing.assert_allclose(t1, t[1, 0, :, :, :, 2].mean(axis=(0, 1)), rtol=1e-6)
        for ch in ('ε', 'vz'):
            fig = eval_plots.plot_eta_profile([a, a], channel=ch, taus=[0.6, 1.0])
            assert len(fig.axes) == 4
            plt.close(fig)


def test_eta_profiles_weighting_and_radial_flow():
    t = _truth()
    t[:, 3] = 0.2                                   # uniform vz
    x, y = COORDS['x_coords'][:, None], COORDS['y_coords'][None, :]
    r = np.sqrt(x ** 2 + y ** 2)
    t[:, 1] = (0.3 * x / r)[None, :, :, None, None]  # pure radial flow, 0.3 c (the blob is
    t[:, 2] = (0.3 * y / r)[None, :, :, None, None]  # centred, no cell sits at r = 0)
    p = t.copy()
    p[:, 1] += 0.05
    ep = EvalPredictions.from_arrays(p, t, COORDS)
    eta, prof = eval_plots.eta_profiles(ep, ('ε', 'vx', 'vz', 'vr', 'vT'), tau=0.6)
    np.testing.assert_allclose(prof['vz'][0], 0.2, rtol=1e-6)
    np.testing.assert_allclose(prof['vT'][0], 0.3, rtol=1e-6)
    assert np.all(prof['vr'][0] > 0.25)              # centroid ~ origin: v_r ~ 0.3
    np.testing.assert_allclose(prof['vx'][1] - prof['vx'][0], 0.05, rtol=1e-6)
    np.testing.assert_allclose(prof['ε'][0], prof['ε'][1])
    with pytest.raises(ValueError, match='unknown quantity'):
        eval_plots.eta_profiles(ep, ('T',))
    fig = eval_plots.plot_eta_profile(ep, channel='all', taus=[0.6, 0.9])
    assert len(fig.axes) == 2 * 5 * 2
    plt.close(fig)
