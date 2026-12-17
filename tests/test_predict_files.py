"""workflow_torch/predict.py and glacierfno.inference.write_prediction: a run's predictions
as hydro-evolution files in the production layout."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
fno_h5_writer = pytest.importorskip("pyglacier.fno_h5_writer")
h5py = pytest.importorskip("h5py")

from glacierfno.data import build_source                     # noqa: E402
from glacierfno.inference import FnoPredictor, write_prediction  # noqa: E402
from test_inference import GRID, NTAU, SHAPE, _events, _make_run  # noqa: E402


def _source_file(path, ev):
    """A production-layout file holding ``ev`` (n, 4, nx, ny, neta, ntau)."""
    attrs = fno_h5_writer.grid_attrs(
        SHAPE[1], SHAPE[2], SHAPE[3], GRID['dx'], GRID['dy'], GRID['deta'],
        GRID['tau_min'], GRID['dtau'], NTAU, x_min=GRID['x_min'], y_min=GRID['y_min'],
        eta_min=GRID['eta_min'], tau_min_MUSIC=0.4)
    with fno_h5_writer.FnoH5Writer(path, attrs, nevents=len(ev), growable_tau=False,
                                   extra_attrs={'hydro': 'MUSIC (test)', 'prod_seed': 7}) as w:
        for i, e in enumerate(ev):
            w.append_event(i, e, NTAU - 1 - i, 0.5 + 0.1 * (NTAU - 1 - i))
            w.write_diag(i, wall_s=1.0)
    return path


def _predict_script():
    path = Path(__file__).resolve().parents[1] / 'workflow_torch' / 'predict.py'
    spec = importlib.util.spec_from_file_location('workflow_torch_predict', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_write_prediction_layout_and_values(tmp_path):
    run, _, _ = _make_run(tmp_path)
    ev = _events(3)
    src = _source_file(tmp_path / 'src.h5', ev)
    p = FnoPredictor.from_run(run, device='cpu')
    out = write_prediction(p, src, tmp_path / 'pred.h5', batch_size=2, log=lambda *a: None)

    data, grid = build_source([str(out)])                    # the production reader
    assert data.shape == ev.shape
    assert all(np.isclose(grid[k], GRID[k]) for k in GRID)
    got = np.asarray(data[0:3])
    np.testing.assert_array_equal(got[..., 0], ev[..., 0])   # frame 0 = the source's
    want = p.predict(ev[..., 0], grid=GRID, n_tau=NTAU, batch_size=2)
    np.testing.assert_array_equal(got, want)                 # lossless, every frame

    with h5py.File(out, 'r') as f:
        a = f.attrs
        assert a['evolution_source'] == 'fno_prediction' and a['complete']
        assert a['source_hydro'] == 'MUSIC (test)' and a['prod_seed'] == 7
        assert a['tau_min_MUSIC'] == pytest.approx(0.4)
        assert list(a['source_rows']) == [0, 1, 2]
        assert json.loads(a['fno_info'])['vz_target'] == 'minus_tanh_eta'
        assert 'n_modes' in a['fno_train_config_yaml']
        assert list(f['ntau_freezeout'][:]) == [NTAU] * 3    # every frame is predicted
        d = f['diag']
        assert list(d['source_row'][:]) == [0, 1, 2]
        assert list(d['source_ntau_freezeout'][:]) == [NTAU - 1, NTAU - 2, NTAU - 3]
        assert np.all(d['v_max_matter'][:] > 0)


def test_predict_script_events_tag_and_no_overwrite(tmp_path, capsys):
    run, _, _ = _make_run(tmp_path)
    ev = _events(3)
    src = _source_file(tmp_path / 'AuAu_test_0001.h5', ev)
    mod = _predict_script()
    args = [str(src), '--run', str(run), '--out-dir', str(tmp_path / 'out'),
            '--events', '2,0', '--device', 'cpu', '--v-max', '0.9']
    mod.main(args)
    out = tmp_path / 'out' / 'AuAu_test_0001_run_best.h5'
    assert 'velocity_limit 0.9' in capsys.readouterr().out
    with h5py.File(out, 'r') as f:
        assert list(f['diag/source_row'][:]) == [2, 0]
        assert json.loads(f.attrs['fno_info'])['velocity_limit'] == 0.9
        arr = f['arr'][:]
    speed = np.sqrt((arr[:, 1:, ..., 1:] ** 2).sum(axis=1))
    assert speed.max() <= 0.9 + 1e-6
    np.testing.assert_array_equal(arr[0, ..., 0], ev[2, ..., 0])
    with pytest.raises(SystemExit, match='refusing to overwrite'):
        mod.main(args)
