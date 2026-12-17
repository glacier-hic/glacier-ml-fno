"""Event-by-event evaluation (evaluate.py scores batch by batch).

Each accumulator must give the numbers of its whole-array counterpart, whatever the
batch size: StreamingModelEval vs ModelEval (numpy backend), ErrorSummaryAccumulator vs
compute_error_summary, FieldDiagnosticsAccumulator vs field_diagnostics,
PredictionsWriter vs save_predictions, iter_inference vs run_inference.
"""

import h5py
import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')

from glacierfno.eval_store import (ErrorSummaryAccumulator, PredictionsWriter,  # noqa: E402
                                   compute_error_summary, save_predictions)
from glacierfno.field_diagnostics import (FieldDiagnosticsAccumulator,  # noqa: E402
                                          field_diagnostics)
from glacierfno.model_eval import ModelEval, StreamingModelEval  # noqa: E402

N, C, NX, NY, NE, NT = 5, 4, 16, 12, 6, 9


def _fields(seed=0):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=(N, C, NX, NY, NE, NT)).astype(np.float32)
    t[:, 0] = np.abs(t[:, 0]) * 2
    t[:, 1:] *= 0.3
    p = (t + rng.normal(0, 0.2, t.shape)).astype(np.float32)
    p[:, 0] = np.abs(p[:, 0])
    return p, t


def _coords():
    return dict(x_coords=np.linspace(-5, 5, NX), y_coords=np.linspace(-4, 4, NY),
                eta_coords=np.linspace(-3, 3, NE), tau_out_coords=0.6 + 0.1 * np.arange(NT))


def _batches(p, t, b):
    for s in range(0, len(p), b):
        yield p[s:s + b], t[s:s + b]


@pytest.mark.parametrize('thr', [None, 0.5])
@pytest.mark.parametrize('batch', [1, 2, 5])
def test_streaming_metrics_equal_model_eval(thr, batch):
    p, t = _fields()
    ref = ModelEval(p, t, active_threshold=thr)
    st = StreamingModelEval(t.shape[1:], active_threshold=thr)
    for pb, tb in _batches(p, t, batch):
        st.add(pb, tb)
    assert st.N == N
    for m in ('nrmse', 'rmse', 'max_error', 'brmse', 'crmse', 'vrmse', 'melr', 'wlr'):
        np.testing.assert_allclose(getattr(st, m)(), getattr(ref, m)(), rtol=1e-10,
                                   atol=1e-12, err_msg=m)
    assert st.active_frac() == pytest.approx(ref.active_frac())
    fr, fs = ref.frmse(), st.frmse()
    for band in fr:
        np.testing.assert_allclose(fs[band], fr[band], rtol=1e-10)
    for args in ((0, 0, -1), (2, 3, 4)):
        for a, b in zip(st.spectral_error_map(*args), ref.spectral_error_map(*args)):
            np.testing.assert_allclose(a, b, rtol=1e-10)
        for a, b in zip(st.energy_spectrum(*args), ref.energy_spectrum(*args)):
            np.testing.assert_allclose(a, b, rtol=1e-10)
    sr, ss = ref.summary(), st.summary()
    assert sr.keys() == ss.keys()
    for k in sr:
        assert ss[k] == pytest.approx(sr[k], rel=1e-10), k


def test_streaming_metrics_plots_and_errors():
    p, t = _fields(1)
    st = StreamingModelEval(t.shape[1:], active_threshold=0.3)
    with pytest.raises(ValueError, match='no events'):
        st.nrmse()
    with pytest.raises(ValueError, match='expected'):
        st.add(p[:, :, :-1], t[:, :, :-1])
    st.add(p, t)
    fig = st.plot_dashboard(channel=0, ieta=2, itau=3)
    assert f'N={N} events' in fig._suptitle.get_text()


@pytest.mark.parametrize('batch', [1, 3])
def test_error_summary_accumulator(batch):
    p, t = _fields(2)
    ei = np.arange(N) + 100
    a0, i0 = compute_error_summary(p, t, _coords(), event_index=ei, k=5)
    acc = ErrorSummaryAccumulator(_coords(), event_index=ei, k=5)
    for pb, tb in _batches(p, t, batch):
        acc.add(pb, tb)
    a1, i1 = acc.result()
    for k in a0:
        np.testing.assert_array_equal(a1[k], a0[k], err_msg=k)
    assert i1 == i0
    # the maps against a direct reduction of the whole arrays
    d = np.abs(p - t)
    np.testing.assert_allclose(a1['max_eta_tau'], d.max(axis=(0, 2, 3)))
    np.testing.assert_allclose(a1['mean_xy'], d.mean(axis=(0, 4, 5)), rtol=1e-5)
    top = np.sort(d[:, 0].ravel())[::-1][:5]
    np.testing.assert_allclose([r['error'] for r in i1['worst']['ε']], top)


def test_field_diagnostics_accumulator():
    p, t = _fields(3)
    co = _coords()
    kw = dict(x=co['x_coords'], y=co['y_coords'], edge_eta=2.5, power_tau_index=(0, 4))
    a0, s0 = field_diagnostics(p, t, co['eta_coords'], co['tau_out_coords'], **kw)
    acc = FieldDiagnosticsAccumulator(co['eta_coords'], co['tau_out_coords'], **kw)
    for pb, tb in _batches(p, t, 2):
        acc.add(pb, tb)
    a1, s1 = acc.result()
    for k in a0:
        np.testing.assert_allclose(a1[k], a0[k], rtol=1e-5, atol=1e-12, equal_nan=True,
                                   err_msg=k)
    for k, v in s0.items():
        if isinstance(v, dict):
            for i in v:
                assert s1[k][i] == pytest.approx(v[i], rel=1e-5, nan_ok=True)
        elif isinstance(v, float):
            assert s1[k] == pytest.approx(v, rel=1e-6, nan_ok=True), k
        else:
            assert s1[k] == v, k


def test_predictions_writer_matches_save_predictions(tmp_path):
    p, t = _fields(4)
    co = _coords()
    save_predictions(tmp_path / 'a.h5', p, t, co, event_index=np.arange(N) + 7, n_events=3,
                     meta={'x': 1})
    with PredictionsWriter(tmp_path / 'b.h5', p.shape[1:], 3, co,
                           event_index=np.arange(N) + 7, meta={'x': 1}) as w:
        for pb, tb in _batches(p, t, 2):           # more events than kept: ignored
            if not w.full:
                w.write(pb, tb)
    with h5py.File(tmp_path / 'a.h5') as fa, h5py.File(tmp_path / 'b.h5') as fb:
        assert set(fa) == set(fb)
        for k in fa:
            np.testing.assert_array_equal(fa[k][()], fb[k][()])
        assert dict(fa.attrs) == dict(fb.attrs)
    w = PredictionsWriter(tmp_path / 'c.h5', p.shape[1:], 3, co)
    w.write(p[:1], t[:1])
    with pytest.raises(ValueError, match='1 of 3 events'):
        w.close()


def test_iter_inference_matches_run_inference():
    torch = pytest.importorskip('torch')
    from glacierfno.eval import iter_inference, run_inference

    class _Scale(torch.nn.Module):
        def forward(self, x, **kw):
            return 1.5 * x + 0.1

    rng = np.random.default_rng(5)
    events = rng.random((6, C, NX, NY, NE, NT + 1)).astype(np.float32) + 1.0
    dev = torch.device('cpu')
    rows = np.array([5, 1, 2, 4])
    xy, eta = slice(2, 14), slice(1, 5)
    ref_p, ref_t = run_inference(_Scale(), 'torch', dev,
                                 np.ascontiguousarray(events[rows][:, :, xy, xy, eta]),
                                 None, batch_size=3)
    got = list(iter_inference(_Scale(), 'torch', dev, events, None, batch_size=3,
                              indices=rows, xyslice=xy, etaslice=eta))
    assert [g[0] for g in got] == [0, 3]
    np.testing.assert_array_equal(np.concatenate([g[1] for g in got]), ref_p)
    np.testing.assert_array_equal(np.concatenate([g[2] for g in got]), ref_t)


@pytest.mark.parametrize('thr', [None, 0.5])
def test_streaming_torch_backend_matches_numpy(thr):
    pytest.importorskip('torch')
    p, t = _fields(6)
    ref = StreamingModelEval(t.shape[1:], active_threshold=thr)
    tor = StreamingModelEval(t.shape[1:], active_threshold=thr, backend='torch', device='cpu')
    for pb, tb in _batches(p, t, 2):
        ref.add(pb, tb)
        tor.add(pb, tb)
    for m in ('nrmse', 'rmse', 'max_error', 'brmse', 'crmse', 'vrmse', 'melr', 'wlr'):
        np.testing.assert_allclose(getattr(tor, m)(), getattr(ref, m)(), rtol=2e-4,
                                   atol=1e-5, err_msg=m)
    fr, ft = ref.frmse(), tor.frmse()
    for band in fr:
        np.testing.assert_allclose(ft[band], fr[band], rtol=2e-4, atol=1e-6)
    for a, b in zip(tor.energy_spectrum(1, 2, 3), ref.energy_spectrum(1, 2, 3)):
        np.testing.assert_allclose(a, b, rtol=2e-4, atol=1e-8)
    sr, st = ref.summary(), tor.summary()
    for k in sr:
        assert st[k] == pytest.approx(sr[k], rel=2e-4, abs=1e-6), k
    with pytest.raises(ValueError, match="backend must be"):
        StreamingModelEval(t.shape[1:], backend='mlx')


def test_torch_vrmse_survives_nearly_constant_slices():
    """vRMSE divides by the variance of each (x, y) slice; in float32, mean(t^2) - mu^2
    cancels to noise where a slice barely varies (velocities at the first tau steps), and
    vRMSE came out 80% off on real events.  Both torch paths use two passes."""
    pytest.importorskip('torch')
    rng = np.random.default_rng(7)
    t = rng.normal(size=(3, C, NX, NY, NE, NT)).astype(np.float32)
    t[:, 0] = np.abs(t[:, 0]) * 2
    t[:, 1, ..., :2] = 0.7 + 1e-4 * rng.normal(size=t[:, 1, ..., :2].shape)
    p = (t + rng.normal(0, 1e-3, t.shape)).astype(np.float32)
    ref = ModelEval(p, t, active_threshold=0.5).vrmse()
    whole = ModelEval(p, t, active_threshold=0.5, backend='torch', device='cpu').vrmse()
    st = StreamingModelEval(t.shape[1:], active_threshold=0.5, backend='torch', device='cpu')
    st.add(p, t)
    np.testing.assert_allclose(whole, ref, rtol=1e-4)
    np.testing.assert_allclose(st.vrmse(), ref, rtol=1e-4)
