"""FnoPredictor(refine=...): zero-shot super-resolution on an integer refinement of the
training grid, opt-in; the refusal of any other grid stays."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from glacierfno.inference import (FnoPredictor, parse_refine,              # noqa: E402
                                  refined_embedding_boundaries, refined_grid)
from neuralop.layers.embeddings import regular_grid_nd                    # noqa: E402

from test_inference import GRID, NTAU, SHAPE, _events, _make_run           # noqa: E402

K = (2, 2, 2)


def _fine_events(ev, k=K):
    """Coarse events (n, 4, nx, ny, neta, T) repeated onto the k-refined grid (the content
    does not matter here, only the shape and the physical range)."""
    for ax, kk in zip((2, 3, 4), k):
        ev = np.repeat(ev, kk, axis=ax)
    return ev


def test_parse_refine():
    assert parse_refine(None) is None
    assert parse_refine((1, 1, 1)) is None
    assert parse_refine((2, 2, 1)) == (2, 2, 1, 1)
    assert parse_refine([1, 1, 2, 2]) == (1, 1, 2, 2)
    for bad in ((0, 1, 1), (2, 2), (1.5, 1, 1), (1, 1, 1, 1, 1)):
        with pytest.raises(ValueError):
            parse_refine(bad)


def test_refined_grid_keeps_the_box_edges():
    g = refined_grid(GRID, (2, 4, 2, 2))
    for lo, d, k, n in (('x_min', 'dx', 2, SHAPE[1]), ('y_min', 'dy', 4, SHAPE[2]),
                        ('eta_min', 'deta', 2, SHAPE[3])):
        assert g[d] == pytest.approx(GRID[d] / k)
        # first and last edges of the box unchanged
        assert g[lo] - g[d] / 2 == pytest.approx(GRID[lo] - GRID[d] / 2)
        assert g[lo] + (n * k - 0.5) * g[d] == pytest.approx(GRID[lo] + (n - 0.5) * GRID[d])
    assert g['tau_min'] == GRID['tau_min'] and g['dtau'] == pytest.approx(GRID['dtau'] / 2)


def test_embedding_coordinates_match_the_training_grid():
    """Each fine cell centre gets the coordinate it has on the training grid: the mean over
    a coarse cell's k fine cells is the coarse embedding, and fine tau frame k (i + 1) - 1
    is coarse frame i."""
    nx, ny, neta, nt = 6, 4, 7, 4                      # coarse; nt output frames
    k = (2, 3, 2, 2)
    fine = (nx * k[0], ny * k[1], neta * k[2], nt * k[3])
    b = refined_embedding_boundaries(fine[:3], fine[3], k)
    gf = [g.numpy() for g in regular_grid_nd(list(fine), b)]
    gc = [g.numpy() for g in regular_grid_nd([nx, ny, neta, nt], [[0, 1]] * 4)]
    for d in range(3):
        f = np.moveaxis(gf[d], d, 0)[:, 0, 0, 0]
        c = np.moveaxis(gc[d], d, 0)[:, 0, 0, 0]
        np.testing.assert_allclose(f.reshape(-1, k[d]).mean(axis=1), c, atol=1e-6)
        np.testing.assert_allclose(np.diff(f), 1 / fine[d], atol=1e-6)
    ft, ct = gf[3][0, 0, 0], gc[3][0, 0, 0]
    np.testing.assert_allclose(ft[k[3] * (np.arange(nt) + 1) - 1], ct, atol=1e-6)


def test_without_refine_the_fine_grid_is_refused(tmp_path):
    run, _, _ = _make_run(tmp_path)
    p = FnoPredictor.from_run(run, device='cpu')
    ic = _fine_events(_events(1))[..., 0]
    with pytest.raises(ValueError, match='not the training grid'):
        p.predict(ic, grid=refined_grid(GRID, K), n_tau=NTAU)


def test_refine_accepts_only_its_grid(tmp_path):
    run, _, _ = _make_run(tmp_path)
    p = FnoPredictor.from_run(run, device='cpu', refine=K)
    ic = _fine_events(_events(1))[..., 0]
    with pytest.raises(ValueError, match=r'refined by \(2, 2, 2, 1\)'):
        p.predict(ic, grid=GRID, n_tau=NTAU)                  # the coarse grid
    shifted = dict(refined_grid(GRID, K), eta_min=GRID['eta_min'])   # node-aligned, not centred
    with pytest.raises(ValueError, match='eta_min'):
        p.predict(ic, grid=shifted, n_tau=NTAU)
    evo = p.predict(ic, grid=refined_grid(GRID, K), n_tau=NTAU)
    assert evo.shape == ic[..., None].shape[:-1] + (NTAU,)
    assert np.isfinite(evo).all()
    assert np.abs(evo[:, 1:4]).max() <= 1.0
    assert p.info['refine'] == [2, 2, 2, 1]


def test_refine_uses_the_fine_eta_and_tau_in_the_normalizer(tmp_path):
    run, _, _ = _make_run(tmp_path)
    p = FnoPredictor.from_run(run, device='cpu', refine=(1, 1, 2, 2), n_tau=NTAU)
    g = refined_grid(GRID, (1, 1, 2, 2))
    assert p.io_normalizer.eta_min == pytest.approx(g['eta_min'])
    assert p.io_normalizer.deta == pytest.approx(g['deta'])
    assert p.io_normalizer.dtau == pytest.approx(g['dtau'])
    assert p.normalizer.deta == GRID['deta']                  # the run's own is untouched
    assert p.n_tau == 2 * (NTAU - 1) + 1
    ic = _fine_events(_events(1), (1, 1, 2))[..., 0]
    evo = p.predict(ic, grid=g)
    assert evo.shape[-1] == 2 * (NTAU - 1) + 1
    # vz on the fine grid is near tanh(eta) of the FINE eta (minus_tanh_eta target): the
    # network's correction is small for these weights, the tanh(eta) added back is exact
    eta = g['eta_min'] + g['deta'] * np.arange(ic.shape[-1])
    resid = evo[0, 3, ..., 1:] - np.tanh(eta)[None, None, :, None]
    assert np.abs(resid).mean() < np.abs(evo[0, 3, ..., 1:]
                                         - np.tanh(eta + g['deta'])[None, None, :, None]).mean()


def test_refine_one_is_the_plain_predictor(tmp_path):
    run, _, _ = _make_run(tmp_path)
    ev = _events(2)[..., 0]
    a = FnoPredictor.from_run(run, device='cpu').predict(ev, grid=GRID, n_tau=NTAU)
    b = FnoPredictor.from_run(run, device='cpu', refine=(1, 1, 1)).predict(
        ev, grid=GRID, n_tau=NTAU)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('model_type', ['causal_fno4d', 'causal_fno4d_tau_eta'])
def test_refine_refused_for_models_with_a_recorded_grid(tmp_path, model_type):
    run, _, _ = _make_run(tmp_path, model_type=model_type)
    with pytest.raises(ValueError, match='plain FNO'):
        FnoPredictor.from_run(run, device='cpu', refine=K)


def test_refine_in_eta_refused_for_reference_profile_norms(tmp_path):
    run, _, _ = _make_run(tmp_path, norm='etau75_eta_3d')
    with pytest.raises(NotImplementedError, match='reference profile'):
        FnoPredictor.from_run(run, device='cpu', refine=K)
    FnoPredictor.from_run(run, device='cpu', refine=(2, 2, 1))        # x, y only: fine
