"""Tests for ``loc_libs/envelope_basis.py`` and the ``norm_utils`` ref refactor.

Two groups:

* **basis / projection** — the fixed (phi_j, psi_k) envelope basis and the
  least-squares projection onto it.  The decisive test is that a planted set of
  coefficients comes back exactly, and that floored (freeze-out-padded) cells
  cannot drag the fit once they are masked — a padded cell is ``log 1e-6``,
  which would otherwise dominate every residual.
* **ref equivalence** — ``Normalizer.fit_lazy`` was rewritten around
  ``_ref_per_event`` / ``_ref_accumulate`` / ``_ref_finalize``.  The refactor is
  only safe if the fitted ``ref`` is still bit-identical to what
  ``NormFn3d.compute_ref_*`` produces on the same events, at any chunk size.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'loc_libs'))

from NormFn3d import NormFn3d                                     # noqa: E402
from envelope_basis import (design_matrix, eta_basis,             # noqa: E402
                            project_log_ref, tau_basis)
from norm_utils import Normalizer, accumulate_chunked             # noqa: E402

TAU = 0.58 + 0.1 * np.arange(39)
ETA = -5.0 + 0.3125 * np.arange(32)
GRID = {'tau_min': 0.58, 'dtau': 0.1, 'eta_min': -5.0, 'deta': 0.3125}


def _planted(a, b, eta_odd=True):
    """Build a ref table that satisfies the envelope model exactly."""
    n_tau, n_eta = len(a), len(b)
    A, tau0, eta_scale = design_matrix(TAU, ETA, n_tau, n_eta, eta_odd=eta_odd)
    coef = np.concatenate([-np.asarray(a, float), np.asarray(b, float)])
    return np.exp((A @ coef).reshape(len(ETA), len(TAU)))


# ---------------------------------------------------------------------------
# bases
# ---------------------------------------------------------------------------
def test_tau_basis_is_powers_of_log_tau():
    phi, tau0 = tau_basis(TAU, 3)
    assert phi.shape == (len(TAU), 3)
    assert tau0 == pytest.approx(TAU[0])
    assert np.allclose(phi[:, 0], 1.0)                  # the constant
    assert np.allclose(phi[:, 1], np.log(TAU / TAU[0]))
    assert np.allclose(phi[:, 2], phi[:, 1] ** 2)


def test_tau_basis_rejects_nonpositive_tau():
    with pytest.raises(ValueError, match='tau must be positive'):
        tau_basis(np.array([0.0, 1.0]), 2)


def test_eta_basis_excludes_the_constant():
    """The constant lives in the phi block only — duplicating it would make the
    design matrix rank-deficient."""
    psi, _ = eta_basis(ETA, 3, odd=True)
    assert psi.shape == (len(ETA), 3)
    assert not np.allclose(psi[:, 0], psi[0, 0])        # no constant column


def test_eta_basis_even_only_cannot_tilt():
    """A purely even psi is symmetric about eta = 0 by construction, so it cannot
    represent an asymmetric system such as d+Au — the reason `odd` exists.

    Checked on a grid that *is* symmetric about 0, so reversal is reflection.
    """
    sym_eta = np.linspace(-4.0, 4.0, 17)
    even, _ = eta_basis(sym_eta, 3, odd=False)
    mixed, _ = eta_basis(sym_eta, 3, odd=True)
    assert np.allclose(even, even[::-1], atol=1e-9)
    assert not np.allclose(mixed, mixed[::-1], atol=1e-9)


def test_even_basis_cannot_fit_an_asymmetric_profile():
    """The consequence that matters: with odd terms the tilt is recovered
    exactly, without them it is not recoverable at any order."""
    sym_eta = np.linspace(-4.0, 4.0, 17)
    A, _, _ = design_matrix(TAU, sym_eta, 2, 2, eta_odd=True)
    ref = np.exp((A @ np.array([-2.0, 1.0, -0.7, 0.4])).reshape(len(sym_eta), len(TAU)))
    with_odd = project_log_ref(ref, TAU, sym_eta, 2, 2, eta_odd=True)
    even_only = project_log_ref(ref, TAU, sym_eta, 2, 5, eta_odd=False)
    assert with_odd.rms < 1e-10
    assert even_only.rms > 0.05        # more terms, still cannot tilt


def test_eta_basis_zero_terms_is_the_null_model():
    psi, _ = eta_basis(ETA, 0)
    assert psi.shape == (len(ETA), 0)


def test_design_matrix_ravel_order_is_eta_major():
    """Rows must ravel as (eta, tau) to match the reference tables' layout."""
    A, _, _ = design_matrix(TAU, ETA, 2, 1)
    assert A.shape == (len(ETA) * len(TAU), 3)
    # column 1 is phi_1(tau), constant along eta -> repeats every n_tau rows
    col = A[:, 1].reshape(len(ETA), len(TAU))
    assert np.allclose(col, col[0][None, :])


# ---------------------------------------------------------------------------
# projection
# ---------------------------------------------------------------------------
def test_projection_recovers_planted_coefficients():
    a, b = [2.0, 1.0, -0.3], [-0.7, 0.3, 0.1]
    fit = project_log_ref(_planted(a, b), TAU, ETA, 3, 3, eta_odd=True)
    assert np.allclose(fit.a, a, atol=1e-9)
    assert np.allclose(fit.b, b, atol=1e-9)
    assert fit.rms < 1e-10
    assert fit.r2 == pytest.approx(1.0)


def test_mask_excludes_freezeout_padding():
    """Floored cells must not move the fit once masked.

    Without the mask, a single padded tau column (log 1e-6 = -13.8) is enough to
    wreck every coefficient — which is exactly what the first run of the
    eta-profile pre-check showed.
    """
    a, b = [2.0, 1.0, -0.3], [-0.7, 0.3, 0.1]
    clean = _planted(a, b)
    padded = clean.copy()
    padded[:, -4:] = 1e-6                       # four dead tau bins
    mask = np.ones_like(padded, dtype=bool)
    mask[:, -4:] = False

    unmasked = project_log_ref(padded, TAU, ETA, 3, 3, eta_odd=True)
    masked = project_log_ref(padded, TAU, ETA, 3, 3, eta_odd=True, mask=mask)

    assert np.allclose(masked.a, a, atol=1e-9)
    assert np.allclose(masked.b, b, atol=1e-9)
    assert not np.allclose(unmasked.a, a, atol=1e-2)     # the damage it avoids
    assert masked.rms < 1e-10 < unmasked.rms


def test_residual_is_nan_outside_the_mask():
    ref = _planted([2.0, 1.0], [-0.7])
    mask = np.ones_like(ref, dtype=bool)
    mask[:, :5] = False
    fit = project_log_ref(ref, TAU, ETA, 2, 1, mask=mask)
    assert np.isnan(fit.residual[:, :5]).all()
    assert np.isfinite(fit.residual[:, 5:]).all()
    assert np.isfinite(fit.log_fit).all()               # fit itself spans the grid


def test_nonpositive_cells_are_dropped_not_logged():
    ref = _planted([2.0, 1.0], [-0.7])
    ref[0, 0] = 0.0
    fit = project_log_ref(ref, TAU, ETA, 2, 1)
    assert not fit.mask[0, 0]
    assert fit.rms < 1e-10


def test_rms_against_compares_this_table_to_another_fit():
    """``rms_against`` must score *this* table under someone else's coefficients
    — scoring it under its own would make the per-event headroom identically 0.
    """
    own = project_log_ref(_planted([2.0, 1.0], [-0.7]), TAU, ETA, 2, 1)
    other = project_log_ref(_planted([2.0, 1.4], [-0.2]), TAU, ETA, 2, 1)
    assert own.rms == pytest.approx(0.0, abs=1e-10)
    assert own.rms_against(other.log_fit) > 0.1
    assert own.rms_against(own.log_fit) == pytest.approx(own.rms, abs=1e-12)


def test_too_few_usable_cells_raises():
    ref = _planted([2.0, 1.0], [-0.7])
    mask = np.zeros_like(ref, dtype=bool)
    mask[0, :2] = True
    with pytest.raises(ValueError, match='usable cells'):
        project_log_ref(ref, TAU, ETA, 2, 1, mask=mask)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match='does not match'):
        project_log_ref(np.ones((3, 4)), TAU, ETA, 2, 1)


# ---------------------------------------------------------------------------
# norm_utils ref refactor — equivalence with the pre-refactor math
# ---------------------------------------------------------------------------
@pytest.fixture
def events():
    rng = np.random.default_rng(0)
    # (n, F, nx, ny, neta, ntau), positive ed in channel 0
    return rng.random((7, 4, 5, 5, 6, 9)) + 0.1


@pytest.mark.parametrize('name,reference', [
    ('etau75_eta_3d', 'compute_ref_etau75_eta'),
    ('etau75_eta_shape_3d', 'compute_ref_etau75_eta_shape'),
])
def test_fit_lazy_matches_normfn3d(events, name, reference):
    """The refactored chunked path must reproduce NormFn3d's whole-array ref."""
    norm = Normalizer(name, GRID, {})
    norm.fit_lazy(events, len(events), slice(None), slice(None), slice(None),
                  chunk_size=3)
    expected = getattr(NormFn3d, reference)(events, GRID['tau_min'], GRID['dtau'])
    assert norm.ref.shape == (events.shape[-2], events.shape[-1])
    assert np.allclose(norm.ref, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize('chunk_size', [1, 2, 3, 7, 64])
def test_fit_lazy_is_chunk_size_independent(events, chunk_size):
    norm = Normalizer('etau75_eta_3d', GRID, {})
    norm.fit_lazy(events, len(events), slice(None), slice(None), slice(None),
                  chunk_size=chunk_size)
    ref_once = Normalizer('etau75_eta_3d', GRID, {})
    ref_once.fit_lazy(events, len(events), slice(None), slice(None), slice(None),
                      chunk_size=len(events))
    assert np.allclose(norm.ref, ref_once.ref, rtol=1e-12, atol=1e-15)


def test_fit_transform_and_fit_lazy_agree(events):
    """The two entry points share _ref_finalize, so they must land on the same
    ref — the DRY violation this refactor removed was exactly a risk of drift."""
    lazy = Normalizer('etau75_eta_3d', GRID, {})
    lazy.fit_lazy(events, len(events), slice(None), slice(None), slice(None))
    eager = Normalizer('etau75_eta_3d', GRID, {})
    eager.fit_transform(events)
    assert np.allclose(lazy.ref, eager.ref, rtol=1e-12, atol=1e-15)


def test_ref_accumulate_is_the_sum_of_per_event(events):
    norm = Normalizer('etau75_eta_3d', GRID, {})
    assert np.allclose(norm._ref_accumulate(events),
                       norm._ref_per_event(events).sum(axis=0))
    assert norm._ref_per_event(events).shape == (len(events), 6, 9)


def test_fit_lazy_is_a_noop_for_analytic_normalizers(events):
    for name in ('none', 'etau75_3d', 'cosh_etau75_3d'):
        norm = Normalizer(name, GRID, {})
        norm.fit_lazy(events, len(events), slice(None), slice(None), slice(None))
        assert norm.ref is None
        assert not norm._ref_needs_fit()


def test_accumulate_chunked_rejects_empty_split(events):
    norm = Normalizer('etau75_eta_3d', GRID, {})
    with pytest.raises(ValueError, match='n_events must be positive'):
        accumulate_chunked(events, 0, slice(None), slice(None), slice(None),
                           norm._ref_accumulate)
