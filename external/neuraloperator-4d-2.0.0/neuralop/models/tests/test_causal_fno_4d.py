"""Tests for the causal 4D FNO family (``CausalFNO4D`` / ``CausalFNO4DTauEta``).

Before this file the causal path had no automated coverage at all, which is how
the Trainer-contract defect survived: ``Trainer`` calls ``model(**sample)`` with
``sample = {'x', 'y'}`` (``training/trainer.py:524``), and both forwards took
``x`` only, so every causal run raised ``TypeError`` on batch 0 and **no causal
model ever completed a training step**.  ``test_trainer_contract_*`` is the
regression guard for that fix.

The remaining tests assert the two structural properties the iterative-rollout
plan depends on — causality and the prefix-truncation identity — which together
are what make growing-prefix rollout the same computation as training.
"""

import pytest
import torch

from neuralop.models import CausalFNO4D, CausalFNO4DTauEta
from neuralop.models.causal_fno_4d import (
    make_eta_tensor,
    make_tau_tensor,
    verify_causality,
)

# Small grid: X, Y, Z, T.  Z=4 -> rfft keeps 3 modes, so n_modes_spatial[2] <= 3.
B, C, X, Y, Z, T = 1, 4, 6, 6, 4, 8
N_MODES = (4, 4, 2)
HIDDEN = 8
N_LAYERS = 2

GRID = dict(tau_min=0.6, dtau=0.2, eta_min=-2.0, deta=1.0)


def _plain():
    return CausalFNO4D(
        in_channels=C, out_channels=C, hidden_channels=HIDDEN,
        n_modes_spatial=N_MODES, n_layers=N_LAYERS,
    )


def _tau_eta(**overrides):
    kw = dict(
        in_channels=C, out_channels=C, hidden_channels=HIDDEN,
        n_modes_spatial=N_MODES, n_layers=N_LAYERS, **GRID,
    )
    kw.update(overrides)
    return CausalFNO4DTauEta(**kw)


BUILDERS = {'CausalFNO4D': _plain, 'CausalFNO4DTauEta': _tau_eta}


@pytest.fixture(params=sorted(BUILDERS))
def model(request):
    torch.manual_seed(0)
    return BUILDERS[request.param]().eval()


# ---------------------------------------------------------------------------
# shape round-trip
# ---------------------------------------------------------------------------
def test_forward_shape(model):
    x = torch.randn(B, C, X, Y, Z, T)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (B, C, X, Y, Z, T)


def test_backward_reaches_lift(model):
    x = torch.randn(B, C, X, Y, Z, T)
    model(x).sum().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
               for g in grads)


# ---------------------------------------------------------------------------
# the Trainer contract — the 0a regression guard
# ---------------------------------------------------------------------------
def test_trainer_contract_absorbs_y(model):
    """``model(**sample)`` with the Trainer's ``{'x', 'y'}`` must not raise.

    This is exactly ``training/trainer.py:524``.  Without ``**kwargs`` on the
    forwards it raised ``TypeError: forward() got an unexpected keyword
    argument 'y'`` before a single optimizer step ran.
    """
    sample = {'x': torch.randn(B, C, X, Y, Z, T),
              'y': torch.randn(B, C, X, Y, Z, T)}
    with torch.no_grad():
        out = model(**sample)
    assert out.shape == sample['y'].shape


def test_trainer_contract_absorbs_extra_keys(model):
    """Collate keys beyond ``x``/``y`` ride along as kwargs and are ignored.

    The windowing collate emits ``u0`` / ``tau_in`` / ``tau_out`` alongside
    ``x``/``y``; the Trainer moves every tensor-valued key to device and passes
    all of them to ``forward``.
    """
    sample = {'x': torch.randn(B, C, X, Y, Z, T),
              'y': torch.randn(B, C, X, Y, Z, T),
              'u0': torch.randn(B, C, X, Y, Z, 1),
              'tau_out': torch.randn(B, T)}
    with torch.no_grad():
        out = model(**sample)
    assert out.shape == sample['y'].shape


# ---------------------------------------------------------------------------
# causality + the properties rollout depends on
# ---------------------------------------------------------------------------
def test_causality(model):
    assert verify_causality(model, shape=(B, C, X, Y, Z, T), verbose=False)


def test_prefix_truncation_identity(model):
    """``model(x)[..., :k+1] == model(x[..., :k+1])`` — a direct consequence of
    causality, and the property that makes growing-prefix rollout identical to
    the training computation (PLAN_iterative_rollout.md §9).

    float32 only — the Tucker-factorised spectral weights are ComplexFloat and
    do not survive ``.double()``.  The tolerance is float32 accumulation noise;
    the plan's own measurement on real weights was max|diff| ~ 1.5e-7.
    """
    x = torch.randn(B, C, X, Y, Z, T)
    with torch.no_grad():
        full = model(x)
        for k in (0, 1, 3, T - 1):
            trunc = model(x[..., : k + 1])
            dev = (full[..., : k + 1] - trunc).abs().max().item()
            assert dev < 1e-5, \
                f'prefix-truncation identity violated at k={k}: max|diff|={dev:g}'


@pytest.mark.parametrize('t', [1, 2, 5, T, 2 * T])
def test_t_independence(model, t):
    """One weight set runs at any T — what lets rollout start from a length-1
    prefix and grow."""
    with torch.no_grad():
        out = model(torch.randn(B, C, X, Y, Z, t))
    assert out.shape[-1] == t


# ---------------------------------------------------------------------------
# tau/eta embedding specifics
# ---------------------------------------------------------------------------
def test_explicit_grid_matches_stored_grid():
    torch.manual_seed(0)
    m = _tau_eta().eval()
    x = torch.randn(B, C, X, Y, Z, T)
    tau = make_tau_tensor(GRID['tau_min'], GRID['dtau'], T)
    eta = make_eta_tensor(GRID['eta_min'], GRID['deta'], Z)
    with torch.no_grad():
        assert torch.allclose(m(x), m(x, tau=tau, eta=eta))


def test_explicit_grid_changes_output():
    """A different physical tau must actually change the prediction — otherwise
    the embedding is not wired in and the tau-grid convention is untestable."""
    torch.manual_seed(0)
    m = _tau_eta().eval()
    x = torch.randn(B, C, X, Y, Z, T)
    shifted = make_tau_tensor(GRID['tau_min'] + GRID['dtau'], GRID['dtau'], T)
    with torch.no_grad():
        assert not torch.allclose(m(x), m(x, tau=shifted))


def test_missing_grid_raises():
    """No silent fallback when neither a stored nor an explicit grid exists."""
    torch.manual_seed(0)
    m = CausalFNO4DTauEta(
        in_channels=C, out_channels=C, hidden_channels=HIDDEN,
        n_modes_spatial=N_MODES, n_layers=N_LAYERS,
    ).eval()
    with pytest.raises(ValueError, match='no tau grid'):
        m(torch.randn(B, C, X, Y, Z, T))
