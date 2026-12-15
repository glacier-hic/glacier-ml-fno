"""Coverage for ``workflow_torch/_model.py`` — the single model-construction seam.

Two things are asserted here that nothing else in the tree checks:

* the **Trainer contract** (0a).  ``Trainer`` calls ``model(**sample)`` with
  ``{'x', 'y'}``; the causal forwards took ``x`` only, so ``causal_fno4d`` and
  ``causal_fno4d_tau_eta`` raised ``TypeError`` on batch 0 and never completed a
  training step.
* the **tau-grid labeling convention** (0b).  The grid must label the slices the
  model is asked about, which differs by one ``dtau`` between ``trajectory``
  (output-labeled) and the autoregressive modes (input-labeled).
* that ``build_model`` returns a **checkpointable** model for every model_type.
  The removed ``_TauEtaWrapper`` was a plain ``nn.Module``, so once 0a let a
  causal run train, ``Trainer.checkpoint()`` died on the missing
  ``save_checkpoint`` — it could train but never save.
"""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / 'workflow_torch',):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _model import build_model, tau_grid_origin          # noqa: E402
from glacierfno.training_utils import load_embedding_grid           # noqa: E402

B, C, X, Y, Z, T = 1, 4, 6, 6, 4, 8
GRID = {'tau_min': 0.6, 'dtau': 0.2, 'eta_min': -2.0, 'deta': 1.0}
SAMPLE_X_SHAPE = (B, C, X, Y, Z, T)
CAUSAL_CFG = {'n_layers': 2}
BUILD = dict(n_modes=[4, 4, 2, 2], hidden_channels=8, device=torch.device('cpu'),
             sample_x_shape=SAMPLE_X_SHAPE, grid_params=GRID,
             causal_cfg=CAUSAL_CFG, log=lambda *a, **k: None)


# ---------------------------------------------------------------------------
# 0b — tau grid labeling
# ---------------------------------------------------------------------------
def test_tau_origin_trajectory_is_output_labeled():
    """x is tau_0 repeated and y = batch[..., 1:T], so slice 0 is tau_1."""
    assert tau_grid_origin(0.6, 0.2, 'trajectory') == pytest.approx(0.8)


@pytest.mark.parametrize('mode', ['autoregressive', 'window', 'pair'])
def test_tau_origin_autoregressive_is_input_labeled(mode):
    """x[..., k] holds the real state u_k, so slice 0 is tau_0."""
    assert tau_grid_origin(0.6, 0.2, mode) == pytest.approx(0.6)


def test_tau_origin_defaults_to_trajectory():
    assert tau_grid_origin(0.6, 0.2, None) == tau_grid_origin(0.6, 0.2, 'trajectory')


def test_tau_origin_rejects_unknown_mode():
    with pytest.raises(ValueError, match='Unknown windowing mode'):
        tau_grid_origin(0.6, 0.2, 'sliding')


@pytest.mark.parametrize('mode,first', [('trajectory', 0.8), ('autoregressive', 0.6)])
def test_model_tau_grid_follows_mode(mode, first):
    """The grid the model rebuilds at forward time must start at the mode's
    origin — training and eval disagreeing by one dtau is exactly 0b."""
    from neuralop.models.causal_fno_4d import make_tau_tensor
    model = build_model('causal_fno4d_tau_eta', windowing_mode=mode, **BUILD)
    assert model.tau_min == pytest.approx(first)
    assert model.dtau == pytest.approx(GRID['dtau'])
    expected = torch.tensor([first + k * GRID['dtau'] for k in range(T)])
    assert torch.allclose(make_tau_tensor(model.tau_min, model.dtau, T),
                          expected, atol=1e-6)
    # eta is mode-independent
    assert model.eta_min == pytest.approx(GRID['eta_min'])


# ---------------------------------------------------------------------------
# 0a — the Trainer contract through the wrapper
# ---------------------------------------------------------------------------
ALL_TYPES = ['fno', 'causal_fno4d', 'causal_fno4d_tau_eta', 'loglo_tau_eta']
LOGLO_CFG = {'patch_size': [3, 3, 4], 'n_layers': 1}


def _build(model_type, **over):
    kw = dict(BUILD)
    kw.update(over)
    if model_type == 'loglo_tau_eta':
        kw.setdefault('loglo_cfg', LOGLO_CFG)
    return build_model(model_type, **kw)


@pytest.mark.parametrize('model_type', ALL_TYPES)
def test_trainer_contract(model_type):
    """Every selectable model_type must survive ``model(**sample)``."""
    model = _build(model_type).eval()
    sample = {'x': torch.randn(*SAMPLE_X_SHAPE), 'y': torch.randn(*SAMPLE_X_SHAPE)}
    with torch.no_grad():
        out = model(**sample)
    assert out.shape == sample['y'].shape


def test_explicit_tau_overrides_stored_grid():
    """A collate emitting a per-batch tau grid (a shifted window start) overrides
    the stored one, so the model does not have to be rebuilt per start."""
    from neuralop.models.causal_fno_4d import make_tau_tensor
    model = build_model('causal_fno4d_tau_eta', windowing_mode='autoregressive',
                        **BUILD).eval()
    x = torch.randn(*SAMPLE_X_SHAPE)
    stored = make_tau_tensor(model.tau_min, model.dtau, T)
    with torch.no_grad():
        assert torch.allclose(model(x), model(x, tau=stored))
        assert not torch.allclose(model(x), model(x, tau=stored + GRID['dtau']))


@pytest.mark.parametrize('model_type', ALL_TYPES)
def test_model_is_checkpointable(model_type, tmp_path):
    """Every model_type must round-trip through the BaseModel checkpoint API the
    Trainer calls at the end of training (``Trainer.checkpoint`` ->
    ``save_training_state`` -> ``model.save_checkpoint``)."""
    model = _build(model_type).eval()
    assert hasattr(model, 'save_checkpoint'), \
        f'{model_type} is not a BaseModel — Trainer.checkpoint() will raise'
    model.save_checkpoint(tmp_path, 'best_model')
    reloaded = type(model).from_checkpoint(tmp_path, 'best_model').eval()
    x = torch.randn(*SAMPLE_X_SHAPE)
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x), atol=1e-6)


def test_state_dict_is_not_re_keyed():
    """No ``m.*`` prefix: the wrapper's re-keying was a checkpoint-portability
    hazard, and plain keys are what every other model_type produces."""
    model = build_model('causal_fno4d_tau_eta', **BUILD)
    assert not any(k.startswith('m.') for k in model.state_dict())


def test_unknown_model_type_raises():
    with pytest.raises(ValueError, match='Unknown model_type'):
        build_model('loglo', **BUILD)


# ---------------------------------------------------------------------------
# embedding_grid.json round-trip (resume / eval must rebuild the same grid)
# ---------------------------------------------------------------------------
def test_embedding_grid_records_mode(tmp_path):
    build_model('causal_fno4d_tau_eta', windowing_mode='autoregressive',
                model_dir=str(tmp_path), save_embedding=True, **BUILD)
    grid = load_embedding_grid(tmp_path)
    assert grid['windowing_mode'] == 'autoregressive'
    assert grid['tau_origin'] == pytest.approx(GRID['tau_min'])
    assert grid['tau_min'] == pytest.approx(GRID['tau_min'])   # data grid, unchanged
    assert grid['n_tau'] == T


def test_embedding_grid_defaults_are_backward_compatible(tmp_path):
    from glacierfno.training_utils import save_embedding_grid
    save_embedding_grid(tmp_path, 'CausalFNO4DTauEta',
                        0.6, 0.2, T, 12.4, -2.0, 1.0, Z, 4.0)
    grid = json.loads((tmp_path / 'embedding_grid.json').read_text())
    assert grid['windowing_mode'] == 'trajectory'
    assert grid['tau_origin'] == pytest.approx(0.6)


# ---------------------------------------------------------------------------
# loglo_tau_eta wire-up
# ---------------------------------------------------------------------------
def test_loglo_takes_the_first_three_n_modes_entries():
    """Same as the causal branches, and it already matches the 4D eta band.

    An earlier version applied PLAN_LogLo_CNO.md §3.5's prescription of doubling
    the third entry to "match" 4D eta resolution.  That was wrong: the rfft
    halving removes the redundant half of a real spectrum, not resolution, so
    `n_modes = n` retains |k| <= n//2 on every axis.  Doubling nearly doubled the
    eta band instead -- confounding the comparison it was meant to protect.
    Measured in neuralop/models/tests/test_loglo_tau_eta.py.
    """
    from neuralop.models.loglo_tau_eta import eta_band_limit
    model = _build('loglo_tau_eta', n_modes=[4, 4, 2, 2])
    assert model.n_modes_spatial == (4, 4, 2)
    # the band, not the stored count, is what has to match the 4D reference
    assert model.eta_band_limit == eta_band_limit(2) == 1


def test_loglo_explicit_n_modes_spatial_wins():
    model = _build('loglo_tau_eta',
                   loglo_cfg={**LOGLO_CFG, 'n_modes_spatial': [4, 4, 5]})
    assert model.n_modes_spatial == (4, 4, 5)


def test_loglo_local_branch_keeps_all_patch_modes():
    model = _build('loglo_tau_eta')
    assert model.n_modes_local == tuple(LOGLO_CFG['patch_size'])


@pytest.mark.parametrize('mode,first', [('trajectory', 0.8), ('autoregressive', 0.6)])
def test_loglo_tau_grid_follows_windowing_mode(mode, first):
    model = _build('loglo_tau_eta', windowing_mode=mode)
    assert model.tau_min == pytest.approx(first)


def test_loglo_is_markovian_by_default():
    model = _build('loglo_tau_eta')
    assert model.causal is False
    assert model.temporal_receptive_field == 1


def test_loglo_embedding_grid_records_the_arch(tmp_path):
    _build('loglo_tau_eta', model_dir=str(tmp_path), save_embedding=True)
    grid = load_embedding_grid(tmp_path)
    assert grid['model_arch'] == 'LogLoTauEta'
    assert grid['windowing_mode'] == 'trajectory'


def test_loglo_patch_size_must_divide_the_grid():
    """And the message must say so, rather than surfacing a raw view() error."""
    model = _build('loglo_tau_eta', loglo_cfg={'patch_size': [4, 4, 4], 'n_layers': 1})
    with pytest.raises(ValueError, match='not divisible by patch_size'):
        model(torch.randn(*SAMPLE_X_SHAPE))


def test_loglo_is_tau_safe_for_windowing():
    """The leakage gate must accept it: T is a pure batch axis, so no output
    position can see any other input position."""
    from glacierfno.data.collate import TAU_SAFE_MODEL_TYPES, validate_windowing
    assert 'loglo_tau_eta' in TAU_SAFE_MODEL_TYPES
    validate_windowing({'mode': 'autoregressive'}, 'loglo_tau_eta')
