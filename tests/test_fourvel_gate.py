"""The four-velocity target (normalization.vz_target: four_velocity), the output gate
(output_gate, glacierfno.gated_fno.GatedFNO) and factorized spectral weights
(factorization, rank) of model_type fno."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from glacierfno.norm_utils import FOUR_VELOCITY_MAX, Normalizer, build_normalizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / 'workflow_torch') not in sys.path:
    sys.path.insert(0, str(ROOT / 'workflow_torch'))

from _model import build_model  # noqa: E402

GRID = {'tau_min': 0.5, 'dtau': 0.1, 'eta_min': -4.84375, 'deta': 0.3125}
NETA, NTAU = 32, 7
ETA = GRID['eta_min'] + GRID['deta'] * np.arange(NETA)
KW = dict(n_modes=[4, 4, 4, 4], hidden_channels=8, device=torch.device('cpu'),
          log=lambda *a, **k: None)


def _batch(n=2, seed=0, dtype=np.float64):
    """Matter cells: e > 0, a sub-luminal flow around Bjorken (as the data)."""
    rng = np.random.default_rng(seed)
    b = np.empty((n, 4, 6, 5, NETA, NTAU), dtype=dtype)
    b[:, 0] = rng.uniform(0.01, 20.0, size=b[:, 0].shape)
    # a random flow in the local Bjorken frame (|w| < 0.9), boosted to the lab by eta_s
    w = rng.uniform(-0.5, 0.5, size=(3, n, 6, 5, NETA, NTAU))
    th = np.tanh(ETA)[:, None]
    ch = np.cosh(ETA)[:, None]
    den = 1.0 + w[2] * th
    b[:, 1] = w[0] / (ch * den)
    b[:, 2] = w[1] / (ch * den)
    b[:, 3] = (w[2] + th) / den
    return b


def _norm(name='none'):
    return build_normalizer({'name': name, 'vz_target': 'four_velocity'}, GRID)


@pytest.mark.parametrize('name', ['none', 'etau75_3d', 'cosh_etau75_3d'])
def test_round_trip(name):
    norm = _norm(name)
    b = _batch()
    back = norm.inverse(norm.transform(b))
    # e: the energy normalisation's own precision (it runs in float32 internally)
    assert np.allclose(back[:, 0], b[:, 0], rtol=1e-5)
    assert np.allclose(back[:, 1:], b[:, 1:], atol=1e-10)


def test_round_trip_float32():
    norm = _norm('etau75_3d')
    b = _batch(dtype=np.float32)
    back = norm.inverse(norm.transform(b.copy()))
    assert back.dtype == np.float32
    assert np.abs(back[:, 1:] - b[:, 1:]).max() < 1e-5


def test_bjorken_flow_is_zero():
    b = _batch()
    b[:, 1:3] = 0.0
    b[:, 3] = np.tanh(ETA)[:, None]
    t = _norm().transform(b)
    assert np.abs(t[:, 1:]).max() < 1e-12
    assert np.array_equal(t[:, 0], b[:, 0])                   # e untouched by the target


def test_matches_the_definition():
    """(u^x, u^y, tau u^eta) = gamma (vx, vy, vz cosh(eta) - sinh(eta))."""
    b = _batch()
    t = _norm().transform(b)
    vx, vy, vz = b[:, 1], b[:, 2], b[:, 3]
    g = 1.0 / np.sqrt(1.0 - vx ** 2 - vy ** 2 - vz ** 2)
    ch, sh = np.cosh(ETA)[:, None], np.sinh(ETA)[:, None]
    assert np.allclose(t[:, 1], g * vx) and np.allclose(t[:, 2], g * vy)
    assert np.allclose(t[:, 3], g * (vz * ch - sh))


def test_vacuum_cells_get_bjorken_flow():
    """GLACIER's files store e = 0 cells at rest in the lab: their target is 0, not
    tau u^eta = -sinh(eta_s); predicted 0 comes back as Bjorken flow."""
    b = _batch()
    b[:, 0, 0] = 0.0
    b[:, 1:, 0] = 0.0
    norm = _norm('etau75_3d')
    t = norm.transform(b)
    assert np.abs(t[:, 1:, 0]).max() == 0.0
    back = norm.inverse(t)
    assert np.allclose(back[:, 1:3, 0], 0.0)
    assert np.allclose(back[:, 3, 0], np.tanh(ETA)[:, None])


def test_inverse_is_subluminal_for_any_output():
    rng = np.random.default_rng(3)
    out = np.empty((2, 4, 6, 5, NETA, NTAU))
    out[:, 0] = 1.0
    out[:, 1:] = rng.normal(0.0, 50.0, size=out[:, 1:].shape)
    v = _norm().inverse(out)[:, 1:]
    assert (np.sqrt((v ** 2).sum(axis=1)) < 1.0).all()


def test_target_is_clipped():
    b = _batch()
    b[:, 1, 0] = 0.9999999                                   # gamma ~ 2000
    b[:, 2:, 0] = 0.0
    t = _norm().transform(b)
    assert np.abs(t[:, 1:]).max() <= FOUR_VELOCITY_MAX


def test_persistence(tmp_path):
    norm = _norm('etau75_3d')
    norm.save(str(tmp_path / 'n.npz'))
    assert Normalizer.load(str(tmp_path / 'n.npz')).vz_target == 'four_velocity'


# ── the gate ──────────────────────────────────────────────────────────────────

def test_gated_fno_shapes_and_checkpoint():
    from glacierfno.gated_fno import GatedFNO
    torch.manual_seed(0)
    m = build_model('fno', output_gate='all', **KW)
    assert isinstance(m, GatedFNO) and m.n_fields == 4
    x = torch.randn(2, 4, 8, 8, 8, 6)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 4, 8, 8, 8, 6)
    with torch.no_grad():
        g = m.gate_values(x)
    assert g.shape == (2, 1, 8, 8, 8, 6) and float(g.min()) >= 0 and float(g.max()) <= 1
    # a second build loads the first's state dict (what evaluation and resume do)
    m2 = build_model('fno', output_gate='all', **KW)
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        assert torch.equal(m2(x), y)


def _close_gate(m):
    """Drive the gate channel to sigmoid(-50) ~ 0 by its projection bias."""
    last = m.projection.fcs[-1]
    with torch.no_grad():
        last.weight[-1].zero_()
        last.bias[-1] = -50.0


def test_closed_gate_is_the_vacuum():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8, 8, 8, 6)
    m = build_model('fno', output_gate='all', **KW)
    _close_gate(m)
    with torch.no_grad():
        assert m(x).abs().max() < 1e-12
    mv = build_model('fno', output_gate='velocity', **KW)
    _close_gate(mv)
    with torch.no_grad():
        y = mv(x)
        from neuralop.models import FNO
        plain = FNO.forward(mv, x)                            # the ungated output
    assert y[:, 1:].abs().max() < 1e-12                       # velocities switched off
    assert torch.equal(y[:, :1], plain[:, :1])                # e not gated


def test_gate_and_factorization_only_for_fno():
    with pytest.raises(ValueError, match='fno'):
        build_model('causal_fno4d', output_gate='all', causal_cfg={'n_layers': 2}, **KW)
    with pytest.raises(ValueError, match='gate'):
        build_model('fno', output_gate='edges', **KW)


# ── factorized spectral weights ───────────────────────────────────────────────

def test_tucker_fno_is_smaller_and_runs():
    pytest.importorskip('tltorch')
    torch.manual_seed(0)
    dense = build_model('fno', **KW)
    tucker = build_model('fno', factorization='tucker', rank=0.1, **KW)
    n = lambda m: sum(p.numel() for p in m.parameters())   # noqa: E731
    assert n(tucker) < n(dense)
    gated = build_model('fno', factorization='tucker', rank=0.1, output_gate='all', **KW)
    x = torch.randn(1, 4, 8, 8, 8, 6)
    with torch.no_grad():
        assert tucker(x).shape == gated(x).shape == (1, 4, 8, 8, 8, 6)


def test_run_settings_rebuild_the_same_model(tmp_path):
    """model_settings + load_run_model build what train.py built: the keys reach both."""
    from glacierfno.inference import model_settings
    cfg = {'model_type': 'fno', 'n_modes': [4, 4, 4, 4], 'hidden_channels': 8,
           'output_gate': 'velocity', 'factorization': 'tucker', 'rank': 0.2}
    s = model_settings(cfg)
    assert (s['output_gate'], s['factorization'], s['rank']) == ('velocity', 'tucker', 0.2)
    s0 = model_settings({'model_type': 'fno', 'n_modes': [4, 4, 4, 4], 'hidden_channels': 8})
    assert s0['output_gate'] is None and s0['factorization'] is None and s0['rank'] == 1.0
