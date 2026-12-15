"""workflow_torch/_model.embedding_scales: the tau/eta embedding is sin/cos(pi x / x_max),
so a grid is embedded without aliasing only if it spans less than 2 x_max. glacier's Au+Au
files reach |eta_s| = 4.84; with the constructors' eta_max default of 4.0 the embedding wraps
past |eta| = 4 and the outer cells take the embeddings of cells near the other side."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "workflow_torch"))
from _model import embedding_scales  # noqa: E402

GRID = dict(tau_origin=0.6, dtau=0.1, n_tau=111, eta_min=-4.84375, deta=0.3125, n_eta=32)


def _embed(x, x_max):
    return np.stack([np.sin(np.pi * x / x_max), np.cos(np.pi * x / x_max)], axis=-1)


def test_old_default_aliases_the_glacier_eta_grid():
    # eta_max = 4: the embedding wraps past |eta| = 4, so eta_s = -4.84 (the outer cell) is
    # embedded as the coordinate +3.16, between the cells at +3.03 and +3.28
    assert np.allclose(_embed(np.array([-4.84375]), 4.0), _embed(np.array([3.15625]), 4.0))
    eta = GRID["eta_min"] + GRID["deta"] * np.arange(GRID["n_eta"])
    e = _embed(eta, 4.0)
    d_outer = np.linalg.norm(e[0] - e[1:], axis=-1).min()           # nearest other cell
    d_step = np.linalg.norm(e[1] - e[2])                             # one cell apart
    assert d_outer < d_step                    # closer to some cell than to a neighbour


def test_default_from_the_grid_is_unique():
    logs = []
    cfg = embedding_scales({}, **GRID, log=logs.append)
    assert cfg["eta_max"] == 5.0 and "tau_max" not in cfg        # tau_max: constructor default
    eta = GRID["eta_min"] + GRID["deta"] * np.arange(GRID["n_eta"])
    e = _embed(eta, cfg["eta_max"])
    d = np.linalg.norm(e[:, None] - e[None], axis=-1) + np.eye(len(eta))
    assert d.min() > 1e-3
    assert not any("[WARN]" in m for m in logs)


def test_explicit_values_kept_and_warned():
    logs = []
    cfg = embedding_scales({"eta_max": 4.0, "tau_max": 5.0}, **GRID, log=logs.append)
    assert cfg["eta_max"] == 4.0 and cfg["tau_max"] == 5.0
    assert sum("[WARN]" in m for m in logs) == 2


def test_recorded_values_win_for_resume_and_evaluation():
    cfg = embedding_scales({}, **GRID, recorded={"eta_max": 4.0, "tau_max": 12.4},
                           log=lambda m: None)
    assert cfg == {"eta_max": 4.0, "tau_max": 12.4}
    cfg = embedding_scales({"eta_max": 6.0}, **GRID, recorded={"eta_max": 4.0},
                           log=lambda m: None)
    assert cfg["eta_max"] == 6.0                                   # the config still wins


@pytest.mark.parametrize("n_tau", [111, 130])
def test_tau_span_shorter_than_the_period_is_not_flagged(n_tau):
    logs = []
    embedding_scales({}, **{**GRID, "n_tau": n_tau}, log=logs.append)
    assert not any("tau_max" in m and "[WARN]" in m for m in logs)
