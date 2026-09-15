"""workflow_mlx/_model.py — the single MLX model-construction seam.

Mirrors ``tests/test_workflow_model.py``. The critical invariant is that
``tau_grid_origin`` agrees with the torch factory: if the two backends label the
same data with different τ, a model trained on one cannot be evaluated with the
other, and nothing errors — the embedding is simply one dtau off.

Run: python -m pytest tests/test_workflow_model_mlx.py -v
"""

import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
from mlx.utils import tree_flatten  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
# Only workflow_mlx goes on sys.path. workflow_torch also ships a module named
# `_model`, so putting both there makes `import _model` resolve to whichever was
# inserted last — silently testing the wrong factory.
for _p in (_ROOT / "workflow_mlx", _ROOT / "loc_libs"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import importlib.util  # noqa: E402


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mlx_model = _load_module("workflow_mlx_model", _ROOT / "workflow_mlx" / "_model.py")

GRID = dict(tau_min=0.58, dtau=0.1, eta_min=-5.0, deta=0.3125)
SHAPE = (1, 4, 16, 16, 8, 5)
N_MODES = [8, 8, 7, 4]

CFG = {
    "fno": {},
    "fno_tau_eta": {},
    "causal_fno4d": {"causal_cfg": {"n_layers": 2}},
    "causal_fno4d_tau_eta": {"causal_cfg": {"n_layers": 2}},
    "loglo_tau_eta": {"loglo_cfg": {"patch_size": (8, 8, 4), "n_layers": 2}},
}


def _build(model_type, **over):
    kw = dict(CFG[model_type])
    kw.update(over)
    return mlx_model.build_model(
        model_type, n_modes=N_MODES, hidden_channels=8, sample_x_shape=SHAPE,
        grid_params=GRID, log=lambda *a, **k: None, **kw)


@pytest.mark.parametrize("model_type", list(CFG))
def test_every_model_type_builds_and_forwards(model_type):
    m = _build(model_type)
    y = m(mx.random.normal(SHAPE))
    mx.eval(y)
    assert y.shape == SHAPE


@pytest.mark.parametrize("model_type", list(CFG))
def test_trainer_contract(model_type):
    """The Trainer calls model(**sample)."""
    m = _build(model_type)
    x = mx.random.normal(SHAPE)
    y = m(**{"x": x, "y": mx.zeros(SHAPE)})
    mx.eval(y)
    assert y.shape == SHAPE


@pytest.mark.parametrize("model_type", list(CFG))
def test_all_parameters_are_visible(model_type):
    """An underscore-prefixed submodule attribute would be silently dropped from
    parameters(), leaving that part of the model untrainable and absent from
    checkpoints. Nothing errors when that happens, so assert the count is sane."""
    m = _build(model_type)
    keys = [k for k, _ in tree_flatten(m.parameters())]
    assert len(keys) > 4, keys


def test_unknown_model_type_raises():
    with pytest.raises(ValueError, match="Unknown model_type"):
        mlx_model.build_model("transformer", n_modes=N_MODES, hidden_channels=8)


@pytest.mark.parametrize("model_type",
                         ["fno_tau_eta", "causal_fno4d_tau_eta", "loglo_tau_eta"])
def test_tau_eta_types_require_grid_params(model_type):
    with pytest.raises(ValueError, match="requires sample_x_shape and grid_params"):
        mlx_model.build_model(model_type, n_modes=N_MODES, hidden_channels=8)


def test_device_is_accepted_and_ignored():
    """One config should be able to drive both factories, so a `device` left in a
    shared YAML must not break the MLX build."""
    m = _build("fno", device="cuda")
    assert m(mx.random.normal(SHAPE)).shape == SHAPE


class TestTauGridOrigin:
    def test_trajectory_is_output_labeled(self):
        assert mlx_model.tau_grid_origin(0.58, 0.1, "trajectory") == pytest.approx(0.68)

    @pytest.mark.parametrize("mode", ["autoregressive", "window", "pair"])
    def test_autoregressive_modes_are_input_labeled(self, mode):
        assert mlx_model.tau_grid_origin(0.58, 0.1, mode) == pytest.approx(0.58)

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown windowing mode"):
            mlx_model.tau_grid_origin(0.58, 0.1, "spiral")

    def test_agrees_with_the_torch_factory(self):
        """The two backends must not label the same data differently."""
        try:
            sys.path.insert(0, str(_ROOT / "neuraloperator-4d-2.0.0"))
            torch_model = _load_module(
                "workflow_torch_model", _ROOT / "workflow_torch" / "_model.py")
        except Exception as exc:                      # pragma: no cover
            pytest.skip(f"torch factory unavailable: {exc}")
        for mode in ("trajectory", "autoregressive", "window", "pair"):
            for tau_min, dtau in ((0.58, 0.1), (0.0, 0.25), (1.37, 0.05)):
                assert (mlx_model.tau_grid_origin(tau_min, dtau, mode)
                        == pytest.approx(
                            torch_model.tau_grid_origin(tau_min, dtau, mode))), mode


class TestCausalWarnings:
    def test_window_of_one_warns_that_the_conv_is_inert(self):
        msgs = []
        _build("loglo_tau_eta",
               loglo_cfg={"patch_size": (8, 8, 4), "n_layers": 2, "causal": True})
        mlx_model._warn_causal_window(1, 4, "window", msgs.append)
        assert any("window of 1" in m for m in msgs)

    def test_window_below_receptive_field_notes_the_mismatch(self):
        msgs = []
        mlx_model._warn_causal_window(3, 8, "window", msgs.append)
        assert any("receptive field" in m for m in msgs)

    def test_adequate_window_is_silent(self):
        msgs = []
        mlx_model._warn_causal_window(16, 8, "autoregressive", msgs.append)
        assert msgs == []


def test_loglo_takes_the_first_three_n_modes_entries():
    m = _build("loglo_tau_eta")
    assert m.n_modes_spatial == tuple(N_MODES[:3])


def test_loglo_explicit_n_modes_spatial_wins():
    m = _build("loglo_tau_eta",
               loglo_cfg={"patch_size": (8, 8, 4), "n_layers": 2,
                          "n_modes_spatial": (4, 4, 3)})
    assert m.n_modes_spatial == (4, 4, 3)


def test_loglo_local_branch_keeps_all_patch_modes():
    m = _build("loglo_tau_eta")
    assert m.n_modes_local == (8, 8, 4)
