"""MLX CausalFNO4D / CausalFNO4DTauEta — mirrors the torch spec tests.

Companion to ``external/neuraloperator-4d-2.0.0/neuralop/models/tests/test_causal_fno_4d.py``.
Cross-backend numerical parity lives in ``test_compare_causal_loglo_torch_mlx.py``;
this file pins the behaviour that must hold regardless of what torch does.

Run: python -m pytest tests/test_causal_fno_4d_mlx.py -v
"""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
from mlx.utils import tree_flatten  # noqa: E402

from neuralop_mlx.models.causal_fno_4d import (  # noqa: E402
    CausalFNO4D,
    CausalFNO4DTauEta,
    make_tau_tensor,
    verify_causality,
)

# Z=4 -> the rfft keeps 3 modes, so n_modes_spatial[2] must be <= 3.
B, C, X, Y, Z, T = 1, 4, 6, 6, 4, 8
N_MODES = (4, 4, 2)
GRID = dict(tau_min=0.58, dtau=0.1, eta_min=-5.0, deta=1.25)


def _build(cls, **kw):
    common = dict(in_channels=C, out_channels=C, hidden_channels=6,
                  n_modes_spatial=N_MODES, n_layers=3)
    if cls is CausalFNO4DTauEta:
        common.update(GRID)
    common.update(kw)
    return cls(**common)


@pytest.fixture(params=[CausalFNO4D, CausalFNO4DTauEta],
                ids=["CausalFNO4D", "CausalFNO4DTauEta"])
def model(request):
    return _build(request.param)


class TestForward:
    def test_forward_shape(self, model):
        y = model(mx.random.normal((B, C, X, Y, Z, T)))
        mx.eval(y)
        assert y.shape == (B, C, X, Y, Z, T)

    def test_no_nans(self, model):
        y = model(mx.random.normal((B, C, X, Y, Z, T)))
        mx.eval(y)
        assert bool(mx.all(mx.isfinite(y)))

    def test_t_independence(self, model):
        """One weight set runs at any T."""
        for t in (1, 2, 5, T, 2 * T):
            y = model(mx.random.normal((B, C, X, Y, Z, t)))
            mx.eval(y)
            assert y.shape[-1] == t


class TestTrainerContract:
    """The Trainer calls model(**sample); the forwards must absorb the extra keys.

    Without ``**kwargs`` every batch raises TypeError before a single training
    step completes — this is a regression guard, not a nicety.
    """

    def test_absorbs_y(self, model):
        x = mx.random.normal((B, C, X, Y, Z, T))
        y = model(**{"x": x, "y": mx.zeros((B, C, X, Y, Z, T))})
        mx.eval(y)
        assert y.shape == x.shape

    def test_absorbs_extra_keys(self, model):
        x = mx.random.normal((B, C, X, Y, Z, T))
        sample = {"x": x, "y": mx.zeros(x.shape), "u0": mx.zeros((B, C, X, Y, Z)),
                  "tau_out": mx.zeros((T,))}
        y = model(**sample)
        mx.eval(y)
        assert y.shape == x.shape


class TestCausality:
    def test_causality(self, model):
        """Output at τ must be unaffected by input at any τ' > τ.

        Causality is structural (left-only pad), so the violation should be at
        machine precision. This is the guard against an mx.pad width list written
        in torch's reversed order, which yields an anti-causal model that still
        trains and still shows a plausible loss curve.
        """
        assert verify_causality(model, shape=(B, C, X, Y, Z, 16), verbose=False)

    def test_prefix_truncation_identity(self, model):
        """model(x)[..., :k+1] == model(x[..., :k+1]) — float32, so 1e-5."""
        model.train(False)
        x = mx.random.normal((B, C, X, Y, Z, T))
        full = model(x)
        mx.eval(full)
        for k in (0, 1, 3, T - 1):
            part = model(x[..., :k + 1])
            mx.eval(part)
            assert float(mx.max(mx.abs(full[..., :k + 1] - part))) < 1e-5, k


class TestReceptiveField:
    @pytest.mark.parametrize("n_layers", [4, 5, 6, 7, 8])
    def test_double_schedule_rf_is_two_to_the_n(self, n_layers):
        m = CausalFNO4D(1, 1, 4, (2, 2, 2), n_layers=n_layers, t_kernel_size=2)
        assert m.temporal_receptive_field == 2 ** n_layers

    def test_constant_schedule(self):
        m = CausalFNO4D(1, 1, 4, (2, 2, 2), n_layers=5, t_kernel_size=2,
                        dilation_schedule="constant")
        assert m.temporal_receptive_field == 5 * (2 - 1) + 1

    def test_bad_schedule_raises(self):
        with pytest.raises(ValueError, match="dilation_schedule"):
            CausalFNO4D(1, 1, 4, (2, 2, 2), n_layers=2, dilation_schedule="triple")

    def test_n_modes_spatial_must_be_a_3_tuple(self):
        with pytest.raises(ValueError, match="3-tuple"):
            CausalFNO4D(1, 1, 4, (2, 2, 2, 2), n_layers=1)


class TestGradients:
    def test_backward_reaches_lift(self, model):
        x = mx.random.normal((B, C, X, Y, Z, T))
        _, grads = nn.value_and_grad(model, lambda m: m(x).sum())(model)
        mx.eval(grads)
        flat = dict(tree_flatten(grads))
        lift = [k for k in flat if "lift" in k and k.endswith("weight")]
        assert lift, f"no lift weight in gradients: {list(flat)[:5]}"
        g = flat[lift[0]]
        assert bool(mx.all(mx.isfinite(g))) and float(mx.sum(mx.abs(g))) > 0

    def test_every_parameter_receives_a_gradient(self, model):
        """Guards the MLX trap where an underscore-prefixed submodule attribute is
        silently omitted from parameters() and therefore never trains."""
        x = mx.random.normal((B, C, X, Y, Z, T))
        _, grads = nn.value_and_grad(model, lambda m: m(x).sum())(model)
        mx.eval(grads)
        flat = tree_flatten(grads)
        assert len(flat) == len(tree_flatten(model.parameters()))
        dead = [k for k, v in flat if float(mx.sum(mx.abs(v))) == 0.0]
        assert not dead, f"parameters with zero gradient: {dead}"

    def test_trunk_is_visible_in_parameters(self):
        """CausalFNO4DTauEta must store its trunk as `model`, never `_model`."""
        m = _build(CausalFNO4DTauEta)
        keys = [k for k, _ in tree_flatten(m.parameters())]
        assert any(k.startswith("model.") for k in keys), keys[:5]


class TestGrid:
    def test_missing_tau_grid_raises(self):
        m = CausalFNO4DTauEta(C, C, 6, N_MODES, n_layers=2)
        with pytest.raises(ValueError, match="no tau grid"):
            m(mx.random.normal((B, C, X, Y, Z, T)))

    def test_missing_eta_grid_raises(self):
        m = CausalFNO4DTauEta(C, C, 6, N_MODES, n_layers=2,
                              tau_min=0.58, dtau=0.1)
        with pytest.raises(ValueError, match="no eta grid"):
            m(mx.random.normal((B, C, X, Y, Z, T)))

    def test_explicit_grid_matches_stored_grid(self):
        m = _build(CausalFNO4DTauEta)
        m.train(False)
        x = mx.random.normal((B, C, X, Y, Z, T))
        tau = make_tau_tensor(GRID["tau_min"], GRID["dtau"], T)
        eta = make_tau_tensor(GRID["eta_min"], GRID["deta"], Z)
        a, b = m(x), m(x, tau=tau, eta=eta)
        mx.eval(a, b)
        assert float(mx.max(mx.abs(a - b))) < 1e-6

    def test_explicit_grid_changes_output(self):
        m = _build(CausalFNO4DTauEta)
        m.train(False)
        x = mx.random.normal((B, C, X, Y, Z, T))
        shifted = make_tau_tensor(GRID["tau_min"] + 5.0, GRID["dtau"], T)
        a, b = m(x), m(x, tau=shifted)
        mx.eval(a, b)
        assert float(mx.max(mx.abs(a - b))) > 1e-6

    def test_wrong_tau_length_raises(self):
        m = _build(CausalFNO4DTauEta)
        with pytest.raises(ValueError, match="tau has"):
            m(mx.random.normal((B, C, X, Y, Z, T)), tau=mx.zeros((T + 1,)))

    def test_per_sample_tau_is_accepted(self):
        """A (B, T) grid is what a Tier-2 per-sample window start produces."""
        m = _build(CausalFNO4DTauEta)
        m.train(False)
        x = mx.random.normal((2, C, X, Y, Z, T))
        tau = make_tau_tensor(GRID["tau_min"], GRID["dtau"], T)
        batched = mx.stack([tau, tau + 1.0])
        y = m(x, tau=batched)
        mx.eval(y)
        assert y.shape == (2, C, X, Y, Z, T)
        # the two samples carry different tau, so their outputs must differ
        assert float(mx.max(mx.abs(y[0] - y[1]))) > 0


def test_factorization_is_rejected_not_ignored():
    """A torch YAML asking for tucker must fail loudly on the dense MLX backend."""
    with pytest.raises(NotImplementedError, match="factorization"):
        CausalFNO4D(1, 1, 4, (2, 2, 2), n_layers=1, factorization="tucker")
