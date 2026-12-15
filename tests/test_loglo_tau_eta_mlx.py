"""MLX LogLoTauEta — mirrors the torch spec tests.

Companion to ``external/neuraloperator-4d-2.0.0/neuralop/models/tests/test_loglo_tau_eta.py``.
The gates that matter most here are the Markovian contract (every τ slice
independent) and the two mode-accounting traps: the local branch must keep every
mode inside its patch, and the η band must equal a 4D FNO's for the same entry.

Run: python -m pytest tests/test_loglo_tau_eta_mlx.py -v
"""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
from mlx.utils import tree_flatten  # noqa: E402

from neuralop_mlx.layers.loglo_block import (  # noqa: E402
    HFPExtractor3D,
    Pointwise,
    merge_patches,
    split_patches,
)
from neuralop_mlx.layers.spectral_convolution import SpectralConvND  # noqa: E402
from neuralop_mlx.models.causal_fno_4d import make_tau_tensor, verify_causality  # noqa: E402
from neuralop_mlx.models.loglo_tau_eta import LogLoTauEta, eta_band_limit  # noqa: E402

B, C, X, Y, Z, T = 1, 4, 16, 16, 8, 5
N_MODES = (8, 8, 7)
PATCH = (8, 8, 4)
GRID = dict(tau_min=0.58, dtau=0.1, eta_min=-5.0, deta=0.3125)


def _build(**kw):
    common = dict(in_channels=C, out_channels=C, hidden_channels=8,
                  n_modes_spatial=N_MODES, patch_size=PATCH, n_layers=2, **GRID)
    common.update(kw)
    return LogLoTauEta(**common)


@pytest.fixture
def model():
    m = _build()
    m.train(False)
    return m


# ─────────────────────────────────────────────────────────────────────────────
# The Markovian contract (gate G-τ)
# ─────────────────────────────────────────────────────────────────────────────


class TestMarkovian:
    def test_tau_slices_are_independent(self, model):
        """causal=False means position k of the output depends only on position k
        of the input — the property that makes autoregressive windowing
        leak-proof by construction."""
        x = mx.random.normal((B, C, X, Y, Z, T))
        full = model(x)
        mx.eval(full)
        tau = make_tau_tensor(GRID["tau_min"], GRID["dtau"], T)
        for k in range(T):
            one = model(x[..., k:k + 1], tau=tau[k:k + 1])
            mx.eval(one)
            assert float(mx.max(mx.abs(full[..., k:k + 1] - one))) < 1e-5, k

    def test_perturbing_one_slice_leaves_the_others_untouched(self, model):
        x = mx.random.normal((B, C, X, Y, Z, T))
        base = model(x)
        bump = mx.zeros(x.shape).at[..., 2].add(mx.ones((B, C, X, Y, Z)))
        d = mx.mean(mx.abs(model(x + bump) - base), axis=(0, 1, 2, 3, 4))
        mx.eval(d)
        assert [k for k in range(T) if float(d[k]) > 1e-6] == [2]

    def test_no_temporal_receptive_field(self, model):
        assert model.temporal_receptive_field == 1
        assert model.temporal_convs is None

    def test_t_independence(self, model):
        for t in (1, 2, 5, 38):
            y = model(mx.random.normal((B, C, X, Y, Z, t)))
            mx.eval(y)
            assert y.shape[-1] == t


# ─────────────────────────────────────────────────────────────────────────────
# Mode accounting — the two traps
# ─────────────────────────────────────────────────────────────────────────────


class TestModes:
    def test_local_branch_keeps_every_patch_mode(self, model):
        """n_modes is the TOTAL count centred on DC and SpectralConvND halves the
        last axis itself, so n_modes_local must default to patch_size. Halving
        first halves twice and band-limits the local branch to roughly what the
        global branch already covers."""
        assert model.n_modes_local == PATCH
        stored = model.blocks[0].local_conv._n_modes
        Px, Py, Pz = PATCH
        assert tuple(stored) == (Px, Py, Pz // 2 + 1)

    def test_the_draft_halving_would_keep_far_fewer_modes(self):
        import math
        good = math.prod(SpectralConvND(4, 4, list(PATCH))._n_modes)
        halved = [p // 2 for p in PATCH[:2]] + [PATCH[2] // 2 + 1]
        bad = math.prod(SpectralConvND(4, 4, halved)._n_modes)
        assert good > 4 * bad

    def test_n_modes_local_is_an_explicit_escape_hatch(self):
        m = _build(n_modes_local=(4, 4, 2))
        assert m.n_modes_local == (4, 4, 2)

    def test_eta_band_limit(self):
        """The rfft halving removes the REDUNDANT half of a real field's
        spectrum, not resolution: n_modes = n means |k| <= n // 2 on every axis.
        A 3D (32,32,16) resolves the same eta band as a 4D (32,32,16,16)."""
        assert eta_band_limit(16) == 8
        assert eta_band_limit((32, 32, 16)) == 8
        assert eta_band_limit(31) == 15

    def test_stored_count_differs_but_band_does_not(self):
        assert SpectralConvND(4, 4, [32, 32, 16])._n_modes[2] == 9      # stored
        assert eta_band_limit((32, 32, 16)) == eta_band_limit(16)       # band

    def test_model_records_its_eta_band(self, model):
        assert model.eta_band_limit == eta_band_limit(N_MODES)


# ─────────────────────────────────────────────────────────────────────────────
# Branch structure
# ─────────────────────────────────────────────────────────────────────────────


class TestBranches:
    def test_soft_gating_has_no_bias(self, model):
        """R3: the package inits the gate bias to *ones* and the gate output is
        added, so bias=True would inject a constant +1 per channel per branch per
        block at initialisation."""
        for blk in model.blocks:
            assert blk.global_gate.bias is None
            assert blk.local_gate.bias is None

    def test_soft_gating_keeps_the_torch_weight_layout(self, model):
        assert model.blocks[0].global_gate.weight.shape == (1, 8, 1, 1, 1)

    def test_no_conv3d_anywhere(self, model):
        """Pointwise stages must stay nn.Linear (deviation D2): a 1x1x1 conv has
        its algorithm chosen per batch shape, which breaks per-τ independence at
        exactly the level a growing-prefix rollout probes."""
        seen = []

        def walk(mod):
            for name, child in mod.children().items():
                for m in (child if isinstance(child, list) else [child]):
                    if isinstance(m, nn.Module):
                        seen.append(type(m).__name__)
                        walk(m)

        walk(model)
        assert "Conv3d" not in seen

    def test_pointwise_is_stable_across_batch_shapes(self):
        pw = Pointwise(4, 4)
        x = mx.random.normal((9, 4, 4, 4, 4))
        one = pw(x[:1])
        nine = pw(x)[:1]
        mx.eval(one, nine)
        rel = float(mx.max(mx.abs(one - nine))) / float(mx.max(mx.abs(nine)))
        assert rel < 1e-6


class TestHFP:
    def test_removes_the_smooth_component(self):
        hfp = HFPExtractor3D(pool=4)
        const = mx.ones((1, 2, 16, 16, 8))
        mx.eval(out := hfp(const))
        assert float(mx.max(mx.abs(out))) < 1e-5

    def test_keeps_the_high_frequency_component(self):
        hfp = HFPExtractor3D(pool=4)
        idx = mx.arange(16).reshape(1, 1, 16, 1, 1)
        alt = mx.broadcast_to(((idx % 2) * 2.0 - 1.0), (1, 2, 16, 16, 8))
        mx.eval(out := hfp(alt))
        assert float(mx.max(mx.abs(out))) > 0.1

    def test_rejects_too_large_a_pool(self):
        with pytest.raises(ValueError, match="hfp_pool"):
            HFPExtractor3D(pool=16)(mx.zeros((1, 2, 16, 16, 8)))

    def test_noise_is_training_only(self):
        m = _build(hfp_noise_alpha=0.5)
        x = mx.random.normal((B, C, X, Y, Z, T))
        m.train(False)
        a, b = m(x), m(x)
        mx.eval(a, b)
        assert float(mx.max(mx.abs(a - b))) == 0.0
        m.train(True)
        c, d = m(x), m(x)
        mx.eval(c, d)
        assert float(mx.max(mx.abs(c - d))) > 0.0


class TestPatches:
    def test_round_trip_is_exact(self):
        x = mx.random.normal((2, 3, 16, 16, 8))
        patches, counts = split_patches(x, PATCH)
        back = merge_patches(patches, 2, (16, 16, 8), PATCH, counts)
        mx.eval(back)
        assert float(mx.max(mx.abs(back - x))) == 0.0

    def test_patch_count(self):
        _, counts = split_patches(mx.zeros((1, 1, 16, 16, 8)), PATCH)
        assert counts == (2, 2, 2)


# ─────────────────────────────────────────────────────────────────────────────
# Causal variant
# ─────────────────────────────────────────────────────────────────────────────


class TestCausalVariant:
    def test_adds_a_temporal_receptive_field(self):
        m = _build(n_layers=3, causal=True)
        assert m.temporal_receptive_field == 2 ** 3
        assert len(m.temporal_convs) == 3

    def test_is_causal(self):
        m = _build(causal=True)
        assert verify_causality(m, shape=(B, C, X, Y, Z, 16), verbose=False)

    def test_costs_exactly_one_conv1d_per_layer(self):
        n = lambda m: sum(v.size for _, v in tree_flatten(m.parameters()))
        base, caus = _build(n_layers=3), _build(n_layers=3, causal=True)
        hidden, K = 8, 2
        assert n(caus) - n(base) == 3 * (hidden * hidden * K + hidden)

    def test_checkpointed_gradients_match(self):
        """mx.checkpoint would return zero parameter gradients with an unchanged
        loss; mlx.nn.utils.checkpoint is the correct API. This is the guard."""
        kw = dict(n_layers=2, hfp_noise_alpha=0.0)
        a, b = _build(**kw), _build(use_checkpoint=True, **kw)
        b.update(a.parameters())
        a.train(True)
        b.train(True)
        x = mx.random.normal((B, C, X, Y, Z, T))
        _, ga = nn.value_and_grad(a, lambda m: m(x).sum())(a)
        _, gb = nn.value_and_grad(b, lambda m: m(x).sum())(b)
        mx.eval(ga, gb)
        fa, fb = dict(tree_flatten(ga)), dict(tree_flatten(gb))
        assert sum(float(mx.sum(mx.abs(v))) for v in fb.values()) > 0
        worst = max(float(mx.max(mx.abs(fa[k] - fb[k])))
                    / max(float(mx.max(mx.abs(fa[k]))), 1e-12) for k in fa)
        assert worst < 1e-5, f"worst relative gradient difference {worst:.2e}"


# ─────────────────────────────────────────────────────────────────────────────
# Construction guards
# ─────────────────────────────────────────────────────────────────────────────


class TestConstruction:
    def test_forward_shape(self, model):
        y = model(mx.random.normal((B, C, X, Y, Z, T)))
        mx.eval(y)
        assert y.shape == (B, C, X, Y, Z, T)

    def test_backward_reaches_the_lift(self, model):
        x = mx.random.normal((B, C, X, Y, Z, T))
        _, grads = nn.value_and_grad(model, lambda m: m(x).sum())(model)
        mx.eval(grads)
        g = dict(tree_flatten(grads))["lift.lin.weight"]
        assert bool(mx.all(mx.isfinite(g))) and float(mx.sum(mx.abs(g))) > 0

    def test_every_parameter_receives_a_gradient(self, model):
        x = mx.random.normal((B, C, X, Y, Z, T))
        _, grads = nn.value_and_grad(model, lambda m: m(x).sum())(model)
        mx.eval(grads)
        dead = [k for k, v in tree_flatten(grads) if float(mx.sum(mx.abs(v))) == 0.0]
        assert not dead, f"parameters with zero gradient: {dead}"

    def test_trainer_contract_absorbs_y(self, model):
        x = mx.random.normal((B, C, X, Y, Z, T))
        y = model(**{"x": x, "y": mx.zeros(x.shape)})
        mx.eval(y)
        assert y.shape == x.shape

    def test_divisibility_guard_names_the_axis(self):
        m = _build(patch_size=(8, 8, 3))
        with pytest.raises(ValueError, match="grid axis Z=8 is not divisible"):
            m(mx.random.normal((B, C, X, Y, Z, T)))

    def test_wrong_channel_count_raises(self, model):
        with pytest.raises(ValueError, match="input channels"):
            model(mx.random.normal((B, C + 1, X, Y, Z, T)))

    def test_wrong_rank_raises(self, model):
        with pytest.raises(ValueError, match=r"expected \(B, C, X, Y, Z, T\)"):
            model(mx.random.normal((B, C, X, Y, Z)))

    def test_missing_grid_raises(self):
        m = LogLoTauEta(C, C, 8, N_MODES, patch_size=PATCH, n_layers=1)
        with pytest.raises(ValueError, match="no tau grid"):
            m(mx.random.normal((B, C, X, Y, Z, T)))

    def test_cno_branch_is_not_silently_ignored(self):
        with pytest.raises(NotImplementedError, match="cno"):
            _build(local_branch="cno")

    def test_unknown_local_branch_raises(self):
        with pytest.raises(ValueError, match="local_branch"):
            _build(local_branch="wavelet")

    def test_factorization_is_rejected_not_ignored(self):
        with pytest.raises(NotImplementedError, match="factorization"):
            _build(factorization="tucker")

    def test_use_delta_tau_changes_the_lift_width(self):
        a, b = _build(), _build(use_delta_tau=True)
        assert b.lift.lin.weight.shape[1] == a.lift.lin.weight.shape[1] + 2
        assert b.n_coord_channels == 6

    def test_delta_tau_bites_on_a_non_uniform_grid(self):
        """Δτ is a constant the lift absorbs when the grid is uniform, so the
        channel only carries information once the grid is non-uniform. Asserting
        the active half is what catches a Δτ channel wired to a constant."""
        m = _build(use_delta_tau=True)
        m.train(False)
        x = mx.random.normal((B, C, X, Y, Z, T))
        uniform = make_tau_tensor(GRID["tau_min"], GRID["dtau"], T)
        stretched = uniform * mx.array([1.0, 1.0, 1.5, 2.0, 3.0])
        a, b = m(x, tau=uniform), m(x, tau=stretched)
        mx.eval(a, b)
        assert float(mx.max(mx.abs(a - b))) > 1e-6

    def test_tau_actually_conditions_the_output(self, model):
        x = mx.random.normal((B, C, X, Y, Z, T))
        a = model(x, tau=make_tau_tensor(0.58, 0.1, T))
        b = model(x, tau=make_tau_tensor(6.0, 0.1, T))
        mx.eval(a, b)
        assert float(mx.max(mx.abs(a - b))) > 1e-6

    def test_yaml_lists_round_trip_as_tuples(self):
        m = _build(n_modes_spatial=[8, 8, 7], patch_size=[8, 8, 4])
        assert m.n_modes_spatial == (8, 8, 7) and m.patch_size == (8, 8, 4)


# ─────────────────────────────────────────────────────────────────────────────
# Branch flags and branch combination (the §5a 2x2, and deviation D5)
# ─────────────────────────────────────────────────────────────────────────────


CELLS = {
    "A_global_only": (False, False),
    "B_local": (True, False),
    "C_hfp": (False, True),
    "D_all_three": (True, True),
}


def _cell(name, **over):
    loc, hfp = CELLS[name]
    return _build(use_local_branch=loc, use_hfp_branch=hfp, **over)


class TestBranchFlags:
    """The 2x2 of PLAN_LogLo_CNO.md §5a runs inside one class rather than
    approximating a cell with a different model."""

    @pytest.mark.parametrize("cell", list(CELLS))
    def test_every_cell_runs(self, cell):
        m = _cell(cell)
        m.train(False)
        y = m(mx.random.normal((B, C, X, Y, Z, T)))
        mx.eval(y)
        assert y.shape == (B, C, X, Y, Z, T)

    def test_branches_off_removes_their_parameters(self):
        n = lambda m: sum(v.size for _, v in tree_flatten(m.parameters()))
        a, b, c, d = (n(_cell(k)) for k in CELLS)
        assert a < b and a < c and b < d and c < d
        # the factorial is clean: adding local costs the same with or without hfp
        assert (b - a) == (d - c)
        assert (c - a) == (d - b)

    def test_disabled_branch_builds_no_submodules(self):
        m = _cell("A_global_only")
        blk = m.blocks[0]
        assert not hasattr(blk, "local_conv") and not hasattr(blk, "hfp_mlp")
        assert m.hfp is None

    def test_branches_off_still_conditions_on_tau(self):
        m = _cell("A_global_only")
        m.train(False)
        x = mx.random.normal((B, C, X, Y, Z, T))
        a = m(x, tau=make_tau_tensor(0.58, 0.1, T))
        b = m(x, tau=make_tau_tensor(6.0, 0.1, T))
        mx.eval(a, b)
        assert float(mx.max(mx.abs(a - b))) > 1e-6

    def test_branches_off_is_still_markovian(self):
        m = _cell("A_global_only")
        m.train(False)
        x = mx.random.normal((B, C, X, Y, Z, T))
        full = m(x)
        mx.eval(full)
        tau = make_tau_tensor(GRID["tau_min"], GRID["dtau"], T)
        for k in range(T):
            one = m(x[..., k:k + 1], tau=tau[k:k + 1])
            mx.eval(one)
            assert float(mx.max(mx.abs(full[..., k:k + 1] - one))) < 1e-5, k


class TestBranchSum:
    """Deviation D5: the branches are averaged, not summed.

    The caller adds the block output to a residual stream, so an unnormalised sum
    makes the per-block increment scale with the *number* of branches and compound
    over depth. That is what made the three-branch cells of the 2x2 start ~100x
    worse in loss and be incomparable with the others at a shared learning rate —
    an initialisation-scale artefact read as "LOGLO hurts".
    """

    @staticmethod
    def _out_std(branch_sum, cell, n_layers=5):
        m = _cell(cell, n_layers=n_layers, branch_sum=branch_sum)
        m.train(False)
        y = m(mx.random.normal((B, C, X, Y, Z, T)))
        mx.eval(y)
        return float(mx.std(y))

    def test_summing_branches_blows_up_the_residual_stream(self):
        one = self._out_std("sum", "A_global_only")
        three = self._out_std("sum", "D_all_three")
        assert three > 5 * one, f"expected a blow-up, got {one:.1f} -> {three:.1f}"

    def test_mean_brings_the_cells_into_one_regime(self):
        one = self._out_std("mean", "A_global_only")
        three = self._out_std("mean", "D_all_three")
        assert 0.05 < three / one < 5, f"cells mismatched: {one:.1f} vs {three:.1f}"

    def test_mean_is_the_identity_for_a_single_branch(self):
        """Exactly identity when only the global branch is active — which is why
        cell A and B checkpoints predating the change are unaffected."""
        a = _cell("A_global_only", branch_sum="mean")
        b = _cell("A_global_only", branch_sum="sum")
        b.update(a.parameters())
        a.train(False)
        b.train(False)
        x = mx.random.normal((B, C, X, Y, Z, T))
        ya, yb = a(x), b(x)
        mx.eval(ya, yb)
        assert float(mx.max(mx.abs(ya - yb))) == 0.0

    def test_mean_is_not_the_identity_once_a_branch_is_added(self):
        a = _cell("B_local", branch_sum="mean")
        b = _cell("B_local", branch_sum="sum")
        b.update(a.parameters())
        a.train(False)
        b.train(False)
        x = mx.random.normal((B, C, X, Y, Z, T))
        ya, yb = a(x), b(x)
        mx.eval(ya, yb)
        assert float(mx.max(mx.abs(ya - yb))) > 1e-4

    def test_branch_sum_is_validated(self):
        with pytest.raises(ValueError, match="branch_sum"):
            _build(branch_sum="average")

    def test_mean_is_the_default(self):
        assert _build().branch_sum == "mean"
        assert _build().blocks[0].branch_sum == "mean"

    def test_branch_sum_does_not_change_the_parameter_count(self):
        """The factorial stays clean: this is a forward-pass change only."""
        n = lambda m: sum(v.size for _, v in tree_flatten(m.parameters()))
        assert n(_build(branch_sum="mean")) == n(_build(branch_sum="sum"))

    def test_branch_sum_round_trips_through_a_checkpoint(self, tmp_path):
        from neuralop_mlx import Trainer
        m = _build(branch_sum="sum")
        m.train(False)
        x = mx.random.normal((B, C, X, Y, Z, T))
        before = m(x)
        mx.eval(before)
        Trainer(model=m, n_epochs=1, verbose=False).checkpoint(str(tmp_path), name="m")
        back = _build(branch_sum="sum")
        tr = Trainer(model=back, n_epochs=1, verbose=False)
        tr.load_checkpoint(str(tmp_path), name="m")
        back.train(False)
        after = back(x)
        mx.eval(after)
        assert back.branch_sum == "sum"
        assert float(mx.max(mx.abs(before - after))) < 1e-6
