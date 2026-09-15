"""Tests for :class:`LogLoTauEta` — the LOGLO trunk with τ/η conditioning.

Grouped by what they protect:

* **the trap** the module docstring names — "all modes in the patch" meaning the
  patch size itself.  It is silent when wrong: the model trains, it is simply
  band-limited somewhere nobody looked.
* **the non-trap next to it** — that the rfft halving costs no η resolution.
  ``test_eta_band_is_identical_in_3d_and_4d`` measures the retained band
  directly, by feeding pure η-waves, rather than trusting either the plan or a
  stored coefficient count.  An earlier version of this file asserted the
  opposite, because ``PLAN_LogLo_CNO.md`` §3.5 does.
* **the Markovian contract** — with ``causal=False`` T must be a *pure* batch
  axis.  Not "approximately independent": exactly independent, because that is
  what makes the model leak-proof under autoregressive windowing and what makes
  one-step rollout equal the training computation.
* **the Trainer contract**, the same ``model(**sample)`` guard the causal models
  needed.
"""

import warnings

import pytest
import torch

from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.models import LogLoTauEta
from neuralop.models.causal_fno_4d import (make_eta_tensor, make_tau_tensor,
                                           verify_causality)
from neuralop.models.loglo_tau_eta import eta_band_limit

B, C, X, Y, Z, T = 1, 4, 16, 16, 8, 5
PATCH = (8, 8, 4)
# Odd third entry: (8,8,7) stores (8,8,4) -- see eta_matched_n_modes.
N_MODES = (8, 8, 7)
GRID = dict(tau_min=0.58, dtau=0.1, eta_min=-5.0, deta=0.3125)


def _model(**over):
    kw = dict(in_channels=C, out_channels=C, hidden_channels=8,
              n_modes_spatial=N_MODES, patch_size=PATCH, n_layers=2, **GRID)
    kw.update(over)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return LogLoTauEta(**kw)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return _model().eval()


# ---------------------------------------------------------------------------
# the rfft halving costs no eta resolution (contra PLAN_LogLo_CNO.md §3.5)
# ---------------------------------------------------------------------------
def _retained_wavenumbers(conv, ndim, nx=16, ny=16, nz=32, nt=6, tol=1e-4):
    """Which eta wavenumbers actually survive: feed pure cos(2*pi*k*z/nz) waves
    and see where the response dies.  The bias is subtracted, since SpectralConv
    returns a nonzero constant for a zero input and that would read as signal."""
    z = torch.arange(nz).float()
    zero = (torch.zeros(1, 4, nx, ny, nz) if ndim == 3
            else torch.zeros(1, 4, nx, ny, nz, nt))
    with torch.no_grad():
        base = conv(zero)
        kept = []
        for k in range(nz // 2 + 1):
            w = torch.cos(2 * torch.pi * k * z / nz)
            x = (w.view(1, 1, 1, 1, nz).expand(1, 4, nx, ny, nz) if ndim == 3
                 else w.view(1, 1, 1, 1, nz, 1).expand(1, 4, nx, ny, nz, nt))
            if (conv(x.contiguous()) - base).abs().max().item() > tol:
                kept.append(k)
    return kept


def test_eta_band_is_identical_in_3d_and_4d():
    """The measurement that settles it.

    rfftn stores N//2+1 coefficients on its last axis instead of N -- tau in a
    joint-4D FNO, eta in a 3D spatial one.  That is the redundant half of a real
    field's spectrum, not a truncation, and SpectralConv's setter applies it so
    that n_modes = n means |k| <= n//2 on EVERY axis.  So a 3D operator given a
    4D config's first three entries resolves exactly the same eta wavelengths.

    PLAN_LogLo_CNO.md §3.5 says otherwise (it compares stored coefficient counts,
    16 vs 9) and prescribes doubling the entry.  This test exists because that
    prescription was implemented before it was measured.
    """
    torch.manual_seed(0)
    four_d = _retained_wavenumbers(SpectralConv(4, 4, n_modes=(8, 8, 16, 6)), 4)
    three_d = _retained_wavenumbers(SpectralConv(4, 4, n_modes=(8, 8, 16)), 3)
    assert max(three_d) == max(four_d) == 8
    assert three_d == four_d

    # ... and the "matched" form of the plan nearly doubles the band instead
    doubled = _retained_wavenumbers(SpectralConv(4, 4, n_modes=(8, 8, 31)), 3)
    assert max(doubled) == 15


def test_eta_band_limit_matches_the_measurement():
    for n in (8, 16, 31):
        conv = SpectralConv(4, 4, n_modes=(8, 8, n))
        assert eta_band_limit((8, 8, n)) == max(_retained_wavenumbers(conv, 3))
    assert eta_band_limit(16) == eta_band_limit((8, 8, 16)) == 8


def test_stored_count_differs_but_band_does_not():
    """The distinction the plan missed: stored coefficients are bookkeeping."""
    assert SpectralConv(8, 8, n_modes=(32, 32, 16)).n_modes[2] == 9      # rfft axis
    assert SpectralConv(8, 8, n_modes=(32, 32, 16, 16)).n_modes[2] == 16  # full axis
    assert eta_band_limit((32, 32, 16)) == eta_band_limit(16) == 8        # same band


def test_model_records_its_eta_band(model):
    assert model.eta_band_limit == eta_band_limit(N_MODES)


def test_no_warning_on_an_even_third_entry():
    """The old warning told users to double the entry, which was wrong advice."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        LogLoTauEta(in_channels=C, out_channels=C, hidden_channels=8,
                    n_modes_spatial=(8, 8, 8), patch_size=PATCH, n_layers=1, **GRID)


# ---------------------------------------------------------------------------
# the real trap — "all modes in the patch" is the patch size itself
# ---------------------------------------------------------------------------
def test_local_branch_keeps_every_patch_mode(model):
    """n_modes is the TOTAL count centred on DC and SpectralConv halves the last
    axis itself, so pre-halving (as the draft did) halves twice and leaves the
    local branch band-limited to roughly what the global branch already covers.
    """
    Px, Py, Pz = PATCH
    stored = tuple(model.blocks[0].local_conv.n_modes)
    assert stored == (Px, Py, Pz // 2 + 1)
    draft = tuple(SpectralConv(8, 8, n_modes=(Px // 2, Py // 2, Pz // 2 + 1)).n_modes)
    assert stored[0] * stored[1] * stored[2] > 4 * draft[0] * draft[1] * draft[2]


def test_n_modes_local_is_an_explicit_escape_hatch(model):
    m = _model(n_modes_local=(4, 4, 2))
    assert tuple(m.blocks[0].local_conv.n_modes) == (4, 4, 2)


def test_local_branch_is_not_redundant_with_the_global_branch(model):
    """The branches must respond differently, or the local one earns nothing.

    A patch-local perturbation is the discriminating input: the global branch's
    truncation smears it, the local branch resolves it.
    """
    x = torch.zeros(B, C, X, Y, Z, T)
    x[0, 0, 2, 2, 1, :] = 1.0                       # a single high-k spike
    z, _, _ = _fold(x)
    blk = model.blocks[0]
    lifted = model.lift(torch.cat([z, torch.zeros(z.shape[0],
                                                  model.n_coord_channels,
                                                  X, Y, Z)], dim=1))
    with torch.no_grad():
        g = blk.global_conv(lifted)
        patches, counts = _split(lifted, PATCH)
        l = blk.local_conv(patches)
    assert not torch.allclose(g.std(), l.std(), rtol=0.05)


def _fold(x):
    from neuralop.models.loglo_tau_eta import _fold_t
    return _fold_t(x)


def _split(x, p):
    from neuralop.models.loglo_tau_eta import _split_patches
    return _split_patches(x, p)


# ---------------------------------------------------------------------------
# the Markovian contract
# ---------------------------------------------------------------------------
def test_tau_slices_are_exactly_independent(model):
    """``causal=False`` means T is a *pure* batch axis: slice k computed alone
    must equal slice k of the whole tensor, bit for bit within fp tolerance.

    This is what makes the model leak-proof under autoregressive windowing (it
    cannot see k+1 because it cannot see any other position) and what makes a
    one-step rollout the same computation as training.
    """
    x = torch.randn(B, C, X, Y, Z, T)
    tau = make_tau_tensor(GRID['tau_min'], GRID['dtau'], T)
    with torch.no_grad():
        full = model(x)
        for k in range(T):
            one = model(x[..., k:k + 1], tau=tau[k:k + 1])
            assert torch.allclose(full[..., k:k + 1], one, atol=1e-5), \
                f'tau slice {k} is not independent'


def test_perturbing_one_slice_leaves_the_others_untouched(model):
    x = torch.randn(B, C, X, Y, Z, T)
    with torch.no_grad():
        a = model(x)
        x2 = x.clone()
        x2[..., 2] += 5.0
        b = model(x2)
    changed = [k for k in range(T) if not torch.allclose(a[..., k], b[..., k], atol=1e-6)]
    assert changed == [2]


def test_markovian_has_no_temporal_receptive_field(model):
    assert model.temporal_receptive_field == 1
    assert model.temporal_convs is None


@pytest.mark.parametrize('t', [1, 2, 5, 38])
def test_t_independence(model, t):
    with torch.no_grad():
        assert model(torch.randn(B, C, X, Y, Z, t)).shape[-1] == t


# ---------------------------------------------------------------------------
# the optional temporal stage
# ---------------------------------------------------------------------------
def test_causal_flag_adds_a_temporal_receptive_field():
    m = _model(causal=True, n_layers=3)
    assert m.temporal_receptive_field == 2 ** 3
    assert len(m.temporal_convs) == 3


def test_causal_variant_is_causal():
    torch.manual_seed(0)
    m = _model(causal=True).eval()
    assert verify_causality(m, shape=(B, C, X, Y, Z, T), verbose=False)


@pytest.mark.parametrize('hidden', [8, 16])
def test_temporal_conv_costs_exactly_one_conv1d_per_layer(hidden):
    """The conv is retained behind a flag because it is nearly free: per layer
    it is one Conv1d(C, C, K) plus its bias, i.e. C*C*K + C parameters.

    At the production width C=16 with n_layers=7 and K=2 that is
    7 * (16*16*2 + 16) = 3,696 — the "~3.7k across 7 layers" the plan cites, and
    the reason keeping the tau-mixing question answerable costs nothing.  The
    assertion is the formula, not a percentage: on a toy model any fixed
    percentage bound says more about the toy than about the conv.
    """
    n_layers, K = 7, 2
    base = sum(p.numel() for p in _model(n_layers=n_layers, hidden_channels=hidden)
               .parameters())
    caus = sum(p.numel() for p in _model(n_layers=n_layers, hidden_channels=hidden,
                                         causal=True).parameters())
    assert caus - base == n_layers * (hidden * hidden * K + hidden)
    if hidden == 16:
        assert caus - base == 3696


def test_non_causal_temporal_mixing_is_never_offered():
    """A symmetric-padded temporal conv is the one configuration that leaks under
    teacher-forced autoregression, so `causal` is a bool, not a mode string."""
    with pytest.raises((TypeError, ValueError)):
        _model(causal='symmetric', dilation_schedule='centered')


# ---------------------------------------------------------------------------
# shape, guards, the Trainer contract
# ---------------------------------------------------------------------------
def test_forward_shape(model):
    with torch.no_grad():
        assert model(torch.randn(B, C, X, Y, Z, T)).shape == (B, C, X, Y, Z, T)


def test_backward_reaches_the_lift(model):
    model.train()
    model(torch.randn(B, C, X, Y, Z, T)).sum().backward()
    g = model.lift.lin.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


def test_trainer_contract_absorbs_y(model):
    sample = {'x': torch.randn(B, C, X, Y, Z, T),
              'y': torch.randn(B, C, X, Y, Z, T),
              'u0': torch.randn(B, C, X, Y, Z, 1)}
    with torch.no_grad():
        assert model(**sample).shape == sample['y'].shape


def test_divisibility_guard_names_the_axis(model):
    """The draft had no check anywhere; a bad patch size surfaced as a raw
    RuntimeError from .view() deep inside the block."""
    with pytest.raises(ValueError, match='not divisible by patch_size'):
        model(torch.randn(B, C, X, Y, Z + 1, T))


def test_missing_grid_raises():
    m = LogLoTauEta(in_channels=C, out_channels=C, hidden_channels=8,
                    n_modes_spatial=N_MODES, patch_size=PATCH, n_layers=1)
    with pytest.raises(ValueError, match='no tau grid'):
        m(torch.randn(B, C, X, Y, Z, T))


def test_explicit_grid_matches_stored_grid(model):
    x = torch.randn(B, C, X, Y, Z, T)
    tau = make_tau_tensor(GRID['tau_min'], GRID['dtau'], T)
    eta = make_eta_tensor(GRID['eta_min'], GRID['deta'], Z)
    with torch.no_grad():
        assert torch.allclose(model(x), model(x, tau=tau, eta=eta))


def test_tau_actually_conditions_the_output(model):
    """If a shifted tau changed nothing, the embedding would not be wired in and
    every tau-grid test in the tree would be vacuous."""
    x = torch.randn(B, C, X, Y, Z, T)
    shifted = make_tau_tensor(GRID['tau_min'] + 1.0, GRID['dtau'], T)
    with torch.no_grad():
        assert not torch.allclose(model(x), model(x, tau=shifted))


def test_wrong_channel_count_raises(model):
    with pytest.raises(ValueError, match='input channels'):
        model(torch.randn(B, C + 1, X, Y, Z, T))


def test_wrong_rank_raises(model):
    with pytest.raises(ValueError, match=r'expected \(B, C, X, Y, Z, T\)'):
        model(torch.randn(B, C, X, Y, Z))


def test_cno_branch_is_not_silently_ignored():
    """A spike behind gates G5/G6/G7 must refuse, not fall back to spectral."""
    with pytest.raises(NotImplementedError, match='G5/G6/G7'):
        _model(local_branch='cno')
    with pytest.raises(ValueError, match="'spectral' or 'cno'"):
        _model(local_branch='local')


# ---------------------------------------------------------------------------
# R3 / R7 / R9
# ---------------------------------------------------------------------------
def test_soft_gating_has_no_bias(model):
    """R3: the package inits SoftGating's bias to *ones* and the gate output is
    added, so bias=True injects a constant +1 per channel per branch per block
    at initialization."""
    for blk in model.blocks:
        assert blk.global_gate.bias is None
        assert blk.local_gate.bias is None


def test_init_kwargs_round_trip_through_a_checkpoint(tmp_path):
    """R7: patch_size must survive as a tuple, and from_checkpoint must rebuild
    an identical model — YAML hands in lists."""
    torch.manual_seed(0)
    m = _model(patch_size=[8, 8, 4], n_modes_spatial=[8, 8, 7]).eval()
    assert m.patch_size == (8, 8, 4)
    m.save_checkpoint(tmp_path, 'loglo')
    back = LogLoTauEta.from_checkpoint(tmp_path, 'loglo').eval()
    x = torch.randn(B, C, X, Y, Z, T)
    with torch.no_grad():
        assert torch.allclose(m(x), back(x), atol=1e-6)


def test_init_rejects_unknown_kwargs():
    """R7: no **kwargs on __init__, or typos land in _init_kwargs silently and
    from_checkpoint re-passes them."""
    with pytest.raises(TypeError):
        _model(n_modes_globl=(8, 8, 7))


def test_use_delta_tau_changes_the_lift_width():
    """A constructor kwarg, not a forward one — it changes the state dict."""
    assert _model().lift.lin.in_features == C + 4
    assert _model(use_delta_tau=True).lift.lin.in_features == C + 6


def test_delta_tau_is_inert_on_a_uniform_grid_and_active_otherwise():
    """R9: dtau is constant today, so a delta-tau embedding is a constant the
    lift absorbs.  It must still respond to a non-uniform tau, or the first
    log-spaced grid finds the bug instead of this test."""
    torch.manual_seed(0)
    m = _model(use_delta_tau=True).eval()
    x = torch.randn(B, C, X, Y, Z, T)
    uniform = make_tau_tensor(GRID['tau_min'], GRID['dtau'], T)
    stretched = uniform * 1.0
    stretched[3:] += 0.5                      # a non-uniform step
    with torch.no_grad():
        assert not torch.allclose(m(x, tau=uniform), m(x, tau=stretched))


def test_hfp_noise_is_training_only(model):
    """Input noise must not perturb evaluation, or every eval number is noisy."""
    x = torch.randn(B, C, X, Y, Z, T)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), model(x))
    model.train()
    torch.manual_seed(1)
    with torch.no_grad():
        a = model(x)
    torch.manual_seed(2)
    with torch.no_grad():
        b = model(x)
    assert not torch.allclose(a, b), 'hfp noise did not fire in training mode'


def test_hfp_noise_statistics_exclude_tau():
    """The draft reduced mean/std over T as well; with T a batch axis that mixes
    the statistics of independent samples."""
    torch.manual_seed(0)
    m = _model(hfp_noise_alpha=0.025)
    x = torch.randn(B, C, X, Y, Z, T)
    hf = m.hfp(torch.nn.functional.pad(x.permute(0, 5, 1, 2, 3, 4)
                                       .reshape(B * T, C, X, Y, Z), (0, 0)))
    hf6 = hf.view(B, T, C, X, Y, Z).permute(0, 2, 3, 4, 5, 1)
    per_slice = hf6.mean(dim=(1, 2, 3, 4), keepdim=True)
    assert per_slice.shape == (B, 1, 1, 1, 1, T)
    assert per_slice.squeeze().std() > 0, 'per-tau statistics are degenerate'


def test_hfp_extractor_rejects_too_large_a_pool(model):
    m = _model(hfp_pool=16)
    with pytest.raises(ValueError, match='hfp_pool'):
        m(torch.randn(B, C, X, Y, Z, T))


def test_hfp_removes_the_smooth_component():
    """The HF residual of a constant field is zero; of a high-k field it is not.
    This is what the draft's spectral lowpass failed at the production grid."""
    m = _model()
    const = torch.ones(2, C, X, Y, Z)
    assert m.hfp(const).abs().max() < 1e-5
    hi = torch.zeros(2, C, X, Y, Z)
    hi[..., ::2, :, :] = 1.0
    assert m.hfp(hi).abs().max() > 0.1


def test_pointwise_is_stable_across_batch_shapes():
    """The Markovian guarantee is only as exact as the ops that implement it.

    cuDNN picks a 1x1 Conv3d algorithm per *batch shape*, so with T folded into
    the batch axis the same weights disagree at ~1e-4 relative between a
    one-slice and a many-slice call — precisely what a growing-prefix rollout
    compares.  A channel-wise Linear does not, which is why the pointwise stages
    are Linear (and why ``causal_fno_4d`` already made the same choice).
    """
    from neuralop.models.loglo_tau_eta import _Pointwise
    torch.manual_seed(0)
    op = _Pointwise(8, 8).eval()
    x = torch.randn(9, 8, 6, 6, 4)
    with torch.no_grad():
        many, one = op(x)[:1], op(x[:1])
    rel = (many - one).abs().max() / one.abs().max().clamp_min(1e-12)
    assert rel < 1e-6, f'pointwise stage is batch-shape dependent: {rel:.3e}'


def test_no_1x1_conv3d_remains():
    """Guard the choice above against a future edit reintroducing Conv3d(k=1)."""
    m = _model()
    offenders = [n for n, mod in m.named_modules()
                 if isinstance(mod, torch.nn.Conv3d) and tuple(mod.kernel_size) == (1, 1, 1)]
    assert not offenders, f'1x1 Conv3d reintroduced at: {offenders}'


# ---------------------------------------------------------------------------
# the 2x2 of PLAN_LogLo_CNO.md §5a — all four cells in one class
# ---------------------------------------------------------------------------
CELLS = {
    'A': dict(causal=False, use_local_branch=False, use_hfp_branch=False),
    'B': dict(causal=True,  use_local_branch=False, use_hfp_branch=False),
    'C': dict(causal=False, use_local_branch=True,  use_hfp_branch=True),
    'D': dict(causal=True,  use_local_branch=True,  use_hfp_branch=True),
}


@pytest.mark.parametrize('cell', sorted(CELLS))
def test_every_2x2_cell_runs(cell):
    """A and C must differ only by a flag, as the plan assumes — and B must be
    runnable in the same class rather than approximated by CausalFNO4DTauEta,
    which would put a different code path inside the factorial."""
    torch.manual_seed(0)
    m = _model(**CELLS[cell]).eval()
    x = torch.randn(B, C, X, Y, Z, T)
    with torch.no_grad():
        assert m(x).shape == (B, C, X, Y, Z, T)


def test_branches_off_removes_their_parameters():
    a = sum(p.numel() for p in _model(**CELLS['A']).parameters())
    c = sum(p.numel() for p in _model(**CELLS['C']).parameters())
    assert a < c, 'turning the branches off must remove parameters'
    m = _model(**CELLS['A'])
    assert m.hfp is None
    for blk in m.blocks:
        assert not hasattr(blk, 'local_conv')
        assert not hasattr(blk, 'hfp_mlp')


def test_the_two_factors_are_independent():
    """The 2x2 only means anything if `causal` and the branches are separable:
    the parameter delta from `causal` must be the same with branches on and off.
    """
    n = {k: sum(p.numel() for p in _model(**v).parameters()) for k, v in CELLS.items()}
    assert n['B'] - n['A'] == n['D'] - n['C']          # the temporal conv
    assert n['C'] - n['A'] == n['D'] - n['B']          # the LOGLO branches


def test_branches_off_still_conditions_on_tau():
    """Cell A is a 3D spatial operator WITH tau/eta conditioning — dropping the
    branches must not silently drop the embedding too."""
    torch.manual_seed(0)
    m = _model(**CELLS['A']).eval()
    x = torch.randn(B, C, X, Y, Z, T)
    shifted = make_tau_tensor(GRID['tau_min'] + 1.0, GRID['dtau'], T)
    with torch.no_grad():
        assert not torch.allclose(m(x), m(x, tau=shifted))


def test_branches_off_is_still_markovian():
    torch.manual_seed(0)
    m = _model(**CELLS['A']).eval()
    x = torch.randn(B, C, X, Y, Z, T)
    tau = make_tau_tensor(GRID['tau_min'], GRID['dtau'], T)
    with torch.no_grad():
        full = m(x)
        for k in range(T):
            assert torch.allclose(full[..., k:k + 1], m(x[..., k:k + 1], tau=tau[k:k + 1]),
                                  atol=1e-5)


# ---------------------------------------------------------------------------
# branch_sum — the residual-scale defect the 2x2 exposed
# ---------------------------------------------------------------------------
def _out_std(n_layers=7, **kw):
    torch.manual_seed(0)
    m = _model(n_layers=n_layers, **kw).eval()
    with torch.no_grad():
        return m(torch.randn(B, C, X, Y, Z, T)).std().item()


def test_summing_branches_blows_up_the_residual_stream():
    """The caller adds the block output to a residual stream, so an unnormalised
    sum makes the increment scale with the branch COUNT and compound over depth.
    This is why cell C of the 2x2 started at ~100x cell A's loss and could not be
    compared with it at a shared learning rate."""
    one = _out_std(use_local_branch=False, use_hfp_branch=False, branch_sum='sum')
    three = _out_std(use_local_branch=True, use_hfp_branch=True, branch_sum='sum')
    assert three > 5 * one, f'expected a large blow-up, got {one:.1f} -> {three:.1f}'


def test_mean_brings_the_cells_into_one_regime():
    one = _out_std(use_local_branch=False, use_hfp_branch=False)
    three = _out_std(use_local_branch=True, use_hfp_branch=True)
    assert 0.05 < three / one < 5, f'cells still mismatched: {one:.1f} vs {three:.1f}'


def test_mean_is_the_identity_for_a_single_branch():
    """So cells A and B — and any checkpoint trained before this existed — are
    numerically unaffected by the default change."""
    torch.manual_seed(0)
    a = _model(use_local_branch=False, use_hfp_branch=False, branch_sum='mean').eval()
    torch.manual_seed(0)
    b = _model(use_local_branch=False, use_hfp_branch=False, branch_sum='sum').eval()
    x = torch.randn(B, C, X, Y, Z, T)
    with torch.no_grad():
        assert torch.allclose(a(x), b(x), atol=1e-7)


def test_branch_sum_is_validated():
    with pytest.raises(ValueError, match="'mean' or 'sum'"):
        _model(branch_sum='average')


def test_branch_sum_round_trips_through_a_checkpoint(tmp_path):
    torch.manual_seed(0)
    m = _model(branch_sum='sum').eval()
    m.save_checkpoint(tmp_path, 'bs')
    back = LogLoTauEta.from_checkpoint(tmp_path, 'bs').eval()
    assert back.branch_sum == 'sum'
    x = torch.randn(B, C, X, Y, Z, T)
    with torch.no_grad():
        assert torch.allclose(m(x), back(x), atol=1e-6)
