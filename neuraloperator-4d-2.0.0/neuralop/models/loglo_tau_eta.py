"""LOGLO-FNO with τ/η coordinate conditioning — a **spatial** 3+1D operator.

The LOGLO analogue of :class:`FNOTauEta`: a spatial operator with τ/η coordinate
conditioning.  I/O stays ``(B, C, X, Y, Z, T)`` for collate/loss compatibility,
but **T is purely a batch axis** — folded in at lifting, never mixed, unfolded at
projection.  See ``PLAN_LogLo_CNO.md`` §4.

Three parallel spatial branches per block (arXiv:2504.04260 Eq. 2):

  * **global** — a truncated-mode 3D ``SpectralConv`` over (X, Y, Z), identical
    to ``CausalFNO4D``'s.  Long-wavelength structure.
  * **local**  — a ``SpectralConv`` on non-overlapping spatial patches keeping
    **every** mode within each patch.  This is what LOGLO is for: transverse
    high-k structure the global truncation discards.
  * **HFP**    — a high-frequency residual ``x - trilinear(AvgPool3d(x))``,
    extracted **once, pre-lifting**, then carried as a recurrent state updated by
    a pointwise ``ChannelMLP`` at each depth.

Why τ leaves the spectral domain
--------------------------------
A joint 4D ``rfftn`` assumes periodicity on τ, which is not periodic, and makes
one set of spectral weights compromise between the early- and late-τ regimes.
Dropping τ from the spectral domain is what ``causal_fno_4d.py`` argues for, and
**that benefit survives removing the temporal convolution** — it comes from the
3D factorization, not from the causal mask.

Markovian by default
--------------------
``causal=False`` (the default) has **no temporal stage at all**: position k of the
output depends only on position k of the input.  That is the right default for
iterative rollout, where the operator is applied one step at a time anyway, and
it is leak-proof under autoregressive windowing by construction.  A *non-causal*
temporal conv is the one configuration that leaks, so it is never offered.

``causal=True`` restores the dilated left-padded Conv1d of ``CausalFNO4D``
(~3.7k parameters across 7 layers) so the question "does τ mixing help, and does
it interact with the LOGLO branches?" stays measurable rather than assumed — the
2×2 of ``PLAN_LogLo_CNO.md`` §5a and ``PLAN_next_steps.md`` §4.

One trap this file handles, and one non-trap worth writing down
---------------------------------------------------------------
**The trap: "all modes in the patch" means the patch size itself.**
``SpectralConv.n_modes`` is the *total* mode count centred on DC and the setter
halves the last axis itself, so passing ``(Px//2, Py//2, Pz//2+1)`` — as the
draft did — halves twice and keeps 6.7x fewer modes than intended, leaving the
local branch band-limited to roughly the content the global branch already
covers.  ``n_modes_local`` therefore defaults to ``patch_size``.

**The non-trap: the rfft halving does not cost η resolution.**
``rfftn`` stores ``N//2+1`` coefficients on its last axis rather than ``N``, and
that axis is τ in a joint-4D FNO but η here.  It is tempting to read that as a
loss of η resolution — ``PLAN_LogLo_CNO.md`` §3.5 does, and prescribes
``(32,32,31)`` to "match" a 4D ``(32,32,16,16)``.  It is not a loss.  The halving
removes the *redundant* half of a real field's spectrum (``F(-k) = conj(F(k))``),
and ``SpectralConv``'s setter applies it precisely so that ``n_modes = n`` means
the same retained band, ``|k| <= n // 2``, on **every** axis
(``spectral_convolution.py:405-411``).  Measured by feeding pure η-waves and
finding where the response dies:

    4D (32,32,16,16)  stores 16 η coeffs  ->  retains |k_eta| <= 8
    3D (32,32,16)     stores  9 η coeffs  ->  retains |k_eta| <= 8   <- already matched
    3D (32,32,31)     stores 16 η coeffs  ->  retains |k_eta| <= 15  <- nearly DOUBLE

So pass the 4D config's first three entries straight through; that is what
``workflow_torch/_model.py`` does.  Use :func:`eta_band_limit` to check an
equivalence rather than guessing from the stored count.  (The 16x parameter
difference between the two is real, but it is the τ axis leaving the spectral
domain — a factor 9 — times the 16/9 of storing η's redundant half; none of it
is η resolution.)  See ``PLAN_LogLo_CNO_deviations.md``.

Usage
-----
    from neuralop.models import LogLoTauEta

    model = LogLoTauEta(
        in_channels=4, out_channels=4, hidden_channels=16,
        n_modes_spatial=(32, 32, 16),     # same |k| band as a 4D (32,32,16,16)
        patch_size=(16, 16, 8),
        tau_min=0.58, dtau=0.1, eta_min=-5.0, deta=0.3125,
    )
    y = model(x)                          # (B, 4, X, Y, Z, T) -> same
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from neuralop.layers.spectral_convolution import SpectralConv
from ..layers.embeddings import (
    EtaBias,
    TauBias,
    sinusoidal_eta_embedding,
    sinusoidal_tau_embedding,
    to_tau_channel_layout,
)
from ..layers.skip_connections import SoftGating
from .base_model import BaseModel
from .causal_fno_4d import make_eta_tensor, make_tau_tensor

__all__ = ['LogLoTauEta', 'eta_band_limit']


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def eta_band_limit(n_modes):
    """Highest ``|k|`` a ``SpectralConv`` retains on an axis asked for ``n`` modes.

    The same on every axis, whether or not the rfft lands on it: a full-FFT axis
    keeps ``n`` signed coefficients spanning ``-n/2 .. n/2-1``, and the rfft axis
    keeps ``n//2+1`` non-negative ones spanning ``0 .. n/2``.  Both are
    ``|k| <= n // 2``.

    Use it to check that a 3D spatial config resolves the same η wavelengths as a
    4D one, instead of comparing stored coefficient counts, which differ by the
    redundant half and say nothing about resolution:

    >>> eta_band_limit(16)          # 4D (32,32,16,16), eta is a full-FFT axis
    8
    >>> eta_band_limit(16)          # 3D (32,32,16), eta is the rfft axis
    8
    >>> eta_band_limit(31)          # 3D (32,32,31) -- nearly twice the band
    15
    """
    if not isinstance(n_modes, int):
        n_modes = int(tuple(n_modes)[2])
    return int(n_modes) // 2


def _fold_t(x):
    """(B, C, X, Y, Z, T) -> (B*T, C, X, Y, Z).  T becomes a batch axis."""
    B, C, X, Y, Z, T = x.shape
    return x.permute(0, 5, 1, 2, 3, 4).reshape(B * T, C, X, Y, Z), B, T


def _unfold_t(x_bt, B, T):
    """(B*T, C, X, Y, Z) -> (B, C, X, Y, Z, T)."""
    C, X, Y, Z = x_bt.shape[1:]
    return x_bt.view(B, T, C, X, Y, Z).permute(0, 2, 3, 4, 5, 1)


class _Pointwise(nn.Module):
    """Channel-mixing ``nn.Linear`` on (N, C, X, Y, Z), i.e. a 1x1x1 convolution.

    Written as a Linear over the channel axis rather than ``nn.Conv3d(k=1)`` —
    the same choice ``causal_fno_4d._ChannelMLP`` already makes, and for a second
    reason that matters here.  cuDNN selects a 1x1 Conv3d algorithm per *batch
    shape*, so the same weights applied to (1, C, X, Y, Z) and to (9, C, X, Y, Z)
    disagree at ~1e-4 relative on this GPU.  With T folded into the batch axis
    that would break the model's headline guarantee — that each tau slice is
    computed independently — at exactly the level a growing-prefix rollout
    probes, since the prefix (and therefore the batch shape) grows every step.
    Measured on the same weights and input: Conv3d 3.8e-4, Linear 8.7e-8.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.lin = nn.Linear(in_ch, out_ch)

    def forward(self, x):
        return self.lin(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)


class _ChannelMLP(nn.Module):
    """Pointwise channel MLP on (B*T, C, X, Y, Z) with a residual.

    Matches the paper's ``W_c2 * sigma[W_c1 * . + .] + .`` branch tail.
    """

    def __init__(self, channels: int, expansion: int = 1):
        super().__init__()
        hidden = channels * expansion
        self.net = nn.Sequential(
            _Pointwise(channels, hidden),
            nn.GELU(),
            _Pointwise(hidden, channels),
        )

    def forward(self, x):
        return self.net(x) + x


class _HFPExtractor3D(nn.Module):
    """High-frequency residual ``x - trilinear(AvgPool3d(x))`` (§3.1, App. E).

    Replaces the draft's ``_spectral_lowpass``, which was **degenerate in exactly
    the direction a jet wake needs**: at the production grid and
    ``n_modes_global=(32,32,16)`` its mask covered every x and y index, so the
    "high-frequency" residual retained no transverse content at all — only the
    single z-Nyquist bin.  It also cost a full ``rfftn``/``irfftn`` pair per block
    on the hidden state (~870 MB transient at production shape).

    One AvgPool3d plus an upsample is the paper's own construction, cheaper in
    both FLOPs and memory, and removes the defect by construction.
    """

    def __init__(self, pool: int = 4):
        super().__init__()
        self.pool_size = int(pool)
        self.pool = nn.AvgPool3d(kernel_size=self.pool_size, stride=self.pool_size,
                                 count_include_pad=False)

    def forward(self, x_bt):
        X, Y, Z = x_bt.shape[2:]
        if min(X, Y, Z) < self.pool_size:
            raise ValueError(
                f'hfp_pool={self.pool_size} exceeds the smallest spatial extent '
                f'({X}, {Y}, {Z}).  Lower hfp_pool, or the pool has no window to '
                f'average over.')
        smooth = F.interpolate(self.pool(x_bt), size=(X, Y, Z),
                               mode='trilinear', align_corners=False)
        return x_bt - smooth


def _split_patches(x_bt, patch_size):
    """(N, C, X, Y, Z) -> (N*M, C, Px, Py, Pz) over non-overlapping patches."""
    N, C, X, Y, Z = x_bt.shape
    Px, Py, Pz = patch_size
    Mx, My, Mz = X // Px, Y // Py, Z // Pz
    return (x_bt.view(N, C, Mx, Px, My, Py, Mz, Pz)
                .permute(0, 2, 4, 6, 1, 3, 5, 7)
                .reshape(N * Mx * My * Mz, C, Px, Py, Pz)), (Mx, My, Mz)


def _merge_patches(y_patches, N, grid, patch_size, counts):
    """Inverse of :func:`_split_patches`."""
    X, Y, Z = grid
    Px, Py, Pz = patch_size
    Mx, My, Mz = counts
    C = y_patches.shape[1]
    return (y_patches.view(N, Mx, My, Mz, C, Px, Py, Pz)
                     .permute(0, 4, 1, 5, 2, 6, 3, 7)
                     .contiguous()
                     .view(N, C, X, Y, Z))


# ─────────────────────────────────────────────────────────────────────────────
# Block
# ─────────────────────────────────────────────────────────────────────────────


class LogLoBlock(nn.Module):
    """One LOGLO layer: global + local + HFP branches, summed (Eq. 2).

    Operates on the T-folded layout ``(B*T, C, X, Y, Z)``.  ``z_prime`` is the
    recurrent HFP state: it is updated only by a pointwise ``ChannelMLP``, so it
    does **not** transport structure spatially — it re-injects the current
    state's high-frequency texture at each depth so successive low-mode
    convolutions do not smooth it away.
    """

    def __init__(self, channels, n_modes_global, patch_size, n_modes_local,
                 factorization='tucker', rank=0.05,
                 use_local_branch=True, use_hfp_branch=True, branch_sum='mean'):
        super().__init__()
        C = channels
        self.patch_size = tuple(patch_size)
        self.use_local_branch = bool(use_local_branch)
        self.use_hfp_branch = bool(use_hfp_branch)
        if branch_sum not in ('mean', 'sum'):
            raise ValueError(f"branch_sum must be 'mean' or 'sum', got {branch_sum!r}")
        self.branch_sum = branch_sum

        self.global_conv = SpectralConv(
            in_channels=C, out_channels=C, n_modes=tuple(n_modes_global),
            factorization=factorization, rank=rank, implementation='factorized')
        self.global_skip = _Pointwise(C, C)
        self.global_mlp = _ChannelMLP(C)
        # bias=False is mandatory (R3): the package inits the bias to *ones* and
        # the gate output is added, so bias=True injects a constant +1 per
        # channel per branch per block at initialization.
        self.global_gate = SoftGating(C, n_dim=3, bias=False)

        if self.use_local_branch:
            self.local_conv = SpectralConv(
                in_channels=C, out_channels=C, n_modes=tuple(n_modes_local),
                factorization=factorization, rank=rank, implementation='factorized')
            self.local_skip = _Pointwise(C, C)
            self.local_mlp = _ChannelMLP(C)
            self.local_gate = SoftGating(C, n_dim=3, bias=False)

        if self.use_hfp_branch:
            self.hfp_mlp = _ChannelMLP(C)

    def forward(self, z_bt, z_prime_bt, apply_activation=True):
        """(B*T, C, X, Y, Z) x2 -> (z_new, z_prime_new)."""
        y_global = F.gelu(self.global_conv(z_bt) + self.global_skip(z_bt))
        y_global = self.global_mlp(y_global) + self.global_gate(z_bt)

        branches = [y_global]
        if self.use_local_branch:
            patches, counts = _split_patches(z_bt, self.patch_size)
            y_patches = F.gelu(self.local_conv(patches) + self.local_skip(patches))
            y_local = _merge_patches(y_patches, z_bt.shape[0], z_bt.shape[2:],
                                     self.patch_size, counts)
            branches.append(self.local_mlp(y_local) + self.local_gate(z_bt))

        # z_prime is passed through unchanged when the HFP branch is off, so the
        # caller's loop needs no special case.
        y_hfp = self.hfp_mlp(z_prime_bt) if self.use_hfp_branch else z_prime_bt
        if self.use_hfp_branch:
            branches.append(y_hfp)

        z_new = sum(branches)
        if self.branch_sum == 'mean' and len(branches) > 1:
            # Average, not sum.  The caller adds z_new to a residual stream, so an
            # unnormalised sum makes the per-block increment scale with the NUMBER
            # of branches, and that compounds over n_layers: measured output std
            # at init with n_layers=7 is 28.7 for the global branch alone against
            # 657 with all three -- 23x, which is why the three-branch cells
            # started at ~100x the loss and could not be compared with the others
            # at a shared learning rate.  Exactly the identity when only the
            # global branch is active, so single-branch runs are unaffected.
            z_new = z_new / len(branches)
        if apply_activation:
            # The paper skips the non-linearity on the last Fourier layer
            # (arXiv:2504.04260 §2 footnote 1).
            z_new = F.gelu(z_new)
        return z_new, y_hfp


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────


class LogLoTauEta(BaseModel, name="LogLoTauEta"):
    """LOGLO-FNO over (X, Y, Z) with sinusoidal τ/η conditioning.

    Parameters
    ----------
    in_channels, out_channels : int
        Physical channel widths.  Coordinate channels are added internally, so
        these stay 4 and 4 for the hydro fields.
    hidden_channels : int
        Latent width C.
    n_modes_spatial : tuple of int, length 3
        Global-branch modes over (X, Y, Z).  The third entry is *stored* halved
        by the rfft but resolves the same ``|k_eta| <= n // 2`` a 4D FNO does for
        the same entry — see :func:`eta_band_limit` and the module docstring.
    patch_size : tuple of int, length 3
        Local-branch patch (Px, Py, Pz).  Must divide the grid exactly.
    local_branch : {'spectral', 'cno'}
        ``'cno'`` is reserved for the alias-free local convolution spike and is
        not implemented here; it raises rather than silently falling back.
    n_modes_local : tuple of int or None
        Modes kept per patch.  ``None`` (default) means ``patch_size``, i.e.
        every mode in the patch — LOGLO's defining property.  An explicit value
        is an ablation escape hatch, not a fallback.
    n_layers : int
        **Spatial depth only.**  With ``causal=False`` there is no temporal
        receptive field, so the RF-vs-rollout-window constraint that binds
        ``CausalFNO4D`` does not apply here.
    factorization, rank : str | None, float
        Forwarded to ``SpectralConv``.
    tau_max, eta_max : float
        Sinusoidal embedding scales.
    tau_min, dtau, eta_min, deta : float, optional
        Physical grid metadata.  When set, ``forward`` builds the coordinate
        vectors from them if none are passed; without either, it raises rather
        than inventing a grid.
    causal : bool
        ``False`` (default) — no temporal stage at all, T is a pure batch axis.
        ``True`` — a dilated left-padded Conv1d per block, as in ``CausalFNO4D``.
        A *non-causal* temporal conv is never offered: it is the one
        configuration that leaks under teacher-forced autoregression.
    t_kernel_size, dilation_schedule : int, str
        Temporal conv parameters; used only when ``causal=True``.
    use_local_branch, use_hfp_branch : bool
        The two branches LOGLO adds on top of the global spectral convolution.
        Both default True.  Turning both off leaves a pure 3D spatial operator
        with tau/eta conditioning -- which is what the 2x2 of
        ``PLAN_LogLo_CNO.md`` §5a calls "branches off", and what lets all four
        cells of that experiment run inside one class rather than approximating
        cell B with a different model.
    branch_sum : {'mean', 'sum'}
        How the three branches combine before entering the residual stream.
        ``'mean'`` (default) averages them; ``'sum'`` is the paper's Eq. 2 and the
        draft's behaviour.  The sum is a defect at depth: the caller adds the
        result to a residual stream, so an unnormalised sum makes the increment
        scale with the branch count and compound over ``n_layers``.  Measured at
        ``n_layers=7``: output std at init 28.7 with the global branch alone
        against 657 with all three.  The three-branch cells then start ~100x worse
        in loss and cannot be compared with the others at a shared learning rate.
        ``'mean'`` is exactly the identity when only the global branch is active.
        See ``PLAN_LogLo_CNO_deviations.md`` D5.
    use_delta_tau : bool
        Add 2 channels embedding the local Δτ.  A **constructor** kwarg, not a
        forward one: it changes the lift width and therefore the state dict.
        Inert on a uniform τ grid, where Δτ is a constant the lift absorbs.
    hfp_pool : int
        AvgPool3d kernel/stride for the high-frequency extractor.
    hfp_noise_alpha : float
        HF-adaptive input noise during training (Appendix E).  0 disables it.
    use_checkpoint : bool
        Gradient-checkpoint each block, trading recompute for activation memory.
    cno_cfg : dict or None
        Reserved for the ``local_branch='cno'`` spike.
    """

    _version = "0.1.0"

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_modes_spatial: tuple[int, int, int],
        patch_size: tuple[int, int, int] = (16, 16, 8),
        local_branch: str = 'spectral',
        n_modes_local: tuple[int, int, int] | None = None,
        n_layers: int = 7,
        factorization: str = 'tucker',
        rank: float = 0.05,
        tau_max: float = 12.4,
        eta_max: float = 4.0,
        tau_min: float = None,
        dtau: float = None,
        eta_min: float = None,
        deta: float = None,
        causal: bool = False,
        t_kernel_size: int = 2,
        dilation_schedule: str = 'double',
        use_delta_tau: bool = False,
        use_local_branch: bool = True,
        use_hfp_branch: bool = True,
        branch_sum: str = 'mean',
        hfp_pool: int = 4,
        hfp_noise_alpha: float = 0.025,
        use_checkpoint: bool = False,
        cno_cfg: dict = None,
    ):
        super().__init__()
        if local_branch not in ('spectral', 'cno'):
            raise ValueError(f"local_branch must be 'spectral' or 'cno', "
                             f'got {local_branch!r}')
        if local_branch == 'cno':
            raise NotImplementedError(
                "local_branch='cno' is a spike behind gates G5/G6/G7 "
                '(PLAN_LogLo_CNO.md Phase 3) and is not implemented.  Its '
                'alias-free activation is an 8x volume expansion in 3D and may '
                'be memory-infeasible at production resolution, so it must be '
                'measured before it is offered.')

        # tuple() so a YAML list round-trips through _init_kwargs (R7).
        n_modes_spatial = tuple(int(m) for m in n_modes_spatial)
        patch_size = tuple(int(p) for p in patch_size)
        if len(n_modes_spatial) != 3 or len(patch_size) != 3:
            raise ValueError('n_modes_spatial and patch_size must both have '
                             f'length 3; got {n_modes_spatial} and {patch_size}')
        if any(p < 1 for p in patch_size):
            raise ValueError(f'patch_size entries must be >= 1, got {patch_size}')

        # LOGLO's defining property: every mode inside the patch.  n_modes is the
        # TOTAL count centred on DC and SpectralConv halves the last axis itself,
        # so patch_size is exactly "all of them" -- halving here first (as the
        # draft did) halves twice.
        n_modes_local = (patch_size if n_modes_local is None
                         else tuple(int(m) for m in n_modes_local))
        if len(n_modes_local) != 3:
            raise ValueError(f'n_modes_local must have length 3, got {n_modes_local}')

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.n_modes_spatial = n_modes_spatial
        self.patch_size = patch_size
        self.n_modes_local = n_modes_local
        self.n_layers = n_layers
        self.tau_max, self.eta_max = tau_max, eta_max
        self.tau_min, self.dtau = tau_min, dtau
        self.eta_min, self.deta = eta_min, deta
        self.causal = bool(causal)
        self.use_delta_tau = bool(use_delta_tau)
        self.use_local_branch = bool(use_local_branch)
        self.use_hfp_branch = bool(use_hfp_branch)
        self.branch_sum = branch_sum
        self.hfp_noise_alpha = float(hfp_noise_alpha)
        self.use_checkpoint = bool(use_checkpoint)
        self.local_branch = local_branch

        C = hidden_channels
        # 2 tau + 2 eta channels, plus 2 more when a local dtau is embedded.
        n_coord = 4 + 2 * int(self.use_delta_tau)
        self.n_coord_channels = n_coord

        # The extractor is only built when the branch that consumes it exists.
        self.hfp = _HFPExtractor3D(pool=hfp_pool) if self.use_hfp_branch else None
        self.lift = _Pointwise(in_channels + n_coord, C)

        self.blocks = nn.ModuleList([
            LogLoBlock(C, n_modes_spatial, patch_size, n_modes_local,
                       factorization=factorization, rank=rank,
                       use_local_branch=self.use_local_branch,
                       use_hfp_branch=self.use_hfp_branch,
                       branch_sum=branch_sum)
            for _ in range(n_layers)
        ])
        self.tau_biases = nn.ModuleList([TauBias(C) for _ in range(n_layers)])
        self.eta_biases = nn.ModuleList([EtaBias(C) for _ in range(n_layers)])

        self.proj = nn.Sequential(
            _Pointwise(C, C),
            nn.GELU(),
            _Pointwise(C, out_channels),
        )

        # -- optional temporal mixing (default absent, not symmetric-padded) ---
        if self.causal:
            if dilation_schedule == 'double':
                dilations = [2 ** i for i in range(n_layers)]
            elif dilation_schedule == 'constant':
                dilations = [1] * n_layers
            else:
                raise ValueError("dilation_schedule must be 'double' or "
                                 f"'constant', got {dilation_schedule!r}")
            self.t_kernel_size = int(t_kernel_size)
            self.t_dilations = dilations
            self.temporal_convs = nn.ModuleList([
                nn.Conv1d(C, C, kernel_size=t_kernel_size, dilation=d,
                          padding=0, bias=True)
                for d in dilations
            ])
            self.temporal_receptive_field = 1 + sum(
                (t_kernel_size - 1) * d for d in dilations)
        else:
            self.temporal_convs = None
            self.temporal_receptive_field = 1

        #: Highest |k_eta| this configuration resolves.  Recorded rather than
        #: warned about: it equals a 4D FNO's for the same n_modes entry, so
        #: there is nothing to correct for -- see the module docstring.
        self.eta_band_limit = eta_band_limit(self.n_modes_spatial)

    def _check_grid(self, X, Y, Z):
        """Divisibility guard — the draft had none anywhere, and a bad patch size
        surfaced as a raw RuntimeError from ``.view()`` deep inside the block."""
        for name, n, p in zip('XYZ', (X, Y, Z), self.patch_size):
            if n % p != 0:
                raise ValueError(
                    f'grid axis {name}={n} is not divisible by patch_size '
                    f'{self.patch_size} (component {p}).  The local branch '
                    f'splits into non-overlapping patches, so every axis must '
                    f'divide exactly.  Note this must also hold AFTER any '
                    f'downsample.spatial_factor.')

    # -- coordinate channels ----------------------------------------------
    def _coord_channels(self, x, tau, eta):
        """Broadcast the coordinate embeddings to (B, n_coord, X, Y, Z, T).

        ``tau`` may be ``(T,)`` — one grid for the batch — or ``(B, T)``, which is
        what a per-sample window start produces (Tier 2).  eta never moves with
        the window, so it stays ``(Z,)``.
        """
        B, _, X, Y, Z, T = x.shape
        dtype = x.dtype
        tau_emb = sinusoidal_tau_embedding(tau, self.tau_max).to(dtype=dtype)
        eta_emb = sinusoidal_eta_embedding(eta, self.eta_max).to(dtype=dtype)  # (Z,2)

        chans = [to_tau_channel_layout(tau_emb).expand(B, 2, X, Y, Z, T),
                 eta_emb.T.view(1, 2, 1, 1, Z, 1).expand(B, 2, X, Y, Z, T)]
        if self.use_delta_tau:
            # Backward difference along tau, first step repeated.  Inert on a
            # uniform grid (R9): test it with a non-uniform tau vector.
            dtau = torch.diff(tau, dim=-1, prepend=tau[..., :1])
            dtau_emb = sinusoidal_tau_embedding(dtau, self.tau_max).to(dtype=dtype)
            chans.append(to_tau_channel_layout(dtau_emb).expand(B, 2, X, Y, Z, T))
        return torch.cat(chans, dim=1), tau_emb, eta_emb

    def _resolve_grid(self, tau, eta, T, Z, device, dtype):
        if tau is not None and tau.shape[-1] != T:
            raise ValueError(
                f'tau has {tau.shape[-1]} entries but x has {T} tau slices; a '
                f'(T,) or (B, T) grid is required.')
        if eta is not None and eta.shape[-1] != Z:
            raise ValueError(
                f'eta has {eta.shape[-1]} entries but x has {Z} eta slices.')
        if tau is None:
            if self.tau_min is None or self.dtau is None:
                raise ValueError(
                    'LogLoTauEta.forward: no tau grid available.  Pass tau=... '
                    'explicitly, or construct the model with tau_min/dtau so the '
                    'physical grid can be built.')
            tau = make_tau_tensor(self.tau_min, self.dtau, T, device=device, dtype=dtype)
        if eta is None:
            if self.eta_min is None or self.deta is None:
                raise ValueError(
                    'LogLoTauEta.forward: no eta grid available.  Pass eta=... '
                    'explicitly, or construct the model with eta_min/deta so the '
                    'physical grid can be built.')
            eta = make_eta_tensor(self.eta_min, self.deta, Z, device=device, dtype=dtype)
        return tau.to(device=device), eta.to(device=device)

    # -- temporal stage ----------------------------------------------------
    def _temporal(self, z_bt, idx, B, T):
        """Dilated causal Conv1d along T, left-padded only (causal=True)."""
        conv = self.temporal_convs[idx]
        z = _unfold_t(z_bt, B, T)                       # (B, C, X, Y, Z, T)
        Bc, C, X, Y, Z, Tt = z.shape
        y = z.permute(0, 2, 3, 4, 1, 5).reshape(Bc * X * Y * Z, C, Tt)
        pad_left = (self.t_kernel_size - 1) * self.t_dilations[idx]
        y = conv(F.pad(y, (pad_left, 0)))
        z = y.reshape(Bc, X, Y, Z, C, Tt).permute(0, 4, 1, 2, 3, 5)
        return _fold_t(z)[0]

    # -- forward -----------------------------------------------------------
    def forward(self, x, tau=None, eta=None, **kwargs):
        """Forward pass.

        ``**kwargs`` absorbs the extra sample keys the Trainer forwards when it
        calls ``model(**sample)`` (``trainer.py:524``) — ``y`` above all.

        Parameters
        ----------
        x   : (B, C_in, X, Y, Z, T)
        tau : ``(T,)`` physical proper times [fm/c], or ``(B, T)`` when each
              sample carries its own grid — which is what a per-sample window
              start produces (Tier 2 of PLAN_iterative_rollout.md §8 B').  Built
              from ``tau_min``/``dtau`` when None; no silent fallback if those
              were not set either.
        eta : (Z,) spacetime rapidities.  Same rule via ``eta_min``/``deta``.

        Returns
        -------
        (B, C_out, X, Y, Z, T)
        """
        if x.ndim != 6:
            raise ValueError(f'expected (B, C, X, Y, Z, T), got shape {tuple(x.shape)}')
        B, C_in, X, Y, Z, T = x.shape
        if C_in != self.in_channels:
            raise ValueError(f'expected {self.in_channels} input channels, got {C_in}')
        self._check_grid(X, Y, Z)
        tau, eta = self._resolve_grid(tau, eta, T, Z, x.device, x.dtype)

        coords, tau_emb, eta_emb = self._coord_channels(x, tau, eta)

        # -- HF extraction happens BEFORE lifting, on the physical channels ----
        # The coordinate channels are smooth by construction and carry no high
        # frequencies, so they are appended to the residual unfiltered rather
        # than passed through the pool; that keeps the lift weights shared
        # between the two streams, as the paper intends.
        x_bt, _, _ = _fold_t(x)
        x_hf_bt = self.hfp(x_bt) if self.use_hfp_branch else None

        if self.use_hfp_branch and self.training and self.hfp_noise_alpha > 0.0:
            # Appendix E Eq. 11.  Reduce over (C, X, Y, Z) only: the draft also
            # reduced over T, which mixes the statistics of independent samples
            # once T is a batch axis.
            x_hf = _unfold_t(x_hf_bt, B, T)
            mu = x_hf.mean(dim=(1, 2, 3, 4), keepdim=True)
            std = x_hf.std(dim=(1, 2, 3, 4), keepdim=True) + 1e-8
            x = x + mu + self.hfp_noise_alpha * std * torch.randn_like(x)
            x_bt, _, _ = _fold_t(x)
            x_hf_bt = self.hfp(x_bt)

        coords_bt, _, _ = _fold_t(coords)
        z_bt = self.lift(torch.cat([x_bt, coords_bt], dim=1))
        z_prime_bt = (self.lift(torch.cat([x_hf_bt, coords_bt], dim=1))
                      if self.use_hfp_branch else z_bt)

        for i, blk in enumerate(self.blocks):
            if self.use_checkpoint and self.training:
                z_new, z_prime_bt = grad_ckpt(
                    blk, z_bt, z_prime_bt, (i != self.n_layers - 1),
                    use_reentrant=False)
            else:
                z_new, z_prime_bt = blk(z_bt, z_prime_bt,
                                        apply_activation=(i != self.n_layers - 1))
            z_bt = z_bt + z_new                       # outer residual
            if self.causal:
                z_bt = self._temporal(z_bt, i, B, T)
            # Coordinate refresh, so the positional signal does not decay with
            # depth (the FNOTauEta two-part injection pattern).
            z = _unfold_t(z_bt, B, T)
            z = self.eta_biases[i](self.tau_biases[i](z, tau_emb), eta_emb)
            z_bt, _, _ = _fold_t(z)

        return _unfold_t(self.proj(z_bt), B, T)


# ─────────────────────────────────────────────────────────────────────────────
# In-file smoke check (the de-facto convention for this model family)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    torch.manual_seed(0)
    B, C, X, Y, Z, T = 1, 4, 16, 16, 8, 5
    grid = dict(tau_min=0.58, dtau=0.1, eta_min=-5.0, deta=0.3125)

    for causal in (False, True):
        model = LogLoTauEta(
            in_channels=C, out_channels=C, hidden_channels=8,
            n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4),
            n_layers=2, causal=causal, **grid)
        n = sum(p.numel() for p in model.parameters())
        x = torch.randn(B, C, X, Y, Z, T)
        y = model(x)
        assert y.shape == (B, C, X, Y, Z, T), y.shape
        y.sum().backward()
        g = model.lift.lin.weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
        print(f'causal={causal!s:<5} params={n:,}  {tuple(x.shape)} -> '
              f'{tuple(y.shape)}  RF={model.temporal_receptive_field}  '
              f'backward reaches lift: ok')

    # T is a pure batch axis when causal=False: any T runs on one weight set,
    # and slices must be independent.
    model = LogLoTauEta(in_channels=C, out_channels=C, hidden_channels=8,
                        n_modes_spatial=(8, 8, 7), patch_size=(8, 8, 4),
                        n_layers=2, **grid).eval()
    with torch.no_grad():
        x = torch.randn(B, C, X, Y, Z, T)
        full = model(x)
        for k in range(T):
            one = model(x[..., k:k + 1],
                        tau=make_tau_tensor(grid['tau_min'], grid['dtau'], T)[k:k + 1])
            assert torch.allclose(full[..., k:k + 1], one, atol=1e-5), k
    print('Markovian: every tau slice is independent of the others  ok')
    for t in (1, 2, 5, 38):
        with torch.no_grad():
            assert model(torch.randn(B, C, X, Y, Z, t)).shape[-1] == t
    print('T-independence: one weight set runs at T = 1, 2, 5, 38  ok')
