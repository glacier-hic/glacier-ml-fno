"""LOGLO-FNO with τ/η coordinate conditioning (MLX) — a **spatial** 3+1D operator.

MLX transcription of ``external/neuraloperator-4d-2.0.0/neuralop/models/loglo_tau_eta.py``.
See that file for the full argument; the short version:

I/O stays ``(B, C, X, Y, Z, T)`` for collate/loss compatibility, but **T is purely
a batch axis** — folded in at lifting, never mixed, unfolded at projection.  A
joint 4D ``rfftn`` assumes periodicity on τ, which is not periodic, and makes one
set of spectral weights compromise between the early- and late-τ regimes.

``causal=False`` (the default) has **no temporal stage at all**: position k of the
output depends only on position k of the input.  That is the right default for
iterative rollout, and it is leak-proof under autoregressive windowing by
construction.  A *non-causal* temporal conv is the one configuration that leaks,
so it is never offered.  ``causal=True`` restores the dilated left-padded Conv1d
of ``CausalFNO4D``.

One trap this file inherits, and keeps handled
----------------------------------------------
``SpectralConvND.n_modes`` is the *total* mode count centred on DC and the
constructor halves the last axis itself, so ``n_modes_local`` defaults to
``patch_size`` — passing ``patch_size // 2`` halves twice and leaves the local
branch band-limited to roughly what the global branch already covers.

MLX-specific departures from the torch file
-------------------------------------------
* ``use_checkpoint`` maps to ``mlx.nn.utils.checkpoint``, **not** ``mx.checkpoint``:
  the latter differentiates only w.r.t. its callable's inputs, so with a module's
  parameters closure-captured it returns an unchanged loss and exactly zero
  parameter gradients.
* The HFP noise uses ``mx.std(..., ddof=1)``; MLX defaults to ``ddof=0`` where
  torch's ``Tensor.std`` defaults to ``ddof=1``.
* Spectral weights are dense (``SpectralConvND`` has no factorized path).  Tucker
  torch checkpoints still load — ``weight_transfer`` densifies them, which is
  exact — but a fresh MLX model carries more parameters than a ``rank=0.05``
  torch one.
"""

import mlx.core as mx
import mlx.nn as nn

try:                                      # available since MLX 0.29
    from mlx.nn.utils import checkpoint as _nn_checkpoint
except ImportError:                       # pragma: no cover
    _nn_checkpoint = None

from neuralop_mlx.layers.causal_temporal import CausalTemporalConv1d
from neuralop_mlx.layers.embeddings import (
    EtaBias,
    TauBias,
    sinusoidal_eta_embedding,
    sinusoidal_tau_embedding,
    to_tau_channel_layout,
)
from neuralop_mlx.layers.loglo_block import (
    ChannelMLPResidual,
    HFPExtractor3D,
    LogLoBlock,
    Pointwise,
)
from neuralop_mlx.models.causal_fno_4d import make_eta_tensor, make_tau_tensor

__all__ = ["LogLoTauEta", "eta_band_limit", "fold_t", "unfold_t"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def eta_band_limit(n_modes):
    """Highest ``|k|`` a ``SpectralConvND`` retains on an axis asked for ``n`` modes.

    The same on every axis, whether or not the rfft lands on it: a full-FFT axis
    keeps ``n`` signed coefficients spanning ``-n/2 .. n/2-1``, and the rfft axis
    keeps ``n//2+1`` non-negative ones spanning ``0 .. n/2``.  Both are
    ``|k| <= n // 2``.

    Use it to check that a 3D spatial config resolves the same η wavelengths as a
    4D one, instead of comparing stored coefficient counts, which differ by the
    redundant half and say nothing about resolution.
    """
    if not isinstance(n_modes, int):
        n_modes = int(tuple(n_modes)[2])
    return int(n_modes) // 2


def fold_t(x):
    """(B, C, X, Y, Z, T) -> (B*T, C, X, Y, Z).  T becomes a batch axis."""
    B, C, X, Y, Z, T = x.shape
    return x.transpose(0, 5, 1, 2, 3, 4).reshape(B * T, C, X, Y, Z), B, T


def unfold_t(x_bt, B, T):
    """(B*T, C, X, Y, Z) -> (B, C, X, Y, Z, T)."""
    C, X, Y, Z = x_bt.shape[1:]
    return x_bt.reshape(B, T, C, X, Y, Z).transpose(0, 2, 3, 4, 5, 1)


class _ProjHead(nn.Module):
    """``Pointwise -> GELU -> Pointwise`` on (N, C, X, Y, Z).

    ``fc1``/``fc2`` rather than a list, so the mapping to torch's
    ``nn.Sequential`` keys ``proj.0.lin.*`` / ``proj.**2**.lin.*`` (GELU occupies
    index 1) stays explicit.
    """

    def __init__(self, channels: int, out_channels: int):
        super().__init__()
        self.fc1 = Pointwise(channels, channels)
        self.fc2 = Pointwise(channels, out_channels)

    def __call__(self, x):
        return self.fc2(nn.gelu(self.fc1(x)))


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────


class LogLoTauEta(nn.Module):
    """LOGLO-FNO over (X, Y, Z) with sinusoidal τ/η conditioning.

    Parameters
    ----------
    in_channels, out_channels : int
        Physical channel widths.  Coordinate channels are added internally.
    hidden_channels : int
        Latent width C.
    n_modes_spatial : tuple of int, length 3
        Global-branch modes over (X, Y, Z).  The third entry is *stored* halved by
        the rfft but resolves the same ``|k_eta| <= n // 2`` a 4D FNO does for the
        same entry — see :func:`eta_band_limit`.
    patch_size : tuple of int, length 3
        Local-branch patch (Px, Py, Pz).  Must divide the grid exactly.
    local_branch : {'spectral', 'cno'}
        ``'cno'`` is reserved for the alias-free local convolution spike and is
        not implemented; it raises rather than silently falling back.
    n_modes_local : tuple of int or None
        Modes kept per patch.  ``None`` (default) means ``patch_size``, i.e. every
        mode in the patch — LOGLO's defining property.
    n_layers : int
        **Spatial depth only.**  With ``causal=False`` there is no temporal
        receptive field.
    tau_max, eta_max : float
        Sinusoidal embedding scales.
    tau_min, dtau, eta_min, deta : float, optional
        Physical grid metadata.  When set, ``__call__`` builds the coordinate
        vectors from them if none are passed; without either, it raises rather
        than inventing a grid.
    causal : bool
        ``False`` (default) — no temporal stage at all, T is a pure batch axis.
        ``True`` — a dilated left-padded Conv1d per block.
    t_kernel_size, dilation_schedule : int, str
        Temporal conv parameters; used only when ``causal=True``.
    use_local_branch, use_hfp_branch : bool
        The two branches LOGLO adds on top of the global spectral convolution.
        Both default True.  Turning both off leaves a pure 3D spatial operator
        with τ/η conditioning — what ``PLAN_LogLo_CNO.md`` §5a calls "branches
        off", and what lets all four cells of that 2x2 run inside one class.
    branch_sum : {'mean', 'sum'}
        How the branches combine before entering the residual stream.  ``'mean'``
        (default) averages them; ``'sum'`` is the paper's Eq. 2 and this port's
        original behaviour.  The sum is a defect at depth: the caller adds the
        result to a residual stream, so an unnormalised sum makes the increment
        scale with the branch count and compound over ``n_layers``.  Measured at
        ``n_layers=7``: output std at init 28.7 with the global branch alone
        against 657 with all three.  The three-branch cells then start ~100x
        worse in loss and cannot be compared with the others at a shared learning
        rate.  ``'mean'`` is exactly the identity when only the global branch is
        active.  See ``PLAN_LogLo_CNO_deviations.md`` D5.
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
    """

    _version = "0.1.0"

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_modes_spatial,
        patch_size=(16, 16, 8),
        local_branch: str = "spectral",
        n_modes_local=None,
        n_layers: int = 7,
        factorization=None,
        rank: float = 1.0,
        tau_max: float = 12.4,
        eta_max: float = 4.0,
        tau_min: float = None,
        dtau: float = None,
        eta_min: float = None,
        deta: float = None,
        causal: bool = False,
        t_kernel_size: int = 2,
        dilation_schedule: str = "double",
        use_delta_tau: bool = False,
        use_local_branch: bool = True,
        use_hfp_branch: bool = True,
        branch_sum: str = "mean",
        hfp_pool: int = 4,
        hfp_noise_alpha: float = 0.025,
        use_checkpoint: bool = False,
        cno_cfg: dict = None,
        init_std="torch",
    ):
        super().__init__()
        if local_branch not in ("spectral", "cno"):
            raise ValueError(f"local_branch must be 'spectral' or 'cno', "
                             f"got {local_branch!r}")
        if local_branch == "cno":
            raise NotImplementedError(
                "local_branch='cno' is a spike behind gates G5/G6/G7 "
                "(PLAN_LogLo_CNO.md Phase 3) and is not implemented.  Its "
                "alias-free activation is an 8x volume expansion in 3D and may "
                "be memory-infeasible at production resolution, so it must be "
                "measured before it is offered.")
        if factorization not in (None, "dense", "none", "None"):
            raise NotImplementedError(
                f"factorization={factorization!r} is not available in the MLX "
                f"backend: SpectralConvND stores dense complex weights only.  A "
                f"Tucker torch checkpoint still loads (weight_transfer densifies "
                f"it), but a fresh MLX model is dense.  Pass factorization=None.")

        n_modes_spatial = tuple(int(m) for m in n_modes_spatial)
        patch_size = tuple(int(p) for p in patch_size)
        if len(n_modes_spatial) != 3 or len(patch_size) != 3:
            raise ValueError("n_modes_spatial and patch_size must both have "
                             f"length 3; got {n_modes_spatial} and {patch_size}")
        if any(p < 1 for p in patch_size):
            raise ValueError(f"patch_size entries must be >= 1, got {patch_size}")

        # LOGLO's defining property: every mode inside the patch.  n_modes is the
        # TOTAL count centred on DC and SpectralConvND halves the last axis
        # itself, so patch_size is exactly "all of them" -- halving here first
        # halves twice.
        n_modes_local = (patch_size if n_modes_local is None
                         else tuple(int(m) for m in n_modes_local))
        if len(n_modes_local) != 3:
            raise ValueError(f"n_modes_local must have length 3, got {n_modes_local}")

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
        self.hfp = HFPExtractor3D(pool=hfp_pool) if self.use_hfp_branch else None
        self.lift = Pointwise(in_channels + n_coord, C)

        self.blocks = [
            LogLoBlock(C, n_modes_spatial, patch_size, n_modes_local,
                       init_std=init_std,
                       use_local_branch=self.use_local_branch,
                       use_hfp_branch=self.use_hfp_branch,
                       branch_sum=branch_sum)
            for _ in range(n_layers)
        ]
        self.tau_biases = [TauBias(C) for _ in range(n_layers)]
        self.eta_biases = [EtaBias(C) for _ in range(n_layers)]
        self.proj = _ProjHead(C, out_channels)

        # -- optional temporal mixing (default absent, not symmetric-padded) ---
        if self.causal:
            if dilation_schedule == "double":
                dilations = [2 ** i for i in range(n_layers)]
            elif dilation_schedule == "constant":
                dilations = [1] * n_layers
            else:
                raise ValueError("dilation_schedule must be 'double' or "
                                 f"'constant', got {dilation_schedule!r}")
            self.t_kernel_size = int(t_kernel_size)
            self.t_dilations = dilations
            self.temporal_convs = [
                CausalTemporalConv1d(C, t_kernel_size, d) for d in dilations
            ]
            self.temporal_receptive_field = 1 + sum(
                (t_kernel_size - 1) * d for d in dilations)
        else:
            self.temporal_convs = None
            self.temporal_receptive_field = 1

        #: Highest |k_eta| this configuration resolves.
        self.eta_band_limit = eta_band_limit(self.n_modes_spatial)

    # -- guards ------------------------------------------------------------
    def _check_grid(self, X, Y, Z):
        """Divisibility guard — a bad patch size otherwise surfaces as a raw
        reshape error deep inside the block."""
        for name, n, p in zip("XYZ", (X, Y, Z), self.patch_size):
            if n % p != 0:
                raise ValueError(
                    f"grid axis {name}={n} is not divisible by patch_size "
                    f"{self.patch_size} (component {p}).  The local branch "
                    f"splits into non-overlapping patches, so every axis must "
                    f"divide exactly.  Note this must also hold AFTER any "
                    f"downsample.spatial_factor.")

    # -- coordinate channels ----------------------------------------------
    def _coord_channels(self, x, tau, eta):
        """Broadcast the coordinate embeddings to (B, n_coord, X, Y, Z, T).

        ``tau`` may be ``(T,)`` — one grid for the batch — or ``(B, T)``, which is
        what a per-sample window start produces (Tier 2).  eta never moves with
        the window, so it stays ``(Z,)``.
        """
        B, _, X, Y, Z, T = x.shape
        tau_emb = sinusoidal_tau_embedding(tau, self.tau_max)
        eta_emb = sinusoidal_eta_embedding(eta, self.eta_max)       # (Z, 2)

        chans = [
            mx.broadcast_to(to_tau_channel_layout(tau_emb), (B, 2, X, Y, Z, T)),
            mx.broadcast_to(eta_emb.T.reshape(1, 2, 1, 1, Z, 1), (B, 2, X, Y, Z, T)),
        ]
        if self.use_delta_tau:
            # Backward difference along tau, first step repeated (torch's
            # diff(..., prepend=tau[..., :1])).  Inert on a uniform grid.
            dtau = mx.concatenate(
                [mx.zeros_like(tau[..., :1]), tau[..., 1:] - tau[..., :-1]], axis=-1)
            dtau_emb = sinusoidal_tau_embedding(dtau, self.tau_max)
            chans.append(mx.broadcast_to(to_tau_channel_layout(dtau_emb),
                                         (B, 2, X, Y, Z, T)))
        return mx.concatenate(chans, axis=1), tau_emb, eta_emb

    def _resolve_grid(self, tau, eta, T, Z):
        if tau is not None and tau.shape[-1] != T:
            raise ValueError(
                f"tau has {tau.shape[-1]} entries but x has {T} tau slices; a "
                f"(T,) or (B, T) grid is required.")
        if eta is not None and eta.shape[-1] != Z:
            raise ValueError(
                f"eta has {eta.shape[-1]} entries but x has {Z} eta slices.")
        if tau is None:
            if self.tau_min is None or self.dtau is None:
                raise ValueError(
                    "LogLoTauEta: no tau grid available.  Pass tau=... "
                    "explicitly, or construct the model with tau_min/dtau so the "
                    "physical grid can be built.")
            tau = make_tau_tensor(self.tau_min, self.dtau, T)
        if eta is None:
            if self.eta_min is None or self.deta is None:
                raise ValueError(
                    "LogLoTauEta: no eta grid available.  Pass eta=... "
                    "explicitly, or construct the model with eta_min/deta so the "
                    "physical grid can be built.")
            eta = make_eta_tensor(self.eta_min, self.deta, Z)
        return tau, eta

    # -- temporal stage ----------------------------------------------------
    def _temporal(self, z_bt, idx, B, T):
        """Dilated causal Conv1d along T, left-padded only (causal=True)."""
        z = unfold_t(z_bt, B, T)                        # (B, C, X, Y, Z, T)
        z = self.temporal_convs[idx](z)
        return fold_t(z)[0]

    # -- forward -----------------------------------------------------------
    def __call__(self, x, tau=None, eta=None, **kwargs):
        """Forward pass.

        ``**kwargs`` absorbs the extra sample keys a trainer forwards when it
        calls ``model(**sample)`` — ``y`` above all.

        Parameters
        ----------
        x   : (B, C_in, X, Y, Z, T)
        tau : ``(T,)`` physical proper times [fm/c], or ``(B, T)`` when each
              sample carries its own grid.  Built from ``tau_min``/``dtau`` when
              None; no silent fallback if those were not set either.
        eta : (Z,) spacetime rapidities.  Same rule via ``eta_min``/``deta``.

        Returns
        -------
        (B, C_out, X, Y, Z, T)
        """
        if x.ndim != 6:
            raise ValueError(f"expected (B, C, X, Y, Z, T), got shape {tuple(x.shape)}")
        B, C_in, X, Y, Z, T = x.shape
        if C_in != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {C_in}")
        self._check_grid(X, Y, Z)
        tau, eta = self._resolve_grid(tau, eta, T, Z)

        coords, tau_emb, eta_emb = self._coord_channels(x, tau, eta)

        # -- HF extraction happens BEFORE lifting, on the physical channels ----
        # The coordinate channels are smooth by construction and carry no high
        # frequencies, so they are appended to the residual unfiltered rather
        # than passed through the pool; that keeps the lift weights shared
        # between the two streams, as the paper intends.
        x_bt, _, _ = fold_t(x)
        x_hf_bt = self.hfp(x_bt) if self.use_hfp_branch else None

        if self.use_hfp_branch and self.training and self.hfp_noise_alpha > 0.0:
            # Appendix E Eq. 11.  Reduce over (C, X, Y, Z) only: reducing over T
            # as well would mix the statistics of independent samples once T is a
            # batch axis.  ddof=1 matches torch's Tensor.std default.
            x_hf = unfold_t(x_hf_bt, B, T)
            mu = mx.mean(x_hf, axis=(1, 2, 3, 4), keepdims=True)
            std = mx.std(x_hf, axis=(1, 2, 3, 4), keepdims=True, ddof=1) + 1e-8
            x = x + mu + self.hfp_noise_alpha * std * mx.random.normal(x.shape)
            x_bt, _, _ = fold_t(x)
            x_hf_bt = self.hfp(x_bt)

        coords_bt, _, _ = fold_t(coords)
        z_bt = self.lift(mx.concatenate([x_bt, coords_bt], axis=1))
        z_prime_bt = (self.lift(mx.concatenate([x_hf_bt, coords_bt], axis=1))
                      if self.use_hfp_branch else z_bt)

        for i, blk in enumerate(self.blocks):
            apply_act = (i != self.n_layers - 1)
            if self.use_checkpoint and self.training:
                if _nn_checkpoint is None:      # pragma: no cover
                    raise RuntimeError(
                        "use_checkpoint=True requires mlx.nn.utils.checkpoint "
                        "(MLX >= 0.29). Note mx.checkpoint is NOT a substitute: "
                        "it returns zero parameter gradients.")
                z_new, z_prime_bt = _nn_checkpoint(blk)(z_bt, z_prime_bt, apply_act)
            else:
                z_new, z_prime_bt = blk(z_bt, z_prime_bt, apply_activation=apply_act)
            z_bt = z_bt + z_new                       # outer residual
            if self.causal:
                z_bt = self._temporal(z_bt, i, B, T)
            # Coordinate refresh, so the positional signal does not decay with
            # depth (the FNOTauEta two-part injection pattern).
            z = unfold_t(z_bt, B, T)
            z = self.eta_biases[i](self.tau_biases[i](z, tau_emb), eta_emb)
            z_bt, _, _ = fold_t(z)

        return unfold_t(self.proj(z_bt), B, T)
