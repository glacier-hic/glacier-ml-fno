"""causal_fno_4d (MLX) — 4D FNO with a structurally causal time axis.

MLX transcription of ``external/neuraloperator-4d-2.0.0/neuralop/models/causal_fno_4d.py``.
See that file for the full design notes; the physics argument in one paragraph:

The standard FNO applies a single FFT-based spectral convolution jointly over all
four axes (X, Y, Z, T).  That assumes periodicity and a two-sided receptive field
along T, neither of which fits an initial-value problem like viscous relativistic
hydrodynamics.  This module replaces the joint 4D spectral convolution with a 3D
spectral convolution over (X, Y, Z) applied at each τ independently, plus an
explicit dilated causal Conv1d along T at each spatial point.  With K=2 and a
doubling dilation schedule, L layers give a causal receptive field of 2^L τ-steps.

Tensor layout throughout: ``(B, C, X, Y, Z, T)``.

Two classes are provided:

  CausalFNO4D        — base model (no coordinate embeddings).
  CausalFNO4DTauEta  — adds sinusoidal τ/η positional embeddings using the same
                       two-part injection as FNOTauEta: 4 sinusoidal input
                       channels + per-block TauBias/EtaBias.

Porting notes
-------------
* ``SpectralConv`` becomes :class:`neuralop_mlx.layers.spectral_convolution.SpectralConvND`,
  which is **dense only**.  Tucker-factorized torch checkpoints are densified at
  load time by ``weight_transfer._get_complex_weight``; a freshly constructed MLX
  model therefore has more parameters than its ``rank=0.05`` torch counterpart.
* The torch ``nn.Conv3d(kernel_size=1)`` spatial skip becomes an ``nn.Linear``
  applied pointwise.  It is the same map, avoids two 5D transposes per block, and
  sidesteps the batch-shape kernel-selection instability recorded in
  ``PLAN_LogLo_CNO_deviations.md`` D2.
* Submodules are **never** stored under a leading-underscore attribute name:
  ``mlx.nn.Module.parameters()`` silently omits those, which would leave the trunk
  untrainable and absent from checkpoints.
"""

import math

import mlx.core as mx
import mlx.nn as nn

from neuralop_mlx.layers.causal_temporal import CausalTemporalConv1d
from neuralop_mlx.layers.channel_mlp import ChannelMLP
from neuralop_mlx.layers.embeddings import (
    EtaBias,
    TauBias,
    sinusoidal_eta_embedding,
    sinusoidal_tau_embedding,
    to_tau_channel_layout,
)
from neuralop_mlx.layers.spectral_convolution import SpectralConvND

__all__ = [
    "CausalFNO4D",
    "CausalFNO4DTauEta",
    "CausalTimeFNOBlock",
    "make_tau_tensor",
    "make_eta_tensor",
    "verify_causality",
]


# ─────────────────────────────────────────────────────────────────────────────
# Helper: coordinate tensors from NormFn3d grid metadata
# ─────────────────────────────────────────────────────────────────────────────


def make_tau_tensor(tau_min: float, dtau: float, n_tau: int,
                    dtype=mx.float32) -> mx.array:
    """Physical τ values ``(n_tau,)`` matching NormFn3d grid metadata."""
    return mx.arange(n_tau, dtype=dtype) * dtau + tau_min


def make_eta_tensor(eta_min: float, deta: float, n_eta: int,
                    dtype=mx.float32) -> mx.array:
    """Physical η values ``(n_eta,)`` matching NormFn3d grid metadata."""
    return mx.arange(n_eta, dtype=dtype) * deta + eta_min


# ─────────────────────────────────────────────────────────────────────────────
# Pointwise channel MLP (lift / projection)
# ─────────────────────────────────────────────────────────────────────────────


# The torch model defines its own ``_ChannelMLP``; the existing MLX
# ``neuralop_mlx.layers.ChannelMLP`` is the same map and already has a weight-transfer
# helper, so it is reused rather than duplicated:
#
#   torch _ChannelMLP(i, o, n_hidden=0)  ==  ChannelMLP(i, o, n_layers=1)
#   torch _ChannelMLP(i, o, n_hidden=1)  ==  ChannelMLP(i, o, hidden_channels=i, n_layers=2)
#
# Its __call__ flattens the spatial axes before the Linear stack, so a 6-D
# (B, C, X, Y, Z, T) input is handled without a special case.


# ─────────────────────────────────────────────────────────────────────────────
# Causal FNO block
# ─────────────────────────────────────────────────────────────────────────────


class CausalTimeFNOBlock(nn.Module):
    """One FNO block with a global spatial and a causal temporal receptive field.

    Parameters
    ----------
    in_channels, out_channels : int
        Channel widths.
    n_modes_spatial : tuple of int, length 3
        (m_x, m_y, m_z) — spectral modes for the 3D spatial FFT.
    t_kernel_size : int
        Kernel size of the causal temporal convolution (K).
    t_dilation : int
        Dilation of the causal temporal convolution (d).  The temporal receptive
        field of this single block is ``1 + (K-1)·d`` timesteps.

    Input / output shape: ``(B, C, X, Y, Z, T)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_modes_spatial,
        t_kernel_size: int = 2,
        t_dilation: int = 1,
        init_std="torch",
    ):
        super().__init__()
        n_modes_spatial = tuple(int(m) for m in n_modes_spatial)
        if len(n_modes_spatial) != 3:
            raise ValueError(
                f"n_modes_spatial must be a 3-tuple (m_x, m_y, m_z); "
                f"got {n_modes_spatial!r}.  The temporal axis is handled "
                f"by a Conv1d, not by a spectral mode."
            )
        self.t_kernel_size = int(t_kernel_size)
        self.t_dilation = int(t_dilation)

        # 3D spectral convolution applied per-timestep.
        self.spatial_conv = SpectralConvND(in_channels, out_channels,
                                           list(n_modes_spatial),
                                           init_std=init_std)
        # Standard FNO linear "W" skip in physical space (torch: Conv3d k=1).
        self.spatial_skip = nn.Linear(in_channels, out_channels)
        # Causal 1D temporal convolution applied per-spatial-point.
        self.temporal = CausalTemporalConv1d(out_channels, t_kernel_size, t_dilation)

    def __call__(self, x: mx.array) -> mx.array:
        B, _, X, Y, Z, T = x.shape

        # ── 1. Spatial spectral convolution at every τ ───────────────────────
        # (B, C, X, Y, Z, T) -> (B*T, C, X, Y, Z)
        x_s = x.transpose(0, 5, 1, 2, 3, 4).reshape(B * T, -1, X, Y, Z)
        skip = self.spatial_skip(x_s.transpose(0, 2, 3, 4, 1)).transpose(0, 4, 1, 2, 3)
        y_s = self.spatial_conv(x_s) + skip
        y_s = nn.gelu(y_s)
        C_out = y_s.shape[1]
        # (B*T, C', X, Y, Z) -> (B, C', X, Y, Z, T)
        y_s = y_s.reshape(B, T, C_out, X, Y, Z).transpose(0, 2, 3, 4, 5, 1)

        # ── 2. Causal 1D temporal convolution at every spatial point ─────────
        # No activation here — GELU lives at the start of the next block's
        # spatial stage (pre-activation residual pattern).
        return self.temporal(y_s)


# ─────────────────────────────────────────────────────────────────────────────
# Full model — base (no coordinate embeddings)
# ─────────────────────────────────────────────────────────────────────────────


class CausalFNO4D(nn.Module):
    """4D Fourier Neural Operator with a structurally causal time axis.

    Parameters
    ----------
    in_channels, out_channels : int
        Channel widths of the model input / output.
    hidden_channels : int
        Width of the latent representation between lift and projection.
    n_modes_spatial : tuple of int, length 3
        Spectral modes along (X, Y, Z) in every block.
    n_layers : int
        Number of CausalTimeFNOBlocks.  With K=2 and ``dilation_schedule="double"``
        the temporal receptive field is ``2**n_layers``.
    t_kernel_size : int
        Kernel size of the causal temporal convolution in every block (K).
    dilation_schedule : str
        ``"double"``   — dilations 1, 2, 4, …, 2^(n_layers-1).  RF = 2^n_layers.
        ``"constant"`` — all dilations = 1.  RF = n_layers·(K-1) + 1.

    Notes
    -----
    ``factorization`` and ``rank`` are accepted for signature compatibility with
    the torch model and with YAML configs written for it, but the MLX
    ``SpectralConvND`` is dense-only, so anything other than ``None``/``"dense"``
    raises rather than silently ignoring the request.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_modes_spatial,
        n_layers: int = 7,
        t_kernel_size: int = 2,
        dilation_schedule: str = "double",
        factorization=None,
        rank: float = 1.0,
        init_std="torch",
    ):
        super().__init__()
        _reject_factorization(factorization)

        if dilation_schedule == "double":
            dilations = [2 ** layer for layer in range(n_layers)]
        elif dilation_schedule == "constant":
            dilations = [1] * n_layers
        else:
            raise ValueError(
                f"dilation_schedule must be 'double' or 'constant', "
                f"got {dilation_schedule!r}"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.n_modes_spatial = tuple(int(m) for m in n_modes_spatial)
        self.n_layers = n_layers
        self.t_kernel_size = int(t_kernel_size)
        self.dilation_schedule = dilation_schedule
        self.dilations = dilations

        # torch _ChannelMLP(in, hidden)            -> one Linear, no activation
        self.lift = ChannelMLP(in_channels, hidden_channels, n_layers=1)
        # torch _ChannelMLP(hidden, out, n_hidden=1) -> Linear, GELU, Linear
        self.proj = ChannelMLP(hidden_channels, out_channels,
                               hidden_channels=hidden_channels, n_layers=2)
        self.blocks = [
            CausalTimeFNOBlock(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                n_modes_spatial=self.n_modes_spatial,
                t_kernel_size=t_kernel_size,
                t_dilation=d,
                init_std=init_std,
            )
            for d in dilations
        ]

        self.temporal_receptive_field = 1 + sum(
            (t_kernel_size - 1) * d for d in dilations
        )

    def __call__(self, x: mx.array, **kwargs) -> mx.array:
        """``(B, C_in, X, Y, Z, T) -> (B, C_out, X, Y, Z, T)``.

        ``**kwargs`` absorbs the extra sample keys the Trainer forwards when it
        calls ``model(**sample)`` — ``y`` above all.  Without it every batch
        raises ``TypeError`` before a single training step completes.
        """
        x = self.lift(x)
        for blk in self.blocks:
            x = blk(x) + x          # outer residual
        return self.proj(x)


# ─────────────────────────────────────────────────────────────────────────────
# Full model — with τ/η positional embeddings
# ─────────────────────────────────────────────────────────────────────────────


class CausalFNO4DTauEta(nn.Module):
    """CausalFNO4D extended with sinusoidal τ/η positional embeddings.

    Follows the same two-part injection pattern as FNOTauEta:

      1. INPUT CONCATENATION: 4 sinusoidal channels (2 τ + 2 η) are appended to
         the physical input before the lifting MLP.
      2. PER-BLOCK ADDITIVE BIAS: a small ``Linear(2→C)`` refreshes the positional
         signal after every block, preventing it from decaying with depth.

    Parameters
    ----------
    in_channels, out_channels : int
        Physical channel widths (τ/η channels are added internally).
    hidden_channels : int
        FNO hidden width.
    n_modes_spatial : tuple of int, length 3
        Spectral modes along (X, Y, Z).
    n_layers, t_kernel_size, dilation_schedule
        See :class:`CausalFNO4D`.
    tau_max, eta_max : float
        Sinusoidal embedding normalisation scales.
    tau_min, dtau, eta_min, deta : float, optional
        Physical grid metadata.  When set, ``__call__`` builds the coordinate
        vectors from them if none are passed; without either it raises rather
        than inventing a grid.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_modes_spatial,
        n_layers: int = 7,
        t_kernel_size: int = 2,
        dilation_schedule: str = "double",
        factorization=None,
        rank: float = 1.0,
        tau_max: float = 12.4,
        eta_max: float = 4.0,
        tau_min: float = None,
        dtau: float = None,
        eta_min: float = None,
        deta: float = None,
        init_std="torch",
    ):
        super().__init__()
        _reject_factorization(factorization)

        self.tau_max = tau_max
        self.eta_max = eta_max
        self.tau_min = tau_min
        self.dtau = dtau
        self.eta_min = eta_min
        self.deta = deta
        self.n_layers = n_layers
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels

        # NOTE: `self.model`, never `self._model` — mlx.nn.Module.parameters()
        # omits underscore-prefixed attributes, which would make the whole trunk
        # untrainable and absent from checkpoints.
        self.model = CausalFNO4D(
            in_channels=in_channels + 4,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
            n_modes_spatial=n_modes_spatial,
            n_layers=n_layers,
            t_kernel_size=t_kernel_size,
            dilation_schedule=dilation_schedule,
            init_std=init_std,
        )

        self.tau_biases = [TauBias(hidden_channels) for _ in range(n_layers)]
        self.eta_biases = [EtaBias(hidden_channels) for _ in range(n_layers)]

    @property
    def n_modes_spatial(self):
        return self.model.n_modes_spatial

    @property
    def temporal_receptive_field(self) -> int:
        return self.model.temporal_receptive_field

    def __call__(self, x: mx.array, tau: mx.array = None, eta: mx.array = None,
                 **kwargs) -> mx.array:
        """Forward pass.

        Parameters
        ----------
        x   : (B, C_in, X, Y, Z, T)
        tau : (T,) physical proper-time values [fm/c], or (B, T) when each sample
              carries its own grid (a per-sample window start).  When None, the
              physical grid is built from the stored tau_min/dtau; if those were
              not set at construction a ValueError is raised (no silent fallback).
        eta : (Z,) spacetime-rapidity values.  Built from eta_min/deta when None,
              with the same error if unavailable.

        Returns
        -------
        (B, C_out, X, Y, Z, T)
        """
        B, C_in, X, Y, Z, T = x.shape

        if tau is None:
            if self.tau_min is None or self.dtau is None:
                raise ValueError(
                    "CausalFNO4DTauEta: no tau grid available. Pass tau=... "
                    "explicitly, or construct the model with tau_min/dtau so the "
                    "physical grid can be built."
                )
            tau = make_tau_tensor(self.tau_min, self.dtau, T)
        if eta is None:
            if self.eta_min is None or self.deta is None:
                raise ValueError(
                    "CausalFNO4DTauEta: no eta grid available. Pass eta=... "
                    "explicitly, or construct the model with eta_min/deta so the "
                    "physical grid can be built."
                )
            eta = make_eta_tensor(self.eta_min, self.deta, Z)

        if tau.shape[-1] != T:
            raise ValueError(
                f"tau has {tau.shape[-1]} entries but x has {T} tau slices; a "
                f"(T,) or (B, T) grid is required.")

        tau_emb = sinusoidal_tau_embedding(tau, self.tau_max)   # (T,2) or (B,T,2)
        eta_emb = sinusoidal_eta_embedding(eta, self.eta_max)   # (Z, 2)

        tau_ch = mx.broadcast_to(to_tau_channel_layout(tau_emb), (B, 2, X, Y, Z, T))
        eta_ch = mx.broadcast_to(eta_emb.T.reshape(1, 2, 1, 1, Z, 1),
                                 (B, 2, X, Y, Z, T))
        x_aug = mx.concatenate([x, tau_ch, eta_ch], axis=1)     # (B, C_in+4, …)

        # Replicate CausalFNO4D.__call__ with per-block τ/η bias injection.
        x_aug = self.model.lift(x_aug)
        for i, blk in enumerate(self.model.blocks):
            x_aug = blk(x_aug) + x_aug          # outer residual
            x_aug = self.tau_biases[i](x_aug, tau_emb)
            x_aug = self.eta_biases[i](x_aug, eta_emb)
        return self.model.proj(x_aug)


# ─────────────────────────────────────────────────────────────────────────────
# Shared guards
# ─────────────────────────────────────────────────────────────────────────────


def _reject_factorization(factorization):
    """The MLX SpectralConvND is dense-only; say so rather than ignoring it."""
    if factorization not in (None, "dense", "none", "None"):
        raise NotImplementedError(
            f"factorization={factorization!r} is not available in the MLX "
            f"backend: neuralop_mlx.layers.SpectralConvND stores dense complex "
            f"weights only.  A Tucker-factorized torch checkpoint still loads — "
            f"weight_transfer densifies it — but a fresh MLX model is dense and "
            f"therefore larger.  Pass factorization=None."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Causality verification utility
# ─────────────────────────────────────────────────────────────────────────────


def verify_causality(
    model,
    shape=(1, 4, 8, 8, 8, 32),
    perturbation_step: int = None,
    tol: float = 1e-6,
    verbose: bool = True,
) -> bool:
    """Confirm that the model's output at τ is unaffected by input changes at τ' > τ.

    Because causality is enforced by left-only padding in Conv1d, the violation
    should be at machine precision, not merely small.  This is the empirical
    guard against an ``mx.pad`` width list written in the wrong order, which
    would produce an anti-causal model that still trains happily.

    Returns
    -------
    bool : True if causal, False otherwise.
    """
    model.train(False)
    B, C, X, Y, Z, T = shape
    if perturbation_step is None:
        perturbation_step = T // 2

    x = mx.random.normal((B, C, X, Y, Z, T))
    y_baseline = model(x)

    bump = mx.zeros((B, C, X, Y, Z, T))
    bump = bump.at[..., perturbation_step].add(mx.ones((B, C, X, Y, Z)))
    y_perturbed = model(x + bump)

    diff = mx.mean(mx.abs(y_perturbed - y_baseline), axis=(0, 1, 2, 3, 4))  # (T,)
    mx.eval(diff)
    max_before = (float(mx.max(diff[:perturbation_step]))
                  if perturbation_step > 0 else 0.0)
    max_after = float(mx.max(diff[perturbation_step:]))
    is_causal = max_before <= tol

    if verbose:
        print(f"Causality check  (perturbed input at τ = {perturbation_step}/{T})")
        print(f"  max |Δy| at τ <  {perturbation_step}: {max_before:.3e}   "
              f"(must be 0 within {tol:.0e})")
        print(f"  max |Δy| at τ >= {perturbation_step}: {max_after:.3e}   "
              f"(should be > 0)")
        print(f"  -> causal: {is_causal}")
    return is_causal
