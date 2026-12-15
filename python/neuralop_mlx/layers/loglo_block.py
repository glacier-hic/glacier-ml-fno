"""LOGLO block primitives (MLX) — global + local + HFP spatial branches.

MLX transcription of the helper classes in
``external/neuraloperator-4d-2.0.0/neuralop/models/loglo_tau_eta.py`` (arXiv:2504.04260
Eq. 2).  Kept in ``layers/`` rather than inlined in the model so the layer-level
parity tests can run on their own.

Three branches per block, summed:

  * **global** — a truncated-mode 3D ``SpectralConvND`` over (X, Y, Z).
  * **local**  — a ``SpectralConvND`` on non-overlapping spatial patches keeping
    *every* mode within each patch.  This is what LOGLO is for: the transverse
    high-k structure the global truncation discards.
  * **HFP**    — a high-frequency residual ``x - trilinear(AvgPool3d(x))``
    carried as a recurrent state and refreshed by a pointwise MLP at each depth.

Naming matters here.  ``ChannelMLPResidual`` stores its two stages as ``fc1`` and
``fc2`` rather than a list, because the torch original is an
``nn.Sequential(_Pointwise, GELU, _Pointwise)`` whose state-dict keys are
``net.0.lin.*`` and ``net.**2**.lin.*`` — GELU occupies index 1.  A list here
would give ``net.0``/``net.1`` and the off-by-one would silently copy the first
Pointwise into both slots.
"""

import mlx.core as mx
import mlx.nn as nn

from neuralop_mlx.layers.skip_connections import SoftGating
from neuralop_mlx.layers.spectral_convolution import SpectralConvND

__all__ = [
    "Pointwise",
    "ChannelMLPResidual",
    "HFPExtractor3D",
    "LogLoBlock",
    "split_patches",
    "merge_patches",
]


class Pointwise(nn.Module):
    """Channel-mixing ``nn.Linear`` on ``(N, C, X, Y, Z)``, i.e. a 1x1x1 convolution.

    Written as a Linear over the channel axis rather than ``Conv3d(k=1)`` — the
    choice torch makes too, and for a reason that carries over: a 1x1 conv has
    its algorithm selected per *batch shape*, so with T folded into the batch axis
    the same weights applied to (1, C, X, Y, Z) and (9, C, X, Y, Z) disagree at a
    level a growing-prefix rollout probes.  See ``PLAN_LogLo_CNO_deviations.md``
    D2.  MLX convolutions are also channels-last, so a Conv3d would need the same
    transpose plus a weight reshape, for nothing.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.lin = nn.Linear(in_ch, out_ch)

    def __call__(self, x: mx.array) -> mx.array:
        return self.lin(x.transpose(0, 2, 3, 4, 1)).transpose(0, 4, 1, 2, 3)


class ChannelMLPResidual(nn.Module):
    """Pointwise channel MLP on ``(N, C, X, Y, Z)`` with a residual.

    Matches the paper's ``W_c2 * sigma[W_c1 * . + .] + .`` branch tail, and the
    torch ``_ChannelMLP``.  ``fc1``/``fc2`` map to torch's ``net.0``/``net.2``.
    """

    def __init__(self, channels: int, expansion: int = 1):
        super().__init__()
        hidden = channels * expansion
        self.fc1 = Pointwise(channels, hidden)
        self.fc2 = Pointwise(hidden, channels)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x))) + x


class HFPExtractor3D(nn.Module):
    """High-frequency residual ``x - trilinear(AvgPool3d(x))`` (§3.1, App. E).

    The paper's own construction, and cheaper in both FLOPs and memory than a
    spectral low-pass — which the torch draft used and which was degenerate in
    exactly the direction a jet wake needs.

    MLX notes: ``nn.AvgPool3d`` and ``nn.Upsample`` are channels-last, hence the
    transposes; and ``nn.Upsample`` takes a *scale factor* rather than a target
    size, so the per-axis scale is computed from the pooled shape.  Verified
    identical to torch's ``F.interpolate(..., mode='trilinear',
    align_corners=False)`` on both divisible and non-divisible grids.
    ``count_include_pad`` has no MLX equivalent but is irrelevant: torch pools
    with ``padding=0``, where the flag does nothing.
    """

    def __init__(self, pool: int = 4):
        super().__init__()
        self.pool_size = int(pool)
        self.pool = nn.AvgPool3d(kernel_size=self.pool_size, stride=self.pool_size)

    def __call__(self, x_bt: mx.array) -> mx.array:
        X, Y, Z = x_bt.shape[2:]
        if min(X, Y, Z) < self.pool_size:
            raise ValueError(
                f"hfp_pool={self.pool_size} exceeds the smallest spatial extent "
                f"({X}, {Y}, {Z}).  Lower hfp_pool, or the pool has no window to "
                f"average over.")
        xc = x_bt.transpose(0, 2, 3, 4, 1)              # (N, X, Y, Z, C)
        pooled = self.pool(xc)
        scale = (X / pooled.shape[1], Y / pooled.shape[2], Z / pooled.shape[3])
        smooth = nn.Upsample(scale_factor=scale, mode="linear",
                             align_corners=False)(pooled)
        if tuple(smooth.shape[1:4]) != (X, Y, Z):
            # Float scale factors reproduce the target size in every case swept,
            # but fail loudly rather than surfacing as a broadcast error later.
            raise RuntimeError(
                f"HFP upsample produced {tuple(smooth.shape[1:4])}, expected "
                f"{(X, Y, Z)} (pool={self.pool_size}).")
        return x_bt - smooth.transpose(0, 4, 1, 2, 3)


def split_patches(x_bt: mx.array, patch_size):
    """(N, C, X, Y, Z) -> (N*M, C, Px, Py, Pz) over non-overlapping patches."""
    N, C, X, Y, Z = x_bt.shape
    Px, Py, Pz = patch_size
    Mx, My, Mz = X // Px, Y // Py, Z // Pz
    out = (x_bt.reshape(N, C, Mx, Px, My, Py, Mz, Pz)
                .transpose(0, 2, 4, 6, 1, 3, 5, 7)
                .reshape(N * Mx * My * Mz, C, Px, Py, Pz))
    return out, (Mx, My, Mz)


def merge_patches(y_patches: mx.array, N: int, grid, patch_size, counts):
    """Inverse of :func:`split_patches`."""
    X, Y, Z = grid
    Px, Py, Pz = patch_size
    Mx, My, Mz = counts
    C = y_patches.shape[1]
    return (y_patches.reshape(N, Mx, My, Mz, C, Px, Py, Pz)
                     .transpose(0, 4, 1, 5, 2, 6, 3, 7)
                     .reshape(N, C, X, Y, Z))


class LogLoBlock(nn.Module):
    """One LOGLO layer: global + local + HFP branches, summed (Eq. 2).

    Operates on the T-folded layout ``(B*T, C, X, Y, Z)``.  ``z_prime`` is the
    recurrent HFP state: it is updated only by a pointwise MLP, so it does **not**
    transport structure spatially — it re-injects the current state's
    high-frequency texture at each depth so successive low-mode convolutions do
    not smooth it away.

    Parameters
    ----------
    use_local_branch, use_hfp_branch : bool
        The two branches LOGLO adds on top of the global spectral convolution.
        Turning both off leaves a pure 3D spatial operator, which is what the 2x2
        of ``PLAN_LogLo_CNO.md`` §5a calls "branches off".  A disabled branch
        builds no submodules at all, so it costs no parameters.
    branch_sum : {'mean', 'sum'}
        How the active branches combine before entering the residual stream.
        ``'mean'`` (default) averages them; ``'sum'`` reproduces the paper's
        Eq. 2.  See ``PLAN_LogLo_CNO_deviations.md`` D5 — the sum is a defect at
        depth, not a faithful detail worth keeping as the default.
    """

    def __init__(self, channels, n_modes_global, patch_size, n_modes_local,
                 init_std="torch", use_local_branch=True, use_hfp_branch=True,
                 branch_sum="mean"):
        super().__init__()
        C = channels
        self.patch_size = tuple(int(p) for p in patch_size)
        self.use_local_branch = bool(use_local_branch)
        self.use_hfp_branch = bool(use_hfp_branch)
        if branch_sum not in ("mean", "sum"):
            raise ValueError(
                f"branch_sum must be 'mean' or 'sum', got {branch_sum!r}")
        self.branch_sum = branch_sum

        self.global_conv = SpectralConvND(C, C, [int(m) for m in n_modes_global],
                                          init_std=init_std)
        self.global_skip = Pointwise(C, C)
        self.global_mlp = ChannelMLPResidual(C)
        # bias=False is mandatory (R3): the package inits the bias to *ones* and
        # the gate output is added, so bias=True injects a constant +1 per
        # channel per branch per block at initialization.
        self.global_gate = SoftGating(C, n_dim=3, bias=False)

        if self.use_local_branch:
            self.local_conv = SpectralConvND(
                C, C, [int(m) for m in n_modes_local], init_std=init_std)
            self.local_skip = Pointwise(C, C)
            self.local_mlp = ChannelMLPResidual(C)
            self.local_gate = SoftGating(C, n_dim=3, bias=False)

        if self.use_hfp_branch:
            self.hfp_mlp = ChannelMLPResidual(C)

    def __call__(self, z_bt, z_prime_bt, apply_activation=True):
        """(B*T, C, X, Y, Z) x2 -> (z_new, z_prime_new)."""
        y_global = nn.gelu(self.global_conv(z_bt) + self.global_skip(z_bt))
        y_global = self.global_mlp(y_global) + self.global_gate(z_bt)

        branches = [y_global]
        if self.use_local_branch:
            patches, counts = split_patches(z_bt, self.patch_size)
            y_patches = nn.gelu(self.local_conv(patches) + self.local_skip(patches))
            y_local = merge_patches(y_patches, z_bt.shape[0], z_bt.shape[2:],
                                    self.patch_size, counts)
            branches.append(self.local_mlp(y_local) + self.local_gate(z_bt))

        # z_prime is passed through unchanged when the HFP branch is off, so the
        # caller's loop needs no special case.
        y_hfp = self.hfp_mlp(z_prime_bt) if self.use_hfp_branch else z_prime_bt
        if self.use_hfp_branch:
            branches.append(y_hfp)

        z_new = branches[0]
        for b in branches[1:]:
            z_new = z_new + b
        if self.branch_sum == "mean" and len(branches) > 1:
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
            z_new = nn.gelu(z_new)
        return z_new, y_hfp
