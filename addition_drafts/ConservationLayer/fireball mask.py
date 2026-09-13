"""
fireball_mask.py
================
FireballMask — smooth fireball-support mask for loss-stage vacuum masking in
3+1D heavy-ion hydrodynamics surrogate training.

Problem
-------
The fixed Cartesian (x, y) grid in Milne coordinates contains a large vacuum
fraction: the QGP fireball is compact, centred near the origin, and expands
with proper time τ. Vacuum cells are not neutral for training:

  * In the LOSS, vacuum cells dilute the gradient signal — the optimizer is
    rewarded for fitting trivial zeros instead of medium dynamics, and the
    sharp fireball/vacuum shoulder dominates the error power spectrum
    (k=0 contrast + aliased boundary energy in the high-k bins).

  * In the FORWARD PASS, the spectral convolutions FFT the full vacuum-laden
    grid, so boundary energy contaminates the retained low modes.

FireballMask addresses ONLY the first problem. It produces a smooth weight
field w ∈ [0, 1] marking the fireball support, to be consumed by a weighted
loss (see combined_causal_loglo_loss.py, which applies it to all three terms
following the weighted-Lp formulation of arXiv:2512.01421 §5.1).

The forward-pass problem is NOT touched by this module — that is the job of
the static conservative spatial crop (union bounding box over all τ, sized to
the worst-case late-τ central event). The two fixes live at different pipeline
stages and are complementary, not redundant.

Design
------
1. SUPPORT from the energy-density channel of the TARGET:
       support = |ed_target| > ε
   evaluated pointwise, so the mask is per-event AND per-τ — it grows with τ
   as the fireball expands (monitor `active_fraction`).

2. Optional UNION with the (detached) PREDICTION support:
       support |= |ed_pred| > ε
   Without the union, the model is never penalized for hallucinating energy
   in true vacuum (those cells are masked out). The union keeps any cell
   active where EITHER field has support, so spurious predicted mass in
   vacuum is compared against the zero target and penalized. The prediction
   is detached: no gradient flows through mask construction.

3. GAUSSIAN SMOOTHING of the binary mask over (x, y, η) per τ-slice.
   A hard 0/1 mask has its own sharp edge; multiplied into the error field
   inside the masked SPECTRAL loss it would re-introduce exactly the Gibbs
   contamination the mask exists to remove. A separable Gaussian blur
   (σ in grid cells, kernel radius 3σ, replicate padding) rolls the edge off
   smoothly. σ may be a scalar or a per-axis (σx, σy, ση) tuple — useful when
   the η_s grid is much coarser than the transverse grid.

Tensor layout: (B, C, X, Y, Z, T), matching read_3d_hdf5.py conventions
(X, Y transverse; Z = η_s; T = τ; channel 0 = energy density).

Usage
-----
    from fireball_mask import FireballMask
    from combined_causal_loglo_loss import CausalLogLoLoss

    masker  = FireballMask(epsilon=1e-3, smooth_sigma=1.0).to(device)
    loss_fn = CausalLogLoLoss(alpha_spectral=0.001, alpha_h1=0.03,
                              warmup_epochs=20)

    for x, target in loader:
        pred = model(x, tau)
        mask = masker(pred.detach(), target)        # (B, 1, X, Y, Z, T)
        total, bd = loss_fn(pred, target, mask=mask)
        total.backward()
        # bd['active_fraction'] — medium fraction of the grid (grows with τ)

Threshold semantics
-------------------
ε is applied to the energy-density channel in WHATEVER units the loss sees —
i.e. normalized units if NormFn3d is applied before the loss (the project
default). With the etau75 family the medium amplitude is O(1), so the default
ε = 1e-3 marks cells below 0.1% of the typical medium amplitude as vacuum.
For unnormalized or strongly varying data set relative=True, which rescales
ε per (event, τ) by the spatial maximum of the target energy density.

References
----------
  Weighted-Lp loss:   NeuralOperator 2.0, arXiv:2512.01421 §5.1
  Vacuum aliasing:    conversation "Handling empty bins in spatial grid
                      simulations" (this project)
  Companion loss:     combined_causal_loglo_loss.py (this project)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _gaussian_kernel1d(sigma: float, dtype: torch.dtype = torch.float32
                       ) -> torch.Tensor:
    """Normalized 1D Gaussian kernel, radius = ceil(3σ), length 2R+1."""
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def active_fraction(mask: torch.Tensor) -> float:
    """Mean of the mask = fraction of grid·τ volume that is medium."""
    return mask.float().mean().item()


# ─────────────────────────────────────────────────────────────────────────────
# FireballMask
# ─────────────────────────────────────────────────────────────────────────────


class FireballMask(nn.Module):
    """
    Smooth per-event, per-τ fireball-support mask from the energy-density
    channel.

    Parameters
    ----------
    epsilon : float
        Energy-density threshold defining the medium support, in the units
        the loss sees (normalized units under the project's NormFn3d
        pipeline). Default 1e-3.
    smooth_sigma : float | tuple[float, float, float]
        Gaussian smoothing width in grid cells over (X, Y, Z=η_s).
        Scalar → isotropic; tuple → per-axis (σx, σy, ση).
        0 (or all-zero tuple) → hard binary mask (NOT recommended when the
        mask feeds the spectral loss — see module docstring).
    channel : int
        Index of the energy-density channel. Default 0 (project convention).
    relative : bool
        If True, ε is rescaled per (event, τ-slice) by the spatial maximum
        of the target energy density: ε_eff(b, τ) = ε · max_{x,y,η} |ed|.
        Use for unnormalized data. Default False (absolute threshold).
    union_with_pred : bool
        If True (default), the support is the UNION of target and detached
        prediction supports, so hallucinated energy in true vacuum is still
        penalized by the loss. If False, the mask is built from the target
        only (pure ground-truth support).

    Input / output
    --------------
    forward(pred, target) with pred, target of shape (B, C, X, Y, Z, T).
    pred may be None (target-only mask regardless of union_with_pred).
    Returns mask of shape (B, 1, X, Y, Z, T), values in [0, 1], no grad.
    """

    def __init__(
        self,
        epsilon: float = 1e-3,
        smooth_sigma: float | tuple[float, float, float] = 1.0,
        channel: int = 0,
        relative: bool = False,
        union_with_pred: bool = True,
    ):
        super().__init__()
        self.epsilon = float(epsilon)
        self.channel = int(channel)
        self.relative = bool(relative)
        self.union_with_pred = bool(union_with_pred)

        if isinstance(smooth_sigma, (int, float)):
            sigmas = (float(smooth_sigma),) * 3
        else:
            sigmas = tuple(float(s) for s in smooth_sigma)
            if len(sigmas) != 3:
                raise ValueError(
                    f"smooth_sigma tuple must have 3 entries (σx, σy, ση); "
                    f"got {smooth_sigma!r}"
                )
        self.smooth_sigma = sigmas

        # Per-axis 1D kernels registered as buffers → follow .to(device).
        # A zero σ on an axis disables smoothing along that axis.
        for name, s in zip(("_kx", "_ky", "_kz"), sigmas):
            k = _gaussian_kernel1d(s) if s > 0 else torch.ones(1)
            self.register_buffer(name, k, persistent=False)

    # ── Support extraction ────────────────────────────────────────────────

    def _support(self, ed: torch.Tensor, eps_eff: torch.Tensor
                 ) -> torch.Tensor:
        """Binary support |ed| > ε_eff. ed: (B, X, Y, Z, T)."""
        return ed.abs() > eps_eff

    def _eps_eff(self, ed_target: torch.Tensor) -> torch.Tensor:
        """
        Effective threshold, broadcastable against (B, X, Y, Z, T).

        relative=False → scalar ε.
        relative=True  → ε · max_{x,y,η}|ed_target| per (event, τ), shape
                         (B, 1, 1, 1, T). Always derived from the TARGET so
                         the model cannot lower its own threshold.
        """
        if not self.relative:
            return ed_target.new_tensor(self.epsilon)
        spatial_max = ed_target.abs().amax(dim=(1, 2, 3), keepdim=True)
        return self.epsilon * spatial_max          # (B, 1, 1, 1, T)

    # ── Smoothing ─────────────────────────────────────────────────────────

    def _smooth(self, m: torch.Tensor) -> torch.Tensor:
        """
        Separable Gaussian blur over (X, Y, Z), per τ-slice.

        m : (B, 1, X, Y, Z, T) float mask.
        Replicate padding so a fireball near the (cropped) domain edge is
        not artificially attenuated. Blur of a [0,1] field with a normalized
        kernel stays in [0,1]; clamped anyway for numerical safety.
        """
        B, _, X, Y, Z, T = m.shape
        # Fold T into batch: (B·T, 1, X, Y, Z)
        m = m.permute(0, 5, 1, 2, 3, 4).reshape(B * T, 1, X, Y, Z)

        for axis, k in enumerate((self._kx, self._ky, self._kz)):
            K = k.numel()
            if K == 1:
                continue
            R = K // 2
            k = k.to(m.dtype)
            # F.pad order for 5D (N, C, X, Y, Z): (z_l, z_r, y_l, y_r, x_l, x_r)
            pad = [0, 0, 0, 0, 0, 0]
            pad[2 * (2 - axis)] = R
            pad[2 * (2 - axis) + 1] = R
            m = F.pad(m, pad, mode="replicate")
            shape = [1, 1, 1, 1, 1]
            shape[2 + axis] = K
            m = F.conv3d(m, k.view(*shape))

        # Unfold: (B·T, 1, X, Y, Z) → (B, 1, X, Y, Z, T)
        m = m.reshape(B, T, 1, X, Y, Z).permute(0, 2, 3, 4, 5, 1)
        return m.clamp_(0.0, 1.0)

    # ── Forward ───────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward(
        self,
        pred: torch.Tensor | None,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Build the mask. Cheap; runs under no_grad (mask carries no gradient).

        Parameters
        ----------
        pred   : (B, C, X, Y, Z, T) model prediction, or None.
                 Only used when union_with_pred=True; detached internally.
        target : (B, C, X, Y, Z, T) ground truth.

        Returns
        -------
        mask : (B, 1, X, Y, Z, T) float tensor in [0, 1].
        """
        if target.dim() != 6:
            raise ValueError(
                f"target must be (B, C, X, Y, Z, T); got {tuple(target.shape)}"
            )
        ed_t = target[:, self.channel]                      # (B, X, Y, Z, T)
        eps_eff = self._eps_eff(ed_t)

        support = self._support(ed_t, eps_eff)
        if self.union_with_pred and pred is not None:
            ed_p = pred.detach()[:, self.channel]
            support = support | self._support(ed_p, eps_eff)

        mask = support.to(target.dtype).unsqueeze(1)        # (B, 1, X, Y, Z, T)

        if any(s > 0 for s in self.smooth_sigma):
            mask = self._smooth(mask)
        return mask

    def extra_repr(self) -> str:
        return (
            f"epsilon={self.epsilon}, smooth_sigma={self.smooth_sigma}, "
            f"channel={self.channel}, relative={self.relative}, "
            f"union_with_pred={self.union_with_pred}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # Synthetic expanding fireball: 2D Gaussian blob in (x, y), width growing
    # with τ, amplitude decaying — channel 0 = energy density.
    B, C, X, Y, Z, T = 2, 4, 32, 32, 8, 16
    xs = torch.linspace(-1, 1, X).view(X, 1, 1, 1)
    ys = torch.linspace(-1, 1, Y).view(1, Y, 1, 1)
    ts = torch.arange(T).view(1, 1, 1, T).float()
    width = 0.10 + 0.0125 * ts                   # grows with τ
    blob = torch.exp(-(xs ** 2 + ys ** 2) / (2 * width ** 2))  # (X, Y, 1, T)
    target = torch.zeros(B, C, X, Y, Z, T, device=device)
    target[:, 0] = blob.expand(X, Y, Z, T).to(device)
    pred = target + 1e-4 * torch.randn_like(target)   # noise « ε

    # ── Test 1: shape, range, no grad ─────────────────────────────────────
    print("── Test 1: shape / range / grad ──────────────────────────────")
    masker = FireballMask(epsilon=1e-3, smooth_sigma=1.0).to(device)
    pred_g = pred.clone().requires_grad_(True)
    mask = masker(pred_g, target)
    assert mask.shape == (B, 1, X, Y, Z, T), f"bad shape {tuple(mask.shape)}"
    assert mask.min() >= 0.0 and mask.max() <= 1.0, "mask outside [0, 1]"
    assert not mask.requires_grad, "mask must not carry gradients"
    print(f"  shape {tuple(mask.shape)}, range "
          f"[{mask.min():.3f}, {mask.max():.3f}], requires_grad=False ✓\n")

    # ── Test 2: active fraction grows with τ ──────────────────────────────
    print("── Test 2: active fraction grows with τ ──────────────────────")
    frac_t = mask.mean(dim=(0, 1, 2, 3, 4))                 # (T,)
    print("  per-τ fraction:",
          " ".join(f"{f:.3f}" for f in frac_t.tolist()))
    assert frac_t[-1] > frac_t[0], "fraction should grow with τ"
    assert (frac_t[1:] >= frac_t[:-1] - 1e-6).all(), "non-monotonic fraction"
    print(f"  overall active_fraction = {active_fraction(mask):.4f} ✓\n")

    # ── Test 3: union vs target-only semantics ────────────────────────────
    print("── Test 3: union_with_pred semantics ─────────────────────────")
    pred_hal = pred.clone()
    pred_hal[:, 0, :3, :3, :, :] = 0.5          # hallucinated mass in corner
    m_union  = FireballMask(union_with_pred=True ).to(device)(pred_hal, target)
    m_target = FireballMask(union_with_pred=False).to(device)(pred_hal, target)
    # Strict check on early-τ slices, where the target support is provably
    # far from the corner (late-τ smoothing skirts may graze it legitimately).
    corner_u = m_union [:, :, :3, :3, :, : T // 2].max().item()
    corner_t = m_target[:, :, :3, :3, :, : T // 2].max().item()
    print(f"  corner weight (early τ): union={corner_u:.3f}, "
          f"target-only={corner_t:.3e}")
    assert corner_u > 0.5,  "union mask must cover hallucinated support"
    assert corner_t < 1e-6, "target-only mask must ignore prediction support"
    print("  union/target-only OK ✓\n")

    # ── Test 4: smoothing suppresses high-k mask power ────────────────────
    print("── Test 4: smoothing suppresses high-k edge power ────────────")
    m_hard   = FireballMask(smooth_sigma=0.0).to(device)(None, target)
    m_smooth = FireballMask(smooth_sigma=1.5).to(device)(None, target)

    def hf_power(m):
        s = m[0, 0, :, :, 0, -1]                # one τ-slice, one η-slice
        f = torch.fft.rfft2(s)
        p = (f.real ** 2 + f.imag ** 2)
        # kx axis is a full FFT: indices > X/2 hold NEGATIVE low frequencies,
        # so select the genuine high-|kx| band X/4 ≤ |kx| ≤ X/2 explicitly.
        return p[X // 4: 3 * X // 4 + 1, :].sum().item()

    p_hard, p_smooth = hf_power(m_hard), hf_power(m_smooth)
    print(f"  high-k power: hard={p_hard:.3e}, smooth={p_smooth:.3e}")
    assert p_smooth < 0.5 * p_hard, "smoothing should suppress edge power"
    print("  smoothing OK ✓\n")

    # ── Test 5: relative threshold ────────────────────────────────────────
    print("── Test 5: relative threshold invariance ─────────────────────")
    m_abs = FireballMask(epsilon=1e-2, relative=True).to(device)(None, target)
    m_scl = FireballMask(epsilon=1e-2, relative=True).to(device)(
        None, target * 1e4)
    assert torch.allclose(m_abs, m_scl), "relative mask must be scale-free"
    print("  relative=True is amplitude-invariant ✓\n")

    # ── Test 6: anisotropic σ ─────────────────────────────────────────────
    print("── Test 6: anisotropic smooth_sigma ──────────────────────────")
    m_anis = FireballMask(smooth_sigma=(1.5, 1.5, 0.5)).to(device)(None, target)
    assert m_anis.shape == (B, 1, X, Y, Z, T)
    print("  per-axis (σx, σy, ση) accepted ✓\n")

    print("All tests passed. ✓")
