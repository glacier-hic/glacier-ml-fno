"""Dilated, left-padded temporal convolution — the causality mechanism.

Shared by ``CausalFNO4D`` and by ``LogLoTauEta``'s optional ``causal=True``
temporal stage.  Both apply the same thing: a ``Conv1d`` along τ at every spatial
point, with ``padding=0`` and an explicit LEFT-only zero pad of ``(K-1)·d``
samples, so the output at τ depends only on inputs at τ' ≤ τ.  No training and no
regularisation is required — causality is structural.

Two MLX-specific details, both of which are silent if you get them wrong:

* **MLX ``nn.Conv1d`` is channels-last** (``N, L, C``) with weight ``(O, K, I)``,
  while this package is channels-first throughout.  Hence the transposes below,
  and the ``(O, I, K) -> (O, K, I)`` permute that weight transfer applies.
* **``mx.pad`` widths are given in axis order**, the reverse of ``torch.nn.
  functional.pad``'s last-axis-first tuple.  Writing ``(0, pad)`` where
  ``(pad, 0)`` belongs produces an *anti*-causal model that still trains and
  still shows a plausible loss curve.  ``verify_causality`` is the guard.

Verified against ``torch.nn.Conv1d(dilation=d) ∘ F.pad((K-1)*d, 0)`` with
transferred weights: max abs diff 6.0e-08.
"""

import mlx.core as mx
import mlx.nn as nn


class CausalTemporalConv1d(nn.Module):
    """Causal dilated Conv1d along T, applied at every spatial point.

    Input / output shape: ``(B, C, X, Y, Z, T)``.

    Parameters
    ----------
    channels : int
        Channel width; the convolution maps C -> C.
    kernel_size : int
        Kernel size K.
    dilation : int
        Dilation d.  The temporal receptive field of this single layer is
        ``1 + (K-1)·d``.
    """

    def __init__(self, channels: int, kernel_size: int = 2, dilation: int = 1):
        super().__init__()
        self.channels = channels
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.pad_left = (self.kernel_size - 1) * self.dilation
        self.conv = nn.Conv1d(
            channels, channels, kernel_size=self.kernel_size,
            dilation=self.dilation, padding=0, bias=True,
        )

    @property
    def receptive_field(self) -> int:
        return 1 + self.pad_left

    def __call__(self, x: mx.array) -> mx.array:
        """(B, C, X, Y, Z, T) -> (B, C, X, Y, Z, T)."""
        B, C, X, Y, Z, T = x.shape
        # (B, C, X, Y, Z, T) -> (B*X*Y*Z, T, C)  — channels-last for MLX Conv1d
        y = x.transpose(0, 2, 3, 4, 5, 1).reshape(B * X * Y * Z, T, C)
        # LEFT-only pad; widths are in AXIS order, unlike torch's F.pad.
        if self.pad_left:
            y = mx.pad(y, [(0, 0), (self.pad_left, 0), (0, 0)])
        y = self.conv(y)                      # output length == T
        return y.reshape(B, X, Y, Z, T, C).transpose(0, 5, 1, 2, 3, 4)
