"""
cno3d_local_branch.py
---------------------
Pure-PyTorch (no StyleGAN3 CUDA ops) 3D Convolutional-Neural-Operator blocks.

Three ways to use it:

  A) Local branch inside CausalTimeFNOBlock (causal_fno_4d.py):
        y_s = self.spatial_conv(x_s) + self.spatial_skip(x_s) + self.local(x_s)
     where self.local = CNOLocalConv3d(C_in, C_out).
     The tau axis is untouched: it stays with your causal Conv1d.

  B) conv_module for neuralop.layers.fno_block.FNOBlocks:
        FNOBlocks(..., conv_module=HybridSpectralLocalConv)
     HybridSpectralLocalConv = SpectralConv (global) + CNOLocalConv3d (local).

  C) Standalone CNO3d U-Net baseline with the same (B, C, X, Y, Z) I/O
     as your per-tau spatial operator.

All ops are conv3d / interpolate / leaky_relu, so FSDP, torch.compile,
bf16 autocast and MPS all work.  Filters are built in float32 and cast
to the activation dtype at call time.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from neuralop.layers.spectral_convolution import SpectralConv
except ImportError:  # keep the file importable without neuralop
    SpectralConv = None


# ─────────────────────────────────────────────────────────────────────────────
# 1. Low-pass filter and alias-free activation (the CNO ingredient)
# ─────────────────────────────────────────────────────────────────────────────
def _kaiser_sinc_1d(taps: int, cutoff: float, beta: float = 6.0) -> torch.Tensor:
    """Windowed-sinc low-pass. cutoff in cycles/sample (0.5 = Nyquist)."""
    n = torch.arange(taps, dtype=torch.float32) - (taps - 1) / 2
    h = 2 * cutoff * torch.sinc(2 * cutoff * n)
    h = h * torch.kaiser_window(taps, periodic=False, beta=beta)
    return h / h.sum()


class LowPass3d(nn.Module):
    """Separable depthwise FIR low-pass, applied to (B, C, X, Y, Z)."""

    def __init__(self, taps: int = 6, cutoff: float = 0.25, pad_mode: str = "replicate"):
        super().__init__()
        self.register_buffer("h", _kaiser_sinc_1d(taps, cutoff))
        self.taps, self.pad_mode = taps, pad_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = x.shape[1]
        h = self.h.to(x.dtype)
        lo, hi = (self.taps - 1) // 2, self.taps // 2
        for dim in (2, 3, 4):
            shape = [1, 1, 1, 1, 1]
            shape[dim] = self.taps
            w = h.view(shape).expand(C, 1, *shape[2:]).contiguous()
            pad = [0] * 6
            # F.pad orders (Z_lo, Z_hi, Y_lo, Y_hi, X_lo, X_hi)
            pad[2 * (4 - dim)] = lo
            pad[2 * (4 - dim) + 1] = hi
            x = F.pad(x, pad, mode=self.pad_mode)
            x = F.conv3d(x, w, groups=C)
        return x


class AliasFreeLReLU3d(nn.Module):
    """
    CNO activation: upsample x2 -> LeakyReLU -> low-pass -> downsample x2.
    Keeps the output inside the band-limited space of the input grid, which is
    what makes the network a (discretization-consistent) operator rather than
    a plain CNN.  Costs 8x activation memory at the upsampled tensor in 3D.
    """

    def __init__(self, up: int = 2, taps: int = 6, slope: float = 0.2,
                 pad_mode: str = "replicate"):
        super().__init__()
        self.up, self.slope = up, slope
        # cutoff = original Nyquist (0.5) expressed on the upsampled grid
        self.lowpass = LowPass3d(taps=taps, cutoff=0.5 / up, pad_mode=pad_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.up == 1:  # plain CNN activation (for ablation)
            return F.leaky_relu(x, self.slope)
        size = x.shape[2:]
        x = F.interpolate(x, scale_factor=self.up, mode="trilinear", align_corners=False)
        x = F.leaky_relu(x, self.slope)
        x = self.lowpass(x)
        # decimate: every up-th sample (cheap; FIR already removed >Nyquist)
        return x[:, :, :: self.up, :: self.up, :: self.up][:, :, : size[0], : size[1], : size[2]]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Basic CNO blocks
# ─────────────────────────────────────────────────────────────────────────────
class CNOBlock3d(nn.Module):
    """conv3d(k) -> GroupNorm -> alias-free activation.  Non-periodic padding."""

    def __init__(self, c_in: int, c_out: int, k: int = 3, groups: int = 8,
                 pad_mode: str = "replicate", alias_free: bool = True, up: int = 2):
        super().__init__()
        self.pad, self.pad_mode = k // 2, pad_mode
        self.conv = nn.Conv3d(c_in, c_out, k, padding=0)
        self.norm = nn.GroupNorm(min(groups, c_out), c_out)
        self.act = AliasFreeLReLU3d(up=up if alias_free else 1, pad_mode=pad_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, [self.pad] * 6, mode=self.pad_mode)
        return self.act(self.norm(self.conv(x)))


class CNOResBlock3d(nn.Module):
    """Invariant (same-resolution) residual block: x + conv(act(conv(x)))."""

    def __init__(self, c: int, **kw):
        super().__init__()
        self.b1 = CNOBlock3d(c, c, **kw)
        self.c2 = nn.Conv3d(c, c, 3, padding=0)
        self.pad_mode = kw.get("pad_mode", "replicate")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.b1(x)
        y = self.c2(F.pad(y, [1] * 6, mode=self.pad_mode))
        return x + y


# ─────────────────────────────────────────────────────────────────────────────
# 3A. Local branch for CausalTimeFNOBlock  /  3B. conv_module for FNOBlocks
# ─────────────────────────────────────────────────────────────────────────────
class CNOLocalConv3d(nn.Module):
    """
    Small local operator with the same I/O contract as SpectralConv:
    (B, C_in, X, Y, Z) -> (B, C_out, X, Y, Z).  Receptive field ~ (k*depth) cells,
    which is what the jet wake / Mach-cone front needs and the low-mode FNO lacks.
    """

    def __init__(self, in_channels: int, out_channels: int, hidden: int | None = None,
                 depth: int = 2, k: int = 3, pad_mode: str = "replicate",
                 alias_free: bool = True):
        super().__init__()
        h = hidden or out_channels
        layers = [CNOBlock3d(in_channels, h, k, pad_mode=pad_mode, alias_free=alias_free)]
        layers += [CNOResBlock3d(h, k=k, pad_mode=pad_mode, alias_free=alias_free)
                   for _ in range(depth - 1)]
        self.body = nn.Sequential(*layers)
        self.proj = nn.Conv3d(h, out_channels, 1)
        nn.init.zeros_(self.proj.weight)      # branch starts as identity-neutral
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.body(x))


class HybridSpectralLocalConv(nn.Module):
    """
    Drop-in `conv_module` for neuralop.layers.fno_block.FNOBlocks:
        y = SpectralConv(x)  +  CNOLocalConv3d(x)
    FNOBlocks itself adds the W-skip and the activation, so nothing else changes.
    Signature mirrors SpectralConv so FNOBlocks can construct it.
    """

    def __init__(self, in_channels: int, out_channels: int, n_modes: Sequence[int],
                 local_hidden: int | None = None, local_depth: int = 2,
                 pad_mode: str = "replicate", **spectral_kwargs):
        super().__init__()
        if SpectralConv is None:
            raise ImportError("neuralop is required for HybridSpectralLocalConv")
        self.n_modes = tuple(n_modes)
        self.spectral = SpectralConv(in_channels, out_channels, self.n_modes, **spectral_kwargs)
        self.local = CNOLocalConv3d(in_channels, out_channels, local_hidden, local_depth,
                                    pad_mode=pad_mode)

    def forward(self, x: torch.Tensor, output_shape=None) -> torch.Tensor:
        # SpectralConv in neuralop 2.x accepts output_shape; pass it through.
        y = self.spectral(x, output_shape=output_shape) if output_shape is not None \
            else self.spectral(x)
        return y + self.local(x)


# ─────────────────────────────────────────────────────────────────────────────
# 3C. Standalone CNO3d U-Net baseline (same I/O as the per-tau spatial operator)
# ─────────────────────────────────────────────────────────────────────────────
class CNO3d(nn.Module):
    """
    lift -> [down x L] -> neck res-blocks -> [up x L with skips] -> project.
    Grid sizes must be divisible by 2**n_levels (e.g. 64x64x32 with n_levels=2).
    """

    def __init__(self, in_channels: int, out_channels: int, width: int = 32,
                 n_levels: int = 2, n_res: int = 2, n_res_neck: int = 4,
                 channel_mult: int = 2, pad_mode: str = "replicate"):
        super().__init__()
        kw = dict(pad_mode=pad_mode)
        self.lift = CNOBlock3d(in_channels, width, **kw)
        chs = [width * channel_mult ** i for i in range(n_levels + 1)]
        self.down, self.res_down = nn.ModuleList(), nn.ModuleList()
        for i in range(n_levels):
            self.res_down.append(nn.Sequential(*[CNOResBlock3d(chs[i], **kw) for _ in range(n_res)]))
            self.down.append(nn.Sequential(LowPass3d(pad_mode=pad_mode),          # anti-alias
                                           nn.Conv3d(chs[i], chs[i + 1], 2, stride=2)))
        self.neck = nn.Sequential(*[CNOResBlock3d(chs[-1], **kw) for _ in range(n_res_neck)])
        self.up, self.res_up = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(n_levels)):
            self.up.append(nn.ConvTranspose3d(chs[i + 1], chs[i], 2, stride=2))
            self.res_up.append(nn.Sequential(CNOBlock3d(2 * chs[i], chs[i], **kw),
                                             *[CNOResBlock3d(chs[i], **kw) for _ in range(n_res)]))
        self.project = nn.Conv3d(width, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        skips = []
        for res, down in zip(self.res_down, self.down):
            x = res(x)
            skips.append(x)
            x = down(x)
        x = self.neck(x)
        for up, res in zip(self.up, self.res_up):
            x = up(x)
            x = res(torch.cat([x, skips.pop()], dim=1))
        return self.project(x)


# ─────────────────────────────────────────────────────────────────────────────
# Quick self-test:  python cno3d_local_branch.py
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    x = torch.randn(2, 9, 32, 32, 16)          # (B, 9 hydro fields, X, Y, eta)
    loc = CNOLocalConv3d(9, 9)
    print("local branch:", loc(x).shape, sum(p.numel() for p in loc.parameters()))
    net = CNO3d(9, 9, width=16, n_levels=2)
    print("CNO3d      :", net(x).shape, sum(p.numel() for p in net.parameters()))
    # resolution transfer check (operator property): run at 2x grid
    x2 = F.interpolate(x, scale_factor=2, mode="trilinear")
    print("2x grid    :", net(x2).shape)
