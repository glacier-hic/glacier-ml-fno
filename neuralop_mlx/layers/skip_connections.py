import mlx.core as mx
import mlx.nn as nn


class LinearSkip(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=False)

    def __call__(self, x):
        shape = x.shape
        x_flat = x.reshape(shape[0], shape[1], -1).transpose(0, 2, 1)
        out = self.linear(x_flat).transpose(0, 2, 1)
        return out.reshape(shape[0], -1, *shape[2:])


class SoftGatingSkip(nn.Module):
    """Per-channel learnable gate: out = alpha[c] * x.

    Matches PyTorch SoftGating: weight shape (channels,), broadcast over spatial dims.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        assert in_channels == out_channels, "SoftGatingSkip requires in_channels == out_channels"
        self.in_channels = in_channels
        self.alpha = mx.ones([in_channels])

    def __call__(self, x):
        # x: (batch, channels, *spatial) — reshape alpha to broadcast
        gate = self.alpha.reshape(1, self.in_channels, *([1] * (x.ndim - 2)))
        return gate * x


class SoftGating(nn.Module):
    """Per-channel learnable gate, layout-exact with the PyTorch ``SoftGating``.

    Given ``x`` of shape ``(batch, channels, *spatial)`` this returns
    ``weight * x`` (plus ``bias`` when requested), where ``weight`` has shape
    ``(1, channels, *(1,) * n_dim)`` — the same shape the torch package stores
    (``neuralop/layers/skip_connections.py:82``), so a state dict transfers with
    no reshape.

    This is deliberately *not* :class:`SoftGatingSkip`, whose ``alpha`` is a flat
    ``(channels,)``.  ``LogLoBlock`` gates are regression-tested on the torch
    layout and on ``bias is None``
    (``neuralop/models/tests/test_loglo_tau_eta.py:337``).

    Parameters
    ----------
    in_features : int
        Number of channels.
    out_features : int, optional
        Accepted for API compatibility with ``nn.Linear``; must equal
        ``in_features`` if given.
    n_dim : int
        Number of spatial dimensions (excluding batch and channel).
    bias : bool
        Whether to add a learnable bias.  Note the package initialises the bias
        to *ones*, not zeros, so ``bias=True`` adds a constant +1 per channel at
        initialisation — which is why the LOGLO gates pass ``bias=False``.
    """

    def __init__(self, in_features: int, out_features: int = None,
                 n_dim: int = 2, bias: bool = False):
        super().__init__()
        if out_features is not None and in_features != out_features:
            raise ValueError(
                f"Got in_features={in_features} and out_features={out_features}, "
                "but these two must be the same for soft-gating"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.n_dim = n_dim
        self.weight = mx.ones((1, in_features) + (1,) * n_dim)
        if bias:
            self.bias = mx.ones((1, in_features) + (1,) * n_dim)
        else:
            self.bias = None

    def __call__(self, x):
        if self.bias is not None:
            return self.weight * x + self.bias
        return self.weight * x


class IdentitySkip(nn.Module):
    def __call__(self, x):
        return x


def build_skip(skip_type: str, in_channels: int, out_channels: int):
    if skip_type == "linear":
        return LinearSkip(in_channels, out_channels)
    elif skip_type == "soft-gating":
        return SoftGatingSkip(in_channels, out_channels)
    elif skip_type == "identity":
        return IdentitySkip()
    elif skip_type is None:
        return None
    else:
        raise ValueError(f"Unknown skip type: {skip_type!r}")
