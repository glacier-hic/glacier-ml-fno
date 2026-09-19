"""MLX FNO model — mirrors neuralop/models/fno.py (FNO class).

Supports arbitrary spatial dimensionality (1D–4D+) via n_modes tuple length.
Dense weights only (no Tucker/CP/TT factorization).
"""

import mlx.core as mx
import mlx.nn as nn

from neuralop_mlx.layers.embeddings import GridEmbeddingND
from neuralop_mlx.layers.channel_mlp import ChannelMLP
from neuralop_mlx.layers.fno_block import FNOBlocks
from neuralop_mlx.utils import count_model_params


class FNO(nn.Module):
    """Fourier Neural Operator (N-dimensional, real-data path).

    Architecture:
        GridEmbeddingND → Lifting MLP → n_layers × FNOBlock → Projection MLP

    Parameters
    ----------
    n_modes : tuple/list of int
        Fourier modes per spatial dimension. len(n_modes) determines n_dim.
    in_channels : int
    out_channels : int
    hidden_channels : int
        Width of the FNO layers.
    n_layers : int, default 4
    lifting_channel_ratio : float, default 2
        Lifting MLP hidden width = hidden_channels * lifting_channel_ratio.
    projection_channel_ratio : float, default 2
        Projection MLP hidden width = hidden_channels * projection_channel_ratio,
        matching the PyTorch FNO. (Before this was fixed, the MLX port used
        out_channels * ratio, giving a much narrower head whenever
        out_channels < hidden_channels.)
    projection_channels : int, optional
        Explicit projection MLP hidden width; overrides the ratio. Pass
        round(out_channels * projection_channel_ratio) to reproduce a model built
        by a pre-fix version of this file.
    positional_embedding : str or None
        "grid" to append coordinate grids, None to skip.
    non_linearity : callable, default nn.gelu
    fno_skip : str, default "linear"
    channel_mlp_skip : str, default "soft-gating"
    use_channel_mlp : bool, default True
    channel_mlp_expansion : float, default 0.5
    """

    def __init__(
        self,
        n_modes,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        n_layers: int = 4,
        lifting_channel_ratio: float = 2,
        projection_channel_ratio: float = 2,
        projection_channels: int = None,
        positional_embedding: str = "grid",
        non_linearity=None,
        fno_skip: str = "linear",
        channel_mlp_skip: str = "soft-gating",
        use_channel_mlp: bool = True,
        channel_mlp_expansion: float = 0.5,
        channel_mlp_dropout: float = 0.0,
    ):
        super().__init__()
        self.n_dim = len(n_modes)
        self.n_modes = list(n_modes)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.non_linearity = non_linearity or nn.gelu

        # Optional positional embedding (adds n_dim channels)
        if positional_embedding == "grid":
            self.positional_embedding = GridEmbeddingND(
                in_channels=in_channels,
                dim=self.n_dim,
                grid_boundaries=[[0, 1]] * self.n_dim,
            )
            lift_in = in_channels + self.n_dim
        else:
            self.positional_embedding = None
            lift_in = in_channels

        # Lifting MLP
        # int(), not round(), to match neuralop/models/fno.py:219 exactly — the
        # two differ on fractional ratios (ratio=1.5, hidden=33 -> 49 vs 50).
        lift_hidden = int(lifting_channel_ratio * hidden_channels)
        self.lifting = ChannelMLP(
            in_channels=lift_in,
            out_channels=hidden_channels,
            hidden_channels=lift_hidden,
            n_layers=2,
        )

        # FNO blocks
        self.fno_blocks = FNOBlocks(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            n_modes=self.n_modes,
            n_layers=n_layers,
            non_linearity=self.non_linearity,
            fno_skip=fno_skip,
            channel_mlp_skip=channel_mlp_skip,
            use_channel_mlp=use_channel_mlp,
            channel_mlp_expansion=channel_mlp_expansion,
            channel_mlp_dropout=channel_mlp_dropout,
        )

        # Projection MLP.
        #
        # The ratio is taken w.r.t. HIDDEN channels, matching
        # neuralop/models/fno.py:222 ("init lifting and projection channels using
        # ratios w.r.t hidden channels").  This package previously used
        # out_channels * ratio, which at the hydro config (hidden=32, out=4,
        # ratio=2) built a 32->8->4 head where torch builds 32->64->4 — an 8x
        # narrower output head.  It was invisible because load_from_torch
        # overwrites the Linear weights with torch's, and MLX nn.Linear takes its
        # shape from the weight, so a transferred model silently became
        # torch-shaped; only training from scratch in MLX saw the narrow head.
        #
        # `projection_channels` overrides the ratio.  Pass
        # round(out_channels * projection_channel_ratio) to reconstruct a model
        # built by a pre-fix version of this file, e.g. to load an MLX-native
        # checkpoint trained back then.
        if projection_channels is None:
            proj_hidden = int(projection_channel_ratio * hidden_channels)
        else:
            proj_hidden = int(projection_channels)
        self.projection_channels = proj_hidden
        self.projection = ChannelMLP(
            in_channels=hidden_channels,
            out_channels=out_channels,
            hidden_channels=proj_hidden,
            n_layers=2,
        )

    def __call__(self, x, **kwargs):
        """Forward pass.

        Parameters
        ----------
        x : mx.array, shape (batch, in_channels, d0, d1, ..., d_{N-1})

        Returns
        -------
        mx.array, shape (batch, out_channels, d0, d1, ..., d_{N-1})
        """
        if self.positional_embedding is not None:
            x = self.positional_embedding(x)

        x = self.lifting(x)

        for i in range(self.n_layers):
            x = self.fno_blocks(x, index=i)

        x = self.projection(x)
        return x
