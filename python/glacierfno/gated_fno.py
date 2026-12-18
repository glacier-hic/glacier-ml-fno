"""glacierfno.gated_fno -- the FNO with a learned gate on the fireball's support.

A Fourier operator represents the steep edge of the fireball with a few smooth global modes:
it rings, and the ringing spills into the vacuum (the halo and the corner structure of the
predicted velocities).  ``GatedFNO`` predicts one channel more than the fields; that channel,
through a sigmoid, multiplies the fields cell by cell:

    y = FNO(x)                                  # (B, n_fields + 1, ...)
    out = y[:, :n_fields] * sigmoid(y[:, -1:])  # gate 'all'

so the network can switch a cell off: 0 in every channel.  In the training's normalised
space that is the vacuum -- the energy normalisations here are pure rescalings
(e^{3/4} tau, ...), and 0 in the velocity targets ``minus_tanh_eta`` and
``four_velocity`` is Bjorken flow -- so a closed gate is what ``eval.fill_vacuum`` writes
by hand.  ``gate='velocity'`` gates the three velocity channels only.  The gate has no loss
of its own: it is learned with the fields.  The idea follows TC-QGP's gated spatial mask
(S. Lee et al., AI4Physics workshop at ICML 2026, a 2+1D encoder/decoder operator); here it
sits on the plain FNO.

A subclass of the fork's ``FNO``, so a ``BaseModel``: ``save_checkpoint`` and plain
state-dict keys as for ``fno`` (the projection has ``n_fields + 1`` output channels).
"""
from __future__ import annotations

import torch
from neuralop.models import FNO

#: which channels the gate multiplies
GATE_MODES = ('all', 'velocity')


class GatedFNO(FNO, name='GatedFNO'):
    """``FNO`` with ``out_channels + 1`` outputs, the last one a sigmoid gate on the
    others (``gate='all'``) or on channels 1.. only (``gate='velocity'``)."""

    def __init__(self, *args, out_channels: int = 4, gate: str = 'all', **kwargs):
        if gate not in GATE_MODES:
            raise ValueError(f'gate must be one of {GATE_MODES}, got {gate!r}')
        super().__init__(*args, out_channels=int(out_channels) + 1, **kwargs)
        self.n_fields = int(out_channels)
        self.gate = gate

    def gate_values(self, x, output_shape=None, **kwargs):
        """The gate in [0, 1], ``(B, 1, ...)`` (diagnostics)."""
        y = super().forward(x, output_shape=output_shape, **kwargs)
        return torch.sigmoid(y[:, -1:])

    def forward(self, x, output_shape=None, **kwargs):
        y = super().forward(x, output_shape=output_shape, **kwargs)
        g = torch.sigmoid(y[:, -1:])
        f = y[:, :-1]
        if self.gate == 'all':
            return f * g
        return torch.cat([f[:, :1], f[:, 1:] * g], dim=1)
