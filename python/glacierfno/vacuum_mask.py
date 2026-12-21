"""Leave the velocities of near-vacuum cells out of the training loss.

GLACIER's files carry velocities in every cell, also where the energy density is close
to zero: at the transverse edges they point outward and reach |v| ~ 0.9 (measured in
the vz / tau-wrap smoke test), in cells that are below freeze-out and never
particlized. The relative L2 and H1 losses run over every cell, so the network spends
capacity on them. With ``vacuum_velocity_mask: {e_min: 0.05}`` the velocity channels
(vx, vy, vz) of prediction and target are set to zero where the TRUE e is below
``e_min`` (GeV/fm^3) before the loss is taken; the energy channel is untouched.

The loss only sees the normalized target. Every energy normalization here (``none``
and the e^(3/4) tau family, with or without a fitted reference) is elementwise and
increasing in e at each (eta, tau) cell, so "true e > e_min" is exactly "normalized
e > T(eta, tau)", with T = e_min pushed through the run's own normalizer once
(``normalized_threshold``). No extra data rides in the batch.

Trajectory windowing only (y = tau steps 1..T-1 of the normalized batch); PyTorch only.
"""

from __future__ import annotations

import numpy as np

__all__ = ['parse_vacuum_mask', 'normalized_threshold', 'VacuumMaskedLoss',
           'describe_vacuum_mask']


def parse_vacuum_mask(value):
    """``vacuum_velocity_mask`` as e_min (GeV/fm^3), or None when off.

    Accepts None / false (off), a number (e_min) or ``{e_min: 0.05}``.
    """
    if value is None or value is False:
        return None
    if isinstance(value, bool):
        raise TypeError('vacuum_velocity_mask: give {e_min: <GeV/fm^3>} or false')
    if isinstance(value, dict):
        unknown = set(value) - {'e_min'}
        if unknown or 'e_min' not in value:
            raise ValueError(f'vacuum_velocity_mask takes {{e_min: <GeV/fm^3>}}; got {value!r}')
        value = value['e_min']
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f'vacuum_velocity_mask e_min must be a number; got {value!r}')
    if value <= 0:
        raise ValueError(f'vacuum_velocity_mask e_min must be > 0; got {value}')
    return float(value)


def describe_vacuum_mask(e_min):
    if e_min is None:
        return 'off (velocities of every cell in the loss)'
    return f'vx, vy, vz left out where the true e < {e_min:g} GeV/fm^3'


def normalized_threshold(normalizer, e_min, n_eta, n_tau_full):
    """``(n_eta, n_tau_full - 1)``: e_min in the normalized units of the trajectory target.

    The target y is ``batch[..., 1:T]`` of the normalized full-T batch, so the
    threshold is taken from a full-T array and sliced the same way.
    """
    arr = np.zeros((1, 4, 1, 1, n_eta, n_tau_full), dtype=np.float32)
    arr[:, 0] = e_min
    if normalizer is not None:
        from .norm_utils import normalizer_is_active
        if normalizer_is_active(normalizer):
            # before a per-event scale (event_scale): VacuumMaskedLoss applies it per event
            arr = normalizer.transform(arr, apply_event_scale=False)
    return np.ascontiguousarray(arr[0, 0, 0, 0, :, 1:])


class VacuumMaskedLoss:
    """Wrap a loss ``loss(y_pred, y, **kw)``: zero vx, vy, vz of both where the true
    e < e_min. The threshold tensor is built on first use from y's shape (so crops and
    downsampling need nothing) and cached per (shape, device, dtype)."""

    def __init__(self, base, normalizer, e_min):
        self.base = base
        self.normalizer = normalizer
        self.e_min = float(e_min)
        self._cache = {}
        self.last_kept_fraction = None

    def threshold(self, y):
        import torch
        key = (tuple(y.shape[-2:]), y.device, y.dtype)
        if key not in self._cache:
            n_eta, n_t = y.shape[-2], y.shape[-1]
            thr = normalized_threshold(self.normalizer, self.e_min, n_eta, n_t + 1)
            self._cache[key] = torch.as_tensor(thr, dtype=y.dtype, device=y.device)
        return self._cache[key]

    def mask(self, y, x=None):
        e = y[:, :1]
        if getattr(self.normalizer, 'event_scale', None):
            # y's energy is divided by each event's scale s; x carries log(s) as its last
            # channel (constant over the event): compare e * s with the threshold
            if x is None:
                raise ValueError('vacuum mask with event_scale needs the input x')
            from .norm_utils import event_log_scale_from_channel
            import torch
            rel = event_log_scale_from_channel(x[:, -1, ..., 0].float(), xp=torch)  # (B,)
            e = e * torch.exp(rel).to(e.dtype).reshape((-1,) + (1,) * (e.ndim - 1))
        keep = (e > self.threshold(y)).to(y.dtype)                    # (B, 1, ..., Z, T)
        self.last_kept_fraction = float(keep.mean())
        import torch
        return torch.cat([torch.ones_like(keep), keep.expand(-1, y.shape[1] - 1,
                                                             *keep.shape[2:])], dim=1)

    def __call__(self, y_pred, y, **kwargs):
        m = self.mask(y, kwargs.get('x'))
        return self.base(y_pred * m, y * m, **kwargs)

    def __getattr__(self, name):           # e.g. the Trainer reading attributes of the loss
        if name in ('base', '__setstate__', '__getstate__'):
            raise AttributeError(name)
        return getattr(self.base, name)
