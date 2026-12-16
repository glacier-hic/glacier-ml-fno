"""The learning-rate schedule of a training run, from the YAML key ``lr_schedule``.

    lr_schedule:
      name: cosine          # cosine | cosine_restarts | cosine_fixed
      period: null          # epochs; see below
      period_mult: 1        # cosine_restarts: each cycle this many times longer
      eta_min: 0.0          # lowest learning rate

* ``cosine`` (default) -- one cosine decay from ``lr`` to ``eta_min`` over the whole run:
  ``period`` null means ``n_epochs``.  The standard choice for a fixed budget.
* ``cosine_restarts`` -- warm restarts (``CosineAnnealingWarmRestarts``): a cosine decay over
  ``period`` epochs (default 30), then a jump back to ``lr``; with ``period_mult: 2`` the
  cycles last 30, 60, 120, ... epochs.  A run of 90 epochs with 30 and 2 ends two cycles at
  a low rate (epochs 30 and 90), so the two cycle ends show whether training longer helps.
* ``cosine_fixed`` -- ``CosineAnnealingLR`` with a fixed ``period`` (default 30) regardless of
  ``n_epochs``: the schedule of every run before this option.  Past ``period`` the rate
  rises again, smoothly, back to ``lr`` at ``2 * period`` (not a restart).

All schedules step once per epoch.  Absent key = ``cosine``; with ``n_epochs: 30`` that is
the same curve as the old fixed schedule.
"""

from __future__ import annotations

import math

NAMES = ('cosine', 'cosine_restarts', 'cosine_fixed')
_DEFAULT_PERIOD = 30


def parse_lr_schedule(cfg, n_epochs):
    """Resolve the ``lr_schedule`` mapping (or None) into a full spec dict:
    ``{name, period, period_mult, eta_min}`` with ``period`` an integer."""
    cfg = dict(cfg or {})
    unknown = set(cfg) - {'name', 'period', 'period_mult', 'eta_min'}
    if unknown:
        raise ValueError(f'lr_schedule: unknown key(s) {sorted(unknown)}')
    name = cfg.get('name') or 'cosine'
    if name not in NAMES:
        raise ValueError(f'lr_schedule.name {name!r}: choose from {NAMES}')
    period = cfg.get('period')
    if period is None:
        period = int(n_epochs) if name == 'cosine' else _DEFAULT_PERIOD
    period = int(period)
    if period < 1:
        raise ValueError(f'lr_schedule.period must be >= 1, got {period}')
    mult = int(cfg.get('period_mult', 1) or 1)
    if mult < 1:
        raise ValueError(f'lr_schedule.period_mult must be an integer >= 1, got {mult}')
    if mult != 1 and name != 'cosine_restarts':
        raise ValueError('lr_schedule.period_mult applies to cosine_restarts only')
    return {'name': name, 'period': period, 'period_mult': mult,
            'eta_min': float(cfg.get('eta_min', 0.0) or 0.0)}


def describe_lr_schedule(spec, n_epochs=None):
    """One log line for a resolved spec."""
    name, T, m = spec['name'], spec['period'], spec['period_mult']
    if name == 'cosine':
        s = f'cosine over {T} epochs'
    elif name == 'cosine_fixed':
        s = f'cosine_fixed, period {T} (rises again after epoch {T})'
    else:
        ends, e, t = [], 0, T
        while n_epochs is not None and e + t <= n_epochs:
            e += t
            ends.append(e)
            t *= m
        s = (f'cosine_restarts, first cycle {T} epochs, x{m} per cycle'
             + (f'; cycle ends at epochs {ends}' if ends else ''))
    s += f', eta_min {spec["eta_min"]:g}'
    if n_epochs is not None and name == "cosine_fixed" and ((n_epochs - 1) // T) % 2:
        s += f'  [run ends while the rate is rising: n_epochs {n_epochs}]'
    return s


def lr_at_epoch(spec, base_lr, epoch):
    """Closed form of the schedule at *epoch* (0-based), as PyTorch's per-epoch stepping
    gives it.  The MLX Trainer calls this through :func:`make_lr_fn`."""
    T, m, lo = spec['period'], spec['period_mult'], spec['eta_min']
    if spec['name'] == 'cosine_restarts':
        t_cur, t_i = epoch, T
        while t_cur >= t_i:
            t_cur -= t_i
            t_i *= m
        frac = t_cur / t_i
    else:                                     # cosine, cosine_fixed: CosineAnnealingLR
        frac = epoch / T
    return lo + (base_lr - lo) * (1.0 + math.cos(math.pi * frac)) / 2.0


def make_lr_fn(spec, base_lr):
    """``epoch -> lr`` callable (the MLX Trainer's ``scheduler=``)."""
    def lr(epoch):
        return lr_at_epoch(spec, base_lr, epoch)
    lr.spec, lr.base_lr = dict(spec), base_lr
    return lr


def build_torch_scheduler(optimizer, spec):
    """The PyTorch scheduler for a resolved spec (stepped once per epoch)."""
    import torch
    if spec['name'] == 'cosine_restarts':
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=spec['period'], T_mult=spec['period_mult'], eta_min=spec['eta_min'])
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=spec['period'], eta_min=spec['eta_min'])
