"""
Global conservation projection layer for neural PDE surrogates.

A model-agnostic, differentiable output layer that enforces GLOBAL conservation
budgets exactly on any predicted field tensor -- FNO, LOGLO-FNO, CNN, anything.
It is a closed-form weighted L2 projection onto the constraint set

    sum_cells  V_cell * q[b, c, ...]  =  budget[b, c]        (per batch, channel)

applied independently per conserved channel (and optionally per time slice).

What it guarantees / does not guarantee
---------------------------------------
+ Exact global budgets at training AND inference (it is part of the forward pass).
+ Removes secular drift of conserved totals in autoregressive rollouts.
+ Fully differentiable, closed form: no inner optimization, negligible cost.
- It is GLOBAL only: it pins 4 numbers per slice (for q = tau*T^{tau nu}), it
  does NOT constrain local flux budgets, so it cannot by itself fix where
  energy flows (v_2/v_3 may improve only modestly). For exact LOCAL
  conservation use a flux-form output or the FV stepper.

Math
----
minimize  sum_i V_i (q_i - qhat_i)^2 / m_i     s.t.   sum_i V_i q_i = Q
=>        q_i = qhat_i + lambda * m_i,   lambda = (Q - sum_i V_i qhat_i)
                                                   / sum_i V_i m_i
where m >= 0 is the correction-distribution weight (e.g. a fireball mask, or
the local energy density): cells with m_i = 0 are NEVER touched.

A 'multiplicative' mode (q_i = qhat_i * Q / sum V qhat) is provided for
strictly-positive channels (energy density): it preserves sign and zeros
naturally, but is undefined when the predicted total ~ 0, so never use it for
momentum-like channels whose totals can vanish.

Shape convention
----------------
q: (B, C, *spatial[, T])  -- any number of trailing dims. `spatial_dims` says
which dims are integrated; every other dim (batch, channel, time) broadcasts,
so per-time-slice budgets work out of the box for (B, C, X, Y, Z, T) tensors
with spatial_dims=(2, 3, 4) and budget of shape (B, C, T).
"""

from __future__ import annotations
from typing import Callable, Optional, Sequence, Union

import torch
import torch.nn as nn

__all__ = [
    "GlobalConservationProjection",
    "WithGlobalConservation",
    "conserved_total",
    "drift",
]


def conserved_total(q: torch.Tensor,
                    spatial_dims: Sequence[int],
                    cell_volume: float = 1.0) -> torch.Tensor:
    """Discrete conserved total: sum over spatial dims times the cell volume."""
    return q.sum(dim=tuple(spatial_dims)) * cell_volume


def drift(q_pred: torch.Tensor, budget: torch.Tensor,
          spatial_dims: Sequence[int], cell_volume: float = 1.0) -> torch.Tensor:
    """Pre-projection violation Q_pred - Q_target, shape = budget. Log this."""
    return conserved_total(q_pred, spatial_dims, cell_volume) - budget


class GlobalConservationProjection(nn.Module):
    """Differentiable closed-form projection onto global conservation budgets.

    Args:
        spatial_dims: dims of the input tensor integrated by the budget,
            e.g. (2, 3, 4) for (B, C, X, Y, Z) or (B, C, X, Y, Z, T) tensors.
        mode: 'additive' (safe default, works for sign-changing channels) or
            'multiplicative' (strictly-positive channels only), or a sequence
            with one mode per channel, e.g. ('multiplicative', 'additive',
            'additive', 'additive') for q = tau*(T^tt, T^tx, T^ty, T^te).
        eps: guard on denominators.

    Forward args:
        q:        (B, C, *rest) prediction.
        budget:   target totals; shape = q reduced over spatial_dims
                  (keepdim or not, both accepted), e.g. (B, C) or (B, C, T).
        weights:  optional m >= 0, broadcastable to q. Where weights == 0 the
                  field is provably untouched (use the fireball mask so vacuum
                  is never edited). Default: uniform.
        cell_volume: scalar V_cell = dx*dy*deta (a constant cancels in
                  'multiplicative' mode and rescales lambda in 'additive').
    """

    def __init__(self,
                 spatial_dims: Sequence[int] = (2, 3, 4),
                 mode: Union[str, Sequence[str]] = "additive",
                 eps: float = 1e-12):
        super().__init__()
        self.spatial_dims = tuple(spatial_dims)
        self.eps = eps
        if isinstance(mode, str):
            self._modes: Optional[tuple] = None
            self._global_mode = mode
        else:
            self._modes = tuple(mode)
            self._global_mode = None
        for m in ([self._global_mode] if self._modes is None else self._modes):
            if m not in ("additive", "multiplicative"):
                raise ValueError(f"unknown mode {m!r}")

    # -- helpers -----------------------------------------------------------
    def _dims(self, q: torch.Tensor) -> tuple:
        return tuple(d % q.dim() for d in self.spatial_dims)

    def _expand(self, t: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Insert singleton spatial dims into a reduced tensor so it
        broadcasts against q (accepts keepdim-shaped input unchanged)."""
        if t.dim() == q.dim():
            return t
        for d in sorted(self._dims(q)):
            t = t.unsqueeze(d)
        return t

    def _project_additive(self, q, budget_k, w, dims, V):
        total = (q * V).sum(dim=dims, keepdim=True)
        denom = (w * V).sum(dim=dims, keepdim=True).clamp_min(self.eps)
        lam = (budget_k - total) / denom
        return q + lam * w

    def _project_multiplicative(self, q, budget_k, dims, V):
        total = (q * V).sum(dim=dims, keepdim=True)
        scale = budget_k / torch.where(total.abs() > self.eps, total,
                                       torch.full_like(total, self.eps))
        return q * scale

    # -- forward -----------------------------------------------------------
    def forward(self,
                q: torch.Tensor,
                budget: torch.Tensor,
                weights: Optional[torch.Tensor] = None,
                cell_volume: float = 1.0) -> torch.Tensor:
        dims = self._dims(q)
        budget_k = self._expand(budget, q)
        w = torch.ones_like(q) if weights is None else weights.to(q.dtype)
        w = w.expand_as(q) if w.dim() == q.dim() else self._expand(w, q).expand_as(q)
        V = cell_volume

        if self._modes is None:
            if self._global_mode == "additive":
                return self._project_additive(q, budget_k, w, dims, V)
            return self._project_multiplicative(q, budget_k, dims, V)

        # per-channel modes (channel axis assumed = 1)
        outs = []
        for c, m in enumerate(self._modes):
            qc = q.narrow(1, c, 1)
            bc = budget_k.narrow(1, c, 1)
            wc = w.narrow(1, c, 1)
            if m == "additive":
                outs.append(self._project_additive(qc, bc, wc, dims, V))
            else:
                outs.append(self._project_multiplicative(qc, bc, dims, V))
        return torch.cat(outs, dim=1)


class WithGlobalConservation(nn.Module):
    """Wrap ANY model so its output is projected onto conservation budgets.

        budget_fn(x, y_pred) -> budget tensor
    receives the model input and raw prediction, and must return the target
    totals (see GlobalConservationProjection.forward for the shape). Typical
    choices:
      * training with ground truth available in x: totals of the target field;
      * physics budget: totals of the initial slice + integrated geometric
        source + boundary flux, with the source integral evaluated
        self-consistently on y_pred (see README);
      * a learned budget head (tiny MLP on global pooled features).

    Stores the last pre-projection drift in `self.last_drift` for logging --
    measure it: a shrinking drift during training means the base model is
    learning conservation; the projection then removes the residual exactly.
    """

    def __init__(self, model: nn.Module,
                 projection: GlobalConservationProjection,
                 budget_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                 weights_fn: Optional[Callable[[torch.Tensor, torch.Tensor],
                                               torch.Tensor]] = None,
                 cell_volume: float = 1.0):
        super().__init__()
        self.model = model
        self.projection = projection
        self.budget_fn = budget_fn
        self.weights_fn = weights_fn
        self.cell_volume = cell_volume
        self.last_drift: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        y = self.model(x, *args, **kwargs)
        budget = self.budget_fn(x, y)
        w = self.weights_fn(x, y) if self.weights_fn is not None else None
        totals = conserved_total(y.detach(), self.projection.spatial_dims,
                                 self.cell_volume)
        self.last_drift = totals - budget.detach().reshape(totals.shape)
        return self.projection(y, budget, weights=w, cell_volume=self.cell_volume)
