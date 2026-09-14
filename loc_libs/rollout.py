"""Growing-prefix autoregressive rollout, and the teacher-forced comparison.

PLAN_iterative_rollout.md §8 D.  The headline number of the whole rollout
programme is the **teacher-forced vs. rollout gap**: how far a model drifts when
it is fed its own predictions instead of the truth.  That divergence *is* the
exposure bias, and it is what any mitigation (§8 E) has to shrink.  Nothing
measured it before this module.

Why growing prefix and not a sliding window
-------------------------------------------
With ``n_layers=7`` the causal trunk's temporal receptive field is
``1 + sum(2^k) = 128``, far larger than ``T = 38``.  A sliding window of length
``W < RF`` would put the causal conv's left zero-padding where it never sat
during training — out of distribution by construction.  Growing prefix keeps
every step in distribution, and the **prefix-truncation identity**
(``model(x)[..., :k+1] == model(x[..., :k+1])``, a direct consequence of
causality) makes rollout step ``k`` the exact computation training performed at
position ``k``.  It costs ``O(T^2/2)`` per-slice passes, which is affordable at
this T.

Normalisation
-------------
The rollout iterates in **normalised** space and inverts once on the assembled
trajectory.  Per-step invert/re-normalise would be equivalent only for the
analytic normalizers and is actively wrong for the single-slice case: several
variants mis-handle a length-1 tau axis (they derive tau positionally, so slice
``k`` is treated as tau_0).  Assembling first avoids the whole class of bug.

A precision caveat worth knowing
--------------------------------
Growing prefix changes the batch shape at every step, and some GPU kernels are
batch-shape dependent: a 1x1 ``nn.Conv3d`` on this machine gives results ~1e-4
apart between a one-slice and a nine-slice call with identical weights, where a
channel-wise ``nn.Linear`` agrees to ~1e-8.  That sets the floor on any
rollout-vs-teacher-forcing comparison, and it is why the pointwise stages of
``LogLoTauEta`` are Linear.  If a model shows a nonzero gap at step 0 — where
both methods see the same real ``u_0`` and must agree exactly — suspect this
before suspecting exposure bias.

Not to be confused with
-----------------------
``ModelEval.ar_rollout`` (``model_eval.py``) is an unused placeholder — single
event, numpy, hardcoded one-slice history, cannot serve a sequence model.
``train/apply.py:iter_model_result`` chains blocks by re-repeating the last slice
and bypasses the normalizer: precedent, not foundation.
"""

import numpy as np
import torch

__all__ = ['growing_prefix_rollout', 'teacher_forced', 'rollout_gap']


def _as_batch(events):
    """(N, C, X, Y, Z, T) float32 ndarray from anything indexable."""
    arr = np.asarray(events, dtype=np.float32)
    if arr.ndim != 6:
        raise ValueError(f'expected (N, C, X, Y, Z, T), got shape {arr.shape}')
    return arr


@torch.no_grad()
def growing_prefix_rollout(model, events, normalizer, device, *, n_steps=None,
                           batch_size=1, tau_min=None, dtau=None,
                           progress=None):
    """Roll the model forward from tau_0 alone, feeding it its own output.

    Seed with ``u_0``, call the model, take output ``[..., -1:]``, append, repeat
    — so step ``k`` runs on a length-``k+1`` prefix of real-then-predicted
    slices.

    Parameters
    ----------
    model : torch.nn.Module
        Maps ``(B, C, X, Y, Z, W) -> (B, C, X, Y, Z, W)``.  Must be tau-safe
        (causal or Markovian); rolling a tau-mixing model is meaningless.
    events : ndarray
        ``(N, C, X, Y, Z, T)`` **raw** (unnormalised) events.
    normalizer : Normalizer | None
        Applied to the whole event before rolling, and inverted once on the
        assembled trajectory.
    n_steps : int | None
        Number of steps to predict (default ``T - 1``, the whole trajectory).
    tau_min, dtau : float, optional
        Physical grid.  When given, each call passes the prefix's tau labels as
        ``tau=``, so a model with tau embeddings sees the right coordinates at
        every prefix length instead of a grid pinned to one W.

    Returns
    -------
    (N, C, X, Y, Z, n_steps) ndarray in **physical** units — the predicted
    trajectory, excluding the seed slice, aligned with ``events[..., 1:]``.
    """
    raw = _as_batch(events)
    N, C, X, Y, Z, T = raw.shape
    n_steps = (T - 1) if n_steps is None else int(n_steps)
    if not 1 <= n_steps <= T - 1:
        raise ValueError(f'n_steps must satisfy 1 <= n <= T-1 = {T - 1}, got {n_steps}')

    norm = raw if normalizer is None or getattr(normalizer, 'name', 'none') == 'none' \
        else np.asarray(normalizer.transform(raw), dtype=np.float32)

    out = np.empty((N, C, X, Y, Z, n_steps), dtype=np.float32)
    model.eval()
    for lo in range(0, N, batch_size):
        hi = min(lo + batch_size, N)
        # prefix starts as the seed slice u_0 and grows by one predicted slice
        prefix = torch.from_numpy(np.ascontiguousarray(norm[lo:hi, ..., :1])).to(device)
        for k in range(n_steps):
            kwargs = {}
            if tau_min is not None and dtau is not None:
                kwargs['tau'] = torch.as_tensor(
                    tau_min + dtau * np.arange(prefix.shape[-1]),
                    dtype=prefix.dtype, device=device)
            nxt = model(prefix, **kwargs)[..., -1:]
            out[lo:hi, ..., k:k + 1] = nxt.detach().cpu().numpy()
            prefix = torch.cat([prefix, nxt], dim=-1)
            if progress is not None:
                progress(lo, k)
        del prefix

    if normalizer is not None and getattr(normalizer, 'name', 'none') != 'none':
        # Invert once on the assembled trajectory: a single-slice inverse is
        # silently wrong for several normalizer variants (they derive tau
        # positionally, so every slice would be treated as tau_0).
        seeded = np.concatenate([norm[..., :1], out], axis=-1)
        out = np.asarray(normalizer.inverse(seeded), dtype=np.float32)[..., 1:]
    return out


@torch.no_grad()
def teacher_forced(model, events, normalizer, device, *, n_steps=None,
                   batch_size=1, tau_min=None, dtau=None):
    """One pass on the true prefix — the reference the rollout is compared to.

    ``x = u_0..u_{T-2}`` in one call, so every position is conditioned on real
    history.  This is the ``windowing: autoregressive`` training task evaluated
    without any feedback, and the difference from
    :func:`growing_prefix_rollout` on the same events is the exposure bias.
    """
    raw = _as_batch(events)
    N, C, X, Y, Z, T = raw.shape
    n_steps = (T - 1) if n_steps is None else int(n_steps)
    if not 1 <= n_steps <= T - 1:
        raise ValueError(f'n_steps must satisfy 1 <= n <= T-1 = {T - 1}, got {n_steps}')

    norm = raw if normalizer is None or getattr(normalizer, 'name', 'none') == 'none' \
        else np.asarray(normalizer.transform(raw), dtype=np.float32)

    out = np.empty((N, C, X, Y, Z, n_steps), dtype=np.float32)
    model.eval()
    for lo in range(0, N, batch_size):
        hi = min(lo + batch_size, N)
        x = torch.from_numpy(
            np.ascontiguousarray(norm[lo:hi, ..., :n_steps])).to(device)
        kwargs = {}
        if tau_min is not None and dtau is not None:
            kwargs['tau'] = torch.as_tensor(tau_min + dtau * np.arange(n_steps),
                                            dtype=x.dtype, device=device)
        out[lo:hi] = model(x, **kwargs).detach().cpu().numpy()
        del x

    if normalizer is not None and getattr(normalizer, 'name', 'none') != 'none':
        seeded = np.concatenate([norm[..., :1], out], axis=-1)
        out = np.asarray(normalizer.inverse(seeded), dtype=np.float32)[..., 1:]
    return out


def rollout_gap(pred_rollout, pred_teacher, truth, *, channel=0, eps=1e-12,
                min_live_frac=0.5):
    """Per-tau relative error of the volume-averaged field, both ways.

    The gate of PLAN_iterative_rollout.md §9: "per-tau relative error of the
    volume-averaged ``e`` from one-pass teacher forcing vs growing-prefix
    rollout on the same events".  A teacher-forced curve that stays flat while
    the rollout curve climbs with tau is exposure bias, and its size is the
    budget §8 E has to work with.

    **Freeze-out padding is excluded.**  Events do not share a lifetime — the
    HDF5 carries a per-event ``ntau_freezeout`` and every event is zero-padded
    out to a common tau axis — so past an event's own freeze-out the truth is
    structurally zero and a *relative* error divides by it.  Left in, those bins
    produce numbers like 1e11 that swamp the curve and make the headline gap
    meaningless.  An event's tau step counts only while it is still live, and a
    tau step is reported only while at least ``min_live_frac`` of events are.

    Parameters
    ----------
    pred_rollout, pred_teacher, truth : (N, C, X, Y, Z, n_steps) arrays
        Physical units, aligned on the same tau steps.
    channel : int
        Which field to score (0 = energy density).
    min_live_frac : float
        Report a tau step only when at least this fraction of events has not yet
        frozen out.  ``0`` reports every step.

    Returns
    -------
    dict with per-tau arrays ``rollout``, ``teacher``, ``gap`` (``nan`` at
    excluded steps) and ``live_frac``, the scalars ``final_gap`` / ``mean_gap``
    / ``final_rollout`` / ``final_teacher`` evaluated over reported steps only,
    and ``n_steps_reported``.
    """
    if not (pred_rollout.shape == pred_teacher.shape == truth.shape):
        raise ValueError(f'shape mismatch: rollout {pred_rollout.shape}, '
                         f'teacher {pred_teacher.shape}, truth {truth.shape}')

    # An event is live at tau step k while its truth is not identically zero.
    live = np.abs(truth[:, channel]).max(axis=(1, 2, 3)) > 0        # (N, n_steps)
    n_live = live.sum(axis=0)
    live_frac = n_live / truth.shape[0]
    keep = live_frac >= min_live_frac

    t = truth[:, channel].mean(axis=(1, 2, 3))                      # (N, n_steps)

    def _curve(pred):
        p = pred[:, channel].mean(axis=(1, 2, 3))
        rel = np.abs(p - t) / np.maximum(np.abs(t), eps)
        # average over live events only, then blank the under-populated steps
        summed = np.where(live, rel, 0.0).sum(axis=0)
        out = np.divide(summed, np.maximum(n_live, 1),
                        out=np.full(rel.shape[1], np.nan), where=(n_live > 0))
        return np.where(keep, out, np.nan)

    roll, teach = _curve(pred_rollout), _curve(pred_teacher)
    gap = roll - teach
    kept = np.flatnonzero(keep & np.isfinite(gap))
    if kept.size == 0:
        raise ValueError(
            f'no tau step has at least {min_live_frac:.0%} of events live — '
            f'every step is past freeze-out.  Lower min_live_frac, or check '
            f'that truth is the raw (unpadded-at-the-front) trajectory.')
    last = int(kept[-1])
    return {'rollout': roll, 'teacher': teach, 'gap': gap,
            'live_frac': live_frac,
            'final_gap': float(gap[last]),
            'mean_gap': float(np.nanmean(gap[kept])),
            'final_rollout': float(roll[last]), 'final_teacher': float(teach[last]),
            'n_steps_reported': int(kept.size), 'last_step_reported': last}
