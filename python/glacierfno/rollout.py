"""Growing-prefix autoregressive rollout, and the teacher-forced comparison.

PLAN_iterative_rollout.md §8 D.  The headline number of the whole rollout
programme is the **teacher-forced vs. rollout gap**: how far a model drifts when
it is fed its own predictions instead of the truth.  That divergence *is* the
exposure bias, and it is what any mitigation (§8 E) has to shrink.  Nothing
measured it before this module.

Which of these can you actually run in a simulation?
-----------------------------------------------------
Only the rollout.  In a real run you have the initial condition and nothing else,
so the distinction is not stylistic:

    function                     needs            use
    ---------------------------  ---------------  --------------------------
    rollout_from_ic              u_0 only         **deployment**
    growing_prefix_rollout       u_0 only         deployment (same thing,
                                                  seeded from a full array)
    teacher_forced               the TRUE traj.   **diagnostic only**

:func:`teacher_forced` feeds the model the real ``u_0 .. u_{T-2}`` at every
position.  You do not have those at inference time — that is the whole problem —
so it can never be a prediction path.  It exists for two reasons: it is the
*training* regime (during training you do have the truth), and at evaluation it
is the **ceiling**, answering "how well does this one-step map do when handed
perfect history?".  A rollout alone cannot separate one-step error from
accumulated drift; running both on the same events and subtracting does, which is
:func:`rollout_gap`.

The two training regimes lead to two different deployment paths, and they do not
cross:

    trained with `trajectory`      -> deploy eval.run_inference(trajectory)
                                      learns f(u_0, tau_k), a direct IC -> tau_k
                                      jump; cannot be iterated, because it only
                                      ever saw a CONSTANT input field.
    trained with `autoregressive`  -> deploy rollout_from_ic
    / `window` / `pair`               learns u_k -> u_{k+1}, which you iterate;
                                      cannot do the one-shot jump, because it
                                      never saw a constant input either.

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

from .norm_utils import shifted_normalizer

__all__ = ['rollout_from_ic', 'growing_prefix_rollout', 'teacher_forced',
           'rollout_gap']


def _as_batch(events):
    """(N, C, X, Y, Z, T) float32 ndarray from anything indexable."""
    arr = np.asarray(events, dtype=np.float32)
    if arr.ndim != 6:
        raise ValueError(f'expected (N, C, X, Y, Z, T), got shape {arr.shape}')
    return arr


@torch.no_grad()
def rollout_from_ic(model, u0, n_steps, normalizer, device, *,
                    batch_size=1, tau_min=None, dtau=None, progress=None,
                    tau_index0=0, perturb=None):
    """Predict ``n_steps`` forward from the initial condition alone.

    **This is the deployment entry point.**  It is the only function here that a
    real simulation can call, because it is the only one whose input is what a
    real simulation has: ``u_0``, and afterwards the model's own predictions.

    Seed with ``u_0``, call the model, take output ``[..., -1:]``, append, repeat
    — so step ``k`` runs on a length-``k+1`` prefix of one real slice followed by
    ``k`` predicted ones.

    Parameters
    ----------
    model : torch.nn.Module
        Maps ``(B, C, X, Y, Z, W) -> (B, C, X, Y, Z, W)``, trained with an
        autoregressive windowing mode.  Must be tau-safe (causal or Markovian);
        rolling a tau-mixing model corresponds to no training-time computation.
        A ``trajectory``-trained model must **not** be rolled: it only ever saw a
        constant input field, so a predicted ``u_k`` is out of distribution.
    u0 : ndarray
        ``(N, C, X, Y, Z, 1)`` or ``(N, C, X, Y, Z)`` — **raw** (unnormalised)
        initial condition, at the physical time ``tau_min``.
    n_steps : int
        How many steps to predict.  The result covers
        ``tau_min + dtau, ..., tau_min + n_steps*dtau``.
    normalizer : Normalizer | None
        Applied to the seed, and inverted once on the assembled trajectory.
    tau_min, dtau : float, optional
        Physical grid, with ``tau_min`` the time of the seed.  When given, each
        call passes the prefix's own tau labels as ``tau=``, so a model with tau
        embeddings sees the right coordinates at every prefix length rather than
        a grid pinned to one window width.
    tau_index0 : int
        Index of the seed **in the normalizer's own tau grid**.  0 (default)
        means the seed is the initial condition.  Set it when restarting
        mid-trajectory — from a saved state, or from a previous rollout you have
        modified — because every normalizer here indexes its per-tau factors
        positionally and would otherwise treat the seed as tau_0.  Measured cost
        of getting this wrong: 12-18% at tau indices 5-15, growing with the
        index, silently.  ``tau_min`` should be the seed's physical time either
        way; the two are independent (one labels the embedding, the other the
        normalizer).
    perturb : callable | None
        ``perturb(u_phys, step, tau) -> u_phys``, called on each newly predicted
        slice **in physical units** before it is fed back, with ``u_phys`` of
        shape ``(n, C, X, Y, Z, 1)``, ``step`` the 0-based step index and ``tau``
        its physical time.  Note ``n`` is the **batch chunk**, not ``N``: the hook
        fires once per (chunk, step), so with ``batch_size=1`` it is called once
        per event per step.  Pass ``batch_size=N`` if a source has to see all
        events at once.  This is the seam for injecting a source mid-rollout
        (``PLAN_jet_source.md`` Step 4's ``inject_source``): modify and return
        the array, or return it unchanged.

        It costs one correctly-shifted single-slice inverse and transform per
        step, which is why it is opt-in: without it the rollout iterates entirely
        in normalised space and inverts once at the end.

    Returns
    -------
    (N, C, X, Y, Z, n_steps) ndarray in **physical** units, excluding the seed.

    Examples
    --------
    >>> pred = rollout_from_ic(model, ic, n_steps=37, normalizer=nz,
    ...                        device=dev, tau_min=0.58, dtau=0.1)
    >>> pred.shape[-1]
    37

    Restarting from a modified state at tau index 12, injecting at step 3:

    >>> def inject(u, step, tau):
    ...     if step == 3:
    ...         u[..., 0, :, :, :, :] += deposit       # energy density
    ...     return u
    >>> pred = rollout_from_ic(model, state_k, 25, nz, dev, tau_min=1.78,
    ...                        dtau=0.1, tau_index0=12, perturb=inject)
    """
    u0 = np.asarray(u0, dtype=np.float32)
    if u0.ndim == 5:
        u0 = u0[..., None]
    if u0.ndim != 6 or u0.shape[-1] != 1:
        raise ValueError(
            f'u0 must be (N, C, X, Y, Z, 1) or (N, C, X, Y, Z); got {u0.shape}.  '
            f'Pass ONE slice — the initial condition — not a trajectory.')
    n_steps = int(n_steps)
    if n_steps < 1:
        raise ValueError(f'n_steps must be >= 1, got {n_steps}')

    use_norm = normalizer is not None and getattr(normalizer, 'name', 'none') != 'none'
    # The normalizers index their per-tau factors POSITIONALLY, so a segment must
    # be handed a normalizer whose tau index 0 is the segment's own start.
    # shifted_normalizer does that (and is a no-op copy at tau_index0 == 0); the
    # naive length-1 transform would treat the seed as tau_0 whatever its real
    # time.  The whole assembled trajectory is inverted once at the end through
    # the same shifted normalizer.
    seg_norm = shifted_normalizer(normalizer, tau_index0, n_steps + 1) if use_norm else None
    seed = np.asarray(shifted_normalizer(normalizer, tau_index0, 1).transform(u0),
                      dtype=np.float32) if use_norm else u0

    N, C, X, Y, Z, _ = seed.shape
    out = np.empty((N, C, X, Y, Z, n_steps), dtype=np.float32)
    model.eval()
    for lo in range(0, N, batch_size):
        hi = min(lo + batch_size, N)
        prefix = torch.from_numpy(np.ascontiguousarray(seed[lo:hi])).to(device)
        for k in range(n_steps):
            kwargs = {}
            if tau_min is not None and dtau is not None:
                kwargs['tau'] = torch.as_tensor(
                    tau_min + dtau * np.arange(prefix.shape[-1]),
                    dtype=prefix.dtype, device=device)
            nxt = model(prefix, **kwargs)[..., -1:]
            if perturb is not None:
                # Hand the caller PHYSICAL units at this slice's own tau, then
                # renormalise at the same index -- both through a normalizer
                # shifted to tau_index0 + k + 1, or the factors would be those of
                # tau_0.
                idx = tau_index0 + k + 1
                nz_k = shifted_normalizer(normalizer, idx, 1) if use_norm else None
                phys = nxt.detach().cpu().numpy()
                if nz_k is not None:
                    phys = np.asarray(nz_k.inverse(phys), dtype=np.float32)
                tau_k = None if (tau_min is None or dtau is None) else tau_min + dtau * (k + 1)
                phys = np.ascontiguousarray(
                    np.asarray(perturb(phys, k, tau_k), dtype=np.float32))
                if phys.shape != tuple(nxt.shape):
                    raise ValueError(
                        f'perturb returned shape {phys.shape}, expected '
                        f'{tuple(nxt.shape)} — it must modify the slice in place '
                        f'or return one of the same shape.')
                if nz_k is not None:
                    phys = np.asarray(nz_k.transform(phys), dtype=np.float32)
                nxt = torch.from_numpy(np.ascontiguousarray(phys)).to(device)
            out[lo:hi, ..., k:k + 1] = nxt.detach().cpu().numpy()
            prefix = torch.cat([prefix, nxt], dim=-1)
            if progress is not None:
                progress(lo, k)
        del prefix

    if use_norm:
        # Invert once on the assembled trajectory, through the normalizer shifted
        # to the seed's index so its per-tau factors line up with the segment.
        out = np.asarray(seg_norm.inverse(np.concatenate([seed, out], axis=-1)),
                         dtype=np.float32)[..., 1:]
    return out


@torch.no_grad()
def growing_prefix_rollout(model, events, normalizer, device, *, n_steps=None,
                           batch_size=1, tau_min=None, dtau=None,
                           progress=None, tau_index0=0, perturb=None):
    """Roll forward from ``events[..., :1]`` — the evaluation-shaped wrapper.

    Identical computation to :func:`rollout_from_ic`, which it delegates to; it
    only takes a whole ``(N, C, X, Y, Z, T)`` array so it lines up with the
    ground truth an evaluation already holds, and defaults ``n_steps`` to
    ``T - 1``.  **Everything after slice 0 is ignored** — pass ``NaN`` there and
    the result is unchanged — so this is still a rollout in the honest sense, not
    a disguised teacher forcing.

    Use :func:`rollout_from_ic` in a simulation, where allocating a full-length
    array just to say "predict T-1 steps" would be the wrong signature.

    Returns
    -------
    (N, C, X, Y, Z, n_steps) ndarray in **physical** units, aligned with
    ``events[..., 1:1+n_steps]``.
    """
    raw = _as_batch(events)
    T = raw.shape[-1]
    n_steps = (T - 1) if n_steps is None else int(n_steps)
    if not 1 <= n_steps <= T - 1:
        raise ValueError(f'n_steps must satisfy 1 <= n <= T-1 = {T - 1}, got {n_steps}')
    return rollout_from_ic(model, raw[..., :1], n_steps, normalizer, device,
                           batch_size=batch_size, tau_min=tau_min, dtau=dtau,
                           progress=progress, tau_index0=tau_index0,
                           perturb=perturb)


@torch.no_grad()
def teacher_forced(model, events, normalizer, device, *, n_steps=None,
                   batch_size=1, tau_min=None, dtau=None):
    """One pass on the true prefix — **a diagnostic, not a prediction path.**

    ``x = u_0..u_{T-2}`` in one call, so every position is conditioned on real
    history.  That history is exactly what a simulation does not have, so this
    can never be deployed; feed it an initial condition alone and the output is
    all NaN.  It is here as the *ceiling*: how well the one-step map does when
    handed perfect history.  Subtracting it from a rollout on the same events is
    what separates one-step error from accumulated drift — see
    :func:`rollout_gap`.

    It is also the ``windowing: autoregressive`` training task evaluated without
    feedback, which is why the gap to the rollout is precisely the train/deploy
    mismatch.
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
