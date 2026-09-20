"""The stepping loop, streaming each record straight into the float32 output buffers.

`fv.rollout` stacks every record of `q` (and of `src`) in solver precision and holds them all: at
65x65x33 float64 with 39 frames that is ~180 MB for each, and it scales with `choose_ntau`.  Since
the output is float32 and only needs (e, vx, vy, vz), converting each record as it is produced and
dropping the float64 state costs one pass and bounds the memory at two frame buffers.

The loop is otherwise a line-for-line copy of `rollout` -- same
``min(dtau_cfl, dtau_max, tau_end - tau, next_rec - tau)`` clipping, same `strang_step` call, same
`src` accumulation between records -- so `tests/test_fast_data_evolve.py` can assert the two agree
record for record, and `rollout` stays available for interactive use and parity checks.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from . import fv as _fv
from .convert import freezeout_index, q_to_fno_frame, zero_after_freezeout

__all__ = ["evolve_event", "EvolutionDiverged"]

#: float32 cannot hold more than this, and a training file must never contain inf or NaN
_F32_MAX = float(np.finfo(np.float32).max)


class EvolutionDiverged(RuntimeError):
    """The solver produced a frame that cannot be written as valid training data."""


def _diagnosis(has_source):
    """The two things that actually cause a divergence, named for whichever applies."""
    if has_source:
        return ("The usual cause is a jet deposit landing in a nearly empty cell, where the "
                "Landau match has no subluminal solution. Reduce the parton energy, place it "
                "inside the fireball (source.placement_weight: energy_weighted), or refine the "
                "grid.")
    return ("With no source attached this is almost always a fireball that was evolved far past "
            "freeze-out, where the grid is essentially vacuum and the scheme is not stable. Keep "
            "output.stop_at_freezeout on (those frames are zeroed anyway), or shorten "
            "time.tau_end.")


def _check_frame(frame, k, tau, has_source=False):
    """Refuse to write a frame that is not physical.

    Writing NaN or a superluminal velocity into a training file is worse than failing: the file
    loads, trains, and quietly poisons the model.
    """
    if not np.isfinite(frame).all():
        n = int((~np.isfinite(frame)).sum())
        raise EvolutionDiverged(
            f"frame {k} (tau = {tau:.3f}) has {n} non-finite value(s). {_diagnosis(has_source)}")
    vmax = float(np.abs(frame[1:4]).max())
    if vmax > 1.0:
        raise EvolutionDiverged(
            f"frame {k} (tau = {tau:.3f}) has |v| = {vmax:.4f} > 1: the energy-momentum tensor "
            f"went spacelike. {_diagnosis(has_source)}")
    if float(np.abs(frame).max()) > _F32_MAX:
        raise EvolutionDiverged(
            f"frame {k} (tau = {tau:.3f}) exceeds the float32 range and cannot be stored. "
            f"{_diagnosis(has_source)}")


def evolve_event(q, pi, Pi, tau_grid, grid, eos, *, transport=None, source=None,
                 cfl=0.4, hydro_dtau=None, dtau_max=None, slope_fn=None, speed="local",
                 out=None, src_out=None, T_fo=0.150, freezeout="max_T",
                 zero_tail=True, stop_at_freezeout=True, progress=None):
    """Evolve one event over `tau_grid` (frame 0 is the initial state) into float32 buffers.

    out     : (4, nx, ny, neta, ntau) float32 -- [e, vx, vy, vz]
    src_out : the same shape, or None -- Delta q accumulated per record, contravariant Milne

    `stop_at_freezeout` ends the loop once the fireball has cooled below T_fo everywhere (and,
    with a source, once every droplet has fired).  The frames past freeze-out are zeroed in any
    case, so continuing to step is pure waste -- and it is not harmless waste: a fireball evolved
    far past freeze-out is essentially vacuum on the grid, and the scheme becomes unstable there.
    A central Au+Au event freezes out around tau = 4 fm and diverges around tau = 9 if it is
    made to keep going.

    Returns a diagnostics dict, including the freeze-out index the writer needs.
    """
    slope_fn = slope_fn or _fv.minmod_slope
    tau_grid = [float(t) for t in tau_grid]
    T = len(tau_grid)
    nx, ny, nz = grid.nx, grid.ny, grid.neta
    if out is None:
        out = np.zeros((4, nx, ny, nz, T), dtype=np.float32)
    if src_out is None and source is not None:
        src_out = np.zeros((4, nx, ny, nz, T), dtype=np.float32)

    t0 = time.perf_counter()
    tau = tau_grid[0]
    dudtau = None
    T_max = np.zeros(T)
    P_cart = np.zeros((T, 4))
    n_steps = 0
    dtau_seen = []
    stopped_early = None

    has_source = source is not None
    frame, temp = q_to_fno_frame(q, pi, Pi, tau, grid, eos)
    f0 = frame[0].detach().cpu().numpy()
    _check_frame(f0, 0, tau, has_source)
    out[..., 0] = f0.astype(np.float32)
    T_max[0] = float(temp.max())

    src_acc = torch.zeros_like(q) if source is not None else None
    P_acc = np.zeros(4)

    for k in range(1, T):
        tau_rec = tau_grid[k]
        while tau < tau_rec - 1e-12:
            dtau = hydro_dtau if hydro_dtau is not None else grid.max_dtau(tau, cfl)
            if dtau_max is not None:
                dtau = min(dtau, dtau_max)
            dtau = min(dtau, tau_rec - tau)
            if hydro_dtau is not None and abs(dtau - hydro_dtau) > 1e-12 and dtau < hydro_dtau:
                # A fixed step was requested but the record boundary cut it short.  That is only
                # a problem for mode="xscape", whose window assumes the C++'s uniform grid; the
                # config validator forbids that combination, so this is a belt-and-braces note.
                pass
            q, pi, Pi, dudtau = _fv.strang_step(q, pi, Pi, tau, dtau, grid, eos, transport,
                                                slope_fn, source, dudtau, speed)
            if source is not None and source.last_dq is not None:
                src_acc = src_acc + source.last_dq
                P_acc += _fv.cartesian_four_momentum(source.last_dq, tau + dtau, grid)[0] \
                    .detach().cpu().numpy()
                if hasattr(source, "frame_index"):
                    source.frame_index[source.fired & (source.frame_index < 0)] = k
            tau += dtau
            n_steps += 1
            dtau_seen.append(dtau)

        frame, temp = q_to_fno_frame(q, pi, Pi, tau, grid, eos)
        f = frame[0].detach().cpu().numpy()
        _check_frame(f, k, tau, has_source)
        out[..., k] = f.astype(np.float32)
        T_max[k] = float(temp.max()) if freezeout != "central_T" else \
            float(temp[0, nx // 2, ny // 2, nz // 2])
        if src_out is not None:
            src_out[..., k] = src_acc[0].detach().cpu().numpy().astype(np.float32)
            P_cart[k] = P_acc
            src_acc = torch.zeros_like(q)
            P_acc = np.zeros(4)
        if progress is not None:
            progress(k, T, tau)

        if stop_at_freezeout and T_max[k] < T_fo and freezeout != "never":
            # Everything from here on is zeroed anyway.  Wait for any droplet still to come,
            # since a deposit can reheat the medium after the background has frozen out.
            pending = bool(has_source and hasattr(source, "fired") and not source.fired.all())
            if not pending:
                stopped_early = k
                break

    if source is not None and hasattr(source, "finalize"):
        source.finalize(tau_end=tau_grid[-1])

    ntau_fo = T if freezeout == "never" else freezeout_index(T_max, T_fo)
    tau_fo = tau_grid[min(ntau_fo, T) - 1]
    if zero_tail and freezeout != "never":
        zero_after_freezeout(out, ntau_fo, src_out)

    vmax = float(np.abs(out[1:4, ..., :max(ntau_fo, 1)]).max()) if out.size else 0.0
    return {
        "ntau_freezeout": int(ntau_fo),
        "tau_freezeout": float(tau_fo),
        "frozen_out": bool(ntau_fo < T),
        "T_max": T_max,
        "P_cart": P_cart,
        "n_steps": int(n_steps),
        "dtau_min": float(min(dtau_seen)) if dtau_seen else 0.0,
        "dtau_max": float(max(dtau_seen)) if dtau_seen else 0.0,
        "v_max": vmax,
        "stopped_early_at": stopped_early,
        "frames_skipped": (T - 1 - stopped_early) if stopped_early is not None else 0,
        "wall_s": time.perf_counter() - t0,
        "arr": out,
        "src": src_out,
    }
