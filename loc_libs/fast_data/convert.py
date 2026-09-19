"""Conserved hydro state -> the FNO4d training channels, plus the freeze-out policy.

The single subtlety, and the one worth testing hardest: the FV solver carries the CONTRAVARIANT
Milne component u^eta (units 1/fm), while MUSIC -- and therefore the training data -- is written
in terms of the ORTHONORMAL Milne component ueta = tau * u^eta, from which the Cartesian lab
three-velocities follow.  Getting the factor of tau wrong yields data that is finite, smooth and
has |v| < 1 everywhere, and is simply wrong; `tests/test_fast_data_convert.py` pins it down with a
fluid at rest in the lab at eta != 0, which must give v = 0 exactly.

Reference (X-SCAPE src/root/FastRootBulkWriter.cc:146-148 via
external_packages/music4gpu/src/HydroinfoMUSIC.cpp:316-329):

    utau = sqrt(1 + ux^2 + uy^2 + ueta^2)
    uz   = utau*sinh(eta) + ueta*cosh(eta)
    ut   = utau*cosh(eta) + ueta*sinh(eta)
    vx, vy, vz = ux/ut, uy/ut, uz/ut
"""

from __future__ import annotations

import numpy as np
import torch

from . import fv as _fv

__all__ = ["q_to_fno_frame", "freezeout_index", "zero_after_freezeout", "cartesian_P_of_source"]


def q_to_fno_frame(q, pi, Pi, tau, grid, eos, prim=None):
    """-> (frame (B,4,X,Y,Z) = [e, vx, vy, vz], T (B,X,Y,Z)).

    `frame` is in the FNO4d channel order with Cartesian LAB three-velocities; `T` is the
    temperature in GeV, used for the freeze-out test.
    """
    if prim is None:
        prim = _fv.primitive_recovery(q, pi, Pi, tau, eos)
    e = prim["e"]
    ux, uy = prim["u_x"], prim["u_y"]
    ueta = tau * prim["u_eta"]                 # contravariant u^eta -> orthonormal
    utau = prim["u_tau"]                       # == sqrt(1 + ux^2 + uy^2 + ueta^2)

    eta = grid.eta.view(1, 1, 1, -1)           # (1,1,1,Z), broadcasting over (B,X,Y,Z)
    ch, sh = torch.cosh(eta), torch.sinh(eta)
    ut = utau * ch + ueta * sh
    uz = utau * sh + ueta * ch
    frame = torch.stack([e, ux / ut, uy / ut, uz / ut], dim=1)
    return frame, prim["T"]


def freezeout_index(T_max_per_frame, T_fo=0.150):
    """1 + the index of the last frame whose peak temperature is still >= T_fo (1 if never).

    Reproduces the relation measured on data/dAu_25ev_mb.h5, where for every event
    `ntau_freezeout == (non-zero frames) + 1` and `tau_freezeout == tau_min + (n-1)*dtau`.
    The reduction over cells is a MAX, not the central cell: a tilted Glauber fireball's hot spot
    is not at the origin, and `ntau_freezeout` in the reference data is a whole-fireball lifetime.
    """
    above = np.nonzero(np.asarray(T_max_per_frame) >= float(T_fo))[0]
    return int(above[-1] + 1) if above.size else 1


def zero_after_freezeout(arr, ntau_fo, *extra):
    """Zero every channel from frame `ntau_fo` onward, in place, on `arr` and any `extra` arrays.

    The solver does not stop at freeze-out -- it keeps evolving a cold fluid -- so this is a
    deliberate post-process that makes the file look like MUSIC output.  It is what
    loc_libs/data/dataset.py:live_tau_lengths reads, since that thresholds channel 0 rather than
    consulting `ntau_freezeout`.
    """
    n = int(ntau_fo)
    if n < arr.shape[-1]:
        arr[..., n:] = 0.0
        for a in extra:
            if a is not None:
                a[..., n:] = 0.0
    return arr


def cartesian_P_of_source(S_frame, tau, grid):
    """Total Cartesian (P^t, P^x, P^y, P^z) in GeV carried by one source frame.

    `S_frame` is (4,X,Y,Z) of Delta q = Delta(tau*T^{tau nu}) in contravariant Milne, so with
    dV = dx*dy*deta (the same weight fv.cartesian_four_momentum uses):

        P^t = sum dV (cosh(eta) S^tau + tau sinh(eta) S^eta)
        P^z = sum dV (sinh(eta) S^tau + tau cosh(eta) S^eta)
    """
    S = np.asarray(S_frame, dtype=np.float64)
    eta = np.asarray(grid.eta.detach().cpu(), dtype=np.float64).reshape(1, 1, -1)
    ch, sh = np.cosh(eta), np.sinh(eta)
    dV = float(grid.dx) * float(grid.dy) * float(grid.deta)
    Pt = np.sum(ch * S[0] + tau * sh * S[3]) * dV
    Pz = np.sum(sh * S[0] + tau * ch * S[3]) * dV
    return np.array([Pt, np.sum(S[1]) * dV, np.sum(S[2]) * dV, Pz], dtype=np.float64)
