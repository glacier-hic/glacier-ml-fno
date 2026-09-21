#!/usr/bin/env python
"""The viscous-Gubser convergence ladder, and the substep scan that goes with it.

`fv.test_gubser_viscous` is a *gate*: it runs n = 32/64 so the self-test stays inside a minute,
and its docstring quotes a ladder someone ran by hand.  This is that ladder, runnable, because
a number nobody can re-measure is not a baseline.

Two instruments, both L1 relative against the Marrochio et al. semi-analytic solution, inside
|r| < 4 fm over tau = 1 -> 2 fm:

    python gubser_ladder.py --n 64 128 256 512        # refine space (and, via CFL, time)
    python gubser_ladder.py --fixed-n 128 \
           --dtau-max 0.05 0.02 0.01 0.005 0.002      # refine ONLY time

The second is the one that earns its keep.  Refining both at once cannot tell a spatial error
from a temporal one, and the question this exists to answer -- what limits pi -- is exactly
that distinction.  Switches for the two usual suspects:

    --no-guards      pi_rho_max = pi_e_min = None; is the stall the vacuum regulator?
    --rmask 1.0      tighten the L1 mask; is the stall in the dilute outer ring?
    --ideal          ideal solver against the eta/s = 0 reference, as a control
    --pi-advection upwind    swap the stencil pi is advected with
    --r-bins 8       report the error per annulus instead of one masked total, so a stall can
                     be *located*.  Run two resolutions and compare bin by bin.
    --slope zero     first-order reconstruction instead of minmod.  Not a scheme anyone wants,
                     but an error that GROWS under refinement smells like a limiter changing
                     which branch it takes, and this is the cheapest way to ask.
    --lbox 32        a bigger box at the same dx -- locality says the mask cannot know, so a
                     difference here would mean the boundary is reaching further than it should.
    --dxu-order 4    keep the solver's own u but difference it to FOURTH order instead of
                     second.  This is the well-posed version of --exact-dxu: same velocity
                     field, only the stencil changes, so the answer is about the
                     discretisation and not about a mismatch between two different u's.
                     Prefer it.  If the stall is the gradient stencil it must move here.
    --exact-dxu      replace the numerical spatial d_i u by the exact Gubser ones, keeping the
                     solver's own u everywhere else.  This is PLAN_fv_vs_music_next.md B1(b):
                     the row of test_gubser_viscous's History table reading "the spatial
                     velocity gradients (freezing them to exact values changed nothing)" was
                     measured while the pre-fix d_tau u dominated, so it only ever established
                     "not the biggest term in 2025".  Read it with care: the exact gradients
                     belong to a velocity field the solver does not have, so at coarse n this
                     measures that inconsistency as much as anything.
    --limiter-stats  report, per annulus, the fraction of cells where `minmod_slope` zeroed the
                     slope.  It does that wherever the one-sided differences disagree in sign,
                     i.e. at every local extremum -- dropping the reconstruction to first order
                     in cells whose POSITION moves as the grid is refined.  The ideal sector
                     only ever integrates that field; the shear sector DIFFERENTIATES it.
    --metric norm    measure node-free quantities instead of single Cartesian components.
                     pi^xx and u^x both CHANGE SIGN across the transverse plane, and an L1
                     relative error whose reference nearly cancels says as much about the
                     cancellation as about the solver.  `norm` uses the transverse speed
                     sqrt(u_x^2 + u_y^2) and the sum of |pi^{ab}| over all ten stored
                     components, neither of which has a node.

Measured on one M3 Max, float64 CPU, at the shipped defaults -- see README_FastData.md for the
tables and what they mean.  n = 512 takes ~5 minutes; everything else is seconds.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loc_libs"))

import numpy as np
import torch

from fast_data import fv as _fv
from fast_data import gubser as _gub
from fast_data.fv import (HBARC, ConformalEoS, Grid, Transport, conserved_from_primitives,
                          minmod_slope, pi_full, primitive_recovery, rollout, zero_slope)

# The reference's parameters, identical to fv.test_gubser_viscous so the two are comparable.
ETA_S, C_RELAX, THAT0, QG = 0.2, 5.0, 1.2, 1.0
TAU0, TAU1, LBOX, RMASK, NETA = 1.0, 2.0, 16.0, 4.0, 3


def _fields(tau, g, That_fn, pibar_fn, dt, dev):
    """The exact solution on g's nodes, in the solver's own variables and units."""
    xs = g.x.detach().cpu().numpy()[:, None, None]
    ys = g.y.detach().cpu().numpy()[None, :, None]
    f = _gub.gubser_fields(tau, xs, ys, QG, That_fn, pibar_fn, _gub.A_E_DEFAULT)
    T = lambda a: torch.as_tensor(np.ascontiguousarray(np.broadcast_to(a, (g.nx, g.ny, g.neta))),
                                  dtype=dt, device=dev).unsqueeze(0)
    e = T(f["e"]) * HBARC                              # fm^-4 -> GeV/fm^3
    u = torch.cat([T(f["utau"]), T(f["ux"]), T(f["uy"]), T(f["ueta"])], 0).unsqueeze(0)
    z = torch.zeros_like(e)
    pi10 = torch.cat([T(f["pitautau"]), T(f["pitaux"]), T(f["pitauy"]), z,
                      T(f["pixx"]), T(f["pixy"]), z, T(f["piyy"]), z,
                      T(f["tau2_pietaeta"]) / tau ** 2], 0).unsqueeze(0) * HBARC
    return e, u, pi10


def _exact_dxu(tau, g, That_fn, pibar_fn, dt, dev, h=1e-5):
    """Exact d_x u^nu and d_y u^nu of the reference solution, on g's nodes.

    A central difference of the *analytic* field at h = 1e-5 fm: truncation goes as h^2 times
    the third derivative, ~1e-10 here, and roundoff as eps/h, ~1e-11.  Both are far below
    anything being measured.  d_eta u is identically zero -- Gubser is boost invariant and
    u^eta vanishes -- so it is not differenced at all.
    """
    xs = g.x.detach().cpu().numpy()[:, None, None]
    ys = g.y.detach().cpu().numpy()[None, :, None]

    def U(xx, yy):
        f = _gub.gubser_fields(tau, xx, yy, QG, That_fn, pibar_fn, _gub.A_E_DEFAULT)
        return np.stack([np.broadcast_to(f[k], (g.nx, g.ny, 1))
                         for k in ("utau", "ux", "uy", "ueta")], 0)          # (4, nx, ny, 1)

    d = [(U(xs + h, ys) - U(xs - h, ys)) / (2.0 * h),
         (U(xs, ys + h) - U(xs, ys - h)) / (2.0 * h)]
    out = [torch.as_tensor(np.ascontiguousarray(np.broadcast_to(a, (4, g.nx, g.ny, g.neta))),
                           dtype=dt, device=dev).unsqueeze(0) for a in d]
    out.append(torch.zeros_like(out[0]))                                     # d_eta u == 0
    return torch.stack(out, 1)                                               # (B,3,4,X,Y,Z)


def _dxu_order4(u, g):
    """d_x, d_y, d_eta of u to fourth order: (-f_{+2} + 8 f_{+1} - 8 f_{-1} + f_{-2}) / 12h.

    Same replicate boundary as `fv.finite_difference_dU`, and the same axis order, so this is
    a drop-in for its rows 1..3 -- changing only the truncation order of the stencil.
    """
    # fv._shift pads a single cell, so a shift of two is two shifts -- which also keeps the
    # replicate convention at the boundary identical to the second-order stencil's.
    sh = _fv._shift
    sh2 = lambda t, ax, k: sh(sh(t, ax, k), ax, k)
    rows = []
    for ax, d in ((2, g.dx), (3, g.dy), (4, g.deta)):
        rows.append((-sh2(u, ax, +1) + 8.0 * sh(u, ax, +1)
                     - 8.0 * sh(u, ax, -1) + sh2(u, ax, -1)) / (12.0 * d))
    return torch.stack(rows, 1)                                              # (B,3,4,X,Y,Z)


def _counting_slope(acc):
    """minmod, plus a running count of where it zeroed the slope.

    `acc` is [per-cell count, number of calls].  A cell counts when the limiter returns zero
    although the neighbours are not equal -- that is the extremum branch, not a flat region.
    Any of the conserved components triggering it is enough, since they share the flux.
    """
    def f(q, axis):
        dl = q - _fv._shift(q, axis, -1)
        dr = _fv._shift(q, axis, +1) - q
        clipped = ((dl * dr) <= 0) & ((dl.abs() + dr.abs()) > 0)
        c = clipped.any(1).to(q.dtype)
        acc[0] = c if acc[0] is None else acc[0] + c
        acc[1] += 1
        return minmod_slope(q, axis)
    return f


def _patched_shear(tau_fields):
    """Make `shear_and_expansion` take its spatial rows from the exact solution.

    Deliberately a patch and not a solver flag: the point is to change what the shear source
    is fed WITHOUT changing the code being measured.  `viscous_step` builds dU via
    `finite_difference_dU` (row 0 = d_tau, rows 1..3 = d_x, d_y, d_eta) and hands it straight
    to `shear_and_expansion` along with tau -- the only place the two are in scope together,
    and so the only place this substitution can be made.
    """
    orig = _fv.shear_and_expansion

    def patched(u, dU, tau):
        dU = dU.clone()
        dU[:, 1:4] = tau_fields(tau, u)
        return orig(u, dU, tau)
    return orig, patched


def one(n, dtau_max=None, guards=True, rmask=RMASK, eta_s=ETA_S, ideal=False,
        pi_advection=None, r_bins=0, metric="component", slope="minmod", lbox=LBOX,
        exact_dxu=False, dxu_order=2, limiter_stats=False,
        dev=torch.device("cpu"), dt=torch.float64):
    """One run at resolution n.  Returns ((e, u^x, pi^xx) L1 rel errors, n_steps, wall_s)."""
    That_fn, pibar_fn = _gub.solve_de_sitter(That0=THAT0, pibar0=0.0, eta_s=eta_s,
                                             c_relax=C_RELAX)
    eos = ConformalEoS(dof=42.25)                      # == gubser.A_E_DEFAULT
    g = Grid(n, n, NETA, lbox / n, lbox / n, 0.5, dev, dt)
    e0, u0, pi0 = _fields(TAU0, g, That_fn, pibar_fn, dt, dev)
    Pi0 = torch.zeros_like(e0).unsqueeze(1)
    q = conserved_from_primitives(e0, u0, TAU0, eos, pi0, Pi0)
    gk = {} if guards else {"pi_rho_max": None, "pi_e_min": None}
    if pi_advection:
        gk["pi_advection"] = pi_advection
    tr = None if ideal else Transport(eta_over_s=eta_s, zeta_over_s=0.0,
                                      tau_pi_coeff=C_RELAX, **gk)

    t0, steps = time.perf_counter(), [0]
    acc = [None, 0]
    orig = None
    if exact_dxu or dxu_order == 4:
        sub = ((lambda t, u: _exact_dxu(t, g, That_fn, pibar_fn, dt, dev)) if exact_dxu
               else (lambda t, u: _dxu_order4(u, g)))
        orig, patched = _patched_shear(sub)
        _fv.shear_and_expansion = patched
    try:
        out = rollout(q, None if ideal else pi0, None if ideal else Pi0, TAU0, TAU1, g, eos,
                      transport=tr, dtau_max=dtau_max,
                      slope_fn=(_counting_slope(acc) if limiter_stats else
                                zero_slope if slope == "zero" else minmod_slope),
                      callback=lambda *a: steps.__setitem__(0, steps[0] + 1))
    finally:
        if orig is not None:
            _fv.shear_and_expansion = orig
    wall = time.perf_counter() - t0

    pi_last = out["pi"][-1] if out["pi"] is not None else None
    Pi_last = out["Pi"][-1] if out["Pi"] is not None else None
    prim = primitive_recovery(out["q"][-1], pi_last, Pi_last, TAU1, eos)
    eE, uE, pE = _fields(TAU1, g, That_fn, pibar_fn, dt, dev)
    X, Y, _ = g.mesh()
    m = ((X ** 2 + Y ** 2).sqrt() < rmask).to(dt)
    rel = lambda a, b: float(((a - b).abs() * m).sum() / ((b.abs() * m).sum() + 1e-300))
    if metric == "norm":
        u_got = (prim["u_x"] ** 2 + prim["u_y"] ** 2).sqrt()
        u_ref = (uE[:, 1] ** 2 + uE[:, 2] ** 2).sqrt()
        pi_got = None if pi_last is None else pi_last.abs().sum(1)
        pi_ref = pE.abs().sum(1)
    else:
        u_got, u_ref = prim["u_x"], uE[:, 1]
        pi_got = None if pi_last is None else pi_full(pi_last)[:, 1, 1]
        pi_ref = pE[:, 4]
    err = (rel(prim["e"], eE), rel(u_got, u_ref),
           float("nan") if pi_got is None else rel(pi_got, pi_ref))
    if limiter_stats and acc[0] is not None:
        frac = acc[0] / acc[1]                       # (B, X, Y, Z)
        R = (X ** 2 + Y ** 2).sqrt()[:, 0]           # (B, X, Y, 1) -> broadcastable weight
        edges = [rmask * k / 8 for k in range(9)]
        print(f"#   limiter zeroed the slope, n = {n}:")
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = ((R >= lo) & (R < hi)).to(frac.dtype)
            w = b.sum() * frac.shape[-1]
            print(f"#     {lo:5.2f}-{hi:5.2f} fm   "
                  f"{float((frac * b).sum() / w.clamp_min(1)):7.3%} of cells")
    if r_bins:
        # Per annulus, as a discrete L1 INTEGRAL -- sum |err| * dx * dy.  The masked total is a
        # ratio of sums, so its cell-count factor cancels; a per-bin sum's does not, and a bin
        # at twice the resolution holds four times the cells.  Without the area weight every
        # bin would appear to get worse under refinement.  Reporting the integral rather than a
        # per-bin relative error is deliberate too: the reference collapses with r, so a
        # per-bin ratio would say as much about its denominator as about the solver.
        area = g.dx * g.dy
        R = (X ** 2 + Y ** 2).sqrt()
        got = (prim["e"], u_got, pi_got)
        ref = (eE, u_ref, pi_ref)
        edges = [rmask * k / r_bins for k in range(r_bins + 1)]
        rows = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = ((R >= lo) & (R < hi)).to(dt)
            cell = []
            for g_, r_ in zip(got, ref):
                if g_ is None:
                    cell += [float("nan"), float("nan")]
                else:
                    cell += [float(((g_ - r_).abs() * b).sum()) * area,
                             float((r_.abs() * b).sum()) * area]
            rows.append((lo, hi, cell))
        return err, steps[0], wall, rows
    return err, steps[0], wall


def _order(a, b):
    return math.log2(a / b) if a == a and b == b and b > 0 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[64, 128, 256],
                    help="transverse resolutions for the space ladder")
    ap.add_argument("--dtau-max", type=float, nargs="*", default=None,
                    help="if given, hold n at --fixed-n and scan these substeps instead")
    ap.add_argument("--fixed-n", type=int, default=128)
    ap.add_argument("--rmask", type=float, default=RMASK, help="L1 mask radius in fm")
    ap.add_argument("--eta-s", type=float, default=ETA_S)
    ap.add_argument("--no-guards", action="store_true",
                    help="pi_rho_max = pi_e_min = None, to ask whether the guards are the floor")
    ap.add_argument("--pi-advection", choices=("centred", "upwind"), default=None,
                    help="stencil the shear stress is advected with (default: Transport's own)")
    ap.add_argument("--r-bins", type=int, default=0,
                    help="report sum|error| and sum|exact| per annulus, to locate a stall")
    ap.add_argument("--metric", choices=("component", "norm"), default="component",
                    help="'component' = pi^xx and u^x (what the gate uses, and both change "
                         "sign); 'norm' = node-free sum|pi^ab| and transverse speed")
    ap.add_argument("--slope", choices=("minmod", "zero"), default="minmod",
                    help="reconstruction for the ideal flux (zero = first order)")
    ap.add_argument("--lbox", type=float, default=LBOX, help="transverse box size in fm")
    ap.add_argument("--dxu-order", type=int, choices=(2, 4), default=2,
                    help="truncation order of the spatial d_i u stencil (B1(b), well-posed)")
    ap.add_argument("--exact-dxu", action="store_true",
                    help="feed the shear source the EXACT spatial d_i u (B1(b))")
    ap.add_argument("--limiter-stats", action="store_true",
                    help="report where minmod zeroed the slope, per annulus")
    ap.add_argument("--ideal", action="store_true",
                    help="ideal solver vs the ideal reference (pass --eta-s 0) -- a control")
    a = ap.parse_args(argv)
    kw = dict(guards=not a.no_guards, rmask=a.rmask, eta_s=a.eta_s, ideal=a.ideal,
              pi_advection=a.pi_advection, r_bins=a.r_bins, metric=a.metric,
              slope=a.slope, lbox=a.lbox, exact_dxu=a.exact_dxu,
              dxu_order=a.dxu_order, limiter_stats=a.limiter_stats)

    head = (f"# |r| < {a.rmask} fm, tau {TAU0} -> {TAU1}, eta/s = {a.eta_s}, "
            f"guards = {not a.no_guards}, pi_advection = {a.pi_advection or 'centred'}, "
            f"{'ideal' if a.ideal else 'Israel-Stewart'}, metric = {a.metric}, "
            f"slope = {a.slope}, Lbox = {a.lbox}"
            + (", EXACT d_i u" if a.exact_dxu else "")
            + (", d_i u 4th order" if a.dxu_order == 4 else ""))
    if a.dtau_max:
        print(f"{head}, n = {a.fixed_n} FIXED")
        cu, cp = ("|u_T|", "sum|pi|") if a.metric == "norm" else ("u^x", "pi^xx")
        print(f"{'dtau_max':>10} {'steps':>6} {'e':>11} {cu:>11} {cp:>11} {'wall_s':>8}")
        for d in a.dtau_max:
            err, ns, w = one(a.fixed_n, dtau_max=d, **kw)
            print(f"{d:>10g} {ns:>6} {err[0]:>11.4e} {err[1]:>11.4e} {err[2]:>11.4e} {w:>8.1f}",
                  flush=True)
        return 0

    print(f"{head}, adaptive CFL")
    cu, cp = ("|u_T|", "sum|pi|") if a.metric == "norm" else ("u^x", "pi^xx")
    print(f"{'n':>5} {'dx':>7} {'steps':>6} {'e':>11} {cu:>11} {cp:>11} {'wall_s':>8}")
    errs, binned = [], []
    for n in a.n:
        out = one(n, **kw)
        err, ns, w = out[0], out[1], out[2]
        errs.append(err)
        if a.r_bins:
            binned.append(out[3])
        print(f"{n:>5} {a.lbox / n:>7.4f} {ns:>6} {err[0]:>11.4e} {err[1]:>11.4e} {err[2]:>11.4e} "
              f"{w:>8.1f}", flush=True)
    for i in range(1, len(errs)):
        o = [_order(errs[i - 1][k], errs[i][k]) for k in range(3)]
        print(f"order {a.n[i - 1]}->{a.n[i]}: e {o[0]:.2f}  {cu} {o[1]:.2f}  {cp} {o[2]:.2f}")

    for i in range(1, len(binned)):
        print(f"\n# per annulus, n = {a.n[i - 1]} -> {a.n[i]}.  'share' is this bin's part of "
              f"the finer run's total sum|pi error|.")
        print(f"{'r [fm]':>12} {'|dpi| coarse':>13} {'|dpi| fine':>13} {'order':>7} "
              f"{'share':>7} {'|pi_exact|':>12}")
        tot = sum(row[2][4] for row in binned[i]) or 1.0
        for cr, fr in zip(binned[i - 1], binned[i]):
            lo, hi = fr[0], fr[1]
            c, f_, ex = cr[2][4], fr[2][4], fr[2][5]
            print(f"{lo:5.2f}-{hi:5.2f} {c:>13.4e} {f_:>13.4e} {_order(c, f_):>7.2f} "
                  f"{f_ / tot:>7.1%} {ex:>12.4e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
