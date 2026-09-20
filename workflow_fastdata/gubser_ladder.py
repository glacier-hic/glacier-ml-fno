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

from fast_data import gubser as _gub
from fast_data.fv import (HBARC, ConformalEoS, Grid, Transport, conserved_from_primitives,
                          pi_full, primitive_recovery, rollout)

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


def one(n, dtau_max=None, guards=True, rmask=RMASK, eta_s=ETA_S, ideal=False,
        pi_advection=None, r_bins=0, metric="component",
        dev=torch.device("cpu"), dt=torch.float64):
    """One run at resolution n.  Returns ((e, u^x, pi^xx) L1 rel errors, n_steps, wall_s)."""
    That_fn, pibar_fn = _gub.solve_de_sitter(That0=THAT0, pibar0=0.0, eta_s=eta_s,
                                             c_relax=C_RELAX)
    eos = ConformalEoS(dof=42.25)                      # == gubser.A_E_DEFAULT
    g = Grid(n, n, NETA, LBOX / n, LBOX / n, 0.5, dev, dt)
    e0, u0, pi0 = _fields(TAU0, g, That_fn, pibar_fn, dt, dev)
    Pi0 = torch.zeros_like(e0).unsqueeze(1)
    q = conserved_from_primitives(e0, u0, TAU0, eos, pi0, Pi0)
    gk = {} if guards else {"pi_rho_max": None, "pi_e_min": None}
    if pi_advection:
        gk["pi_advection"] = pi_advection
    tr = None if ideal else Transport(eta_over_s=eta_s, zeta_over_s=0.0,
                                      tau_pi_coeff=C_RELAX, **gk)

    t0, steps = time.perf_counter(), [0]
    out = rollout(q, None if ideal else pi0, None if ideal else Pi0, TAU0, TAU1, g, eos,
                  transport=tr, dtau_max=dtau_max,
                  callback=lambda *a: steps.__setitem__(0, steps[0] + 1))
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
    ap.add_argument("--ideal", action="store_true",
                    help="ideal solver vs the ideal reference (pass --eta-s 0) -- a control")
    a = ap.parse_args(argv)
    kw = dict(guards=not a.no_guards, rmask=a.rmask, eta_s=a.eta_s, ideal=a.ideal,
              pi_advection=a.pi_advection, r_bins=a.r_bins, metric=a.metric)

    head = (f"# |r| < {a.rmask} fm, tau {TAU0} -> {TAU1}, eta/s = {a.eta_s}, "
            f"guards = {not a.no_guards}, pi_advection = {a.pi_advection or 'centred'}, "
            f"{'ideal' if a.ideal else 'Israel-Stewart'}, metric = {a.metric}")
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
        print(f"{n:>5} {LBOX / n:>7.4f} {ns:>6} {err[0]:>11.4e} {err[1]:>11.4e} {err[2]:>11.4e} "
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
