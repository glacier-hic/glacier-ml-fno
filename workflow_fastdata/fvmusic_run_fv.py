#!/usr/bin/env python
"""Phase 3 of PLAN_fv_vs_music.md: run ONE FV-solver leg on the shared IC and MUSIC's tau grid.

Deliberately NOT driven through workflow_fastdata/generate.py.  That pipeline adds a K
calibration, the FNO output schema, freeze-out zeroing and `choose_ntau`, all of which this
comparison has to switch off anyway -- and two of its config keys (`initial_state.cache` and
`initial_state.eos_from_file`) are documented but never read by driver.py.  Calling
evolve_event directly keeps the two legs on literally the same tau grid, read out of the
MUSIC run's own metadata.

What is matched to MUSIC, and why (see the plan for the full list):
  * tau grid      taken verbatim from the MUSIC .npz, so no interpolation in tau
  * hydro_dtau    MUSIC's Delta_Tau (0.02 fm/c), so the substeps coincide too
  * grid.eta      overridden to MUSIC's axis, eta_i = i*deta - neta*deta/2, NOT the
                  symmetric (i-(neta-1)/2)*deta that fv.Grid builds.  The Milne equations
                  are eta-translation invariant so this does not touch the dynamics, but
                  vz = f(cosh eta, sinh eta) at output: at the centre cell the two
                  conventions differ by deta/2 = 0.15625, which is dvz ~ 0.155 for a fluid
                  at rest in the lab.  The comparison script cross-checks this by also
                  converting both sides back to Milne u^eta.
  * float64/cpu   MUSIC runs beastMode 0 (double); mps has no float64 at all
  * freeze-out    off (freezeout="never", zero_tail=False, stop_at_freezeout=False) -- the
                  defaults zero every frame past freeze-out to mimic MUSIC's file format,
                  which would show up as a total disagreement rather than as missing data

Usage
-----
    conda activate fno_env
    python fvmusic_run_fv.py --leg ideal_conformal \
        --ic out/ic_fvmusic_AuAu_b0.h5 \
        --music-npz $XSCAPE/build_gpu/out_fvcmp/music_ideal_conformal.npz \
        --out out/fv_ideal_conformal.npz
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loc_libs"))

LEGS = ("ideal_conformal", "ideal_eos91", "is_eos91")
# MUSIC's EOS_to_use 0 is an ideal gas with dof = 2(Nc^2-1) + 7/2 Nc Nf = 42.25 for
# Nc = 3, Nf = 2.5 (eos_idealgas.cpp:10-11,62).  fast_data's ConformalEoS defaults to
# 47.5, so leg 1 must set this explicitly or the two codes run different equations of state.
MUSIC_IDEAL_GAS_DOF = 42.25
MUSIC_DELTA_TAU = 0.02          # must equal Delta_Tau in config/FVvsMUSIC/music_input_fv
ETA_OVER_S = 0.08               # leg 3; must equal <shear_viscosity_eta_over_s>


def music_eta_axis(neta, deta, dtype, device):
    """MUSIC's spatial-rapidity axis: eta_i = i*deta - eta_size/2 with eta_size = neta*deta
    (grid_info.cpp:404-405, and music.cpp sets eta_size = nz*dz on the profile-42 path)."""
    import torch
    return (torch.arange(neta, dtype=dtype, device=device) - neta / 2.0) * deta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leg", choices=LEGS, required=True)
    ap.add_argument("--ic", required=True)
    ap.add_argument("--music-npz", required=True,
                    help="output of run_music_leg.py; supplies the tau grid and geometry")
    ap.add_argument("--out", required=True)
    ap.add_argument("--event", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    ap.add_argument("--hydro-dtau", type=float, default=MUSIC_DELTA_TAU,
                    help="fixed substep; None-like 0 falls back to the CFL condition")
    ap.add_argument("--eta-axis", choices=("music", "symmetric"), default="music")
    ap.add_argument("--eta-over-s", type=float, default=None,
                    help=f"shear viscosity for the is_eos91 leg (default {ETA_OVER_S}).  Must "
                         f"match <shear_viscosity_eta_over_s> in the MUSIC leg XML.")
    ap.add_argument("--tau-pi-coeff", type=float, default=None,
                    help="shear relaxation time factor, tau_pi = c * eta/(e+p).  fast_data's "
                         "Transport defaults to 5.0; MUSIC reads it from its input file, where "
                         "stock music_input ships 4.65 (read_in_parameters.cpp:238 defaults to "
                         "5.0, but the file overrides).  They have never matched.")
    ap.add_argument("--pi-advection", choices=("centred", "upwind"), default=None,
                    help="stencil the shear stress is advected with (default: Transport's own, "
                         "'centred').  The cheap discriminator for PLAN_fv_vs_music_next.md "
                         "section B: how much of the viscous leg's gap against MUSIC moves "
                         "without touching d_tau u at all.")
    ap.add_argument("--no-tau-snap", action="store_true",
                    help="use MUSIC's float32 tau axis as it comes, without rounding it to 6 "
                         "decimals.  Since the substep-absorption fix in evolve_event this "
                         "runs to completion on its own; before it, the Israel-Stewart leg "
                         "died at tau ~ 1.6 fm/c.  Here to keep that verifiable.")
    ap.add_argument("--ntau", type=int, default=None,
                    help="truncate the tau grid (default: all MUSIC frames)")
    a = ap.parse_args(argv)

    import torch
    from fast_data import fv as _fv, glauber, convert   # noqa: F401
    from fast_data.evolve import evolve_event

    dtype = getattr(torch, a.dtype)
    device = torch.device(a.device)

    # ---- the tau grid and geometry MUSIC actually used ------------------------------
    m = np.load(a.music_npz, allow_pickle=False)
    nx, ny, neta = int(m["nx"]), int(m["ny"]), int(m["neta"])
    dx, dy, deta = float(m["dx"]), float(m["dy"]), float(m["deta"])
    tau0, dtau, ntau = float(m["tau_min"]), float(m["dtau"]), int(m["ntau"])
    # MUSIC's native store is float32, so its tau axis comes back as
    # 0.5799999833106995 + k*0.10000000149011612.  Snap it to 6 decimals (-> 0.58, 0.1) so a
    # fixed hydro_dtau divides the record spacing EXACTLY.
    #
    # This used to be load-bearing.  evolve_event clipped the last substep of each frame to
    # `tau_rec - tau` and only skipped it below 1e-12, so a float32 crumb left a ~1e-9 fm/c
    # step at every frame boundary.  d_tau u is then (u_after - u_before)/1e-9 -- a difference
    # of two Newton-recovered velocities divided by almost nothing -- which feeds the shear
    # source and blew the Israel-Stewart run up at tau ~ 1.6 fm/c.  The ideal sector never
    # touches d_tau u and was unaffected, which is what made it look like an IS instability
    # when it was really a time-axis bug.  (Rounding to 9 decimals is NOT enough:
    # round(0.5799999833106995, 9) = 0.579999983, crumb intact.)
    #
    # evolve_event now absorbs a crumb-sized residual into the step before it, so --no-tau-snap
    # completes too -- measured, not assumed.  The snap stays the default anyway: it costs
    # nothing, and it keeps the tau axis this script WRITES readable (0.58, not 0.5799999833).
    if not a.no_tau_snap:
        tau0, dtau = round(tau0, 6), round(dtau, 6)
    if a.ntau is not None:
        ntau = min(ntau, a.ntau)
    tau_grid = [tau0 + k * dtau for k in range(ntau)]
    print(f"MUSIC reference : {a.music_npz}")
    print(f"  grid {nx}x{ny}x{neta} at ({dx}, {dy}, {deta}) fm")
    print(f"  tau {tau0} .. {tau_grid[-1]} fm/c in {ntau} frames of {dtau}")

    # ---- the shared initial condition ------------------------------------------------
    e0, meta = glauber.load_events(a.ic, slice(a.event, a.event + 1))
    if tuple(e0.shape[1:]) != (nx, ny, neta):
        raise SystemExit(f"IC grid {tuple(e0.shape[1:])} != MUSIC grid {(nx, ny, neta)}")
    tau0_ic = float(meta["tau0"])
    if abs(tau0_ic - tau0) > 1e-6:
        raise SystemExit(f"IC tau0 = {tau0_ic} but MUSIC started at {tau0}")
    for got, want, nm in ((float(meta["dx"]), dx, "dx"), (float(meta["deta"]), deta, "deta")):
        if abs(got - want) > 1e-12:
            raise SystemExit(f"IC {nm} = {got} != MUSIC {nm} = {want}")
    print(f"IC              : {a.ic} event {a.event}, "
          f"e_max = {e0[0].max():.6g} GeV/fm^3 at tau0 = {tau0_ic}")

    # ---- grid, with MUSIC's eta axis -------------------------------------------------
    grid = _fv.Grid(nx, ny, neta, dx, dy, deta, device=device, dtype=dtype)
    eta_sym = grid.eta.clone()
    if a.eta_axis == "music":
        grid.eta = music_eta_axis(neta, deta, dtype, device)
    print(f"eta axis        : {a.eta_axis}  "
          f"[{float(grid.eta[0]):+.5f}, {float(grid.eta[-1]):+.5f}]  "
          f"(symmetric would be [{float(eta_sym[0]):+.5f}, {float(eta_sym[-1]):+.5f}])")

    # ---- EoS, per leg ------------------------------------------------------------------
    if a.leg == "ideal_conformal":
        eos = _fv.ConformalEoS(dof=MUSIC_IDEAL_GAS_DOF)
        eos_desc = f"conformal dof={MUSIC_IDEAL_GAS_DOF} (= MUSIC EOS_to_use 0)"
    else:
        np_eos = glauber.load_eos(a.ic)          # the table stored in the IC file itself
        eos = glauber.to_fv_eos(np_eos, _fv, device=device, dtype=dtype)
        eos_desc = f"table '{np_eos.name}' from the IC file (= MUSIC EOS_to_use 91)"
    print(f"EoS             : {eos_desc}")

    # ---- transport ----------------------------------------------------------------------
    if a.leg == "is_eos91":
        kw = {"pi_advection": a.pi_advection} if a.pi_advection else {}
        if a.tau_pi_coeff is not None:
            kw["tau_pi_coeff"] = a.tau_pi_coeff
        eta_s = a.eta_over_s if a.eta_over_s is not None else ETA_OVER_S
        transport = _fv.Transport(eta_over_s=eta_s, zeta_over_s=0.0, **kw)
        tr_desc = (f"Israel-Stewart shear, eta/s = {eta_s}, zeta/s = 0, "
                   f"tau_pi_coeff = {transport.tau_pi_coeff}, "
                   f"pi_advection = {transport.pi_advection}")
    else:
        transport = None
        tr_desc = "ideal"
    print(f"transport       : {tr_desc}")

    # ---- initial state: zero flow, zero pi, zero Pi --------------------------------------
    e_t = torch.as_tensor(e0[0], dtype=dtype, device=device)[None]
    q = _fv.initial_state_from_energy(e_t, tau0, eos)
    pi = torch.zeros(1, 10, nx, ny, neta, dtype=dtype, device=device)
    Pi = torch.zeros(1, 1, nx, ny, neta, dtype=dtype, device=device)

    hydro_dtau = a.hydro_dtau if a.hydro_dtau and a.hydro_dtau > 0 else None
    print(f"stepping        : hydro_dtau = {hydro_dtau}, dtype = {a.dtype}, "
          f"device = {a.device}")
    if hydro_dtau is not None:
        sub = dtau / hydro_dtau
        off = abs(sub - round(sub))
        if off > _fv.DTAU_ABSORB:
            # evolve_event refuses this outright; say so here, where the tau axis came from.
            print(f"  WARNING: record spacing {dtau} is not an integer multiple of "
                  f"hydro_dtau {hydro_dtau} ({sub:.6f}).  evolve_event will refuse it: the "
                  f"residual step at every frame boundary destroys the Israel-Stewart "
                  f"d(u)/d(tau) difference.  Use --hydro-dtau 0 (CFL) instead.")
        elif off > 0.0:
            print(f"                  {round(sub)} substeps per recorded frame, to within "
                  f"{off:.1e} of the ratio -- a float32 crumb, which evolve_event absorbs")
        else:
            print(f"                  {round(sub)} substeps per recorded frame, exactly")

    t0 = time.perf_counter()
    diag = evolve_event(q, pi, Pi, tau_grid, grid, eos, transport=transport, source=None,
                        hydro_dtau=hydro_dtau,
                        # the comparison window is set by MUSIC, not by our freeze-out
                        freezeout="never", zero_tail=False, stop_at_freezeout=False,
                        progress=lambda k, T, tau: (
                            print(f"    frame {k}/{T-1}  tau = {tau:.3f} fm/c", flush=True)
                            if k % 20 == 0 else None))
    arr = diag["arr"]                      # (4, nx, ny, neta, ntau), [e, vx, vy, vz]
    print(f"\ndone in {time.perf_counter() - t0:.1f} s, {diag['n_steps']} substeps "
          f"(dtau {diag['dtau_min']:.4g} .. {diag['dtau_max']:.4g})")
    print(f"  e: min={arr[0].min():.4g} max={arr[0].max():.4g} GeV/fm^3; "
          f"finite = {bool(np.isfinite(arr).all())}")
    print(f"  |v|_max = {diag['v_max']:.6f}; T_max: {diag['T_max'][0]:.4f} -> "
          f"{diag['T_max'][-1]:.4f} GeV")
    below = np.nonzero(diag["T_max"] < 0.150)[0]
    if below.size:
        print(f"  peak T drops below 150 MeV at frame {below[0]} "
              f"(tau = {tau_grid[below[0]]:.3f} fm/c) -- compare only up to there")

    # Store transposed to (ntau, nx, ny, neta, 4) so both legs have the identical layout.
    out = np.ascontiguousarray(np.transpose(arr, (4, 1, 2, 3, 0)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    np.savez_compressed(
        a.out, arr=out,
        tau_min=np.float64(tau0), dtau=np.float64(dtau), ntau=np.int64(ntau),
        x_min=np.float64(float(grid.x[0])), dx=np.float64(dx),
        y_min=np.float64(float(grid.y[0])), dy=np.float64(dy),
        eta_min=np.float64(float(grid.eta[0])), deta=np.float64(deta),
        nx=np.int64(nx), ny=np.int64(ny), neta=np.int64(neta),
        eta_axis=np.str_(a.eta_axis), leg=np.str_(a.leg), ic=np.str_(os.path.abspath(a.ic)),
        eos_desc=np.str_(eos_desc), transport_desc=np.str_(tr_desc),
        T_max=np.asarray(diag["T_max"], dtype=np.float64),
        n_steps=np.int64(diag["n_steps"]), dtype=np.str_(a.dtype),
    )
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
