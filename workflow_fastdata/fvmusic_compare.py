#!/usr/bin/env python
"""Phase 4 of PLAN_fv_vs_music.md: diff one FV leg against the matching MUSIC leg.

Metric design follows /Users/du8478/JetScape/music_gpu_vs_cpu/compare_gpu_cpu.py and its
writeup VELOCITY_GPU_VS_CPU.md, where velocities *appeared* to disagree ~100x worse than the
energy density purely because 94.5% of the grid is vacuum.  In a near-vacuum cell the Landau
match is ill-conditioned and the reported |v| describes the reconstruction, not the fluid --
and the two codes floor the vacuum differently (MUSIC clamps eps >= 1e-16 fm^-4;
fv.primitive_recovery uses e_floor = 1e-12 and caps |v| at V_CAP = 0.9999).  So:

  * every velocity number is ENERGY-WEIGHTED, sum(e |dv|) / sum(e), and
  * a fluid mask e > `--e-thresh` * e_max(frame) is reported alongside the all-cell number,
  * cells with |eta| > 4.6 are excluded: a fluid at rest in the lab has Milne speed tanh(eta)
    there, which exceeds fv's V_CAP, so those cells are a documented solver artefact,
  * `--edge` cells at the x/y boundary are excluded (fv is replicate/outflow only).

Both sides are also converted back to Milne (u^x, u^y, u^eta) using EACH FILE'S OWN eta axis.
That comparison is invariant under the half-cell eta offset between the two grid conventions,
so it cross-checks the axis override in fvmusic_run_fv.py rather than trusting it: if the two
agree in Milne but not in vz, the offset was mishandled.

Usage
-----
    python fvmusic_compare.py --fv out/fv_ideal_conformal.npz \
        --music $XSCAPE/build_gpu/out_fvcmp/music_ideal_conformal.npz \
        --plot out/fvmusic_ideal_conformal.png
"""

from __future__ import annotations

import argparse
import os

import numpy as np

ETA_CAP = 4.6      # |eta| beyond which tanh(eta) > fv's V_CAP = 0.9999
HBARC = 0.19733


def load(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["arr"] = np.asarray(d["arr"], dtype=np.float64)     # (ntau, nx, ny, neta, 4)
    return d


def eta_axis(d):
    return float(d["eta_min"]) + np.arange(int(d["neta"])) * float(d["deta"])


def to_milne(arr, eta):
    """(vx, vy, vz) in the lab -> (u^x, u^y, ueta) with ueta = tau u^eta, using this file's eta.

    Inverse of HydroinfoMUSIC.cpp:316-329:
        ut = utau cosh(eta) + ueta sinh(eta),  uz = utau sinh(eta) + ueta cosh(eta)
        v  = (ux, uy, uz)/ut
    so with gamma = ut = 1/sqrt(1 - v^2):  ueta = gamma (vz cosh eta - sinh eta).
    """
    vx, vy, vz = arr[..., 1], arr[..., 2], arr[..., 3]
    v2 = np.clip(vx * vx + vy * vy + vz * vz, 0.0, 1.0 - 1e-12)
    gamma = 1.0 / np.sqrt(1.0 - v2)
    ch, sh = np.cosh(eta), np.sinh(eta)                   # broadcast over the eta axis
    return gamma * vx, gamma * vy, gamma * (vz * ch - sh)


def masks(d_ref, e_thresh, edge):
    """(fluid, geom) boolean masks of shape (ntau, nx, ny, neta), from the REFERENCE run."""
    e = d_ref["arr"][..., 0]
    nx, ny, neta = int(d_ref["nx"]), int(d_ref["ny"]), int(d_ref["neta"])
    peak = e.max(axis=(1, 2, 3), keepdims=True)
    fluid = e > e_thresh * np.maximum(peak, 1e-30)
    geom = np.ones((nx, ny, neta), dtype=bool)
    if edge > 0:
        geom[:edge, :, :] = geom[-edge:, :, :] = False
        geom[:, :edge, :] = geom[:, -edge:, :] = False
    geom &= (np.abs(eta_axis(d_ref)) <= ETA_CAP)[None, None, :]
    return fluid & geom[None], geom[None]


def wmean(x, w):
    s = w.sum()
    return float((x * w).sum() / s) if s > 0 else float("nan")


def rel_l2(a, b, m):
    num = float((((a - b) ** 2) * m).sum())
    den = float(((b ** 2) * m).sum())
    return float(np.sqrt(num / den)) if den > 0 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fv", required=True)
    ap.add_argument("--music", required=True)
    ap.add_argument("--e-thresh", type=float, default=1e-3,
                    help="fluid mask: e > this fraction of the frame's peak")
    ap.add_argument("--edge", type=int, default=2, help="x/y boundary cells to drop")
    ap.add_argument("--tau-max", type=float, default=None,
                    help="stop the comparison at this tau [fm/c] (default: all frames)")
    ap.add_argument("--ic", default=None,
                    help="the IC HDF5, for its EoS (default: the path recorded in the "
                         "MUSIC .npz).  Only used for the exact energy sum.")
    ap.add_argument("--energy-e-min", type=float, default=1e-6,
                    help="vacuum floor [GeV/fm^3] for the Cartesian energy sum")
    ap.add_argument("--plot", default=None)
    a = ap.parse_args(argv)

    fv, mu = load(a.fv), load(a.music)
    for k in ("nx", "ny", "neta"):
        if int(fv[k]) != int(mu[k]):
            raise SystemExit(f"{k}: fv {int(fv[k])} != music {int(mu[k])}")
    # 1e-6 fm/c, not 1e-9: MUSIC's native store is float32, so its tau axis comes back as
    # 0.5799999833106995 rather than 0.58, and fvmusic_run_fv.py deliberately snaps its copy
    # (a fixed substep has to divide the record spacing exactly -- see the comment there).
    # The two therefore differ by ~2e-8 fm/c while describing the same tau.  Spacings stay at
    # 1e-9, where a real mismatch would show up.
    for k, tol in (("dx", 1e-9), ("dy", 1e-9), ("deta", 1e-9),
                   ("tau_min", 1e-6), ("dtau", 1e-6)):
        if abs(float(fv[k]) - float(mu[k])) > tol:
            raise SystemExit(f"{k}: fv {float(fv[k])} != music {float(mu[k])}")

    n = min(int(fv["ntau"]), int(mu["ntau"]))
    tau = float(mu["tau_min"]) + np.arange(n) * float(mu["dtau"])
    if a.tau_max is not None:
        n = int(np.searchsorted(tau, a.tau_max, side="right"))
        tau = tau[:n]
    A, B = fv["arr"][:n], mu["arr"][:n]            # A = FV, B = MUSIC (the reference)

    print(f"FV    : {a.fv}")
    print(f"        leg={fv['leg']} eos={fv.get('eos_desc')} transport={fv.get('transport_desc')}")
    print(f"        eta axis '{fv.get('eta_axis')}' -> [{float(fv['eta_min']):+.5f}, "
          f"{float(fv['eta_min']) + (int(fv['neta']) - 1) * float(fv['deta']):+.5f}]")
    print(f"MUSIC : {a.music}")
    print(f"        leg={mu['leg']}  eta_min={float(mu['eta_min']):+.5f}")
    print(f"frames: {n} of ({int(fv['ntau'])} fv, {int(mu['ntau'])} music), "
          f"tau {tau[0]:.3f} .. {tau[-1]:.3f} fm/c")
    d_eta_min = float(fv["eta_min"]) - float(mu["eta_min"])
    print(f"eta_min difference fv - music = {d_eta_min:+.6f} fm "
          f"({'aligned' if abs(d_eta_min) < 1e-9 else 'OFFSET: vz is not directly comparable'})")

    fluid, geom = masks({**mu, "arr": B}, a.e_thresh, a.edge)
    print(f"\nmask: fluid cells {fluid.sum()} of {geom.sum() * n} in-geometry "
          f"({100.0 * fluid.sum() / max(geom.sum() * n, 1):.2f}%), "
          f"e_thresh={a.e_thresh}, edge={a.edge}, |eta|<={ETA_CAP}")

    eF, eM = A[..., 0], B[..., 0]
    uA = to_milne(A, eta_axis(fv))
    uB = to_milne(B, eta_axis(mu))

    print("\n=== energy density ===")
    print(f"  rel L2, fluid cells      : {rel_l2(eF, eM, fluid):.4e}")
    print(f"  rel L2, all in-geometry  : {rel_l2(eF, eM, np.broadcast_to(geom, eF.shape)):.4e}")
    print(f"  max |de|/e_max, fluid    : "
          f"{float((np.abs(eF - eM) * fluid).max() / max(eM.max(), 1e-30)):.4e}")
    print(f"  peak e  : FV {eF.max():.6g}  MUSIC {eM.max():.6g} GeV/fm^3")

    print("\n=== velocities, energy-weighted by MUSIC's e (sum e|dv| / sum e) ===")
    w = eM * fluid
    print(f"  Cartesian  |dvx| {wmean(np.abs(A[..., 1] - B[..., 1]), w):.4e}   "
          f"|dvy| {wmean(np.abs(A[..., 2] - B[..., 2]), w):.4e}   "
          f"|dvz| {wmean(np.abs(A[..., 3] - B[..., 3]), w):.4e}")
    print(f"  Milne      |du^x| {wmean(np.abs(uA[0] - uB[0]), w):.4e}   "
          f"|du^y| {wmean(np.abs(uA[1] - uB[1]), w):.4e}   "
          f"|dueta| {wmean(np.abs(uA[2] - uB[2]), w):.4e}")
    wall = eM * np.broadcast_to(geom, eM.shape)
    print(f"  (unweighted, all in-geometry, for contrast: "
          f"|dvz| {float(np.abs(A[..., 3] - B[..., 3])[np.broadcast_to(geom, eM.shape)].mean()):.4e})")

    print("\n=== per tau ===")
    print(f"  {'tau':>7} {'e relL2':>11} {'e_max FV':>11} {'e_max MU':>11} "
          f"{'w|dvx|':>11} {'w|dueta|':>11} {'n_fluid':>9}")
    rows = []
    for k in range(n):
        f_k = fluid[k]
        w_k = eM[k] * f_k
        r = dict(tau=tau[k],
                 e=rel_l2(eF[k], eM[k], f_k),
                 emaxF=float(eF[k].max()), emaxM=float(eM[k].max()),
                 dvx=wmean(np.abs(A[k, ..., 1] - B[k, ..., 1]), w_k),
                 dueta=wmean(np.abs(uA[2][k] - uB[2][k]), w_k),
                 nf=int(f_k.sum()))
        rows.append(r)
        if k % max(1, n // 20) == 0 or k == n - 1:
            print(f"  {r['tau']:7.3f} {r['e']:11.4e} {r['emaxF']:11.4e} {r['emaxM']:11.4e} "
                  f"{r['dvx']:11.4e} {r['dueta']:11.4e} {r['nf']:9d}")

    # ---- conservation, independent of any mask -------------------------------------
    dV = float(mu["dx"]) * float(mu["dy"]) * float(mu["deta"])
    p_of_e, p_desc = make_p_of_e(str(mu["leg"]), a.ic or (str(mu["ic"]) if "ic" in mu else None))
    print(f"\n=== total Cartesian energy  sum dV tau T^{{tau t}}  [{p_desc}] ===")
    print("    (MUSIC prints this as 'total energy T^{taut}'; the tau0 row should match it)")
    rF = [_cartesian_energy(A[k], tau[k], eta_axis(fv), p_of_e, dV, a.energy_e_min)
          for k in range(n)]
    rM = [_cartesian_energy(B[k], tau[k], eta_axis(mu), p_of_e, dV, a.energy_e_min)
          for k in range(n)]
    EF = np.array([r[0] for r in rF])
    EM = np.array([r[0] for r in rM])
    print(f"  vacuum cut e > {a.energy_e_min:g} GeV/fm^3 (see the docstring: float32 |v| >= 1 "
          f"in the vacuum saturates gamma^2)")
    print(f"    at tau_f it drops  FV {rF[-1][1]} cells carrying {rF[-1][2]:+.4g} GeV,  "
          f"MUSIC {rM[-1][1]} cells carrying {rM[-1][2]:+.4g} GeV")
    print(f"  tau0  : FV {EF[0]:.6g}   MUSIC {EM[0]:.6g}   "
          f"rel {abs(EF[0] - EM[0]) / max(abs(EM[0]), 1e-30):.3e}")
    print(f"  tau_f : FV {EF[-1]:.6g}   MUSIC {EM[-1]:.6g}   "
          f"rel {abs(EF[-1] - EM[-1]) / max(abs(EM[-1]), 1e-30):.3e}")
    print(f"  drift over the window: FV {EF[-1] / EF[0] - 1:+.3%}   "
          f"MUSIC {EM[-1] / EM[0] - 1:+.3%}")
    print("  This is the decisive mask-free diagnostic: Cartesian energy is conserved by the")
    print("  exact equations, so a drift is the code's own truncation error, not a difference")
    print("  of convention.  fast_data documents ~2.5% at deta = 0.3 from the Milne->Cartesian")
    print("  truncation alone (README_FastData.md).")

    if a.plot:
        _plot(a.plot, tau, rows, EF, EM, fv, mu)
        print(f"\nwrote {a.plot}")
    return 0


def cartesian_energy(frame, tau, eta, p_of_e, dV, e_min=1e-6):
    return _cartesian_energy(frame, tau, eta, p_of_e, dV, e_min)[0]


def _cartesian_energy(frame, tau, eta, p_of_e, dV, e_min):
    """Total Cartesian energy in the frame: sum dV * tau * T^{tau t}, GeV.

    T^{tau t} = cosh(eta) T^{tau tau} + sinh(eta) (tau T^{tau eta}), with the ideal
    T^{tau tau} = (e+p) utau^2 - p and tau T^{tau eta} = (e+p) utau ueta, ueta = tau u^eta.
    This is the quantity MUSIC prints as `total energy T^{taut}`; at tau0 it reproduces
    MUSIC's own number to the digits it prints, which is what validates the (e, v) -> T^{mu nu}
    inversion used everywhere else in this script.

    Viscous corrections are NOT included -- the dump carries only (e, vx, vy, vz) -- so on the
    Israel-Stewart leg this is the ideal part of the energy, evaluated identically on both
    datasets and therefore still a fair like-for-like comparison.

    `e_min` is NOT cosmetic.  Both dumps are float32, and in the vacuum MUSIC stores speeds
    that round to |v| >= 1 (measured: max |v| = 1.00000007), where gamma^2 = 1/(1-v^2)
    saturates.  Those cells hold no energy but (e+p) gamma^2 is then astronomically large:
    on leg 1 at tau = 4.78, 6586 cells with e < 1e-6 GeV/fm^3 contributed a spurious 28.6 TeV
    on top of a real 11.6 TeV.  Cutting at 1e-6 GeV/fm^3 -- ten orders of magnitude below the
    fireball -- removes them and costs 0.002% of the FV energy.  The caller is told how much
    was dropped so the number stays auditable.
    """
    e = frame[..., 0]
    vx, vy, vz = frame[..., 1], frame[..., 2], frame[..., 3]
    v2 = np.clip(vx * vx + vy * vy + vz * vz, 0.0, 1.0 - 1e-12)
    gamma = 1.0 / np.sqrt(1.0 - v2)
    ch, sh = np.cosh(eta), np.sinh(eta)
    ueta = gamma * (vz * ch - sh)
    utau = np.sqrt(1.0 + (gamma * vx) ** 2 + (gamma * vy) ** 2 + ueta ** 2)
    p = p_of_e(e)
    Ttt = (e + p) * utau * utau - p
    Tte = (e + p) * utau * ueta
    dens = tau * (ch * Ttt + sh * Tte) * dV
    keep = e > e_min
    return float(dens[keep].sum()), int((~keep).sum()), float(dens[~keep].sum())


def make_p_of_e(leg, ic_path):
    """p(e) for the leg, so the energy sum is exact rather than a proxy."""
    if leg == "ideal_conformal":
        return (lambda e: e / 3.0), "conformal p = e/3"
    if ic_path and os.path.exists(ic_path):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "loc_libs"))
        from fast_data import glauber
        eos = glauber.load_eos(ic_path)
        return eos.p, f"table '{eos.name}' from {os.path.basename(ic_path)}"
    return (lambda e: e / 3.0), "FALLBACK conformal p = e/3 (IC file not found)"


def _plot(path, tau, rows, EF, EM, fv, mu):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2), constrained_layout=True)
    ax[0].semilogy(tau, [r["e"] for r in rows], "o-", ms=3)
    ax[0].set_ylabel("rel L2 of e, fluid cells")
    ax[1].semilogy(tau, [r["emaxM"] for r in rows], "k-", label="MUSIC")
    ax[1].semilogy(tau, [r["emaxF"] for r in rows], "--", label="FV")
    ax[1].set_ylabel(r"peak $e$ [GeV/fm$^3$]")
    ax[1].legend()
    ax[2].semilogy(tau, [r["dvx"] for r in rows], "o-", ms=3, label=r"$\langle|\Delta v_x|\rangle_e$")
    ax[2].semilogy(tau, [r["dueta"] for r in rows], "s-", ms=3, label=r"$\langle|\Delta u^\eta\tau|\rangle_e$")
    ax[2].set_ylabel("energy-weighted velocity difference")
    ax[2].legend()
    ax[3].plot(tau, EM / EM[0], "k-", label="MUSIC")
    ax[3].plot(tau, EF / EF[0], "--", label="FV")
    ax[3].set_ylabel(r"Cartesian $E$ / $E(\tau_0)$")
    ax[3].legend()
    for r in ax:
        r.set_xlabel(r"$\tau$ [fm/c]")
        r.grid(alpha=0.3)
    fig.suptitle(f"FV solver vs MUSIC, leg '{fv['leg']}' -- same MC-Glauber IC, no jet source")
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    raise SystemExit(main())
