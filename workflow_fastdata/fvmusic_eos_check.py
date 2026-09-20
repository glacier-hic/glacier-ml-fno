#!/usr/bin/env python
"""Phase 0 of PLAN_fv_vs_music.md: how far apart are the two codes' equations of state?

fast_data and MUSIC read the SAME file (`hrg_hotqcd_eos_SMASH_binary.dat`, EOS id 91), but
they do different things with it:

  MUSIC      eos_hotQCD's own segmented lookup on the raw table.
  fast_data  glauber.TableEoS resamples to `n_points` log-spaced points and prepends a
             60-point power-law extension below the table; fv.TabulatedEoS then resamples
             THAT onto 65536 uniform-in-log(e) points, and takes cs2 = dp/de by
             torch.gradient of the resampled p(e).

c_s enters the KT numerical viscosity on both sides (MUSIC advance.cpp:1227,
fv.max_signal_speed), so a p(e) difference is not cosmetic -- it changes the dissipation.
Whatever this script measures is the floor on any FV-vs-MUSIC agreement that can be claimed,
so it runs BEFORE any hydro.

MUSIC's side comes from its own dump, which is the EoS the run actually uses:

    cd $XSCAPE/build_gpu
    sed -e 's/^mode 2/mode 71/' -e 's/^EOS_to_use .*/EOS_to_use 91/' \
        music_input > /tmp/music_input_eoscheck
    ./external_packages/music4gpu/src/MUSIChydro /tmp/music_input_eoscheck
    # -> check_EoS_91_PST.dat   (columns: e[GeV/fm^3] P s T cs^2)

Usage
-----
    conda activate fno_env
    python fvmusic_eos_check.py \
        --music-check $XSCAPE/build_gpu/check_EoS_91_PST.dat \
        --eos-binary  $XSCAPE/build_gpu/EOS/hotQCD/hrg_hotqcd_eos_SMASH_binary.dat \
        --plot out/fvmusic_eos_check.png
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loc_libs"))

from fast_data import glauber   # noqa: E402

# The range that actually matters: a central Au+Au fireball runs from e_max ~ 45 GeV/fm^3 at
# tau0 down through freeze-out at T = 0.15 GeV (e ~ 0.1 GeV/fm^3).  Differences far outside
# this band live in cells that the fluid mask throws away anyway.
FIREBALL = (0.1, 50.0)


def rel(a, b):
    """Relative difference |a-b| / max(|b|, tiny), elementwise."""
    b = np.asarray(b, dtype=float)
    return np.abs(np.asarray(a, dtype=float) - b) / np.maximum(np.abs(b), 1e-300)


def summarise(name, a, b, e, band):
    m = (e >= band[0]) & (e <= band[1])
    r = rel(a, b)
    return dict(name=name,
                max_all=float(r.max()), med_all=float(np.median(r)),
                max_band=float(r[m].max()), med_band=float(np.median(r[m])),
                argmax_e=float(e[m][int(np.argmax(r[m]))]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--music-check", required=True,
                    help="MUSIC's check_EoS_<id>_PST.dat dump (running_mode 71)")
    ap.add_argument("--eos-binary", required=True,
                    help="the raw hotQCD binary both codes read")
    ap.add_argument("--n-points", type=int, default=1500,
                    help="glauber.TableEoS resampling, must match eos.n_points in the FV config")
    ap.add_argument("--plot", default=None, help="write a PNG here")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="advisory threshold on the median in-band relative difference")
    a = ap.parse_args(argv)

    # ---- MUSIC's own lookup, sampled on its own grid -------------------------------
    raw = np.loadtxt(a.music_check, comments="#")
    e_m, p_m, T_m, cs2_m = raw[:, 0], raw[:, 1], raw[:, 3], raw[:, 4]
    band = (e_m >= FIREBALL[0]) & (e_m <= FIREBALL[1])
    print(f"MUSIC dump      : {a.music_check}")
    print(f"  {len(e_m)} rows, e in [{e_m[0]:.3e}, {e_m[-1]:.3e}] GeV/fm^3, "
          f"{band.sum()} in the fireball band {FIREBALL}")

    # ---- fast_data, numpy side (the IC and the K calibration use this) -------------
    np_eos = glauber.TableEoS.from_music_binary(a.eos_binary, n_points=a.n_points)
    print(f"\nfast_data numpy : {np_eos.name}  (n_points={a.n_points})")
    print("  " + np_eos.report().replace("\n", "\n  "))

    # ---- fast_data, solver side (this is what actually evolves) --------------------
    import torch
    from fast_data import fv as _fv
    fv_eos = glauber.to_fv_eos(np_eos, _fv, device=torch.device("cpu"), dtype=torch.float64)
    et = torch.as_tensor(e_m, dtype=torch.float64)
    p_fv = fv_eos.p(et).numpy()
    T_fv = fv_eos.T(et).numpy()
    cs2_fv = fv_eos.cs2(et).numpy() if hasattr(fv_eos, "cs2") else \
        np.interp(np.log(e_m), fv_eos.loge.numpy(), fv_eos.cs2_tab.numpy())

    rows = [
        summarise("p(e)    numpy vs MUSIC", np_eos.p(e_m),   p_m,   e_m, FIREBALL),
        summarise("p(e)    fv    vs MUSIC", p_fv,            p_m,   e_m, FIREBALL),
        summarise("T(e)    numpy vs MUSIC", np_eos.T(e_m),   T_m,   e_m, FIREBALL),
        summarise("T(e)    fv    vs MUSIC", T_fv,            T_m,   e_m, FIREBALL),
        summarise("cs2(e)  numpy vs MUSIC", np_eos.cs2(e_m), cs2_m, e_m, FIREBALL),
        summarise("cs2(e)  fv    vs MUSIC", cs2_fv,          cs2_m, e_m, FIREBALL),
        summarise("p(e)    fv    vs numpy", p_fv,   np_eos.p(e_m),   e_m, FIREBALL),
    ]

    print(f"\nRelative differences ('band' = e in {FIREBALL} GeV/fm^3):\n")
    print(f"  {'quantity':<26} {'med band':>10} {'max band':>10} {'@ e':>9} "
          f"{'med all':>10} {'max all':>10}")
    for r in rows:
        print(f"  {r['name']:<26} {r['med_band']:10.3e} {r['max_band']:10.3e} "
              f"{r['argmax_e']:9.3g} {r['med_all']:10.3e} {r['max_all']:10.3e}")

    worst = max(r["med_band"] for r in rows if "vs MUSIC" in r["name"])
    print()
    if worst > a.tol:
        print(f"  !! worst in-band median vs MUSIC = {worst:.3e} > tol {a.tol:.0e}.")
        print("     This is the floor on any FV-vs-MUSIC agreement.  Consider raising")
        print("     eos.n_points, or importing MUSIC's dump directly with")
        print("     TableEoS.from_music_check() so both codes share one interpolant.")
    else:
        print(f"  OK: worst in-band median vs MUSIC = {worst:.3e} <= tol {a.tol:.0e}.")

    if a.plot:
        _plot(a.plot, e_m, p_m, T_m, cs2_m, np_eos, p_fv, T_fv, cs2_fv)
        print(f"\n  wrote {a.plot}")
    return 0 if worst <= a.tol else 1


def _plot(path, e, p_m, T_m, cs2_m, np_eos, p_fv, T_fv, cs2_fv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig, ax = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
    for j, (lab, ref, npv, fvv) in enumerate(
            [("p [GeV/fm$^3$]", p_m, np_eos.p(e), p_fv),
             ("T [GeV]", T_m, np_eos.T(e), T_fv),
             ("$c_s^2$", cs2_m, np_eos.cs2(e), cs2_fv)]):
        ax[0, j].loglog(e, ref, "k-", lw=2, label="MUSIC")
        ax[0, j].loglog(e, npv, "--", label="fast_data numpy")
        ax[0, j].loglog(e, fvv, ":", label="fast_data fv")
        ax[0, j].set_ylabel(lab)
        ax[0, j].legend(fontsize=8)
        ax[1, j].loglog(e, rel(npv, ref), "--", label="numpy vs MUSIC")
        ax[1, j].loglog(e, rel(fvv, ref), ":", label="fv vs MUSIC")
        ax[1, j].set_ylabel("relative difference")
        ax[1, j].legend(fontsize=8)
        for r in ax[:, j]:
            r.set_xlabel("e [GeV/fm$^3$]")
            r.axvspan(*FIREBALL, color="0.9", zorder=0)
    fig.suptitle("EOS 91 (hotQCD/SMASH): MUSIC's lookup vs fast_data's resampled tables\n"
                 "shaded band = the central Au+Au fireball range")
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    raise SystemExit(main())
