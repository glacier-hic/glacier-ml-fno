#!/usr/bin/env python
"""Phase 1 of PLAN_fv_vs_music.md: write the ONE initial condition both codes will read.

Two modes, both emitting the same `mc_glauber_tilted/initial_state` HDF5 layout so the FV
leg (`initial_state.kind: from_file`) and the MUSIC leg (run_music_leg.py) read them through
identical code paths:

  glauber   central Au+Au at 200 GeV, b = 0, 65x65x33 at 0.3125 fm.  The physics IC.
  probe     one off-centre Gaussian blob at DISTINCT x, y and eta.  The Phase 2 gate:
            because no two axes are interchangeable and the peak is at a unique cell, a
            transposed index, a flipped axis or a half-cell eta offset all show up as a
            moved arg-max rather than as a small numeric difference.

`initial_state.cache` is deliberately not used: config.py documents it as "written if absent"
but glauber.save_events is never called from driver.py, so the cache is read-only in practice.

Usage
-----
    conda activate fno_env
    python fvmusic_make_ic.py --mode glauber --out out/ic_fvmusic_AuAu_b0.h5 \
        --eos-binary $XSCAPE/build_gpu/EOS/hotQCD/hrg_hotqcd_eos_SMASH_binary.dat
    python fvmusic_make_ic.py --mode probe   --out out/ic_fvmusic_probe.h5 \
        --eos-binary $XSCAPE/build_gpu/EOS/hotQCD/hrg_hotqcd_eos_SMASH_binary.dat
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loc_libs"))

from fast_data import glauber          # noqa: E402
from fast_data.eos import write_eos_group   # noqa: E402

# The shipped production geometry (config_AuAu200_central.yaml).  Square in x/y is not
# optional: MUSIC's Initial_profile 42 recovers nx as sqrt(e.size()/neta) and sets ny = nx
# (init.cpp:135-137).
GRID = (65, 65, 33)
SPACING = (0.3125, 0.3125, 0.3125)
TAU0 = 0.58
TARGET_T = 0.30        # GeV at the centre, b = 0; measured default for central Au+Au @ 200
E_FLOOR = 1.0e-6
SEED = 20260920

# Probe: deliberately distinct in all three coordinates, and off-centre in each, so that
# every index permutation and every half-cell shift moves the arg-max cell.
PROBE = dict(x0=2.5, y0=-1.25, eta0=0.9375, sigma=0.75, sigma_eta=0.6, e_peak=30.0)


def make_glauber(eos, path, overwrite):
    K = glauber.calibrate_K(TARGET_T, kind="T", quantity="entropy", eos=eos,
                            proj="Au", targ="Au", b=0.0, sigma_nn_mb=42.0,
                            n_events=25, seed=SEED)
    print(f"  calibrated K = {K:.6g} (1/fm) for target_T = {TARGET_T} GeV at b = 0")
    glauber.save_events(path, 1, "Au", "Au", eos=eos, K=K, quantity="entropy",
                        tau0=TAU0, b=0.0, sigma_nn_mb=42.0, grid=GRID, spacing=SPACING,
                        seed=SEED, e_floor=E_FLOOR, overwrite=overwrite, progress=False,
                        calibration={"kind": "T", "target": TARGET_T, "n_events": 25})
    return path


def make_probe(eos, path, overwrite):
    """A single anisotropic Gaussian blob, written in the stage-1 layout by hand."""
    import h5py

    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite")
    nx, ny, neta = GRID
    dx, dy, deta = SPACING
    x, y, eta = (glauber.centres(n, d) for n, d in zip(GRID, SPACING))
    p = PROBE
    e = (p["e_peak"]
         * np.exp(-((x[:, None, None] - p["x0"]) ** 2 + (y[None, :, None] - p["y0"]) ** 2)
                  / (2.0 * p["sigma"] ** 2))
         * np.exp(-(eta[None, None, :] - p["eta0"]) ** 2 / (2.0 * p["sigma_eta"] ** 2)))
    e = e + E_FLOOR
    ijk = np.unravel_index(int(np.argmax(e)), e.shape)
    print(f"  probe peak {e.max():.6g} GeV/fm^3 at index {ijk} = "
          f"(x={x[ijk[0]]:.5f}, y={y[ijk[1]]:.5f}, eta={eta[ijk[2]]:.5f})")

    with h5py.File(path, "w") as f:
        a = f.attrs
        a["format"], a["format_version"] = glauber.FORMAT, glauber.FORMAT_VERSION
        a["layout"] = "(N, X, Y, eta); cell centres, symmetric about zero"
        a["units"] = "e0: GeV/fm^3, lengths: fm, T: GeV"
        a["proj"], a["targ"], a["sigma_nn_mb"] = "probe", "probe", 0.0
        a["tau0"], a["quantity"] = float(TAU0), "energy"
        a["K"], a["e_floor"] = 1.0, float(E_FLOOR)
        a["nx"], a["ny"], a["neta"] = nx, ny, neta
        a["dx"], a["dy"], a["deta"] = dx, dy, deta
        a["x_min"], a["y_min"], a["eta_min"] = float(x[0]), float(y[0]), float(eta[0])
        a["master_seed"] = SEED
        a["b_mode"], a["b_arg"], a["b_max"] = "fixed", np.array([0.0]), np.nan
        for k, v in glauber._PROFILE_DEFAULTS.items():
            a[f"profile_{k}"] = np.nan if v is None else v
        a["probe"] = repr(PROBE)
        write_eos_group(f, eos)
        f.create_dataset("e0", data=e[None].astype("f4"),
                         chunks=(1, nx, ny, neta), compression="gzip",
                         compression_opts=4, shuffle=True)
        f.create_dataset("b", data=np.zeros(1))
        f.create_dataset("npart", data=np.zeros(1, dtype=np.int64))
        f.create_dataset("ncoll", data=np.zeros(1, dtype=np.int64))
        f.create_dataset("e_max", data=np.array([float(e.max())]))
        f.create_dataset("T_max", data=np.array([float(eos.T(e.max()))]))
        f.create_dataset("seed", data=np.array([SEED], dtype=np.uint64))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("glauber", "probe"), default="glauber")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eos-binary", required=True,
                    help="MUSIC's hrg_hotqcd_eos_SMASH_binary.dat (EOS id 91)")
    ap.add_argument("--n-points", type=int, default=1500,
                    help="TableEoS resampling; must match eos.n_points in the FV config")
    ap.add_argument("--nxy", type=int, default=None,
                    help="override the transverse cell count (kept square: profile 42 "
                         "forces ny = nx)")
    ap.add_argument("--dxy", type=float, default=None,
                    help="override the transverse spacing; keep nxy*dxy fixed to hold the range")
    ap.add_argument("--neta", type=int, default=None,
                    help="override the number of eta cells (for the resolution ladder)")
    ap.add_argument("--deta", type=float, default=None,
                    help="override the eta spacing; keep neta*deta fixed to hold the eta range")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    if a.neta or a.deta or a.nxy or a.dxy:
        global GRID, SPACING
        nxy = int(a.nxy or GRID[0])
        dxy = float(a.dxy or SPACING[0])
        GRID = (nxy, nxy, int(a.neta or GRID[2]))
        SPACING = (dxy, dxy, float(a.deta or SPACING[2]))
        print(f"grid override: {GRID} at {SPACING} fm  "
              f"(x range +-{GRID[0] * SPACING[0] / 2:.5f}, "
              f"eta range +-{GRID[2] * SPACING[2] / 2:.5f})")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    eos = glauber.TableEoS.from_music_binary(a.eos_binary, n_points=a.n_points)
    print(f"EoS: {eos.name} (MUSIC id {glauber._eos_id(eos)}), n_points={a.n_points}")

    print(f"writing {a.mode} IC -> {a.out}")
    (make_glauber if a.mode == "glauber" else make_probe)(eos, a.out, a.overwrite)

    e0, meta = glauber.load_events(a.out, slice(0, 1))
    ijk = np.unravel_index(int(np.argmax(e0[0])), e0[0].shape)
    print(f"\nverified round-trip: e0 {e0.shape} {e0.dtype}, "
          f"C-contiguous={e0[0].flags['C_CONTIGUOUS']}")
    print(f"  tau0 = {meta['tau0']}  grid = ({meta['nx']},{meta['ny']},{meta['neta']}) "
          f"d = ({meta['dx']},{meta['dy']},{meta['deta']})")
    print(f"  e_max = {e0[0].max():.6g} GeV/fm^3 at index {ijk}; "
          f"T_max = {float(meta['T_max'][0]):.4f} GeV")
    print(f"  b = {float(meta['b'][0]):.3f} fm, Npart = {int(meta['npart'][0])}, "
          f"Ncoll = {int(meta['ncoll'][0])}")
    # MUSIC's Initial_profile 42 walks idx = (ny*neta)*ix + neta*iy + ieta, which is exactly
    # C order on (nx, ny, neta).  Print the flat index the injector will see.
    nx, ny, neta = e0[0].shape
    print(f"  MUSIC flat index of the peak = {(ny * neta) * ijk[0] + neta * ijk[1] + ijk[2]}"
          f" of {e0[0].size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
