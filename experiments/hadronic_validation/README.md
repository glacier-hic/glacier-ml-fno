# Hadronic validation: MUSIC and the FNO through the same freeze-out

How well do the larger check's models (`experiments/larger_check/`) describe the hadrons? The
40 test events of `AuAu_0_10_v1` (Au+Au 200 GeV, 0–10 %, 8 files of 5 events, never trained
on) are evolved by MUSIC and predicted by FNO runs, and both evolutions go through **the same**
freeze-out and hadronization, so the hadrons differ only through the predicted (e, v):

```
MUSIC test file ──────────────────────────────┐
                                              ├─> X-SCAPE SurfaceFinder (T_sw = 150 MeV)
FNO run ─ predict.py ─> prediction file ──────┘     -> iSS (100 samples, decays) -> hadron file
                                                    -> smooth Cooper–Frye        -> *_smoothcf.npz
```

The plan, the decisions and the results are in the running note "Glacier FNO improvements"
(section *Hadronic validation*).

## What is held the same

- The evolution on the FNO grid (64 × 64 × 32 × 112, |η| ≤ 4.84): MUSIC as stored, the FNO as
  predicted from MUSIC's τ = 0.5 frame (`glacierfno.inference.FnoPredictor`, physical units).
- T, P, s from the production's EoS (EOS 91, MUSIC's hotQCD table).
- The speed limit: cells at or past c are capped at 0.9 in the local Bjorken frame (no MUSIC
  cell is touched; an FNO prediction has about 0.1 % of its hot cells there for MV, several
  per cent for the raw-vz baseline).
- X-SCAPE's SurfaceFinder on the stored grid's own lattice (X-SCAPE `c3d66ae` or later: 2 s
  per surface, the surface charge densities set).
- iSS with the production's `hadronize.xml` (resonance decays, the base decay level), the
  same seed for an event in every source.

The freeze-out is **ideal** (the files hold no viscous stress) and there is **no
afterburner**: this compares evolutions, not with data.

## Running it

Needs the `js_fno` environment (pyglacier with its compiled core, iSS), a glacier-contrib
clone with `contribs/PyFnoHydro3d` (branch `pyfnohydro3d` until merged) and the trained runs.

```bash
conda activate js_fno
RUNS_ROOT=~/Glacier/glacier-ml-fno/workflow_torch/runs/larger_check \
    bash experiments/hadronic_validation/run_predict.sh     # ~15 s per file and run (GB10 GPU)
CONTRIB=~/Glacier/glacier-contrib \
    bash experiments/hadronic_validation/run_hadronize.sh   # ~20 min for 4 sources x 40 events
jupyter lab notebooks/hadronic_comparison.ipynb             # the comparison
```

Both scripts take their settings from the environment (`RUNS`, `CHECKPOINT`, `TEST_DIR`,
`OUT`, `SOURCES`, `OVERSAMPLE`, `THREADS`, `PYTHON`; see their headers). `run_predict.sh` skips
prediction files that exist; `run_hadronize.sh` runs the sources in parallel (5 threads each)
and stops a source whose output exists.

## Outputs (`~/Glacier/hadronic_validation/`)

| folder | what | size |
|---|---|---|
| `predictions/` | `<test file>_<run>_best.h5`: the predicted evolutions, the production layout, provenance in `fno_info` | 0.8 GB per file |
| `hadrons_a5/<source>/` | `<file>_hadrons.h5` (pyglacier hadron file, tag `bulk_bg`, 100 samples per event, the surface checks per event in `units/`) and `<file>_hadrons_smoothcf.npz` (smooth Cooper–Frye spectra and flow vectors), per source `MUSIC`, `B0_s2`, `MV_s2`, `MV_s1` | ~19 MB per event |
| `hadrons_a5/<source>.log` | the run's log | |

`glacierfno.hadronic.load_source(folder)` reads a source folder into per-event observables (and
caches them as `observables_cache.pkl`); `paired(...)` lines the sources up by event.

## Results (2026-12-17, 40 test events, 100 iSS samples each)

Ratio to MUSIC: mean(model) / mean(MUSIC), the error from the paired per-event differences.
v_n{2} iSS: charged hadrons at |η| < 1, the first half of an event's samples correlated with the
second half (no non-flow). Smooth Cooper–Frye: direct π⁺ + K⁺ + p, |y| < 0.5, 0.2–3 GeV, no
sampling noise. Ψ_n: rms of the per-event difference to MUSIC (smooth Cooper–Frye).

| | MUSIC | baseline B0_s2 | best MV_s2 | MV_s1 (2nd seed) |
|---|---|---|---|---|
| surface energy / energy at τ₀ | 1.029 | 0.673 | 1.101 | 1.127 |
| hot cells past c per event | 0 | 75,041 | 2,427 | 3,075 |
| dN_ch/dη, \|η\| < 0.5 | 641 ± 10 | 0.998 ± 0.003 | 1.011 ± 0.004 | 0.981 ± 0.005 |
| dN/dy π / K / p | 587 / 109 / 33.5 | 1.001 / 1.001 / 0.987 | 1.012 / 1.016 / 1.013 | 0.981 / 0.983 / 0.983 |
| ⟨pT⟩ π / K / p [GeV] | 0.491 / 0.701 / 0.958 | 0.989 / 0.991 / 0.989 | 0.994 / 0.993 / 0.989 | 0.997 / 0.999 / 0.994 |
| v2{2} iSS | 0.0336 | 0.724 ± 0.042 | 0.952 ± 0.021 | 0.940 ± 0.028 |
| v3{2} iSS | 0.0141 | 0.604 ± 0.042 | 1.001 ± 0.046 | 0.980 ± 0.046 |
| v2 / v3 / v4 smooth CF | 0.0372 / 0.0171 / 0.0095 | 0.762 / 0.645 / 0.735 | 0.974 / 0.984 / 0.977 (± 0.011–0.015) | 0.924 / 0.963 / 0.998 |
| Ψ2 / Ψ3 rms [rad] | | 0.332 / 0.173 | 0.050 / 0.043 | 0.071 / 0.056 |

- **The best model (MV_s2) reproduces MUSIC's hadrons to 1–2.5 %:** yields 1–1.6 % high,
  ⟨pT⟩ 0.6–1.1 % low, v2, v3, v4 2–3 % low, the event planes within 0.05 rad. Its dN/dη follows
  MUSIC to 1–1.5 % over |η| < 4. The other seed (MV_s1) is 2 % low in the yields and 8 % low in
  v2: the seed spread is as large as MV_s2's distance to MUSIC.
- **The baseline (B0_s2) gets the yields at mid-rapidity right but not the flow:** v2 −24 to
  −28 %, v3 −35 to −40 %, Ψ2 off by 0.33 rad rms; dN/dη is asymmetric in η (+6 % at η ≈ 2.3,
  −10 % and worse beyond |η| ≈ 3), and its surface carries only 67 % of the τ₀ energy: the raw
  vz target's wrap and its |v| > 1 cells (75,000 hot cells per event).
- The pT spectra ratios are flat to a few per cent below 2 GeV for all models.
- The freeze-out is ideal and there is no afterburner, the same for all: these are the
  evolutions' differences, not a comparison with data.

The figures are in `notebooks/hadronic_comparison.ipynb`.
