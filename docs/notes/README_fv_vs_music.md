# Reproducing the FV solver vs. MUSIC comparison

> Historical: describes code removed in the glacier-ml-fno cleanup (in the tag `fno4d-final`).

Everything needed to regenerate the study from scratch: which repos, which branches, which
build artefacts, and the commands in order. Design lives in
[`PLAN_fv_vs_music.md`](PLAN_fv_vs_music.md), the measured numbers and their caveats in
[`RESULTS_fv_vs_music.md`](RESULTS_fv_vs_music.md), and what to do next in
[`PLAN_fv_vs_music_next.md`](PLAN_fv_vs_music_next.md).

**If you only read one thing:** run `workflow_fastdata/fvmusic_run_all.sh`. It does every step
below in order, refuses to continue past the initial-condition gate if that fails, and takes
about 35 minutes. The rest of this file is what it does and why, so you can run the pieces
individually or debug one.

---

## 1. What the study is

One head-on ($b=0$) Au+Au event at 200 GeV, the **same** initial condition handed to both
codes, **no jet energy deposition** — so nothing is left to differ except the hydro solver.
The initial condition is `fast_data`'s own tilted MC-Glauber, *not* X-SCAPE's 3dMCGlauber and
not Trento.

| leg | EoS | transport | rel $L^2$ of $e$ **at freeze-out** | **pooled** over the window |
|---|---|---|---|---|
| `ideal_conformal` | MUSIC `EOS_to_use 0`, ideal gas dof 42.25 | ideal | 3.8e-3 | 9.3e-4 |
| `ideal_eos91` | hotQCD/SMASH lattice, EOS 91 | ideal | 2.6e-3 | 8.9e-4 |
| `is_eos91` | EOS 91 | Israel–Stewart, $\eta/s = 0.08$ | 1.4e-2 | 7.6e-3 |

All three step the FV solver at MUSIC's own $\Delta\tau = 0.02$ fm/c.

**Two numbers, and it matters which you are looking at.** The difference grows monotonically
with τ, so the *per-frame* value at the freeze-out frame (the last column of
`fvmusic_compare.py`'s per-τ table, and what `fv_vs_music.ipynb` reports as `relL2 @ fo`) is
larger than the same quantity *pooled over every frame in the window*, which is what
`fvmusic_compare.py` prints as its headline `rel L2, fluid cells`. Everything quoted in
`RESULTS_fv_vs_music.md` is the at-freeze-out number, because it is the conservative one.

## 2. Repos and branches

Three repos are involved; **two need a branch switch**, the third only needs to be new enough.

| repo | path (default) | branch | state used here |
|---|---|---|---|
| **X-SCAPE** | `~/JetScape/X-SCAPE` | **`fv_vs_music`** (off `music4gpu_test`) | `1956f0f9` |
| **FNO4d** | `~/FNO4d` | **`fv_vs_music`** (off `main`) | `f359e83` |
| js-contrib (PyJetscape) | `X-SCAPE/external_packages/js-contrib` | `main` | `d1a7941`, unmodified |

```bash
cd ~/JetScape/X-SCAPE && git checkout fv_vs_music
cd ~/FNO4d            && git checkout fv_vs_music
```

**js-contrib is not modified by this study**, but it must already provide three things, which
the preflight in §4 checks for you:

- `PyInitialState`, the `InitialState` trampoline with `set_entropy_density_from_numpy`
  (`contribs/PyJetscape/src/bind_initial_state.cc`) — this is how the IC gets in with no new C++;
- `MpiMusic.get_native_evolution_numpy` (`src/bind_music.cc`) — how the evolution comes out;
- `run_jetscape.per_event_loop` — needed because it yields *after* an event has run but
  *before* its memory is released, which is the only point at which MUSIC's native store can
  still be read.

### What lives where

| file | repo | what |
|---|---|---|
| `config/FVvsMUSIC/run_music_leg.py` | X-SCAPE | Python `InitialState` subclass + the MUSIC driver |
| `config/FVvsMUSIC/music_input_fv` | X-SCAPE | pristine MUSIC parameter file (copied per leg into the build tree at run time) |
| `config/FVvsMUSIC/fv_vs_music_*.xml` | X-SCAPE | one user XML per leg |
| `workflow_fastdata/fvmusic_make_ic.py` | FNO4d | writes the shared IC and the probe |
| `workflow_fastdata/fvmusic_run_fv.py` | FNO4d | the FV leg, on MUSIC's τ grid |
| `workflow_fastdata/fvmusic_eos_check.py` | FNO4d | the EoS floor |
| `workflow_fastdata/fvmusic_compare.py` | FNO4d | the metrics |
| `workflow_fastdata/fvmusic_run_all.sh` | FNO4d | all of the above, in order |
| `workflow_fastdata/fv_vs_music.ipynb` | FNO4d | the figures and the write-up |

## 3. Prerequisites

**Build.** X-SCAPE built into a tree you point `XSCAPE_BUILD` at (`build_gpu/` by
default), giving:

- `$XSCAPE_BUILD/external_packages/music4gpu/src/MUSIChydro` — the *standalone* MUSIC binary. Only
  used once, to dump the EoS MUSIC actually evaluates (§5.1).
- `$XSCAPE_BUILD/external_packages/music4gpu/src/libmusic.dylib`
- `pyjetscape_core.cpython-3XX-*.so` under
  `external_packages/js-contrib/contribs/PyJetscape/python/jetscape/`
  (`cmake --build $XSCAPE_BUILD --target pyjetscape_core`)
- `$XSCAPE_BUILD/music_input` — the stock MUSIC parameter file, used as the *template* the study
  derives from. Not modified.

ROOT is **not** required: the evolution is exported straight to `.npz` through
`get_native_evolution_numpy`, which also sidesteps `FastRootBulkWriter`'s 1 GB per-object limit.

**EoS table.** `$XSCAPE_BUILD/EOS/hotQCD/hrg_hotqcd_eos_SMASH_binary.dat`. Both codes read this
same file. If it is missing:

```bash
cd $XSCAPE_BUILD/EOS && bash download_hotQCD.sh SMASH_binary .
```

**Python.** One conda env for everything, matching the `pyjetscape_core` ABI — the shipped `.so`
is `cpython-313`, so the env must be Python 3.13. Needs `numpy`, `h5py`, `torch`,
`matplotlib`, and `jupyter`/`nbconvert` for the notebook. The env used here is `fno_env`.

```bash
conda activate fno_env
```

## 4. Run it

```bash
cd ~/FNO4d/workflow_fastdata
./fvmusic_run_all.sh              # everything, ~35 min
./fvmusic_run_all.sh gate         # stop after the IC gate (~1 min) -- do this first
./fvmusic_run_all.sh ladder       # everything plus the grid-resolution ladder
```

Override paths from the environment if your checkouts — or your **build tree** — are elsewhere:

| variable | default | what it is |
|---|---|---|
| `XSCAPE` | `~/JetScape/X-SCAPE` | the X-SCAPE checkout |
| `XSCAPE_BUILD` | `$XSCAPE/build_gpu` | **the build tree.** Set this if you built into `build/`, `build_cuda/`, … |
| `FNO4D` | `~/FNO4d` | the FNO4d checkout |
| `CONDA_ENV` | `fno_env` | the Python environment |
| `OMP_NUM_THREADS` | `8` | threads for MUSIC and torch |

```bash
XSCAPE=/opt/X-SCAPE XSCAPE_BUILD=/opt/X-SCAPE/build CONDA_ENV=myenv ./fvmusic_run_all.sh
```

`XSCAPE_BUILD` is read by all three entry points — the driver script, the notebook, and
`run_music_leg.py` (which also takes `--workdir` to override it per invocation) — so setting it
once is enough. The preflight prints the build tree it resolved. Everything else takes explicit
file paths on the command line (`--eos-binary`, `--music-npz`, `--music-check`, `--ic`,
`--out`), so nothing else assumes a build layout.

The preflight prints a checklist and refuses to start if anything is missing:

```
==> 0. preflight
  build tree: /Users/you/JetScape/X-SCAPE/build_gpu
  ok      MUSIChydro (standalone, for the EoS dump)
  ok      music_input in the build tree
  ok      EOS 91 table
  ok      pyjetscape_core importable
  ok      InitialState trampoline
  ok      MpiMusic.get_native_evolution_numpy
  ok      python: numpy / h5py / torch / matplotlib
```

## 5. The steps individually

Set these once:

```bash
export XSCAPE=~/JetScape/X-SCAPE
export XSCAPE_BUILD=$XSCAPE/build_gpu              # wherever you built
export FNO4D=~/FNO4d
export EOSB=$XSCAPE_BUILD/EOS/hotQCD/hrg_hotqcd_eos_SMASH_binary.dat
export OUT=$FNO4D/workflow_fastdata/out            # gitignored
export MOUT=$XSCAPE_BUILD/out_fvcmp                # the build tree is untracked
conda activate fno_env
```

### 5.1 Dump the EoS MUSIC actually uses

`running_mode 71` makes MUSIC write out its own `p`, `T` and `c_s^2` lookup. This is the
reference for §5.2 — the *interpolant*, not the raw table, because that is what differs.

```bash
cd $XSCAPE_BUILD
sed -e 's/^mode 2/mode 71/' -e 's/^EOS_to_use .*/EOS_to_use 91/' \
    music_input > /tmp/fvmusic_eoscheck.input
./external_packages/music4gpu/src/MUSIChydro /tmp/fvmusic_eoscheck.input
# -> check_EoS_91_PST.dat   (columns: e P s T cs^2)
```

### 5.2 Measure the EoS floor — before any hydro

Both codes read the same file, but `fast_data` resamples it twice and takes $c_s^2$ from
`torch.gradient` of the resampled $p(e)$. Whatever this measures is the floor below which no
agreement can be claimed.

```bash
cd $FNO4D/workflow_fastdata
python fvmusic_eos_check.py --music-check $XSCAPE_BUILD/check_EoS_91_PST.dat \
    --eos-binary $EOSB --plot $OUT/fvmusic_eos_check.png
```

Expect `p(e)` median **1.2e-5** over the fireball range — two orders below the result, so not
limiting. Exit code is nonzero if it exceeds `--tol`; the driver treats that as advisory.

### 5.3 Write the shared initial conditions

```bash
python fvmusic_make_ic.py --mode glauber --out $OUT/ic_fvmusic_AuAu_b0.h5 \
    --eos-binary $EOSB --overwrite
python fvmusic_make_ic.py --mode probe   --out $OUT/ic_fvmusic_probe.h5 \
    --eos-binary $EOSB --overwrite
```

Au+Au, `b = 0`, 65×65×33 at 0.3125 fm, $\tau_0 = 0.58$ fm/c, `seed = 20260920`. Expect
`Npart = 376`, `Ncoll = 1194`, `e_max = 42.06` GeV/fm³, `T_max = 0.396` GeV — if those differ,
the rest will not match the published numbers.

The **probe** is one Gaussian blob at deliberately distinct, off-centre $x$, $y$, $\eta$, so no
two axes are interchangeable. It exists only for the gate.

> `initial_state.cache` is deliberately not used: `config.py` documents it as "written if
> absent", but `save_events` is never called from `driver.py`, so it is read-only in practice.

### 5.4 THE GATE — does the IC arrive intact?

**Nothing downstream means anything until this passes.** A transposed index, a flipped axis, a
wrong `s_factor` or a missing `hbarc` would all still produce a plausible fireball.

```bash
cd $XSCAPE_BUILD
MUSIC_FORCE_CPU=1 OMP_WAIT_POLICY=passive OMP_NUM_THREADS=8 \
python $XSCAPE/config/FVvsMUSIC/run_music_leg.py --leg ideal_conformal --probe \
    --ic $OUT/ic_fvmusic_probe.h5 --out $MOUT/music_probe.npz
```

```
arg-max cell : IC (40, 28, 19)  MUSIC (40, 28, 19)   OK
peak         : IC 30.000002  MUSIC 30.000002
max rel diff : all cells 7.535e-08, fluid cells 7.367e-08
eta axis     : fast_data [-5.00000, +5.00000]  MUSIC [-5.15625, +4.84375]  (offset -0.15625)
=> PASS (tolerance 2.0e-06)
```

The η offset is exactly $-d\eta/2$ and is expected — see §7.

### 5.5 The three legs

MUSIC first (it sets the τ grid), then the FV solver on that grid.

```bash
for LEG in ideal_conformal ideal_eos91 is_eos91; do
  ( cd $XSCAPE_BUILD && MUSIC_FORCE_CPU=1 OMP_WAIT_POLICY=passive OMP_NUM_THREADS=8 \
    python $XSCAPE/config/FVvsMUSIC/run_music_leg.py --leg $LEG \
      --ic $OUT/ic_fvmusic_AuAu_b0.h5 --out $MOUT/music_$LEG.npz \
      2>&1 | tee $MOUT/leg_$LEG.log )
  ( cd $FNO4D/workflow_fastdata && python fvmusic_run_fv.py --leg $LEG \
      --ic $OUT/ic_fvmusic_AuAu_b0.h5 --music-npz $MOUT/music_$LEG.npz \
      --out $OUT/fv_$LEG.npz )
done
```

`MUSIC_FORCE_CPU=1` and `<beastMode>0` are deliberate: this is a numerics comparison, so it has
to measure MUSIC's algorithm and not the fp32 GPU path. (For the ideal legs `advance.cpp:333`
disables the GPU anyway.) `OMP_WAIT_POLICY=passive` stops idle OpenMP threads spinning.

Check each MUSIC log for:

```
Number of source terms: 0
Total E sources = 0 GeV.
```

### 5.6 Compare

```bash
cd $FNO4D/workflow_fastdata
python fvmusic_compare.py --fv $OUT/fv_ideal_conformal.npz \
    --music $MOUT/music_ideal_conformal.npz --ic $OUT/ic_fvmusic_AuAu_b0.h5 \
    --tau-max 4.78 --plot $OUT/fvmusic_ideal_conformal.png
```

`--tau-max` is each leg's freeze-out (last frame with peak $T \ge 150$ MeV): **4.78** /
**8.78** / **8.58** fm/c. The notebook derives these from each run's stored `T_max` rather
than hardcoding them.

For `ideal_conformal` this prints:

```
=== energy density ===
  rel L2, fluid cells      : 9.3363e-04        <- pooled over all frames
  max |de|/e_max, fluid    : 7.2380e-04
  peak e  : FV 42.0642  MUSIC 42.0642 GeV/fm^3
...
    4.680  3.7815e-03  ...                     <- per-frame, at freeze-out
```

Both are correct; see the note in §1 about which is which.

### 5.7 The notebook

```bash
cd $FNO4D/workflow_fastdata && jupyter lab fv_vs_music.ipynb
```

It generates nothing — it reads the `.npz` files above and prints the exact commands for
anything missing. Ships with outputs cleared; ~4 minutes to run.

## 6. Runtimes and disk

Indicative, one M3 Max, 8 threads.

| step | wall | output |
|---|---|---|
| EoS dump + floor check | ~10 s | 1.7 MB + a PNG |
| both ICs | ~20 s | 380 KB |
| gate | ~4 s | 5.7 MB |
| MUSIC, per leg | ~0.5–1.5 min | 124–247 MB |
| FV, `ideal_conformal` (61 frames) | **149 s** | 118 MB |
| FV, `ideal_eos91` (121 frames) | **777 s** | 247 MB |
| FV, `is_eos91` (121 frames) | **737 s** | 247 MB |
| compare, per leg | ~30 s | a PNG |

**Total ≈ 35 min and ≈ 1.5 GB.** The FV side dominates: it runs float64 on CPU (MPS has no
float64, and this has to match MUSIC's double precision), and the tabulated EoS costs ~5× the
conformal one.

Both output directories are untracked — `workflow_fastdata/out/` is gitignored and the
build tree is not in the X-SCAPE index — so nothing large enters either repo.

## 7. Settings that are load-bearing

Changing any of these silently invalidates the comparison. All are already correct in the
shipped configs; this is for when you change something.

- **`<MUSIC><EOS>` does not select the EoS MUSIC evolves with.** MUSIC builds it in its
  constructor from `EOS_to_use` in the *input file* (`music.cpp:24-26`); the wrapper's later
  `set_parameter("EOS", v)` only assigns `DATA.whichEOS` and never rebuilds the object, then
  rewrites the file — so **the file ends up looking right while the run used the old EoS**.
  `run_music_leg.py` therefore writes `EOS_to_use` into its per-leg copy *before* MUSIC is
  constructed. Check the log for `initialze EOS ideal gas` vs `reading EOS hotQCD`.
- **`shear_relax_time_factor` comes from the input *file*, and stock ships 4.65.** MUSIC's
  in-code default is 5.0 (`read_in_parameters.cpp:238`) but `music_input` overrides it, and no
  XML tag touches it — so a run off stock solves τ_π = 4.65 η/(e+p) while `fast_data` solves
  5.0. `music_input_fv` sets it to 5.0 to match. Check the file, not the docstrings: this one
  survived a term-by-term audit of the second-order couplings because it is not one of them.
- **`<temperature_dependent_bulk_viscosity>` can only turn bulk viscosity *on*.** A `0` leaves
  whatever `Include_Bulk_Visc_Yes_1_No_0` the input file had, and stock `music_input` ships
  `3`. `music_input_fv` sets it to `0`.
- **`<Preequilibrium><taus>` is MUSIC's $\tau_0$**, not `<MUSIC><Initial_time_tau_0>`.
  `run_music_leg.py` refuses to run if it disagrees with the IC file.
- **A fixed FV substep must divide the record spacing.** MUSIC's native store is float32, so
  its τ axis arrives as `0.5799999833… + k·0.1000000015…`. `evolve_event` used to leave a
  ~1e-9 fm/c remainder step at every frame, and since `∂_τu` is a difference of recovered
  velocities *divided by that*, the Israel–Stewart run died at τ ≈ 1.6 fm — the ideal sector
  never touches `∂_τu`, which is why it presented as an IS instability. **Fixed:**
  `evolve_event` now merges a residual below `fv.DTAU_ABSORB = 1e-6` of the step into the step
  before it, and refuses outright a fixed `hydro_dtau` that a record spacing does not divide.
  `fvmusic_run_fv.py --no-tau-snap` runs the raw float32 axis end to end and agrees with the
  snapped run to 3.7e-8 in `e`. The snap stays the default because it costs nothing and keeps
  the τ axis this study *writes* readable — **`round(x, 9)` would not be enough**:
  `round(0.5799999833106995, 9) = 0.579999983`.
- **η offset.** MUSIC's axis is $\eta_i = i\,d\eta - n_\eta d\eta/2$; `fast_data`'s is
  symmetric. Half a cell is $\Delta v_z \approx 0.155$ for a fluid *at rest in the lab*. Milne
  is η-translation invariant so it is only a labelling question, but `fvmusic_run_fv.py`
  adopts MUSIC's axis and `fvmusic_compare.py` cross-checks by converting both sides back to
  Milne $u^\eta$ using each file's own axis.
- **`<setReuseHydro>false`** — the `jetscape_main.xml` default reuses hydro across 10 events.
- **`beastMode` 0, never 2** — 2 grows `delta_tau` mid-run, so the recorded `dtau` stops
  describing the τ axis.
- **Square transverse grid** — `Initial_profile 42` recovers `nx = sqrt(size/neta)` and sets
  `ny = nx`, and `MusicWrapper.cc:629` sets `bulk_info.ny = get_nx()`.
- **Vacuum floor on any energy sum.** float32 storage lets MUSIC write `|v| >= 1` (max seen
  1.00000007), where $\gamma^2$ saturates; 6586 empty cells once contributed a spurious
  28.6 TeV over a real 11.6 TeV. `fvmusic_compare.py` applies `--energy-e-min` and reports
  what it dropped.

### Two harmless log lines

- `DeltaX = 0.317383 fm` in the startup banner is `X_grid_size_in_fm/(nx-1)` from the file,
  printed before the IC overwrites it with `0.3125`. The grid printed *after*
  `Using Initial_profile = 42` is the real one. This is also why
  `reset_dtau_use_CFL_condition` must stay `0`.
- `non-zero eta/s = 0.08 is set with Include_Shear_Visc = 0` on the ideal legs: MUSIC checks
  the file's value during construction, before the wrapper applies the XML. The authoritative
  line is `Running ideal hydrodynamic simulations ...`.

## 8. Optional: the grid ladder

`./fvmusic_run_all.sh ladder` adds three short (τ ≤ 1.58 fm) variants of leg 1 at other
resolutions. `run_music_leg.py` takes its geometry from the IC file, so **no XML edit is
needed** — only a different `--neta/--deta` or `--nxy/--dxy` on `fvmusic_make_ic.py`.

That mode refines the transverse grid, which turns out to be the direction that does **not**
matter. Use **`./fvmusic_ladder.sh`** instead (~45 min): it refines dx, dη and the FV Δτ
*separately*, on both the ideal and the viscous leg, which is what it takes to say which
discretisation the FV↔MUSIC difference actually depends on. The answer — the ideal difference is
longitudinal truncation converging at order 1.57, the viscous difference refines away in no
direction at all — is in *Is the difference truncation error?* in
[`RESULTS_fv_vs_music.md`](RESULTS_fv_vs_music.md).

## 9. If something breaks

| symptom | cause |
|---|---|
| gate fails on the arg-max cell | index ordering — the IC is not reaching MUSIC as C-order `(nx, ny, neta)` |
| gate passes but a leg disagrees at the 0.5 level | the EoS actually loaded; grep the log for `reading EOS` |
| `EvolutionDiverged` at τ ≈ 1.6 on the viscous leg only | the τ-axis remainder (§7), fixed — if you see this on an older `fast_data`, that is it, and the message's freeze-out advice is wrong for it |
| `ValueError: a fixed substep of … does not divide the record spacing` | `evolve_event` refusing a τ axis up front (§7). Snap the axis or pass `--hydro-dtau 0` |
| `tau_min: fv … != music …` | the compare tolerance; snapped vs raw float32 differ by ~2e-8 while describing the same τ |
| MUSIC runs to 30 fm | `--tau-max` not set. MUSIC only self-terminates when `frozen == 1 && tau > source_tau_max`, which never fires without sources |
| `ModuleNotFoundError: jetscape` | wrong conda env, or `pyjetscape_core` built against a different Python than the env |
| module silently absent from the task list | a new `.cc` needs adding to `src/CMakeLists.txt` **and** a CMake re-configure |
