# FV solver vs. a true MUSIC event on one shared MC-Glauber IC (no jet source)

**Executed — results and the numbers are in [`RESULTS_fv_vs_music.md`](RESULTS_fv_vs_music.md).**
Two items below turned out to be wrong in ways worth knowing: `<MUSIC><EOS>` does not actually
select MUSIC's EoS, and mismatch 6's τ-axis advice was not strict enough — a fixed substep has
to divide the record spacing *exactly*, or `evolve_event`'s remainder step destroys ∂_τu and
takes the viscous sector with it. Both are documented in the results.

How to actually run it: [`README_fv_vs_music.md`](../README_fv_vs_music.md).

Branch `fv_vs_music` in **both** repos. Paths below are relative to the FNO4d root;
X-SCAPE paths are prefixed `$XSCAPE/` = `/Users/du8478/JetScape/X-SCAPE`.

## Context

`loc_libs/fast_data` generates FNO training data with its own 3+1D **structure-preserving
finite-volume Milne hydro** (`fv.py`) started from its own **tilted Bozek–Wyskieł
MC-Glauber** (`glauber.py`) — deliberately *not* X-SCAPE's 3dMCGlauber or Trento.
`README_FastData.md` states the gap plainly:

> *"Relative accuracy against MUSIC at production resolution is unmeasured. The two have
> not been run on an identical setup."*
>
> *"The one test that would close the gap: run one identical Au+Au event through both
> codes — same initial condition, same EoS, same η/s, MUSIC with
> `include_second_order_terms = 0` — and compare the evolutions."*

This plan is that test, restricted to **backgrounds only — no jet energy deposition** — so
it isolates the hydro solver.

**Verdict: feasible, and no new C++ is required.**

**Decisions taken:** Au+Au 200 GeV, `b = 0`, 65×65×33 · Python `InitialState` subclass via
PyJetscape · all three physics legs as a ladder.

---

## Why it works

**What `fast_data` produces** — `glauber.save_events` ([glauber.py:495](../../loc_libs/fast_data/glauber.py#L495)):
`e0 (N, X, Y, eta)` = **energy density GeV/fm³ at `tau0`**, plus the EoS tables and grid
metadata in the same file. The FV solver starts from `_fv.initial_state_from_energy` —
**zero flow, zero π, zero Π**.

**What MUSIC consumes** — chain verified end to end:

| # | file | what happens |
|---|---|---|
| 1 | `$XSCAPE/src/preequilibrium/NullPreDynamics.cc:36-56` | copies `ini->GetEntropyDensityDistribution()` into `e_` as **energy density** (the name is a misnomer), with `u^μ=(1,0,0,0)`, `π=0`, `Π=0`, and `P_ = e/3` |
| 2 | `$XSCAPE/src/hydro/MusicWrapper.cc:391-399` | `initialize_hydro_from_jetscape_preequilibrium_vectors(tau0, dx, dz, z_max, nz, pre_eq_ptr->e_, …)` |
| 3 | `$XSCAPE/external_packages/music4gpu/src/music.cpp:220-257` | forces `Initial_profile = 42`; sets `neta=nz`, `delta_eta=dz`, `delta_x=delta_y=dx`, `tau0`; calls `Init::InitArena` |
| 4 | `$XSCAPE/external_packages/music4gpu/src/init.cpp:132-155` | **sizes the arena from the IC vector**: `nx = sqrt(e.size()/neta)`, `ny = nx`, `x_size = delta_x*nx`; `resizeFields` at `:202-204` |
| 5 | `$XSCAPE/external_packages/music4gpu/src/init.cpp:1232` | `epsilon = e[idx]*sFactor/hbarc`, `idx = (ny*neta)*ix + neta*iy + ieta` |

Step 5's index is **C-order `(nx, ny, neta)`** — literally `e0[0].ravel()`. The framework's
own `InitialState::CoordFromIdx` (`$XSCAPE/src/framework/InitialState.cc:67`) inverts the
*same* ordering and returns `-grid_max + i·step`, so framework and MUSIC agree. (Docstrings
in `InitialState.h:322` and `bind_initial_state.cc:32` claim `for y { for x }` — that is the
2-D `TrentoInitial` convention and is **wrong for 3-D**. Trust `CoordFromIdx`.)

`sFactor` defaults to `1.0` and is never set by the wrapper, so GeV/fm³ passes through
unscaled. `hbarc` is `0.19733` on both sides. `MusicWrapper.cc:363`'s own local
`entropy_density` is **dead code**; the payload travels via `pre_eq_ptr->e_`.

**EoS is the same file** — `fast_data`'s `hotqcd_smash` *is*
`hrg_hotqcd_eos_SMASH_binary.dat` = MUSIC **EOS 91**.

**Injection needs no C++.** PyJetscape's `PyInitialState` trampoline overrides
`Init/Exec/Clear` and provides `set_entropy_density_from_numpy` (a flat C-order `assign`)
(`$XSCAPE/external_packages/js-contrib/contribs/PyJetscape/src/bind_initial_state.cc:29-57`).
The framework reaches it: `JetScapeTask::ExecuteTasks` calls `it->Exec()`
(`JetScapeTask.cc:72`), which the trampoline intercepts. `InitialState::ExecuteTask()` is an
empty stub, so a Python `Exec()` that does **not** call `super().Exec()` loses nothing.
`run_manual` in `python/jetscape/run_jetscape.py:196-213` already inserts Python trampoline
modules (`PyFNOHydro` is the precedent). (`src/initialstate/InitialFromFile.cc` is **not**
reusable — 2-D/boost-invariant only.)

---

## The real mismatches

### 1. `NullPreDynamics`' `P_ = e/3` — resolved, no code change needed

It hardcodes `P_ = e/3`, and `initial_with_jetscape` turns that into
`piBulk = P_in/hbarc − p_EoS(e)`, which is nonzero for EOS 91.

**But `init.cpp:349-372` zeroes `piBulk_` and all 14 `Wmunu_` in both arenas whenever
`viscosity_flag == 0`** — it runs after the `Initial_profile` dispatch, so for the ideal legs
the bogus value never survives initialization. `MusicWrapper.cc:143-144` sets
`Viscosity_Flag_Yes_1_No_0 = 0` when `<shear_viscosity_eta_over_s>` is 0.

For **leg 3** (`viscosity_flag = 1`, bulk off) the stale value *does* survive init and
appears in the τ₀ output frame, though it is dynamically inert — every consumer
(`dissipative.cpp:57,101`; `advance.cpp:953`) is gated on `turn_on_bulk`, and `reconst.cpp`
never mentions it. Check it at τ₀ rather than assuming.

Also: `MusicWrapper.cc:238` sets `Include_Bulk_Visc = 1` whenever
`<temperature_dependent_bulk_viscosity> != 0`, **independently of shear** — and the template
ships `3`. Set it to `0`.

### 2. The η offset — compare in Milne and it disappears

- `fast_data`: `centres(n,d) = (i − (n−1)/2)·d` → symmetric, `η ∈ [−5.0, +5.0]`.
- MUSIC: `η = i·dη − eta_size/2` with `eta_size = neta·dη` → `η ∈ [−5.15625, +4.84375]`.

The Milne equations are **η-translation invariant** (`g = diag(−1,1,1,τ²)`; no explicit η in
the Christoffels), so both codes evolve the same array identically. The offset only bites at
output, through `cosh η`/`sinh η` — and it bites hard: at the centre cell the two η values
differ by `0.15625`, so a fluid **at rest in the lab** would show `Δvz ≈ tanh(0.15625) ≈
0.155`. An energy-weighted velocity metric would report that as a physics difference.

**Fix: compare in Milne, not Cartesian.** Invert MUSIC's transform
(`HydroinfoMUSIC.cpp:316-329`) with MUSIC's own `η_M = i·dη − neta·dη/2`:
`γ = 1/√(1−v²)`, `ueta = γ(vz·cosh η_M − sinh η_M)`, and compare against `fv`'s
`tau * prim["u_eta"]` ([convert.py:38](../../loc_libs/fast_data/convert.py#L38)). The offset
cancels exactly.

*(Alternative, for a Cartesian comparison: override `g.eta = (arange(neta) − neta/2)·deta`
after constructing `fv.Grid` — note `neta/2`, not `(neta−1)/2`. Only `q_to_fno_frame` and
`cartesian_P_of_source` read it, so the dynamics is untouched.)*

### 3. EoS: same table, different function — measure this floor first

`fast_data` reads MUSIC's own EOS-91 binary, but then `glauber.TableEoS` resamples to
`n_points=1500`, `fv.TabulatedEoS` resamples again onto a log-`e` grid with linear
interpolation ([fv.py:195-205](../../loc_libs/fast_data/fv.py#L195)), and `cs2` comes from
`torch.gradient` of that *resampled* `p(e)` ([fv.py:155](../../loc_libs/fast_data/fv.py#L155)) —
whereas MUSIC uses `eos_hotQCD`'s own lookup. `c_s` enters the KT numerical viscosity on both
sides (`advance.cpp:1227`, `fv.py:505`), so a small `p(e)` difference changes the dissipation.
**Dump and diff `p(e)` and `cs2(e)` before running any hydro** — this sets the floor on any
agreement the study can claim.

### 4. Precision

`config_AuAu200_central.yaml` ships `device: mps, dtype: float32` (MPS has no float64).
Use **`device: cpu`, `dtype: float64`** on the FV side and **`<beastMode>0`** (double) plus
`MUSIC_FORCE_CPU=1` on the MUSIC side. Note `advance.cpp:333` disables the GPU path outright
when `viscosity_flag != 1`, so the ideal legs are CPU regardless — good for determinism, but
size `Total_evolution_time_tau` for a slow run.

### 5. Reconstruction: match the limiter

MUSIC uses generalized minmod with `Minmod_Theta 1.8` (`minmod.h:30-38`); `fv` uses plain
minmod, θ = 1 ([fv.py:251-266](../../loc_libs/fast_data/fv.py#L251)). **Set `Minmod_Theta 1.0` in
the MUSIC input file** — free, and removes a first-order discrepancy.

Not fixable from config: MUSIC's geometric source uses the discretized
`cosh(Δη/2)/sinh(Δη/2)` form (`advance.cpp:1261-1277`) where `fv` uses the analytic one
([fv.py:493-502](../../loc_libs/fast_data/fv.py#L493)); they agree only as Δη → 0, so expect an
`O(Δη²/24) ≈ 0.4 %` floor at `Δη = 0.3125`. RK2 (Heun) and the replicate/clamp boundaries
**do** match.

### 6. τ axis

- **τ₀ comes from `<Preequilibrium><taus>`**, not `<MUSIC><Initial_time_tau_0>`
  (`MusicWrapper.cc:391` → `PreequilibriumDynamics.cc:58`). Set `<taus>` = the HDF5's `tau0`.
- Keep `<evolutionInMemory>0`, else `MusicWrapper.cc:505-508` overrides `Delta_Tau` with the
  pre-eq `dtau`. The `BulkFastTest` template already does this.
- **Set `reset_dtau_use_CFL_condition 0`.** `check_parameters()` runs at `MusicWrapper.cc:357`,
  *before* `music.cpp:245` overwrites `delta_x` — so the CFL would use the file's stale
  `delta_x`.
- Never use `beastMode 2`: `evolve.cpp:98-106` grows `delta_tau` mid-run, giving a non-uniform
  τ axis that the recorded `dtau` does not reflect.
- Keep `output_evolution_every_N_x/y/eta = 1`: `HydroinfoMUSIC.cpp:365,377` and
  `grid_info.cpp:384` compute the skipped extent differently and agree only at 1.
- Recorded axis is `τ_m = taus + m · Delta_Tau · N_timesteps · tau_stride`
  (`FastRootBulkWriter.cc:127,141`). With `Delta_Tau 0.02` and `N_timesteps 5` that is 0.1 fm —
  exactly `fast_data`'s `record_dtau`.
- The FV side is the flexible one: `evolve.evolve_event` takes an **explicit list of record
  times** and clips each step to land on them.

### 7. `zero_after_freezeout` / `stop_at_freezeout` must be off

`evolve_event` defaults `zero_tail=True, stop_at_freezeout=True` and zeroes every frame from
`ntau_freezeout − 1` on, to mimic MUSIC's file format
([convert.py:80-101](../../loc_libs/fast_data/convert.py#L80)). Left on, you would be diffing
MUSIC's real late-time fields against exact zeros. Pass `zero_tail=False,
stop_at_freezeout=False` and bound the comparison window explicitly instead — and stay below
the documented τ ≈ 9 fm divergence, since MUSIC's own `ntau` is capped by its Cornelius
freeze-out break (`evolve.cpp:395`), which is an unrelated criterion.

### 8. `initial_state.cache` does not do what its comment says

`config.py` documents it as *"written if absent, reused if present"*, but `save_events` is
**never called from `driver.py`** — `make_initial_state` only ever reads
([driver.py:44-52](../../loc_libs/fast_data/driver.py#L44)). Write the IC explicitly.

---

## Step ordering

### Phase −1 — repo setup

0. Branch **`fv_vs_music`** created in both X-SCAPE (from `music4gpu_test`) and FNO4d
   (from `main`). This plan lives at the FNO4d root.

**Deliverables, by repo:**

| repo | file | what |
|---|---|---|
| FNO4d | `PLAN_fv_vs_music.md` | this plan |
| X-SCAPE | `config/FVvsMUSIC/music_input_fv` | dedicated MUSIC param file (step 4) |
| X-SCAPE | `config/FVvsMUSIC/fv_vs_music_{ideal_conformal,ideal_eos91,is_eos91}.xml` | the three legs |
| X-SCAPE | `config/FVvsMUSIC/run_music_leg.py` | Python `InitialState` subclass + `run_manual` driver |
| X-SCAPE | `config/FVvsMUSIC/README.md` | how to run it |
| FNO4d | `workflow_fastdata/config_fvmusic_AuAu_b0.yaml` | the FV leg |
| FNO4d | `workflow_fastdata/fvmusic_make_ic.py` | writes the shared IC HDF5 |
| FNO4d | `workflow_fastdata/fvmusic_eos_check.py` | Phase 0 step 2, `p(e)` / `cs2(e)` diff |
| FNO4d | `workflow_fastdata/fvmusic_compare.py` | Phase 4, adapted from `compare_gpu_cpu.py` |

### Phase 0 — de-risk, read-only

1. Confirm which `music_input` the run resolves to and read `Grid_size_in_x/y`, `Delta_Tau`,
   `reset_dtau_use_CFL_condition`, `s_factor`, `boost_invariant`, `Minmod_Theta`,
   `Runge_Kutta_order`.
2. **Plot `p(e)` and `cs2(e)`**, MUSIC's `eos_hotQCD` vs `fast_data`'s rebuilt table, over
   `e ∈ [1e-3, 100]` GeV/fm³ (mismatch 3). If they differ by more than a few 1e-4, fix the
   interpolation before touching hydro.

### Phase 1 — the IC and the config

3. One event via `glauber.save_events(grid=(65,65,33), spacing=(0.3125,)*3, tau0=0.58,
   proj/targ="Au", b=0.0, sigma_nn_mb=42.0, quantity="entropy", eos=get_eos(91, …),
   K=calibrate_K(target=0.30, kind="T"), seed=…, n_events=1)`. This file is the single source
   of truth; its `eos/` group pins the EoS for the FV leg.
4. Write a **dedicated copy** of `music_input` — `MusicWrapper.cc:124,243` rewrite the file on
   disk (`EOS_to_use`, `Include_Bulk_Visc`), so don't share the one other configs use. Set:
   `Delta_Tau 0.02`, `reset_dtau_use_CFL_condition 0`, `Minmod_Theta 1.0`, `s_factor 1.00`,
   `boost_invariant 0`, `Runge_Kutta_order 2`, `output_evolution_every_N_x/y/eta 1`,
   `output_evolution_every_N_timesteps 5`, `Total_evolution_time_tau` ≥ 12.
   Keep `Grid_size_in_x/y 65` consistent for readability — the arena is sized from the IC
   vector (step 4 of the table above), but `check_parameters()` reads the file first.
5. User XML derived from `$XSCAPE/config/BulkFastTest/OO_one_event_fast.xml` (already has
   `NullPreDynamics`, `<evolutionInMemory>0`, `<dump_hydro_only>1`, `<skip_surface>1`,
   `<output_evolution_to_memory>1`, no `<Eloss>`). Change:
   - `<enableAutomaticTaskListDetermination>false`, drop the `<MCGlauber>` block, keep the
     `<IS><grid_*>` tags: ranges `10.15625 / 10.15625 / 5.15625`, steps `0.3125` — so
     `GetXSize()=65`, `GetZSize()=33` (`0.3125 = 5/16` is exact in binary, so the `ceil` is safe)
   - `<Preequilibrium><taus>0.58`
   - `<MUSIC>`: `InitialProfile 42`, `beastMode 0`, `Include_second_order_terms 0`,
     `Include_Rhob 0`, `Include_QS 0`, `temperature_dependent_bulk_viscosity 0`,
     `output_evolution_every_N_timesteps 5`, and per leg `shear_viscosity_eta_over_s` = 0
     (legs 1–2) or 0.08 with `T_dependent_Shear_to_S_ratio 0` (leg 3)
   - `<setReuseHydro>false`, `<nReuseHydro>1`, `<nEvents>1` (recorded trap: the main-XML
     default reuses hydro across 10 events)
   - `<FastRootBulkWriter>` native, `tau_stride 1`
6. Keep the grid **square**: `MusicWrapper.cc:629-633` sets `bulk_info.ny = get_nx()` and
   `y_min`/`dy` from the x accessors — a known latent bug, harmless only at `nx == ny`.

### Phase 2 — prove the IC arrives intact (the gate)

7. Write the Python `InitialState` subclass (~40 lines): override `Exec()`, read `e0[0]`,
   `np.ascontiguousarray(...astype(np.float64))`, `set_entropy_density_from_numpy`. Do **not**
   call `super().Exec()`. Confirm from the log that it fired and that
   `GetXSize/GetYSize/GetZSize` report 65/65/33.
8. Run ~2 τ-steps with a deliberately **asymmetric** probe profile (one off-centre blob at
   distinct x, y, η). Pull frame 0 via `get_native_evolution_numpy()` and assert it equals the
   input cellwise **and** that the arg-max cell index matches. Check the log for
   `Number of source terms: 0` / `Total E sources = 0 GeV` (`MusicWrapper.cc:415-419`) and that
   the banner prints `DeltaX = 0.3125`.
   **Do not proceed until this is exact** — it catches a transpose, the η offset, `s_factor`
   and the `hbarc` convention in one shot.

### Phase 3 — one step, then the ladder

9. One MUSIC step and one `fv.ideal_step` at `dtau = 0.02` from the identical `q0`. Diff
   `e, ux, uy, u^η`. This is the irreducible scheme+EoS floor — record it before anything else.
10. **Leg 1** ideal + conformal EoS → **Leg 2** ideal + EOS 91 → **Leg 3** IS shear,
    constant η/s = 0.08, no bulk, no second-order terms.
11. For each: run MUSIC, read back `tau_min/dtau/ntau` and the grid metadata, then run the FV
    leg on `tau_grid = tau_min + k·dtau` with `hydro_dtau = 0.02`, `zero_tail=False`,
    `stop_at_freezeout=False`, `device: cpu`, `dtype: float64`, `source.enabled: false`.

### Phase 4 — compare

12. Convert MUSIC's `(vx, vy, vz)` back to `(ux, uy, u^η)` with MUSIC's own `η_M` (mismatch 2);
    transpose `fv`'s `(4, X, Y, Z, T)` to `(T, X, Y, Z, 4)`.
13. Reuse `/Users/du8478/JetScape/music_gpu_vs_cpu/compare_gpu_cpu.py`, which already has the
    right metrics for this layout: `rel_l2`, per-τ curves, an `e > E_THRESH` fluid mask and an
    **energy-weighted** velocity section. Point it at two arrays instead of two ROOT files.
    Energy weighting is not optional — `VELOCITY_GPU_VS_CPU.md` documents velocities
    *appearing* to disagree ~100× worse than `e` purely because 94.5 % of the grid is vacuum,
    and the two codes floor vacuum differently (MUSIC clamps `ε ≥ 1e-16` fm⁻⁴; `fv` uses
    `e_floor = 1e-12`). Exclude the `|η| > 4.6` shell, where a lab-at-rest fluid exceeds `fv`'s
    `V_CAP = 0.9999`.
14. Add two mask-independent diagnostics: total `∫ τT^{ττ} dV` vs τ on each side, and the
    η-integrated `dE/dη` profile.

---

## Honest assessment of what will limit it

- **Different schemes.** `fast_data` is unstaggered structure-preserving FV (KT/Rusanov +
  Heun); MUSIC is KT with generalized minmod. They will not agree to round-off. The useful
  question is whether they **converge to each other under refinement** — so run at **two
  resolutions** and report the trend. A single-resolution number is close to uninterpretable.
- **A hard floor of ~0.4 %** from the geometric-source discretization at `Δη = 0.3125`
  (mismatch 5), plus whatever Phase 0 step 2 measures for the EoS.
- **`fast_data` has no freeze-out surface, no Cooper–Frye, no baryon diffusion.** This compares
  evolutions, not event pipelines.
- **This is the GPU-port branch** — force `MUSIC_FORCE_CPU=1` and `beastMode 0`.
- **Cartesian energy conservation** in the FV solver is truncation-order only (documented 2.5 %
  at `dη = 0.3`), so expect that floor on lab-frame energy comparisons.

## Verification

1. **Phase 2 gate** — IC round-trip exact with an asymmetric probe. Nothing downstream is
   meaningful until it passes.
2. **`Π` at τ₀** printed per leg; zero for the ideal legs by `init.cpp:349-372`, checked for leg 3.
3. **Phase 3 step 9** one-step diff as the declared irreducible floor.
4. **Conservation on each side separately** before differencing.
5. **Convergence** — repeat leg 1 at two resolutions; the FV↔MUSIC difference must shrink.
