# Plan: Python port of the X-SCAPE CausalLiquefier → jet-source training data for FNO4d

Status: plan written 2026-09-16; implementation not started.
Related: `PLAN_jet_source.md` (surrogate design; this plan is its data generator, §7).

## Context

FNO4d (`/Users/du8478/FNO4d`) trains on MUSIC 3+1D d+Au runs (HDF5 `arr` of shape (N, 4 = e, vx, vy, vz, 65, 65, 33, T)). The data has no jets.
`PLAN_jet_source.md` designs how to add a jet source to the surrogate: a window-integrated source S_k (Milne components) plus exact injection. None of it is implemented yet, and it needs a data generator.

The goal is to reuse X-SCAPE's causal liquefier kernel from Python, so that one can inject test partons, or droplets replayed from real Matter+LBT events, and get two things:
1. the source channel S_k on the FNO grid;
2. the hydro response as paired background/jet targets, from **MUSIC** (the user's GPU port) and from the **Python FV draft solver**.

User choices:
- Target engines: MUSIC with Python droplets, and the FV draft.
- Parton input: a parton becomes one droplet, or droplets are replayed from X-SCAPE events.

**Short answer: yes.** The kernel is analytic: the Green's function of causal (telegraph) diffusion, built from I1/I2 Bessel functions (`src/liquefier/CausalLiquefier.cc:104-212`). It needs only numpy/scipy. Three things take real work:
- keeping it conservative on the coarse FNO grid;
- MUSIC not accepting liquefier droplets together with MCGlauber string sources (profile 131, which is what the dAu data uses);
- getting identical-IC background/jet pairs.

## Reference physics (verified in C++)

- **Droplet.** x = (τ_d, x_d, y_d, η_d), p = Cartesian (E, px, py, pz), stored as float.
  - `LiquefierBase::add_hydro_sources` (`LiquefierBase.cc:157-228`) builds dP = Σp_in − Σ(kept p_out).
  - Soft partons (E_lrf < 2 GeV), missing momentum and holes are excluded from "kept". Holes therefore contribute negatively.
  - The position is the midpoint of the incoming x_in and the last kept outgoing x_in.
- **Time window.** A droplet is active only in the hydro slice with τ − dτ/2 ≤ τ_d + tau_delay < τ + dτ/2.
- **Causality cut.** τ ≥ τ_d and ds² ≥ 0 (`LiquefierBase::get_source`).
- **Source.** Δt = t − t_d and r = the 3D lab distance (the droplet sits at rest at fixed z_d).
  - K_ρ = e^{−γt}/(4π)·(ρ_smooth + ρ_δ), K_j = e^{−γt}/(4π)·(j_smooth + c·ρ_δ), with γ = 0.5/time_relax and c = √(d_diff/time_relax).
  - K_τ = K_ρ·cosh η − ((z − z_d)/r)·K_j·sinh η.
  - j^μ = K_τ/dτ · (E ch − pz sh, px, py, pz ch − E sh). The η component is orthonormal (MUSIC's τu^η convention). Units are GeV/fm⁴; MUSIC divides by ħc.
- **Defaults** (`config/jetscape_main.xml:420-446`): dtau 0.02 (must equal MUSIC Δτ), tau_delay 2.0, time_relax 0.1, d_diff 0.08, width_delta 0.1. No grid renormalization is applied.
- **MUSIC Heun step.** The net Δ(τT^{τν}) = τ_n·K_τ·P_Milne, split ½/½ across the two neighbouring steps.
- **Exact discrete conservation.** Cartesian P is conserved exactly iff Σ τ·dx·dy·dη·K_τ = 1, so a single scalar per droplet fixes all 4 components.

## Design decisions

- **D1 — Pairing: two MpiMusic instances in one event.**
  - "MUSIC" is the background and must be first (FastRootBulkWriter and the signal manager use the first hydro). "MUSIC_jet" has the liquefier.
  - Both call `ini->GetQCDStringList()` from the same initial-state run, so the ICs are identical (gate G3.2).
  - XML `<Hydro><MUSIC>` settings are *not* per-instance (`JetScapeXML` takes the first child). Per-instance settings are applied through setters after `Init()`.
  - Energy loss must run between the hydros, so two-stage mode needs **no MainClock** (`JetScapePerEvent.cc:91-121`).
- **D2 — Source convention** (stored as an HDF5 attribute).
  - S_k = Σ_{deposits in window k} Δq/τ_k, with Δq = τT^{τν}, so that Δq = τ_k·S_k (PLAN_jet_source J2). Units: GeV/fm³ for the τ, x, y components.
  - The η component is stored contravariant (FV convention). An orthonormal helper is provided.
  - Window k = [τ_k, τ_{k+1}). A MUSIC deposit exactly on an FNO frame is split ½/½.
  - Two normalizations:
    - `normalize_to="droplet"` (exact P_i) for FV targets;
    - `normalize_to="music"` (what MUSIC actually injected: point-sampled on its node grid, float32-emulated) for MUSIC targets.
  - Both norms are stored.
- **D3 — `tau_delay` is a dataset parameter.** It is stored as an attribute.
  - dAu background freeze-out is 1.98–4.08 fm (10 of 25 events before 3 fm). With the default of 2 fm, many deposits land at or after freeze-out.
  - Test partons sample τ_d so that τ_dep ∈ [τ0 + 0.2, τ_fo − 0.5].
  - Out-of-range droplets are flagged, never silently dropped.
- **D4 — Code location.**
  - The pure-Python physics goes in FNO4d `loc_libs/jet_source/`; `loc_libs` is already a pip package, so fno_env can import it.
  - The C++ bindings and the event driver go in PyJetscape.
  - The composite source goes in music4gpu (the user's repo). CPU-MUSIC builds compile it out.

## Phases

### P1 — `loc_libs/jet_source/` (pure numpy, optional torch); add `scipy` to `loc_libs/pyproject.toml`

| File | Contents |
|---|---|
| `params.py` | `LiquefierParams(dtau, tau_delay, time_relax, d_diff, width_delta)` with `c_diff`, `gamma_relax`, `from_xml(main, user)`, `to_attrs()` |
| `kernel.py` | `rho_smooth`, `j_smooth`, `rho_delta`, `kernel_rho`, `kernel_j`, `k_tau`. Bessel terms use `ive(n,x)·exp(x − γt)` (scipy; torch uses i0e/i1e plus the recurrence, series for small x). `get_source_xscape(tau,x,y,eta,drops,p, emulate_float32=True)` reproduces the C++ point by point: window, ds² cut, DBL_MIN guard, orthonormal η |
| `droplets.py` | Columns `(tau,x,y,eta,E,px,py,pz)`, (M,8) float64 + event offsets. `parton_to_droplet(xmu,pmu,coords="cartesian"\|"milne")`, `partons_to_droplets`, `deposit_tau`, `snap_to_hydro_grid(tau_dep,tau0,dtau)`, `save/load_droplets_npz`, `validate` |
| `grids.py` | `NodeGrid`; `music_node_grid` (−n·d/2 + i·d), `fno_grid_from_h5_attrs`, `from_fv_grid` |
| `milne.py` | `cart_to_milne(P, eta, tau, eta_comp=...)` and inverse, `cartesian_vector_to_milne_q` (same as the FV draft), `cartesian_four_momentum`, `cartesian_to_milne_source` |
| `deposit.py` | `droplet_weights(drop, tau_eval, grid, p, mode="conservative"\|"xscape", n_sub="auto")`: support box from the causal radius; sub-cell quadrature when the δ-shell weight is > 1e-3 (the 0.1 fm shell is thinner than the 0.3125 fm cells); norm on an extended lattice → scalar renorm, with `in_grid_frac` reported separately. Also `deposit_dq(...)` and `window_source(drops, fno_grid, fno_tau, p, hydro_tau0, hydro_dtau, mode, normalize_to) -> S (4,X,Y,Z,T), diag` |
| `diagnostics.py` | `music_injection_norm(drops, music_grid, p, tau0, dtau)`, `conservation_report` |

Tests: `FNO4d/tests/test_jet_source_kernel.py`, `test_jet_source_deposit.py`.

**Gates:**
- G1.1: ∫4πr²K_ρ dr = 1 to 1e-3.
- G1.2: reproduce `examples/unittests/causal_liquifier.cc` TEST_GRID_TAU_ETA numbers. Its Cartesian test is dead code (`i < 0`).
- G1.3: conservative mode gives Cartesian ΔP = P_i to 1e-12 for random droplets, including η_d up to 5, negative E and small tau_delay.
- G1.4: sub-cell quadrature converges (L1 < 2% vs n_sub = 32).
- G1.5: numpy and torch agree.
- G1.6: no NaN/inf at r → 0 or c·Δt ≤ width_delta.
- G1.7: npz round-trip.

### P2 — PyJetscape bindings (`external_packages/js-contrib/contribs/PyJetscape`)

- **New `src/bind_liquefier.cc`**
  - `Droplet`.
  - `LiquefierBase`: `add_a_droplet`, `add_droplets_numpy((M,8))`, `droplets_numpy()`, `get_dropletlist_size`, `get_dropletlist_total_energy`, `ClearTask`, `get_source`, `get_source_numpy(tau, x[], y[], eta[])` (GIL released).
  - `CausalLiquefier`: the 4-arg ctor (no XML) and the default ctor; read-only params; `set_parameters(**kw)` recomputes c and γ; `set_t_delay`; the kernel_* functions.
  - Register it in `src/pyjetscape_core.cc` before `bind_fluid_dynamics`. Add it to CMake and to `python/jetscape/__init__.py`. Check that the GSL include path reaches PyJetscape.
- **`src/bind_fluid_dynamics.cc`:** `add_a_liquefier(liq)` and `get_liquefier()`. The public weak_ptr getter already exists at `FluidDynamics.h:860`; lock it and return None if empty.
- **`src/bind_music.cc`**
  - `set_dump_hydro_only`, `set_skip_surface` (C++ setters already exist at `MusicWrapper.h:268,275`), `set_music_parameter(name, value)`.
  - `get_native_evolution_on_grid_numpy(x_min,dx,nx, y_min,dy,ny, eta_min,deta,neta, tau_min,dtau,ntau, fields)`: a streaming resampler that bit-for-bit matches FastRootBulkWriter `grid` mode. The writer only serves the first hydro, and its grid mode would copy the whole store.
- **`src/bind_initial_state.cc`:** `get_qcd_string_list_numpy()`, used for the IC fingerprint.

**Gates:**
- G2.1: Python vs C++ kernel_ρ/kernel_j agree to ≤ 1e-12 relative.
- G2.2: `get_source_xscape(emulate_float32)` vs C++ `get_source_numpy` on 1e5 random points around droplets agree to ≤ 2e-6; zero patterns match away from window/front edges.
- G2.3: droplet round-trip; `ClearPerEvent` empties the attached liquefier.

### P3 — MUSIC composite source and X-SCAPE wiring

- **music4gpu**
  - **New `src/hydro_source_composite.{h,cpp}`: `HydroSourceComposite(dynamic, external)`.**
    - It forwards `get_number_of_sources`, the energy/rhob/rhoq/rhos sources and `prepare_list_for_current_tau_frame`.
    - `sync_tau_bounds()`: τ_min and τStart_max come from dynamic; τ_max = max of both. These getters are non-virtual in `hydro_source_base.h`.
    - The external part is enabled only after the first `prepare_list_for_current_tau_frame`, so `Init`'s `get_hydro_energy_source_before_tau` (`init.cpp:1175-1181`) cannot pull droplets into the IC.
  - **`src/music.{h,cpp}`:**
    - Separate `external_source_ptr_` / `dynamic_source_ptr_` slots and `set_combine_hydro_sources(bool)` (default false = today's replace behaviour, `music.cpp:53-88`).
    - `refresh_hydro_source_bounds()` is called before Init/Evolve are built.
  - **Optional `MUSIC_SOURCE_AUDIT=1`** in `advance.cpp` (both the CPU-prefill path at :352-395 and `FirstRKStepT`): sums the injected Σ q_source·dτ·dV per stage.
- **X-SCAPE**
  - **`src/framework/LiquefierBase.{h,cc}`:** `get_source_subset(drops, ...)`, which `get_source` now calls; `virtual get_droplet_deposit_tau(drop)` (NaN by default). `CausalLiquefier` overrides it with τ_d + tau_delay.
  - **`src/hydro/MusicWrapper.h`, `HydroSourceJETSCAPE`:**
    - Override `prepare_list_for_current_tau_frame(τ)` to keep only droplets with τ − dτ_L/2 ≤ τ_dep < τ + dτ_M + dτ_L/2. That covers both RK stages; today every cell loops over every droplet.
    - Cache the liquefier pointer outside the OMP loop.
    - Add `get_droplet_tau_max()`.
  - **`src/hydro/MusicWrapper.cc`**
    - **New XML flags** (default 0, so X-SCAPE behaviour is unchanged):
      - `<Hydro><MUSIC><combine_liquefier_with_dynamic_sources>`
      - `<source_tau_max_from_droplets>`: replaces the constructor's `set_source_tau_max(1000.0)` (:48).
        - That value disables MUSIC's early exit after freeze-out (`evolve.cpp:397`) whenever the X-SCAPE adapter is MUSIC's source pointer, **with or without droplets**. The run then continues to `Total_evolution_time_tau` (30 fm in `build_gpu/music_input`, ~29 GB store). Freeze-out surface finding is not gated.
        - With strings alone, the background still stops, because the string source sets its own τ_max. With the composite, τ_max = max(strings, 1000) unless this flag is on.
      - `<pass_thinned_evolution_every_N>`: in `dump_hydro_only` mode, also fill `bulk_info` every N frames so energy loss can read the background.
    - **In the `InitializeHydroEnergyProfile` branches** (:370-395):
      - call `set_hydro_dtau` in every branch;
      - hard-abort if liquefier dtau ≠ MUSIC `delta_tau`, or if beastMode = 2 with droplets;
      - guard the composite with a music4gpu compile definition.
    - **In `EvolveHydro`:** warn with a count for droplets whose τ_dep < τ0.

**Gates:**
- G3.1: flags off, and also flags on with 0 droplets: `MUSIC_PACK_DUMP` store is bit-identical to the P0 reference.
- G3.2: two instances with no droplets give bit-identical stores (identical IC and GPU determinism).
- G3.3: audited injection = `music_injection_norm × P_i` to ≤ 1e-5, including the ħc mismatch (MUSIC `Util::hbarc` 0.19733 vs 0.197327053), for η_d ∈ {0, 2, 4} and negative E.
- G3.4: the active-list filter is bit-identical to the full list, and costs ≤ 1.2× an unsourced run with ~1000 droplets.
- G3.5: the jet run stops at max(freeze-out, τ_dep,max + dτ).
- G3.6: a TRENTo profile-42 two-stage event is unchanged with the flags off.

### P4 — Paired MUSIC driver and HDF5 writer

- **PyJetscape `python/jetscape/paired_hydro.py`**
  - `PairGrabber` (a Python `JetScapeModuleBase` placed between the two hydros). It resamples the background onto the FNO grid, records τ0/dτ/τ_fo, calls `clear_hydro_info_from_memory()` (keeping peak memory at one store, ~4 GB), and applies the D3 flags/policy.
  - `PairCollector` does the same after MUSIC_jet.
  - `build_paired_pipeline(main_xml, user_xml, mode, liquefier)`.
- **Modes**
  - **`parton`:** manual pipeline MCGlauber → NullPreDynamics → MUSIC → PairGrabber → MUSIC_jet(+liquefier) → PairCollector. After `Init()`, set per instance: dump_hydro_only = 1, skip_surface = 1, every_N = 1. Droplets come from P1 `partons_to_droplets` and are added before `ExecPerEvent`.
  - **`two_stage`:** XML with two `<Hydro>` blocks + Eloss(Matter+LBT, `AddLiquefier`), no MainClock. The background uses `pass_thinned_evolution_every_N`. After `ExecPerEvent`, read both stores and dump droplets plus the IC fingerprint and seed to npz via `hydro_jet.get_liquefier().droplets_numpy()`.
  - **`replay`:** the `parton` pipeline with droplets loaded from npz. The event is regenerated from its seed and skipped/logged if the sha256 of the string list differs.
- **`example/paired_fno_data.py`** CLI: `--mode --partons/--droplets --tau-delay --events --fno-grid-from <h5> --out --dump-droplets`.
- **FNO4d `loc_libs/jet_source/paired_h5.py`:** `PairedH5Writer(path, grid_attrs, params, choose_ntau).append_event(bg, jet, S, droplets, meta)` and `PairedH5Array(paths)[i] -> dict` (same pid-safe handle pattern as `MultiH5Array` in `loc_libs/read_3d_hdf5.py:186`).
- **`loc_libs/jet_source/sources_from_music.py`:** `music_window_source(..., normalize_to="music")`.

**Gates:**
- G4.1: 0 droplets gives `arr_jet == arr` bit for bit.
- G4.2: the streaming resampler matches FastRootBulkWriter grid output.
- G4.3: wake linearity at E = 1, 2, 4 GeV (ratio 1.9–2.1).
- G4.4: the ideal Cartesian ΔE (jet − bg) in the first frame after deposit is N_music·E within 3%; S summed over the grid gives Σ s_i·P_i·in_grid to 1e-6.
- G4.5: `read_3d_data_hdf5`, `MultiH5Array`, `build_source` and `live_tau_lengths` still load the file.
- G4.6: replay of a two_stage dump reproduces its `arr_jet`.
- G4.7: peak memory reported.

### P5 — FV draft solver (can start right after P1)

- **`loc_libs/jet_source/fv_source.py`: `CausalLiquefierSource(droplets, params, mode="conservative", normalize_to="droplet", device, dtype)`.**
  - It is duck-typed to the draft's hook: `step(tau, dtau, grid, prim) -> dq (B,4,X,Y,Z)` plus `last_dq`, `reset`, `clone`, `bookkeeping`.
  - `step` deposits droplets whose τ_dep ∈ [τ, τ+dτ), evaluates the kernel at τ_dep, and converts at τ + dτ, where `strang_step` adds the source (`structure_preserving_hydro _fv.py:624-625`). The η component is contravariant.
  - `rollout` and `paired_rollout` (:634, :841) work unchanged.
- **`loc_libs/jet_source/fv_bridge.py`**
  - `load_fv_module(path)` uses importlib, because the filename contains a space.
  - `fno_to_fv_state(e,vx,vy,vz,tau,grid,eos)` and `fv_to_fno(...)` use Cartesian lab velocities as in `HydroinfoMUSIC.cpp:319-329`.
  - `run_fv_pair(bg_frame, tau_start, tau_end, drops, params, grid, eos, record_dtau=0.1)` starts after the strings end and writes the P4 schema with `target_engine="fv"`.

**Gates:**
- G5.1: Cartesian ΔP over a rollout = Σ P_i·in_grid to 1e-12 (η_d = 4 and negative E included).
- G5.2: 0 droplets gives bg == jet.
- G5.3: wake linearity.
- G5.4: the rollout `src` accumulator = `window_source` to 1e-12.
- G5.5: the FV `--selftest` still passes.
- G5.6: FV vs MUSIC wake centroid and energy for one parton (informational).

## Variant: backgrounds without MCGlauber strings

Use this path when the initial state creates no MUSIC-internal sources:
- 3D TRENTo (`TrentoInitial` with nonzero `--eta-max`, `TrentoInitial.cc:198`) or `InitialFromFile`,
- with NullPreDynamics or FreestreamMilne (MUSIC profile 42).

For these, `generate_hydro_source_terms()` (`MusicWrapper.cc:390`) creates nothing, so the liquefier stays MUSIC's only source.

**Cost:** the existing dAu MCGlauber data (`data/dAu_*.h5`) cannot be paired, so new background events are needed. P1, P5 and the HDF5 schema are unchanged.

### C++ changes in this variant

No change to X-SCAPE core or music4gpu is required. The only required C++ is PyJetscape binding code.

| Item | Status | Note |
|---|---|---|
| `bind_liquefier.cc`: `Droplet`; `add_a_droplet`, `add_droplets_numpy`, `droplets_numpy`, `ClearTask`; `CausalLiquefier` ctor + `set_parameters` | **Required** | js-contrib only |
| `add_a_liquefier` / `get_liquefier` on FluidDynamics | **Required** | C++ getter exists (`FluidDynamics.h:860`) |
| `.def` for `set_dump_hydro_only`, `set_skip_surface` | **Required** | C++ setters exist (`MusicWrapper.h:268,275`); XML settings are not per instance |
| `get_source_numpy` binding | Recommended | Only for G2.2 |
| Composite source, `set_combine_hydro_sources` (music4gpu) | Dropped | No string source to combine with |
| `get_qcd_string_list_numpy` | Dropped | IC fingerprint from `get_entropy_density_numpy` (already bound) |
| `source_tau_max_from_droplets` | Workaround | See "Stop time" below |
| `get_native_evolution_on_grid_numpy` | Workaround | Existing `get_native_evolution_numpy` on each instance + `loc_libs/downsample.py`. The new binding would only save memory and match FastRootBulkWriter bit for bit |
| dtau / beastMode abort in `MusicWrapper.cc` | Workaround | Check in Python: liquefier `dtau` (XML) = `Delta_Tau` in `music_input`, and `beastMode` ≠ 2 |
| Active-droplet filter in `HydroSourceJETSCAPE` | Optional | Only matters for replay with many droplets; the GPU build still fills the source on the CPU for every cell × droplet × RK stage |
| `MUSIC_SOURCE_AUDIT` | Optional | G4.4 checks ΔE from the stored fields instead |
| `pass_thinned_evolution_every_N` | Optional | In `two_stage` mode, store the background evolution the normal way instead (~3.5× memory) |

### Stop time

- For every non-string profile, MUSIC's source pointer is the X-SCAPE adapter with `source_tau_max = 1000` (`MusicWrapper.cc:48`), even with zero droplets.
- The early exit after freeze-out (`evolve.cpp:397`) requires τ > source_tau_max. So **background and jet runs both** continue to `Total_evolution_time_tau` (30 fm in `build_gpu/music_input`). Surface finding is not affected.
- Pairing stays symmetric; the cost is only time and memory.
- **Workaround:** set `Total_evolution_time_tau` in `music_input` just past the later of the longest expected freeze-out and the latest τ_dep. Find each run's freeze-out in Python (first frame with max T < T_freeze) to fill `ntau_freezeout[_jet]`, and zero-pad after it as in the existing data.

### Phase changes

- **P2:** only the required and recommended bindings above.
- **P3:** skipped.
- **P4:**
  - `parton` pipeline: TRENTo (3D) → NullPreDynamics/FreestreamMilne → MUSIC → PairGrabber → MUSIC_jet (+liquefier) → PairCollector. `PairGrabber` reads `get_native_evolution_numpy(tau_stride)`, resamples to the FNO grid, then calls `clear_hydro_info_from_memory()`.
  - Add droplets before `ExecPerEvent`. For profile 42, MUSIC enables sources only if droplets exist when `Advance` is built (`advance.cpp:686-692`).
  - Keep `Include_QS` off: the GPU path refuses to run with sources when it is on (`advance.cpp:344`).
  - `replay`: fingerprint = sha256 of the entropy density.
- **Order:** P0 (TRENTo reference event with `MUSIC_PACK_DUMP`) → P1 → P2 (reduced) → P4. P5 runs in parallel after P1.

### Gate changes

- **Dropped:** G3.1 and G3.3–G3.6 (no MUSIC C++ changes).
- **Kept:** G3.2 (two instances, 0 droplets, bit-identical stores). Run it before P4.
- **G4.2:** Python resampling of the first hydro agrees with FastRootBulkWriter `grid` output to float32 tolerance, not bit for bit.
- **G4.4** also stands in for the audit: ideal ΔE (jet − bg) in the first frame after deposit = `music_injection_norm`·E within 3%.
- **New:** background and jet runs have the same number of frames (both stop at `Total_evolution_time_tau`).

## Paired HDF5 schema (`arr` stays the background, so existing loaders keep working)

- **Root attributes**
  - Existing grid keys (`nx..deta, tau_min, dtau, tau_min_MUSIC, choose_ntau, nevents`).
  - `pairing="bg_jet"`, `target_engine`, `droplet_mode`, `source_mode`, `source_normalize_to`, `source_convention` (D2 text).
  - Liquefier params, git hashes (X-SCAPE, music4gpu, PyJetscape), XML paths, seed.
- **Datasets**
  - `arr`, `arr_jet` (N,4,X,Y,Z,T) float32, lzf, one event per chunk.
  - `ntau_freezeout[_jet]`, `tau_freezeout[_jet]`.
- **`source/`:** `S` (N,4,X,Y,Z,T), `P_cart_window` (N,T,4), `P_cart_in_grid` (N,T,4), `in_grid_fraction` (N,T).
- **`droplets/`**
  - `data` (M,8), `offsets` (N+1).
  - Per droplet: `tau_dep`, `tau_n`, `window_index`, `norm_music`, `norm_fno_ext`, `in_grid`.
  - `origin` (0 parton, 1 replay, 2 two-stage).
  - `flags` bitmask: before τ0, after τ_fo, vacuum, forward/shell-dominated, hole.
- **`event/`:** `seed`, `ic_fingerprint`, `tau0_music`, `dtau_music`, `n_droplets`, `E_total`.
- **`partons/`:** `data`, `offsets` (parton mode only).
- **Droplet npz (replay):** `data`, `offsets`, `columns`, `event_index`, `seed`, `ic_fingerprint`, `liquefier_params` (json), `xml_user`, `xscape_hash`.

## Order

P0 (branches in X-SCAPE, music4gpu and PyJetscape; record a profile-131 dAu reference event with `MUSIC_PACK_DUMP` + FastRootBulkWriter grid output) → P1 → P2 → P3 → P4 `parton` → P4 `two_stage`/`replay`.

P5 runs in parallel after P1 and shares the P4 writer.

## Verification (end to end)

1. `python -m pytest FNO4d/tests/test_jet_source_*.py` (P1 gates, in fno_env).
2. Rebuild `build_gpu` (METAL) and PyJetscape. Run the P2 comparison script (Python vs C++ `get_source_numpy`).
3. Run the reference dAu event with flags off/on and 0 droplets; `cmp` the `MUSIC_PACK_DUMP` files (G3.1, G3.2). Then run 1 parton at η_d ∈ {0, 2, 4} with `MUSIC_SOURCE_AUDIT=1` and compare to `music_injection_norm` (G3.3).
4. `python example/paired_fno_data.py --mode parton --events 2 --fno-grid-from FNO4d/data/dAu_25ev_mb.h5 --out /tmp/.../paired.h5`. Check G4.1–G4.5 and load the file with `loc_libs.data.sources.build_source`.
5. `--mode two_stage --dump-droplets`, then `--mode replay`, for G4.6.
6. FV: `run_fv_pair` on a background frame from the paired file; G5.1–G5.5; `python "structure_preserving_hydro _fv.py" --selftest`.

## Caveats to surface in the results

- **Forward droplets.** The kernel diffuses at rest in the lab frame. A droplet at η_d deposits near η ≈ asinh(τ_d·sinh η_d/τ_dep), with a short lab Δt, so the thin δ-shell dominates.
  - MUSIC's own point-sampled injection is then 0.79–1.21 of P for |η_d| ≥ 2.
  - Point sampling on the FNO grid can lose all of it.
  - Hence conservative mode plus the stored norms.
- **Massless partons and holes.** Massless partons deposit a lightlike T^{τμ}, which pushes v → 1 in dilute cells; holes can make e < 0, which MUSIC floors. Flag both, and place test partons inside the fireball.
- **Stored fields.** MUSIC's native store has no π^{μν}, so energy checks on stored data are ideal-fluid only.
- **FV backgrounds.** They differ from MUSIC (no strings, different EoS and viscosity) and are labelled by `target_engine`.
