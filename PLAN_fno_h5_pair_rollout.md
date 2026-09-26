# PLAN: FNO rollout of PyJetscape pair h5 files (`fno_h5_pair_rollout`)

## Context

PyJetscape's `PairH5Writer` stores MUSIC pairs:
- `arr` is the jet leg, with the CausalLiquefier source.
- `arr_bg` is the background leg: the same initial condition, no source.
- `source/droplets` and `source/offsets` hold the droplets, and the root attributes hold `liquefier_*`.

We want an FNO rollout that reproduces `arr` by stepping a hydro-only model and injecting each droplet's
ΔQ = Δ(τT^{τν}) at the right frame, the way X-SCAPE/MUSIC does. We want to validate it against the h5 file,
and measure the error floor this approach carries before any training.

What we established:
- Each droplet deposits once, at τ_dep = τ_drop + τ_delay. The source does not depend on the fluid.
- MUSIC adds τ·j·dt to the ideal q inside each Heun stage (½ + ½), at the 0.02 step node nearest τ_dep, then
  re-solves for (e, u) with the equation of state.
- FNO4d already has most of the pieces:
  - the kernel port and `CausalLiquefierSource` (`loc_libs/fast_data/liquefier/`);
  - `fv.conserved_from_primitives`, `fv.primitive_recovery` and `convert.q_to_fno_frame`;
  - the hotqcd equation of state (`fast_data/eos.resolve_eos`);
  - `rollout_from_ic(..., perturb=)` (`loc_libs/rollout.py:99`).
- What's missing:
  - the glue between the pair file and the grid, droplets and parameters;
  - lab v → Milne u in torch;
  - the per-frame source schedule and the injection `perturb`;
  - the internal MUSIC step Δτ in the file, which is only implicit today, as `liquefier_dtau`.
- No rollable checkpoint exists yet: all current checkpoints use `windowing_mode: trajectory`. So the
  test and the notebook have to work with oracle steppers until a pair-windowed hydro model is trained.

Decisions made:
- Physical injection first. The source as an input channel is a later phase.
- Δτ is written by the js-contrib driver or writer. No X-SCAPE rebuild.
- The plan is saved as `FNO4d/PLAN_fno_h5_pair_rollout.md`.

## Step 0: branches and plan file
- FNO4d: `git switch -c fno_h5_pair_rollout` off `main` (83855a7). The first commit is this plan, as `PLAN_fno_h5_pair_rollout.md`.
- js-contrib: `git switch -c fno_h5_pair_rollout` off `main` (b50c281).
- X-SCAPE and music4gpu: no changes.

## Step 1: js-contrib, write the internal MUSIC step into the h5 file
- New `python/jetscape/music_params.py`:
  - `music_hydro_step(music_input_path, xml_root) -> dict`.
  - Move `music_delta_tau()` here from `example/prod_AuAu_0_10_jet/run_prod_jet.py:121`.
  - It parses `Delta_Tau`, `reset_dtau_use_CFL_condition` and `beastMode` (XML), plus `output_evolution_every_N_timesteps` (XML).
  - It raises if CFL reset is on, if `beastMode == 2`, or if there's a pre-equilibrium dtau override (InitialProfile 42 with evolution in memory).
  - It returns `{dtau_hydro_MUSIC: 0.02, output_every_N_MUSIC: 5}`.
- `run_prod_jet.py` (provenance dict, `:246`) and `example/prod_AuAu_0_10/run_prod.py` (`:395`): merge the dict into `extra_attrs`.
  - Read the job's working-directory `music_input`, which is the copy MUSIC reads.
  - Keep the existing `liquefier_dtau == Delta_Tau` guard (`run_prod_jet.py:190`).
- `pair_h5.py` `_open()` (`:466-475`) and `fast_h5_bulk.py` (`:317-321`): if `dtau_hydro_MUSIC` is present, check that
  `dtau_hydro_MUSIC * output_every_N_MUSIC ≈ dtau_MUSIC` (tolerance 1e-5). Warn on a mismatch.
  - No `FORMAT_VERSION` bump: an optional attribute, following the existing practice.
- Docs: PJ `README.md` "What is written" table (`:866-880`), `example/prod_AuAu_0_10_jet/README.md`, and FNO4d `README_h5_data.md`.
- New `example/prod_AuAu_0_10_jet/grid_native_music.yaml` for the resolution study:
  - x and y: `-15 .. 14.7`, n = 100; eta: `-6 .. 5.8`, n = 60; tau: `min 0.5`, `dtau 0.1`.
  - It passes `check_inside`, and uses the same τ frames as `grid_fno.yaml`.
- Tests in `tests/test_pair_h5.py`:
  - the parser on a temporary `music_input`, and each error case (CFL on, beastMode 2);
  - the attribute is written through `extra_attrs`;
  - the consistency warning.
- Regenerate `out/AuAu_0_10_jet_seed0001.h5` (1 event, about 30 s) so it carries the attribute.
- Also produce a native-grid file for the same seed (a seed reproduces a pair bit for bit, per
  `prod_AuAu_0_10_jet/README.md:142`). Expect several GB of extra peak memory.

## Step 1b: js-contrib, store the equation of state in the h5 file (self-contained files)
Use the existing `eos/` group layout, so the readers already in place work unchanged:
- FNO4d `fast_data/eos.read_eos_group` → `glauber.load_eos`;
- FastHydro `fast_data/viz`, which reads `eos/e_tab` and `eos/p_tab` for c_s and the Mach angle.

The layout is the one `write_eos_group` writes (`FNO4d/loc_libs/fast_data/eos.py:133`, same in FastHydro):
- attrs `kind="table"`, `name`, `music_eos_id` (9), `n_ext`, `e_raw_range`, `source_path`;
- datasets `e_tab`, `p_tab`, `T_tab` (about 1.5k points, about 40 kB).

**Processing.** The processed tables are what `TableEoS.from_music_binary(path, n_points=1500)` produces:
1. filter the rows and sort by e;
2. resample on a geometric grid;
3. extend down to a floor of 60 points.

PyJetscape does not import FastHydro. So vendor that small processing function into
`python/jetscape/eos_h5.py`, copied rather than imported, the same way `fno_h5_writer.py` vendors FNO4d code.
Pin it with a test showing it is bit-identical to FNO4d's `TableEoS.from_music_binary` on the same file.

**Raw and provenance data:**
- `eos/raw`: MUSIC's table exactly as MUSIC read it, (N, 4) float64 columns e, P, s, T. That's 3.2 MB before Blosc, once per file.
- `eos` attr `source_sha256`.
- Locate the table the job actually opened: MUSIC EOS 9 is `hrg_hotqcd_eos_binary.dat` under the build's `EOS/hotQCD`. Check the exact path through MusicWrapper and the job working directory during implementation.
- Cross-check against the `eos_kind` attribute and the MUSIC XML `<EOS>`. Raise if the EOS id is not in {9, 91}; other tables are not supported yet.

**Where it is written.** Once, in `PairH5Writer._open` and in `fast_h5_bulk` (the hydro-only production).
- Drivers pass the table path; there's a `--no-eos` switch to leave it out.
- Update `fno_h5_writer.py`'s docstring (`:13`), which says `/eos` is not written.

**FNO4d side.** `pair_source.eos_from_h5(path, device, dtype) -> (np_eos, fv_eos)`:
- `read_eos_group`, then `glauber.to_fv_eos` (as in `resolve_eos`, `eos.py:94`).
- If the group is missing, fall back to `resolve_eos({'kind': 'hotqcd', 'path': ...})` with a warning.
- Every place that needs q ↔ (e, v) (injection, P bookkeeping, E1–E3) takes the EOS from the file by default.

**Tests:**
- js-contrib: the group round-trips, and `glauber.load_eos` reads it (with FastHydro importable). Checksum and id mismatches raise.
- FNO4d: `eos_from_h5` on the synthetic file equals `resolve_eos('hotqcd')` on the same table, bit for bit. A missing group warns and falls back.

## Step 2: FNO4d, pair-file glue and physics (new modules under `loc_libs/`)

**`loc_libs/pair_source.py`**
- `grid_from_h5_attrs(attrs, *, trim=(xyslice, etaslice), device, dtype) -> fv.Grid`
  - Override `grid.x`, `grid.y` and `grid.eta` with `x_min + i·dx` and so on. The precedent is `workflow_fastdata/fvmusic_run_fv.py:149`.
  - The default `fv.Grid` is symmetric about 0, which is wrong for these files.
  - Honour the training trim (`[null, -1]`).
- `liquefier_params_from_attrs(attrs) -> LiquefierParams` (`fast_data/liquefier/params.py:25`).
  - Raise if a key is missing. Never fall back to `XSCAPE_DEFAULTS`: their `tau_delay` is 2.0, and the file uses 1.0.
- `hydro_step_from_attrs(attrs)`: `dtau_hydro_MUSIC`, falling back to `liquefier_dtau` with a warning.
- `read_pair_event(path, i) -> dict`, holding:
  - `arr`, `arr_bg` and `droplets` (sliced by `offsets`);
  - `tau0_music` and `ntau_freezeout(_bg)`;
  - the attributes. Import `hdf5plugin`: the Blosc filter is needed.
- `frame_of_deposit(tau_dep, tau_min, dtau)`: `floor((tau_dep - tau_min)/dtau + 1e-6) + 1`.
  - This matches the half-open window of `CausalLiquefierSource.step` (`source.py:109`). Stored `tau_min` is float32.
- `music_step_node(tau_dep, tau0, dtau_hydro)`: τ_n = τ0 + round((τ_dep − τ0)/Δτ)·Δτ.
  - It flags nodes that land on a frame time. MUSIC's Heun ½/½ then splits that deposit across two frame intervals.
- `PairSourceSchedule(droplets, params, grid, tau_min, dtau, ntau, *, mode="xscape"|"conservative", tau_eval="music_step"|"dep", tau0, dtau_hydro)`:
  - Wraps one `CausalLiquefierSource` per event. `supports_batch = False`, so it's per event.
  - It precomputes `dq[k]`, (4, X, Y, Z) in torch, on the frames that have deposits.
  - Late droplets (τ_dep past the last frame) are reported and skipped, like `diag/E_droplets_late`.
  - `report()` gives a per-droplet table: τ_dep, k, τ_n, E, `n_raw`, flags.

**`loc_libs/hydro_frames.py`**
- `lab_v_to_milne_u(frame, tau, grid)`, ported to torch from `workflow_fastdata/fvmusic_compare.py:51`:
  - γ = 1/√(1 − v²); u^x = γv_x; u^y = γv_y;
  - ũ^η = γ(v_z coshη − sinhη), with contravariant u^η = ũ^η/τ;
  - u^τ = γ(coshη − v_z sinhη).
- `fno_frame_to_q(frame, tau, grid, eos)`: `fv.conserved_from_primitives` (ideal, which is what MUSIC's q is).
- `inject_dq(frame, dq, tau, grid, eos) -> (frame', stats)`: q + ΔQ, then `fv.primitive_recovery`, then `convert.q_to_fno_frame`.
  - Count cells capped at the e floor or `v_cap`. This matters for negative droplets (holes).

**`loc_libs/pair_rollout.py`**
- `make_injection_perturb(schedule, grid, eos, *, side="post"|"pre")`, returning `perturb(u, step, tau)`.
  - `post`: add `dq[k]` at `step == k-1`. That's the predicted frame k, the hook's native meaning (`rollout.py:213`).
  - `pre`: put it into frame k−1, so it gets evolved through the step. The reported frame k−1 then shows the source
    up to 0.1 fm/c early. The default side is chosen from the E3 study below.
- `rollout_pair(model, normalizer, path, events, device, *, side, mode, tau_eval, with_bg=True, n_steps=None)`:
  - Runs one event at a time with `batch_size=1`, because the perturb hook has no event index.
  - The seed is `arr_bg[..., 0]`, asserted equal to `arr[..., 0]`.
  - Passes `tau_min`, `dtau` and `tau_index0`.
  - Returns `pred_jet`, `pred_bg`, `wake = pred_jet − pred_bg` and the truth references.
  - Warns if `n_steps` exceeds the normalizer's data-driven ref table (`norm_utils.shifted_normalizer:339` raises). The jet leg is longer: 106 frames against 95.
- `OracleStepper(truth_norm)`: a public version of the `_Replay` test double (`tests/test_windowing.py`), for plumbing checks.

**`loc_libs/pair_metrics.py`**
- Masked `rel_l2`, and energy-weighted |Δv| (the definitions of `fvmusic_compare.py:85`).
- Per-τ curves, masked by `ntau_freezeout[_bg]`.
- `cartesian_P_frames(arr, tau, grid, eos)`: `fno_frame_to_q` followed by `fv.cartesian_four_momentum` (`fv.py:964`).
- Reuse `rollout.rollout_gap` (`:325`).

## Step 3: FNO4d, pre-training error budget (`loc_libs/pair_error_budget.py`, called from the notebook)

All of these run without a trained model.

**E1, resolution (grid representation).** Uses the native-grid file from Step 1.
1. Restrict native → FNO grid with `downsample.resample_spatial` (trilinear, X-SCAPE style). It should equal the production file to about 1e-6. This validates the setup.
2. Prolong FNO grid → native and compare with native. Report per-τ rel-L2 of e, energy-weighted |Δv|, and the same metrics
   for the **wake** arr − arr_bg. The wake is the physics signal, and we expect it to lose the most.
3. Check four-momentum on both grids: P^μ_jet(τ) − P^μ_bg(τ) against the cumulative Σ droplet P^μ for τ_dep ≤ τ.
   The difference between the two grids is the loss in conserved quantities. Ideal T only, since π is not stored, so this is an approximate check.
4. Record the effect of the training trim (64×64×32).

**E2, source representation.**
1. ΔQ_k on the FNO grid in `xscape` mode (τ_eval at the MUSIC step node) and in `conservative` mode: per droplet, `n_raw` and
   the grid ΔP^t against E. Also on the native grid in `xscape` mode, which should reproduce what MUSIC injected.
2. Check against the data at the first deposit frame k₁ (6 for seed 1; arr and arr_bg are bit-identical before it).
   Compare q(arr_k₁) − q(arr_bg_k₁) with ΔQ_k₁: the total ΔP^μ, and the spatial rel-L2. This includes up to 0.1 fm/c of evolution.

**E3, injection timing (operator splitting).** The fast_data FV solver is a proxy stepper F: ideal hydro, `evolve.evolve_event`, hotqcd.
1. For each deposit frame k, start from the true jet frame at τ_{k−1} (π = 0).
2. Compare three versions:
   - (i) a reference with the source fired inside the step at τ_dep, on fine substeps (like MUSIC);
   - (ii) post-step injection, inject(F(u));
   - (iii) pre-step injection, F(inject(u)).
3. Report rel-L2 of (ii) and (iii) against (i), for e, v and the wake near the droplet, relative to the wake's size.
   This isolates the splitting error from how well F matches MUSIC. Also quote ‖F(u) − arr_k‖ for context.
4. The result sets the default `side`.

**Summary table.** One line per error source, with the numbers from E1–E3. This is the floor any trained rollout inherits.

## Step 4: FNO4d tests (`tests/test_pair_rollout.py`)

The pattern is the `sys.path` insert to `loc_libs`, `importorskip` for torch and h5py, and a `tmp_path` fixture that writes a tiny pair h5 file
with droplets, the `liquefier_*` attributes, `x_min`, `dtau_hydro_MUSIC` and `diag/tau0_music`. It extends
`tests/test_h5_pair_key.py:29` `_write_pair`.

1. `grid_from_h5_attrs`: the coordinates are `x_min + i·dx`, including the trimmed case.
2. `liquefier_params_from_attrs` uses the file's `tau_delay`, not 2.0. A missing key raises.
3. `frame_of_deposit`: interior values, an exact boundary with a float32 `tau_min`, and agreement with `CausalLiquefierSource.step`'s windows.
4. The round trip `fno_frame_to_q` → `inject_dq` with ΔQ = 0 returns the input frame (|v| < 0.9, several η and τ; tolerance 1e-5).
5. Four-momentum is conserved: ΔP_cart(inject) = Σ droplet P in conservative mode (about 1e-6), and `n_raw·P` in xscape mode.
6. The schedule uses only event i's droplets. Each droplet fires once. Late droplets are skipped and reported. The Heun split works at a boundary.
7. With `make_injection_perturb` and `_ExactStep`: frames before k are unchanged, frame k changes, and the change propagates. Both sides work.
8. `rollout_pair` with `OracleStepper` replaying `arr` reproduces `arr` exactly. Without `dtau_hydro_MUSIC`, the fallback warns.
9. A smoke test on the real file, skipped if absent; the path comes from `FNO4D_PAIR_EXAMPLE`, defaulting to the js-contrib example.
   The first deposit frame must equal `diag/frames_identical` (6), and the ΔP^t bookkeeping at k₁ must be within the tolerance set by E2.

## Step 5: FNO4d notebook (`workflow_torch/pair_rollout_compare.ipynb`, stripped by nbstripout)

0. Configuration:
   - required: the pair file and the event;
   - optional: the native-grid file, and the eval config or model directory;
   - the equation-of-state path, which must be absolute (`workflow_fastdata/eos/hotQCD`).
1. A file summary, and the source schedule table: droplets, τ_dep, k, τ_n, E, n_raw, flags.
2. E1 (if a native file is given), E2 and E3 plots, then the error-budget summary table.
3. An oracle plumbing check: replay rollout against `arr`, which should give zero error.
4. If a checkpoint is given, loaded the way `workflow_torch/evaluate.py:225-282` does
   (`_model.build_model`, `Normalizer.load`, `eval.load_torch_model`, `verify_embedding_grid`):
   - the background rollout against `arr_bg`;
   - the jet rollout with injection against `arr`;
   - the predicted wake against the true wake;
   - per-τ rel-L2 and |Δv| curves; e and wake slices at η ≈ 0 (xy) and y ≈ 0 (x-η); P^μ bookkeeping curves; `rollout_gap`.

## Relation to the pairwise-trained rollout
This is the same workflow used after training.
- `rollout_pair` is the inference path for a model trained with `windowing: pair` (one frame to the next).
  The oracle stepper only stands in for that model until a checkpoint exists.
- The notebook, the metrics and the error budget apply unchanged to any checkpoint.
- **Physical injection (this branch).** The source is applied at inference only; training is hydro-only.
  Training data can be the `arr_bg` windows, and also the `arr` windows that contain no deposit:
  a jet-leg transition with no droplet firing is also pure hydro, and it adds states that already carry a wake.
  `frame_of_deposit` from `pair_source.py` supplies the mask. The loader and collate change (skip those windows) is a follow-up.
- **Source as an input channel (Phase B).** The same `PairSourceSchedule` produces ΔQ_k for the training samples and for the rollout.
  Only the way it is consumed changes: an input channel instead of `perturb`.
- `rollout_from_ic` re-feeds a growing prefix, O(T²). A pair-trained Markovian model only needs the last frame, so add a
  `markov=True` option (feed `[..., -1:]`) in `rollout.py` for speed. Test it against the prefix path, using a model that reads only the last frame.

## Out of scope (follow-ups, noted in the plan)
- Training a rollable hydro model on `arr_bg`: `loglo_tau_eta`, `windowing: pair`, `unique_bg: true` (`README_Iter_LogLo.md` §7C).
- Phase B, the source as an input channel:
  - add ΔQ_k plus the τ offset within the frame to the collate;
  - `in_channels` 4 → 8 (`workflow_torch/_model.py:134`);
  - relax the rollout's C_in == C_out assumption;
  - train on jet and background legs together.
- Refresh the stale status lines in `PLAN_iterative_rollout.md`, `PLAN_jet_source_xscape.md` and `README_Iter_LogLo.md` §11.

## Verification
- js-contrib: `pytest contribs/PyJetscape/tests/test_pair_h5.py`, in a js_fno clone (see memory: venv/OpenSSL clash).
  - Then `python run_prod_jet.py --seed 1 ...` twice, with `grid_fno.yaml` and with `grid_native_music.yaml`.
  - `h5_inspect` both files: `dtau_hydro_MUSIC = 0.02`, `output_every_N_MUSIC = 5`.
  - Both files have an `eos/` group whose `source_sha256` matches the build's table.
- FNO4d: `pytest tests/test_pair_rollout.py tests/test_windowing.py tests/test_fast_data_source.py` (js_fno env).
- `jupyter nbconvert --execute workflow_torch/pair_rollout_compare.ipynb` on the seed-1 files. Check:
  - the oracle replay error is 0;
  - the first deposit frame is 6;
  - the E1–E3 table is filled in.
- Nothing is pushed or turned into a PR until the user asks. PRs use "Create a merge commit".
