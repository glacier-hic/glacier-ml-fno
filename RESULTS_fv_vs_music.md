# FV solver vs. MUSIC on one shared MC-Glauber IC — results

Companion to [`PLAN_fv_vs_music.md`](PLAN_fv_vs_music.md). Branch `fv_vs_music` in FNO4d and
in X-SCAPE. `$XSCAPE` = `/Users/du8478/JetScape/X-SCAPE`.

This closes the gap `README_FastData.md` flags:

> *"Relative accuracy against MUSIC at production resolution is unmeasured. The two have not
> been run on an identical setup."*

They have now.

## Headline

**From an identical initial condition, the FV solver and MUSIC agree to ~0.3 % in energy
density over the full lifetime of a central Au+Au event in both ideal legs, and to ~1–3 % with
Israel–Stewart shear.**

| leg | EoS | transport | window | rel L2 of `e`, fluid cells | energy-weighted `⟨\|Δvx\|⟩` |
|---|---|---|---|---|---|
| 1 | MUSIC `EOS_to_use 0` ideal gas, dof 42.25 | ideal | τ 0.58 → 4.68 fm/c | **3.8e-3** | 2.4e-4 |
| 2 | EOS 91 hotQCD/SMASH lattice | ideal | τ 0.58 → 8.78 fm/c | **2.6e-3** | 1.3e-4 |
| 3 | EOS 91 | Israel–Stewart shear, η/s = 0.08 | τ 0.58 → 8.48 fm/c | **1.4e-2** (peak 2.9e-2 at τ ≈ 3.4) | 1.4e-3 |

Leg 3 required adaptive CFL stepping rather than MUSIC's fixed Δτ — see below — so its
substeps do not match MUSIC's, unlike legs 1 and 2. Its ~1–3 % agreement against the ideal
legs' ~0.3 % is the expected cost of two different Israel–Stewart implementations:
`fast_data` omits the second-order couplings `tau_pipi`, `phi_7`, `lambda_piPi`,
`lambda_Pipi`, which is why MUSIC runs with `Include_second_order_terms 0` here, but the two
still differ in how π is advected and regulated.

For context, the ideal-leg numbers grow smoothly from `2.4e-8` at τ₀ (pure float32 round-off)
and are still below 4e-3 at freeze-out. Peak energy density tracks to 0.13 % (leg 1, τ = 4.68:
FV 0.98689 vs MUSIC 0.98558 GeV/fm³) and 0.06 % (leg 2, τ = 8.78: 0.25372 vs 0.25358).

That is a much better result than `README_FastData.md` anticipated, and it is a real
validation of the ideal sector against a production code rather than against an analytic
solution.

## What was run

Au+Au at 200 GeV, `b = 0`, 65×65×33 cells at 0.3125 fm, τ₀ = 0.58 fm/c, one event
(`seed = 20260920`, Npart = 376, Ncoll = 1194, `e_max` = 42.06 GeV/fm³, `target_T` = 0.30 GeV).
No jet energy deposition on either side. MUSIC on CPU in double precision
(`MUSIC_FORCE_CPU=1`, `beastMode 0`); FV solver on CPU in float64.

The IC is `fast_data`'s own tilted Bozek–Wyskieł MC-Glauber, written once to HDF5 and read by
both codes — not X-SCAPE's 3dMCGlauber or Trento.

## Phase 0 — the EoS floor

Both codes read the same `hrg_hotqcd_eos_SMASH_binary.dat`, but `fast_data` resamples it twice
(`TableEoS` to 1500 log-spaced points, then `fv.TabulatedEoS` to 65536) and takes `cs2` from
`torch.gradient` of the resampled `p(e)`, while MUSIC uses `eos_hotQCD`'s own lookup.
Measured against MUSIC's own `check_EoS_91_PST.dat` dump over the fireball range
`e ∈ [0.1, 50]` GeV/fm³:

| quantity | median | max |
|---|---|---|
| `p(e)` | 1.2e-5 | 4.6e-5 |
| `T(e)` | 5.8e-7 | 3.2e-4 |
| `cs2(e)` | 3.3e-7 | 2.1e-3 (at `e` = 0.116, the transition dip) |

The second resampling costs nothing (`fv` vs `numpy`: 3.4e-11). So the EoS contributes ~1e-5
to the floor — two orders of magnitude below the measured FV↔MUSIC difference, i.e. not the
limiting factor.

## Phase 2 — the IC round-trip gate

An asymmetric probe (one Gaussian blob at deliberately distinct, off-centre `x`, `y`, `η`) is
injected, MUSIC runs two τ steps, and frame 0 is compared to the input array:

```
arg-max cell : IC (40, 28, 19)  MUSIC (40, 28, 19)   OK
peak         : IC 30.000002  MUSIC 30.000002
max rel diff : all cells 7.535e-08, fluid cells 7.367e-08
eta axis     : fast_data [-5.00000, +5.00000]  MUSIC [-5.15625, +4.84375]  (offset -0.15625)
```

The η offset is exactly the predicted `-dη/2`. Because the Milne equations are
η-translation invariant, it only affects the reported `vz`; the runner overrides `fv.Grid`'s
η axis to MUSIC's, and the comparison independently converts both sides back to Milne `u^η`
using each file's own axis as a cross-check.

## Leg 3 — Israel–Stewart needs adaptive stepping

With the plan's settings (fixed substep 0.02 fm/c, matching MUSIC's `Delta_Tau`) the FV
solver **diverges at τ ≈ 1.58 fm/c** — `EvolutionDiverged`, float32 overflow — which is early
in a fireball that lives to ~9 fm.

Isolated:

| variant | outcome |
|---|---|
| fixed `hydro_dtau = 0.02`, MUSIC η axis | diverges, frame 10 |
| fixed `hydro_dtau = 0.02`, symmetric η axis | diverges, frame 10 — **η override exonerated** |
| fixed `hydro_dtau = 0.02`, τ grid snapped so it divides exactly | diverges, frame 10 |
| adaptive CFL (`--hydro-dtau 0`, steps 0.0025 … 0.1) | **completes**, 123 substeps, freeze-out at τ = 8.58 |

A *smaller* step destabilising an explicit scheme is the signature of the stiff IS relaxation,
not of the ideal sector — the ideal legs are untroubled at the same 0.02. `evolve_event`'s own
error message blames "a fireball evolved far past freeze-out", which is wrong here and would
send a reader down the wrong path.

`README_FastData.md` lists IS shear as "production-ready … stable; lifetime monotonic in η/s",
validated on production Au+Au at η/s = 0.005 … 0.16. That validation evidently did not cover
a fixed small substep. **This is worth fixing or documenting in `fast_data` independently of
this comparison.**

## Two X-SCAPE traps found along the way

Both are general, not specific to this study.

### `<MUSIC><EOS>` does not choose the EoS MUSIC evolves with

MUSIC builds its EoS in the constructor initialiser list, `eos(DATA.whichEOS)`
(`music.cpp:24-26`), from `EOS_to_use` in the MUSIC **input file**. The wrapper's later
`set_parameter("EOS", v)` only assigns `DATA.whichEOS` (`read_in_parameters.cpp:1012`) and
never rebuilds that object. `MusicWrapper.cc:124` then rewrites `EOS_to_use` in the file for
iSS's benefit — so **the input file ends up looking correct while the run used the old EoS**.

Caught here because the first "ideal + conformal" leg logged `reading EOS hotQCD` while its
input file said `EOS_to_use 0`. It produced a plausible-looking but meaningless comparison
(rel L2 of `e` = 0.50, and an apparent 13 % FV energy loss) until the EoS was actually
matched, after which the same leg agreed to 3.8e-3. The driver now writes `EOS_to_use` into
its per-leg copy before MUSIC is constructed.

### `<temperature_dependent_bulk_viscosity>` can only turn bulk viscosity ON

`MusicWrapper.cc:236` is `if (flag_bulkvis != 0) set_parameter(...)`, so `0` in the XML leaves
whatever `Include_Bulk_Visc_Yes_1_No_0` the input file had. Stock `build_gpu/music_input`
ships `3`, so the viscous leg ran with bulk viscosity on until `music_input_fv` was fixed to
`0`.

## A caveat on the energy diagnostic

The mask-free Cartesian-energy sum `Σ dV τ T^{τt}` reproduces MUSIC's own printed
`total energy T^{taut}` exactly at τ₀ (13683.2 vs 13683.1 GeV), which is what validates the
`(e, v) → T^{μν}` inversion used throughout. But it is **not** safe in the vacuum: both dumps
are float32, and MUSIC stores speeds that round to `|v| ≥ 1` (measured max 1.00000007), where
`γ² = 1/(1−v²)` saturates. On leg 1 at τ = 4.78, 6586 cells holding `e < 1e-6` GeV/fm³
contributed a spurious **28.6 TeV** on top of a real 11.6 TeV.

`fvmusic_compare.py` therefore applies a vacuum floor (`--energy-e-min`, default 1e-6
GeV/fm³) and reports how many cells and how much energy it dropped, so the number stays
auditable. With that cut, leg 2 gives FV −14.8 % against MUSIC −15.8 % over τ 0.58 → 8.78 —
the two codes lose Cartesian energy at the same rate, which is η-boundary outflow, not a
solver defect. Leg 1's ideal-gas EoS has no low-`e` table floor and its vacuum is dirtier, so
its energy number remains contaminated even after the cut; the field-level agreement
(3.8e-3) is the trustworthy statement there.

This is the same vacuum-conditioning problem documented in
`$XSCAPE/../music_gpu_vs_cpu/VELOCITY_GPU_VS_CPU.md`, which is why every velocity number here
is energy-weighted and masked.

## Things tried that turned out not to matter

Measured on leg 1 *before* the EoS bug was found, so the absolute numbers are void, but the
insensitivities are real and were each a separate run:

- **Time step.** FV energy drift 3.3981 % at Δτ = 0.02 vs 3.3968 % at Δτ = 0.005 — a 4×
  refinement changes nothing.
- **Velocity cap.** Identical drift at `V_CAP` = 0.9999, 0.999999, 0.99999999 (γ_max 70 →
  7071).
- **η resolution and η range.** Halving dη (33 → 66 cells) and doubling the η range
  (|η|max 5.16 → 10.31) each left the FV↔MUSIC field difference unchanged to four digits
  (5.907e-2), while MUSIC's own energy drift improved 10× under dη refinement.

The last one was the clue that the disagreement was not longitudinal at all — it was the EoS.

## Open

- **Leg 3's IS instability at fixed small Δτ** should be chased down in `fast_data` on its
  own; the leg was completed here with adaptive CFL instead. Until then, `evolve_event`'s
  divergence message is actively misleading for this failure mode.
- **Transverse convergence.** A 130×130 × 0.15625 fm ladder point was generated
  (`ic_fvmusic_AuAu_b0_fineXY.h5`) but its MUSIC leg predates the EoS fix; rerun it to confirm
  the ~3e-3 agreement is convergent rather than coincidental.
- **More events / centralities.** One `b = 0` event is a single sample of one geometry.
- **Bulk viscosity** remains untested on both sides.
