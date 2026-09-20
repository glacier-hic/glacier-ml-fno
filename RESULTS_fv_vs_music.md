# FV solver vs. MUSIC on one shared MC-Glauber IC — results

Companion to [`PLAN_fv_vs_music.md`](PLAN_fv_vs_music.md); to reproduce any number here,
see [`README_fv_vs_music.md`](README_fv_vs_music.md). Branch `fv_vs_music` in FNO4d and
in X-SCAPE. `$XSCAPE` = `/Users/du8478/JetScape/X-SCAPE`.

This closes the gap `README_FastData.md` flags:

> *"Relative accuracy against MUSIC at production resolution is unmeasured. The two have not
> been run on an identical setup."*

They have now.

## Headline

**From an identical initial condition, the FV solver and MUSIC agree to ~0.3 % in energy
density over the full lifetime of a central Au+Au event in both ideal legs, and to ~1–3 % with
Israel–Stewart shear.**

| leg | EoS | transport | window | rel L2 of `e`, fluid cells, **at freeze-out** | energy-weighted `⟨\|Δvx\|⟩` |
|---|---|---|---|---|---|
| 1 | MUSIC `EOS_to_use 0` ideal gas, dof 42.25 | ideal | τ 0.58 → 4.68 fm/c | **3.8e-3** | 2.4e-4 |
| 2 | EOS 91 hotQCD/SMASH lattice | ideal | τ 0.58 → 8.78 fm/c | **2.6e-3** | 1.3e-4 |
| 3 | EOS 91 | Israel–Stewart shear, η/s = 0.08 | τ 0.58 → 8.48 fm/c | **1.4e-2** (peak 2.8e-2 at τ ≈ 3.4) | 1.3e-3 |

All three legs run on MUSIC's own substep, Δτ = 0.02 fm/c, so time integration is removed as a
variable throughout.

Leg 3's ~1–3 % against the ideal legs' ~0.3 % is **not** explained by the second-order
couplings, which are matched — see [Why the viscous leg is worse](#why-the-viscous-leg-is-worse)
below.

For context, the ideal-leg numbers grow smoothly from `2.4e-8` at τ₀ (pure float32 round-off)
and are still below 4e-3 at freeze-out. These are *per-frame* values at the freeze-out frame;
`fvmusic_compare.py`'s headline `rel L2, fluid cells` pools every frame in the window and so
reads lower (9.3e-4, 8.9e-4, 7.6e-3). The at-freeze-out number is quoted throughout because it
is the conservative one. Peak energy density tracks to 0.13 % (leg 1, τ = 4.68:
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

## A time-axis bug that masqueraded as an Israel–Stewart instability

**Corrected.** This was first reported here as "the IS sector diverges at MUSIC's fixed Δτ and
needs adaptive CFL". That was wrong, and the way it was wrong is worth recording.

The symptom was real: with `hydro_dtau = 0.02` the viscous leg raised `EvolutionDiverged` at
τ ≈ 1.58 fm/c, and it failed *earlier* for smaller steps — 1.68 at Δτ = 0.05, 1.58 at 0.02,
1.48 at 0.01 — while Δτ = 0.1 completed. A smaller step destabilising an explicit scheme is
not a CFL problem, so the conclusion drawn was "stiff IS relaxation, use adaptive stepping".

The actual cause is in `evolve_event`, and it is a **time-axis** bug, not a physics one. The τ
grid is read from MUSIC's native store, which is float32, so it comes back as
`0.5799999833106995 + k·0.10000000149011612`. `evolve_event` clips the last substep of each
frame to `tau_rec - tau` and only skips it when it falls below `1e-12`, so every frame boundary
left a residual step of ~1e-9 fm/c. Then

```
dudtau = (prim_final["u"] - prim["u"]) / dtau
```

is a difference of two Newton-recovered velocities divided by 1e-9 — garbage, carried into the
next step as the lagged ∂_τu and fed to the shear source. The **ideal** sector never touches
∂_τu, which is exactly why only the viscous leg failed and why it looked like an IS problem.
`fv.finite_difference_dU`'s own docstring had already flagged this term as the fragile one:
*"freezing d_tau u fixed everything"*.

The earlier "isolation table" listed a row for *"τ grid snapped so it divides exactly — still
diverges"*, which appeared to rule the crumb out. That row was void: the snap used
`round(x, 9)`, and `round(0.5799999833106995, 9) = 0.579999983`, so the crumb survived intact.
Rounding to 6 decimals gives 0.58 / 0.1, and the leg then runs at Δτ = 0.02 to completion —
600 substeps, exactly 5 per recorded frame, no divergence. Confirmed independently by calling
`evolve_event` directly on an exact τ grid at Δτ = 0.02, 0.05 and 0.1: all complete.

Two things follow.

- **Adaptive CFL was never the fix and was never missing.** It is already `evolve_event`'s
  default (`hydro_dtau=None` → `grid.max_dtau`). It only appeared to help because at
  `record_dtau = 0.1` it takes one 0.1 fm/c step per frame and therefore never generates a
  remainder.
- **The latent bug is still in `fast_data`.** `evolve_event`'s `1e-12` threshold is far too
  small to catch a remainder that matters, and `validate_config` only requires
  `record_dtau / hydro_dtau` to be an integer for `source.mode: xscape` — every other
  combination is permitted and will silently produce these crumbs. Suggested fix: absorb a
  remainder below some fraction of `hydro_dtau` (say 1e-6 of it) into the preceding step
  instead of taking it as its own, and extend the integer-ratio check to any fixed
  `hydro_dtau`.

## Why the viscous leg is worse

Not the second-order couplings. That was claimed here at first and it was wrong: with
`Include_second_order_terms 0` MUSIC omits *the same set* `fast_data` omits, which is the whole
reason the flag is set. Verified term by term in `external_packages/music4gpu/src/dissipative.cpp`:

| term in MUSIC's shear source | coefficient | gated by | active in these runs |
|---|---|---|---|
| `NS_term` = $-2\eta\sigma^{\mu\nu}$ | — | never gated | **yes** |
| `tempf` = $-(1+\delta_{\pi\pi}\theta)W^{\mu\nu}$ | `delta_pipi_coeff` = **4/3** (`:230`) | **never gated** (`:228`) | **yes** |
| `Wsigma_term` ($\tau_{\pi\pi}$) | 10/7 | `include_second_order_terms == 1` (`:174`) | no |
| `WW_term` ($\phi_7$) | 9/70 | same | no |
| `Coupling_to_Bulk` ($\lambda_{\pi\Pi}$) | — | same (`:344`) | no |
| `Vorticity_term` | $2\tau_\pi$ | `Include_vorticity_terms`, an **independent** flag, default 0 | no |

`fast_data`'s `Transport` keeps `delta_pipi = 4/3` — the identical value — and omits
`tau_pipi`, `phi_7`, `lambda_piPi`, `lambda_Pipi`, with no vorticity term. So both codes are
solving the same truncation of the Israel–Stewart equations. The η definition also matches:
MUSIC uses $\eta = (\eta/s)\,s_{\rm EoS}$ and `fast_data` $(\eta/s)(e+p)/T$, equal at
$\mu_B=0$ up to the EoS floor measured in Phase 0.

What is left, in order of suspicion:

1. **$\partial_\tau u$.** $\sigma^{\mu\nu}$ feeds *both* surviving terms, and `fast_data`
   builds its τ-component by differencing two Newton-recovered velocities
   (`fv.py:870`). `finite_difference_dU`'s docstring already calls this the accuracy
   bottleneck of the viscous sector, and its fragility is what produced the crash above.
2. **How π is advected** — `fast_data`'s `pi_advection` stencil (`centred` by default) against
   MUSIC's Kurganov–Tadmor treatment of $W^{\mu\nu}$ (`Diss::Make_uWRHS`).
3. **How π is regulated** — `fv.regulate_pi` (`pi_rho_max = 1`, `pi_e_min = 1e-3`, frozen in
   velocity-capped cells) against MUSIC's own violation handling.
4. A genuine but probably inert difference: MUSIC clamps
   $\tau_\pi \in [3\Delta\tau, 10]$ fm (`:193`) where `fast_data` floors at
   `tau_min = 0.02`. With $\tau_\pi \approx 0.2$ fm in the hot core, neither bound binds
   there; they differ only in the cold tail.

This matters for what to do next: with the couplings matched, (1) is the leading suspect rather
than one of several, which is what [`PLAN_fv_vs_music_next.md`](PLAN_fv_vs_music_next.md)
section B targets.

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

These, and the `fast_data` fixes this study turned up, are scoped in
[`PLAN_fv_vs_music_next.md`](PLAN_fv_vs_music_next.md).

- **The `evolve_event` remainder-substep bug** above is diagnosed but not fixed — the fix
  belongs in `fast_data`, not in this comparison's harness, which works around it by snapping
  its τ grid. `EvolutionDiverged`'s message ("evolved far past freeze-out") is actively
  misleading for this failure mode and should name the τ-grid case too.
- **Transverse convergence.** A 130×130 × 0.15625 fm ladder point was generated
  (`ic_fvmusic_AuAu_b0_fineXY.h5`) but its MUSIC leg predates the EoS fix; rerun it to confirm
  the ~3e-3 agreement is convergent rather than coincidental.
- **More events / centralities.** One `b = 0` event is a single sample of one geometry.
- **Bulk viscosity** remains untested on both sides.
