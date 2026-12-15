# FV solver vs. MUSIC on one shared MC-Glauber IC — results

Companion to [`PLAN_fv_vs_music.md`](PLAN_fv_vs_music.md); to reproduce any number here,
see [`README_fv_vs_music.md`](../README_fv_vs_music.md). Branch `fv_vs_music` in FNO4d and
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
- **The latent bug in `fast_data` is now fixed.** It was real: `evolve_event`'s `1e-12`
  threshold was far too small to catch a remainder that matters, and `validate_config` only
  required `record_dtau / hydro_dtau` to be an integer for `source.mode: xscape`. Both halves
  of the suggested fix are in: `evolve_event` (and `fv.rollout`, which clips the same way)
  merge a residual below `fv.DTAU_ABSORB = 1e-6` of the nominal step into the step before it,
  and a fixed `hydro_dtau` that does not divide *every* record spacing is refused before the
  first step, on the floats themselves rather than on the config. Measured:

  | | substeps over 10 frames | smallest substep | rel L2 of `e` vs the clean-axis answer |
  |---|---|---|---|
  | before | 60 | 1.5e-9 fm/c | **1.30e-1** |
  | after | 50 | 0.02 fm/c | **3.52e-8** |

  **That middle column is the part that matters, and "it crashes at τ ≈ 1.6" undersold it.**
  The crash is what a large production event does. A smaller or smoother one does not crash —
  it completes, reports nothing wrong, and hands back a viscous evolution 13 % off in energy
  density with a peak |v| of 0.973 against a true 0.853. A silent wrong answer is worse than a
  divergence, and that is what was actually fixed.

  `fvmusic_run_fv.py --leg is_eos91 --no-tau-snap` — MUSIC's raw float32 axis, no rounding —
  now runs all 121 frames to τ = 12.58 fm/c, where it used to die at 1.58. The harness keeps
  the snap anyway: it costs nothing and it keeps the τ axis this study *writes* readable.
  `EvolutionDiverged` also names the substep now, and does it before the freeze-out text, which
  is what sent the first round of this work in the wrong direction. A `generate.py` run is
  bit-identical across the change (`arr`, `diag/n_steps` and every other dataset; only
  `diag/wall_s` moves), so nothing already produced is affected — as expected, since
  `derived_tau_grid` builds an exact axis and every shipped config uses adaptive CFL anyway.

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
`tau_pipi`, `phi_7`, `lambda_piPi`, `lambda_Pipi`, with no vorticity term.

> **They were not, however, solving the same equations, and this section said they were.**
> The audit above covered the second-order *couplings* and missed the coefficient the whole
> shear sector relaxes on. MUSIC takes `shear_relax_time_factor` from its input file
> (`read_in_parameters.cpp:238`, default 5.0) and **stock `music_input` ships 4.65**; nothing in
> the XML, `MusicWrapper` or `run_music_leg.py` overrides it. `fast_data` uses 5.0. So every
> viscous number in the first round of this study was MUSIC at τ_π = 4.65 η/(e+p) against
> `fast_data` at 5.0 — a 7.5 % difference in the one timescale the sector is built around, and
> one no grid refinement can remove.
>
> `music_input_fv` now sets **5.0**, which is the DNMR conformal value, MUSIC's own code
> default, and what `fv.test_gubser_viscous` validates against. Re-running the viscous leg with
> both codes matched:
>
> | | mismatched (as published) | matched |
> |---|---|---|
> | τ = 0.98 | 1.58e-3 | **8.23e-4** |
> | τ = 1.38 | 3.89e-3 | 3.58e-3 |
> | at freeze-out | 1.390e-2 | 1.391e-2 |
> | pooled | 7.597e-3 | 7.678e-3 |
>
> **It halves the disagreement at early τ** — where the π build-up transient runs and τ_π has
> the most leverage — **and leaves the headline unchanged.** Both halves of that matter: the
> flaw was real and is fixed, and the conclusion does not rest on it. The ladder above was run
> on the mismatch; since the matched and mismatched headline agree to 1 %, its conclusion is
> unaffected, but the rungs have not been re-measured.

So both codes are now solving the same truncation of the Israel–Stewart equations. The η definition also matches:
MUSIC uses $\eta = (\eta/s)\,s_{\rm EoS}$ and `fast_data` $(\eta/s)(e+p)/T$, equal at
$\mu_B=0$ up to the EoS floor measured in Phase 0.

What is left, in order of suspicion — **reordered, because the first two have now been
measured and neither is the answer**:

1. ~~**$\partial_\tau u$**~~ — **ruled out.** It was the leading suspect on the strength of
   `strang_step`'s comment, but that comment quotes a *pre-fix* measurement (see
   `test_gubser_viscous`). Holding the grid fixed and refining only Δτ from 0.05 to 0.002 on
   the Gubser problem moves `π` by 6 %, non-monotonically, and it settles rather than diverging.
   A `1/Δτ` noise term from differencing recovered velocities would show up there and does not,
   in float64. The mechanism is real — it needs the ~1e-9 fm/c residual step above, an
   amplification of 1e7 rather than 25 — but it is not what limits accuracy.
2. **How π is advected** — **~11 % of the gap, measured.** Re-running the leg with
   `pi_advection: upwind` against MUSIC's Kurganov–Tadmor treatment of $W^{\mu\nu}$:

   | | pooled rel $L^2$ of `e` | at freeze-out | FV energy drift |
   |---|---|---|---|
   | `centred` (shipped) | 7.60e-3 | 1.39e-2 | −8.78 % |
   | `upwind` | 6.93e-3 | 1.24e-2 | −8.72 % |
   | MUSIC | — | — | −9.96 % |

   Real but small, and **it is not that upwind is better physics**: on the Gubser problem
   upwind makes `π` converge *worse* (order 0.87 against 1.28 over 128 → 256). It is a
   different truncation that happens to land nearer MUSIC on this event.
3. **How π is regulated** — **ruled out.** `pi_rho_max = None, pi_e_min = None` on the Gubser
   ladder is **bit-identical** to the shipped guards at every resolution up to n = 512. They
   never fire on a fluid that is behaving.
4. A genuine but probably inert difference: MUSIC clamps
   $\tau_\pi \in [3\Delta\tau, 10]$ fm (`:193`) where `fast_data` floors at
   `tau_min = 0.02`. With $\tau_\pi \approx 0.2$ fm in the hot core, neither bound binds
   there; they differ only in the cold tail.

**What the measurements point at instead.** Extending the Gubser ladder to n = 512 — one point
past where it had ever been run — `π` stalls at order 0.39 and drags `e` and `u` to 1.12 and
0.77. The ideal sector on the identical box, mask and τ window does not (1.74 and 1.82), so it
is not the box, the mask, the η direction, the reference or the recovery. Holding Δτ fixed for
every resolution reproduces the stall, so it is not the time step. Binning the error in radius,
**80 % of it is in $1.5 < r < 2.5$ fm, and in $1.5 < r < 2.0$ the absolute error *grows* under
refinement** (1.44e-1 → 1.78e-1) after converging at order 1.52 over the previous step. An error
that gets bigger when the grid is refined is not truncation — something switches on between
n = 256 and n = 512.

This is on the *Gubser* problem at dx = 0.031 fm. The comparison here runs at 0.3125 fm, nine
times coarser, so it is not an explanation for the 1.4e-2 — it is a separate finding, and a
reason the convergence ladder below matters more than it did.
[`PLAN_fv_vs_music_next.md`](PLAN_fv_vs_music_next.md) §B0c has the numbers and §B1 the next
step.

## Is the difference truncation error?  The convergence ladder

The headline runs at one resolution, which cannot distinguish "the two codes' truncation errors
differ" from "the two codes are converging to different answers". Both are consistent
discretisations of the same equations, so if the difference is truncation it **must** vanish as
the grid is refined; if it plateaus, something in the two viscous sectors genuinely differs.

Refining each direction **separately** — that is the point, since refining everything at once
cannot say which one matters — on the same event (same seed, same `K`, Npart = 376 and
Ncoll = 1194 on every grid), pooled over τ ≤ 3.08:

| variant | ideal, EOS 91 | vs base | Israel–Stewart | vs base |
|---|---|---|---|---|
| baseline: dx 0.3125, dη 0.3125, Δτ 0.02 | 8.096e-4 | 1.000 | 5.978e-3 | 1.000 |
| transverse dx halved (65 → 130) | 8.151e-4 | 1.007 | 5.334e-3 | 0.892 |
| **longitudinal dη halved (33 → 66)** | **2.724e-4** | **0.336** | 5.969e-3 | 0.999 |
| FV Δτ halved (0.02 → 0.01) | 8.111e-4 | 1.002 | 5.982e-3 | 1.001 |

**The two legs answer differently, and that is the result.**

- **The ideal difference is truncation error, and it is entirely longitudinal.** Halving dη cuts
  it by a factor 2.97 — order **1.57** — at every frame, while halving dx or Δτ changes it by
  under 1 %. At dη = 0.3125 fm the η direction is by far the least resolved, and it sets the
  whole 0.08 %. The two ideal solvers are converging to the same continuum solution, and the
  agreement is improvable for free by refining η.
- **The viscous difference is not truncation.** It is flat under every direction tried: dη gives
  0.999, Δτ 1.001, and dx 0.892 — and that last one is not convergence either, since per frame it
  runs from 1.49 at τ = 1.4 to 0.73 at τ = 3.1 rather than falling uniformly. A difference that
  does not refine away means the two viscous sectors converge to **different** answers.

So the ~5× excess of the viscous leg over the ideal ones is a genuine, resolution-independent
difference in the viscous implementations — not a numerical artefact that a finer grid would
remove.

Reproduce with `workflow_fastdata/fvmusic_ladder.sh` (~45 min).

### Two resolution-independent candidates, both tested, both dead

The plateau makes any *resolution-independent* difference a suspect. The two obvious ones were
measured, and neither survives.

**The τ_π regularisation — never binds.** MUSIC clamps
`tau_pi = std::min(10., std::max(3.*DATA.delta_tau, tau_pi))` (`dissipative.cpp:194`);
`fast_data` floors at `tau_min = 0.02` with no ceiling. Since
τ_π = 5(η/s)ħc/T = 0.0789/T, the two differ only where τ_π > 10 fm, i.e. **T < 7.89 MeV**, which
on this EoS is e < 2.4e-7 GeV/fm³. The comparison's fluid mask is e > 1e-3·e_max — 2.4e-4
GeV/fm³ even at the last frame, three orders above — and `fast_data` freezes π entirely below
e = 1e-3, four orders above that. **Zero cells in the mask are in the band, at every frame.**
The minimum clamp is inert too: 3Δτ = 0.06 fm needs T > 1.3 GeV, against a T_max of 0.396.

**The π regulator and velocity-cap freeze — fire too late.** Inside the comparison mask
(|η| ≤ 4.6, edge dropped), no cell has π frozen by `pi_e_min` before τ ≈ 5, and the
velocity cap touches 0.14 % of cells at τ = 2.58. But by τ = 2.58 the disagreement has already
reached **86 % of its peak** (2.39e-2 of 2.78e-2). The guards cannot explain something that has
already happened before they activate. (At τ = 8.58 they do fire — 3.3 % of cells π-frozen — but
those carry 0.05 % of the energy.)

Note both were also "ruled out" on the Gubser problem, where they are bit-identical — and that
was not evidence, because Gubser has no vacuum inside the mask and the guards never fire there
at all. The measurement that counts is the one above, on the real event.

**What that leaves is genuinely puzzling.** The viscous difference is invariant under refining
dx, dη *and* Δτ independently, while every term-level candidate checked so far matches: the
second-order couplings (audited above), δ_ππ (MUSIC's
`tempf = -(1 + (4/3)τ_π θ)W^{μν}`, divided by τ_π at `:360`, equals `fast_data`'s exponential
target exactly), the η definition, and the initial π = 0.

### Does it scale with η/s?  Yes — linearly, at small η/s

Both codes at η/s ∈ {0.02, 0.04, 0.08, 0.16}, τ_π matched at 5.0, same IC, τ ≤ 3.08, with the
ideal leg as the η/s → 0 reference:

| η/s | rel L2 | excess over the ideal baseline | local slope |
|---|---|---|---|
| 0 (ideal) | 8.096e-4 | — | — |
| 0.02 | 2.445e-3 | 1.635e-3 | — |
| 0.04 | 4.000e-3 | 3.191e-3 | **0.96** |
| 0.08 | 6.064e-3 | 5.255e-3 | 0.72 |
| 0.16 | 8.208e-3 | 7.399e-3 | 0.49 |

Log-log slope over the whole range 0.725; **0.96 between 0.02 and 0.04**. So the excess is
**first order in the shear stress** where the shear stress is small, rolling off to sublinear as
η/s grows — which is what a more diffusive, smoother solution should do, since it shrinks the
gradients the two schemes can disagree about.

Three things follow, and they narrow the hunt rather than end it.

- **The framing is right: it is the viscous physics.** A fixed offset unrelated to the shear
  sector would have given slope 0. It did not.
- **It is not a missing second-order coupling.** Those enter at O(η²) and would have given slope
  near 2. This is an independent confirmation of the term-by-term audit above, by a route that
  does not depend on reading either code correctly.
- **It is something first order in π** — the Navier–Stokes source, the relaxation, or the
  advection of π — not a threshold, regulator or vacuum guard, which would show up as
  non-monotone or strongly nonlinear rather than as a clean power law. That is consistent with
  the direct finding above that the guards fire too late to matter.

Of those, π advection is the only one measured: swapping `centred` → `upwind` moves ~11 % of the
gap. σ and τ_π are checked and match. The residual is still unexplained, and the honest summary
is that it is first order in π, resolution independent, and not yet attributed.

**Practical consequence:** the 1.4e-2 is not a fixed defect of the viscous sector. It is a smooth
function of how much viscosity is being run — roughly (η/s)^0.7 over this range — so a study at
η/s = 0.02 would see the two codes agree to 2.4e-3, three times the ideal baseline rather than
seventeen.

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

> **Read these with the date in mind.** Everything in this section, and the longer elimination
> table in `fv.test_gubser_viscous`'s docstring, was measured while some *other* error
> dominated — the EoS bug for the rows below, the pre-fix `∂_τu` for the ones in the docstring.
> "Changed nothing" means "was not the dominant term then". It does not mean "does not matter
> now", and at least one of those rows will need re-running before the π stall above is found.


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

> **And that η row has since flipped, which is the clearest warning this document can give about
> its own history.** It was measured when the difference was 5.9e-2; with the EoS fixed it is
> 8.1e-4, seventy times smaller, and halving dη now cuts it by a factor of three — it is the
> *dominant* term, not an irrelevant one. The row was never wrong about what it measured; it was
> measuring a quantity that the EoS bug had swamped. Every "made no difference" in this section
> and in `fv.test_gubser_viscous`'s History table carries the same caveat.

## Open

These, and the `fast_data` fixes this study turned up, are scoped in
[`PLAN_fv_vs_music_next.md`](PLAN_fv_vs_music_next.md).

- ~~**The `evolve_event` remainder-substep bug**~~ — **fixed**, see above, along with
  `EvolutionDiverged`'s misleading message.
- **The π stall in the dilute ring**, the one thing the follow-up work opened rather than
  closed. Located to $1 < r < 4$ fm on the Gubser problem but not yet to a term;
  [`PLAN_fv_vs_music_next.md`](PLAN_fv_vs_music_next.md) §B has the next two steps.
- ~~**Transverse convergence.**~~ **Done** — see the ladder above, and it is not the transverse
  direction that matters. What is now open instead: the viscous difference does not refine away
  in *any* direction, so the next measurement is the τ_π regularisation, the one remaining
  resolution-independent difference between the two viscous sectors that has not been tested.
- **More events / centralities.** One `b = 0` event is a single sample of one geometry.
- **Bulk viscosity** remains untested on both sides.
