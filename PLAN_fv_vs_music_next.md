# FV vs. MUSIC — what to do next

Follow-up to [`PLAN_fv_vs_music.md`](PLAN_fv_vs_music.md) and
[`RESULTS_fv_vs_music.md`](RESULTS_fv_vs_music.md); to re-run anything, see
[`README_fv_vs_music.md`](README_fv_vs_music.md). Branch `fv_vs_music` in FNO4d and X-SCAPE.
Line numbers are as of commit `92d50a1`.

## Context

The comparison is done and the ideal sector agrees with MUSIC to ~0.3 %. Two things came out
of it that are worth acting on separately from the comparison itself:

- three **hygiene** items in `fast_data`, diagnosed while getting the viscous leg to run and
  deliberately left unapplied because they are core solver code, not harness code;
- one item that could actually **move a number** — `∂_τu`, which is both the fragility behind
  the crash and, on the solver's own evidence, the accuracy bottleneck of the viscous sector.

Nothing here changes any result already reported. Section A is robustness; section B is the
only part with a measurable prize.

---

## A. Hygiene in `fast_data` (small, low risk)

### A1. Absorb a tiny remainder substep instead of taking it

**Where:** [`loc_libs/fast_data/evolve.py:116-125`](loc_libs/fast_data/evolve.py#L116).

The loop clips the last substep of each frame to `tau_rec - tau` and only skips it below
`1e-12`:

```python
while tau < tau_rec - 1e-12:
    dtau = hydro_dtau if hydro_dtau is not None else grid.max_dtau(tau, cfl)
    ...
    dtau = min(dtau, tau_rec - tau)
    if hydro_dtau is not None and abs(dtau - hydro_dtau) > 1e-12 and dtau < hydro_dtau:
        # A fixed step was requested but the record boundary cut it short. ...
        pass                                    # <-- the site
```

The `pass` is already the right place: the author spotted the case and judged it harmless
because `validate_config` forbids the one combination then known to care. It is not harmless.
`strang_step` computes `dudtau = (prim_final["u"] - prim["u"]) / dtau`
([`fv.py:870`](loc_libs/fast_data/fv.py#L870)), a difference of two *Newton-recovered*
velocities divided by the step. A residual step of ~1e-9 fm/c turns that into noise, the noise
goes into the shear source, and the Israel–Stewart run dies at τ ≈ 1.6 fm. The ideal sector
never consumes `dudtau` (`fv.py:872` returns it unused when `transport is None`), which is why
only the viscous leg fails and why it presents as an IS instability.

**Change:** look ahead one step and extend rather than leaving a stub behind.

```python
ABSORB = 1e-6          # fraction of hydro_dtau below which a residual is merged, not taken
rem = tau_rec - tau
if hydro_dtau is not None:
    dtau = min(hydro_dtau, rem)
    if 0.0 < rem - dtau < ABSORB * hydro_dtau:
        dtau = rem     # take one slightly long step instead of a ~0 one next iteration
else:
    dtau = min(grid.max_dtau(tau, cfl), rem)
```

**Also add a runtime ratio check**, once, before the loop — on the actual floats, not on the
config:

```python
if hydro_dtau is not None and len(tau_grid) > 1:
    ratio = (tau_grid[1] - tau_grid[0]) / hydro_dtau
    if abs(ratio - round(ratio)) > 1e-9:
        raise ValueError(...)        # name both numbers and the ratio
```

**Expected improvement.** Nothing measurable for `generate.py`: `derived_tau_grid`
([`config.py:184`](loc_libs/fast_data/config.py#L184)) builds the axis from config floats and
`writer.grid_attrs` stores `tau_min`/`dtau` as float64, so a config-driven run already gets an
exact ratio — verified on the leg-3 rerun, 600 substeps, exactly 5 per frame. The gain is that
**the storage precision of an input can no longer silently change the physics of the viscous
sector**. Today, handing `evolve_event` a τ axis that has been through float32 anywhere — MUSIC's
native store, a downsampled dataset, a `f4` attribute — breaks it. That is the direction this
project keeps moving, and right now anyone reproducing the comparison has to know to snap the
axis or they get a divergence that reads as a physics result.

### A2. Extend the config check — optional, and subsumed by A1

[`config.py:255-275`](loc_libs/fast_data/config.py#L255) demands an integer
`record_dtau / hydro_dtau` only for `source.mode: xscape`.

**This would not have caught the bug that motivated it.** The ratio in question was exactly 5;
the crumbs were in the values, not the ratio. It catches a different and rarer error — someone
writing `hydro_dtau: 0.03` against `record_dtau: 0.1`. A1's runtime check catches both
populations, so do this only if an early, config-time failure is wanted for its own sake.

### A3. Stop `EvolutionDiverged` from misdirecting

**Where:** [`evolve.py:34-45`](loc_libs/fast_data/evolve.py#L34) (`_diagnosis`) and
[`evolve.py:47`](loc_libs/fast_data/evolve.py#L47) (`_check_frame`).

The source-free branch currently asserts:

> *"With no source attached this is almost always a fireball that was evolved far past
> freeze-out … Keep `output.stop_at_freezeout` on, or shorten `time.tau_end`."*

For the A1 failure mode that is confidently wrong, and acting on it makes things worse: you
truncate the run, the symptom disappears, and you conclude the solver is fine. It produced a
wrong conclusion in a committed document here and a second round of work to retract it.

**Change:** thread the last substep taken and the nominal one into `_check_frame`, and when
they differ by orders of magnitude, say so first:

```
frame 10 (tau = 1.580) exceeds the float32 range.
The last substep before this frame was 1.0e-09 fm/c against a nominal 0.02 -- a record grid
that does not divide the substep leaves a residual step, and d_tau u is a difference of
recovered velocities divided by it, which destroys the Israel-Stewart source.  Snap the tau
grid, or pass hydro_dtau=None for adaptive CFL.
```

Keep the freeze-out text as the fallback when the substeps are uniform. **Highest payoff per
line of the three**: no numerics change, and it is the failure mode hardest to attribute.

### Verification for A

1. `python loc_libs/fast_data/fv.py --selftest` and `pytest tests/test_fast_data_*.py` —
   expect **no change**, since none of them drives a non-dividing grid.
2. Regression for A1: `evolve_event` on a deliberately float32-poisoned axis
   (`np.float32(0.58) + k*np.float32(0.1)`, `hydro_dtau=0.02`, `transport=Transport()`),
   asserting it completes and that every substep is within `ABSORB` of nominal. It diverges at
   τ = 1.58 today, so the test fails before the fix and passes after.
3. Re-run the comparison's leg 3 **without** the harness snap (`fvmusic_run_fv.py:104`,
   `round(..., 6)`) and confirm it now completes on its own. Then decide whether to keep the
   snap as belt-and-braces.
4. Bit-compare one `generate.py` run before and after, to confirm A1 is a no-op on the
   config-driven path.

---

## B. The one that could move a number: `∂_τu`

**Where:** [`fv.py:870`](loc_libs/fast_data/fv.py#L870) in `strang_step`, and
[`finite_difference_dU`](loc_libs/fast_data/fv.py), whose docstring already says this is the
term that matters:

> *"The gradients were never the problem — freezing them to exact values changed nothing,
> freezing d_tau u fixed everything."*

and quantifies it against the Marrochio *et al.* Gubser solution:

> *"with the solver's d_tau u the shear stalls at 2.5e-01 (order -0.18 from n = 128 to 256) …
> with the exact d_tau u, and every spatial gradient still numerical, pi converges at order
> 0.97"*

So `∂_τu` is not merely a stability liability — it is the **accuracy bottleneck of the viscous
sector**, and its fragility to a small step (A1) is the same weakness in a different guise.

### B0. First, reconcile two numbers that disagree

The docstring above reports the shear *stalling* at order −0.18 from n = 128 → 256. The table
in `README_FastData.md` reports `π^xx` converging at **order 1.28** over the same refinement
(L1 1.28e-1 → 5.26e-2). Those cannot both describe the same quantity under the same conditions.
Resolve which measurement is current and under what settings **before** optimising anything —
otherwise there is no baseline to improve against.

### B1. Options, cheapest first

| | idea | cost | what it fixes |
|---|---|---|---|
| a | **Decouple the difference baseline from the substep** — keep a `u` snapshot at a fixed *physical* lag (≈0.05 fm) instead of the previous substep, so the noise floor is ε/0.05 regardless of `hydro_dtau` | small | the ε/Δτ scaling directly; makes the solver step-size-robust. Costs a lag error, so it trades noise for bias — measure both |
| b | **Second-order backward difference** (BDF2) over three τ levels | small | truncation order of `∂_τu`, not its noise floor |
| c | **Get the τ part of σ from the equations of motion** rather than by differencing recovered velocities | larger | removes the Newton-recovery noise at the root; the principled fix |

(a) and (c) attack the noise; (b) attacks truncation. The docstring's evidence — that the
*exact* `∂_τu` restores convergence while exact spatial gradients change nothing — points at
noise, so (a) or (c) before (b).

### B2. How to measure it

Three instruments, in increasing realism:

1. `fv.test_gubser_viscous` ([`fv.py:1632`](loc_libs/fast_data/fv.py#L1632)) — the convergence
   order of `e`, `u` and `π` at n = 64/128/256. The controlled test, and B0's baseline.
2. The Δτ-sensitivity scan that found the bug: fixed `hydro_dtau` ∈ {0.1, 0.05, 0.02, 0.01} on
   the same event. Today the solution *changes* with Δτ far more than it should; a good
   `∂_τu` should make those four agree.
3. **The comparison itself**, which did not exist before and is the realistic one. The target
   is explicit:

   | leg | rel L2 of `e` vs MUSIC |
   |---|---|
   | ideal, EOS 91 | 2.6e-3 |
   | ideal, conformal | 3.8e-3 |
   | **Israel–Stewart** | **1.4e-2** |

   The ~5× gap is **not** the second-order couplings. Those are matched: with
   `Include_second_order_terms 0` MUSIC drops exactly the set `fast_data` drops
   (`tau_pipi`, `phi_7`, `lambda_piPi`), both keep `delta_pipi = 4/3`, and vorticity is off on
   both — verified term by term in
   [*Why the viscous leg is worse*](RESULTS_fv_vs_music.md). So the gap is `∂_τu`, π advection,
   or π regulation, and (1) is the leading suspect because σ feeds both surviving terms.
   Re-running `fvmusic_run_fv.py --leg is_eos91` and `fvmusic_compare.py` after a change gives
   the number in about 15 minutes.

**Honest caveat.** The gap may turn out to be π advection (`fv.pi_advection` vs MUSIC's KT
treatment of `W^{μν}` in `Diss::Make_uWRHS`) or π regulation rather than `∂_τu`, in which case
this work buys nothing measurable. B0 and instrument 2 are cheap and will say which before
committing to (c). A cheap discriminator: rerun leg 3 with `pi_advection: upwind` and see how
much of the 1.4e-2 moves without touching `∂_τu` at all.

---

## C. Still open on the comparison itself

Not repeated here — see the *Open* section of
[`RESULTS_fv_vs_music.md`](RESULTS_fv_vs_music.md). In short: **convergence is not
demonstrated** (one resolution only; the transverse ladder point
`ic_fvmusic_AuAu_b0_fineXY.h5` exists but its MUSIC leg predates the EoS fix and needs
rerunning), one event at one centrality and one η/s, and bulk viscosity untested on both sides.

The convergence ladder is a prerequisite for reading much into B: without it there is no way to
tell a genuine improvement in `∂_τu` from a coincidence at 0.3125 fm.

## Not worth doing

- **Implementing adaptive CFL.** It already exists and is `evolve_event`'s default
  (`hydro_dtau=None`). It was never the fix for the crash — at `record_dtau = 0.1` it simply
  takes one 0.1 fm/c step per frame and so never generates a residual.
- **A viscous/parabolic CFL bound.** The failure got *worse* with smaller steps
  (1.68 → 1.58 → 1.48 fm at Δτ = 0.05 → 0.02 → 0.01), which is the opposite of a stability
  limit. No step-size controller addresses it.
