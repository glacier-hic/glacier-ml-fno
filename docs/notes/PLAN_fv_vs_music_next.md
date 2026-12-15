# FV vs. MUSIC — what to do next

Follow-up to [`PLAN_fv_vs_music.md`](PLAN_fv_vs_music.md) and
[`RESULTS_fv_vs_music.md`](RESULTS_fv_vs_music.md); to re-run anything, see
[`README_fv_vs_music.md`](../README_fv_vs_music.md). Branch `fv_vs_music` in FNO4d and X-SCAPE.
Line numbers are as of commit `92d50a1`.

> **Status.** Section A is **done** (A1 and A3 applied, A2 deliberately not — see A2).
> Section B0 is **done, and it did not say what this plan expected**: the −0.18 stall quoted
> below is a *pre-fix* measurement, and the live bottleneck is spatial, not `∂_τu`. B1/B2 are
> rewritten accordingly. Section C is untouched. Each section says what was measured.

## Context

The comparison is done and the ideal sector agrees with MUSIC to ~0.3 %. Two things came out
of it that are worth acting on separately from the comparison itself:

- three **hygiene** items in `fast_data`, diagnosed while getting the viscous leg to run and
  deliberately left unapplied because they are core solver code, not harness code;
- one item that could actually **move a number** — `∂_τu`, which is both the fragility behind
  the crash and, on the solver's own evidence, the accuracy bottleneck of the viscous sector.
  **The first half of that is right, and §A fixes it. The second half was read off a comment
  describing code that no longer existed** — there is a bottleneck, and it is somewhere else
  entirely. §B.

Nothing here changes any result already reported. Section A is robustness; section B was
expected to be the only part with a measurable prize, and instead turned into the part that
found a new question.

---

## A. Hygiene in `fast_data` (small, low risk) — **done**

Applied as described, with two departures noted inline: the same absorption went into
`fv.rollout` as well (the module docstring calls `evolve_event` a line-for-line copy of it, and
`rollout` clips to its record boundary the same way — `tests/test_fast_data_evolve.py` now holds
the two together record for record), and the runtime ratio check uses the *absorption threshold*
as its tolerance rather than `1e-9`, so that the two populations meet exactly: anything the loop
cannot absorb is refused, and nothing falls between them.

### A1. Absorb a tiny remainder substep instead of taking it

**Where:** [`loc_libs/fast_data/evolve.py:116-125`](../../loc_libs/fast_data/evolve.py#L116).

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
([`fv.py:870`](../../loc_libs/fast_data/fv.py#L870)), a difference of two *Newton-recovered*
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

**Measured.** On the float32-poisoned axis, 10 frames at `hydro_dtau = 0.02`: **60 substeps
with a smallest of 1.5e-9 fm/c before, 50 substeps of exactly 0.02 after** — and, against the
same run on a clean axis, **rel L2 of `e` 1.30e-1 before, 3.52e-8 after**, with peak |v| going
0.973 → 0.853. That number is the real argument for this fix: the crash at τ ≈ 1.6 is what a
production-sized event does, but a smaller one completes silently and is 13 % wrong. `generate.py` is
bit-identical across the change (every dataset, `arr` and `diag/n_steps` included; only
`diag/wall_s` moves). `fv --selftest` is bit-identical output for output. The end-to-end proof
is `fvmusic_run_fv.py --leg is_eos91 --no-tau-snap`: MUSIC's raw float32 τ axis, all 121 frames
to τ = 12.58 fm/c where it used to die at 1.58, agreeing with the snapped run to **3.7e-8** in
`e` — which is the size of the crumb itself.

**Expected improvement** (as written before the work, and it held). Nothing measurable for
`generate.py`: `derived_tau_grid`
([`config.py:184`](../../loc_libs/fast_data/config.py#L184)) builds the axis from config floats and
`writer.grid_attrs` stores `tau_min`/`dtau` as float64, so a config-driven run already gets an
exact ratio — verified on the leg-3 rerun, 600 substeps, exactly 5 per frame. The gain is that
**the storage precision of an input can no longer silently change the physics of the viscous
sector**. Today, handing `evolve_event` a τ axis that has been through float32 anywhere — MUSIC's
native store, a downsampled dataset, a `f4` attribute — breaks it. That is the direction this
project keeps moving, and right now anyone reproducing the comparison has to know to snap the
axis or they get a divergence that reads as a physics result.

### A2. Extend the config check — **not done, on this plan's own reasoning**

[`config.py:255-275`](../../loc_libs/fast_data/config.py#L255) demands an integer
`record_dtau / hydro_dtau` only for `source.mode: xscape`.

Skipped. **It would not have caught the bug that motivated it.** The ratio in question was exactly 5;
the crumbs were in the values, not the ratio. It catches a different and rarer error — someone
writing `hydro_dtau: 0.03` against `record_dtau: 0.1`. A1's runtime check catches both
populations, and it fires on the first event of a `generate.py` run — seconds in, not hours —
so the config-time failure buys little. `validate_config`'s existing `xscape` block stays: it
also checks `hydro_dtau == source.params.dtau` and the CFL bound, neither of which A1 covers.

### A3. Stop `EvolutionDiverged` from misdirecting — **done**

**Where:** [`evolve.py:34-45`](../../loc_libs/fast_data/evolve.py#L34) (`_diagnosis`) and
[`evolve.py:47`](../../loc_libs/fast_data/evolve.py#L47) (`_check_frame`).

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

Applied. One honest caveat on it: with A1 in place `evolve_event` can no longer *generate* a
stub from a record boundary, so this branch is now a guard rather than a live diagnosis. It
still fires on a hand-built τ axis with a tiny leading interval, and it costs three lines.

### Verification for A — all four done

1. `fv --selftest` **bit-identical**, and `pytest tests/test_fast_data_*.py` 152 passed,
   1 skipped. As expected: nothing in either drives a non-dividing grid.
2. `tests/test_fast_data_evolve.py`, new, nine tests. The float32-poisoned axis is the first
   of them. It asserts the *invariant* rather than the crash — every substep within `ABSORB`
   of nominal, and exactly 5 per frame — because on the 10×10×6 toy the stub amplifies `∂_τu`
   without diverging, while on production Au+Au it kills the run; the invariant is what both
   have in common, and it fails before the fix (60 steps, min 1.5e-9) and passes after.
3. Done, and the snap **stays** — as a courtesy, not a crutch. `fvmusic_run_fv.py` grew a
   `--no-tau-snap` flag so the claim remains checkable; with it the IS leg runs to τ = 12.58 fm/c
   and agrees with the snapped run to 3.7e-8 in `e`. The snap keeps the τ axis this study
   *writes* readable (0.58, not 0.5799999833), which is worth the one line on its own.
4. Done, bit-identical — see A1.

---

## B. The one that could move a number: ~~`∂_τu`~~ **the shear sector in the dilute ring**

**B0 is done, and it says this section was aimed at the wrong term.** The evidence that put
`∂_τu` here was a quotation from `strang_step`'s comment. That comment describes the *pre-fix*
`∂_τu` — the one the block it sits in replaced — and did not say so; it does now. Everything
below is what was measured instead, and where it points.

Everything here is reproducible with `workflow_fastdata/gubser_ladder.py`, which exists because
the ladder these arguments rest on was previously a hand-run table nobody could re-measure.

### B0. Reconcile the two numbers — **done: they were never in conflict**

`strang_step`'s −0.18 stall and `README_FastData.md`'s order 1.28 describe the same quantity at
different times: −0.18 is `(prim_new - prim_old)/dtau`, before the fix; 1.28 is the consistent
difference that replaced it. The comment's tense was the whole problem and is corrected.

Then, because a baseline nobody has re-run is not a baseline, the ladder was re-measured — and
extended by one point, which is where it got interesting.

**The ladder had been stopping one refinement short of the interesting part** (L1 relative,
|r| < 4 fm, τ = 1 → 2, adaptive CFL):

| n | dx | e | u^x | π^xx |
|---|---|---|---|---|
| 128 | 0.125 | 2.70e-2 | 2.12e-2 | 1.28e-1 |
| 256 | 0.062 | 9.03e-3 | 7.44e-3 | 5.26e-2 |
| **512** | **0.031** | **4.16e-3** | **4.35e-3** | **4.02e-2** |
| order 128 → 256 | | 1.58 | 1.51 | 1.28 |
| **order 256 → 512** | | **1.12** | **0.77** | **0.39** |

π stalls, and drags `e` and `u` down with it — the same *shape* as the pre-fix failure, two
refinements further out. So there is still a bottleneck. It is just not the one named above.

### B0b. What it is not — four controls, each a separate run

| control | result | rules out |
|---|---|---|
| **Refine only Δτ**, n = 128 fixed, 0.05 → 0.002 | π moves 6 % non-monotonically and settles near 1.3e-1; `e`, `u^x` fall ~10 % onto a floor | **`∂_τu` and the time integration.** A 1/Δτ noise term would diverge here. It does not, in float64 — that mechanism needs the ~1e-9 fm/c stub of §A, an amplification of 1e7, not 25 |
| **Refine only dx**, Δτ = 0.0125 held for every n (so the ladder no longer refines time at all) | orders 1.58 / 1.86 / 1.28 → 1.59 / 1.48 / 1.25 → **0.98 / 0.68 / 0.37** | the same thing from the other side: the stall is there with the time step nailed down. *(n = 512 reproduces the CFL ladder exactly — 0.0125 is its CFL step — which is a free consistency check on both.)* |
| **Guards off** (`pi_rho_max = pi_e_min = None`) | **bit-identical** at n = 128, 256 and 512 | the π regulator and the velocity-cap freeze. They never fire on a fluid that is behaving |
| **Ideal sector**, identical box, mask, τ window, CFL | `e` and `u^x` orders 1.27 / 1.85 → 1.27 / 1.85 → **1.74 / 1.82**, no stall | the box, the transverse boundary, the η direction, the reference solution, the recovery, the ideal flux — everything the two sectors share |
| **Tighten the mask to \|r\| < 1 fm** | π orders **1.71 then 1.64** through 512; `e` 1.99 / 1.64, `u^x` 1.63 / 1.69 | the core. **The stall is entirely in 1 < r < 4 fm** |

And a fifth, because the *metric* was the last thing left to doubt: `π^xx` and `u^x` both change
sign across the transverse plane, so an L1 error whose reference nearly cancels says as much
about the cancellation as about the solver. Re-measured on node-free quantities — `Σ|π^{ab}|`
over all ten components, and the transverse speed — the 256 → 512 orders are **e 1.12,
|u_T| 0.72, Σ|π| 0.16**. *Worse.* The stall is real.

**So: the shear sector's spatial terms, in the dilute outer ring, and nowhere else.** That is a
much smaller target than "the viscous sector", and it is one no previous measurement had
isolated — because the pre-fix `∂_τu` error was large enough everywhere to hide it.

### B0c. Where, exactly — B1(a) below, done

Binning the error in radius (`gubser_ladder.py --r-bins 8 --metric norm`), 256 → 512:

| r [fm] | order | share of total \|π\| error | same annulus, 128 → 256 |
|---|---|---|---|
| 0.0–1.5 | 2.75 / 1.54 / 0.97 | 3.1 % | 2.30 / 1.37 / 1.21 |
| **1.5–2.0** | **−0.30** | **32.7 %** | **1.52** |
| **2.0–2.5** | **0.10** | **47.1 %** | 0.97 |
| 2.5–4.0 | 1.38 / 0.65 / −1.38 | 17.0 % | 1.30 / 1.60 / 1.21 |

**80 % of the error is in 1.5 < r < 2.5 fm, and in the 1.5–2.0 annulus the absolute error grows
under refinement** (1.44e-1 → 1.78e-1) after converging at 1.52 over the previous step. An error
that gets *bigger* when you refine is not truncation. Something switches on between n = 256 and
n = 512 — a threshold, a limiter changing its mind, or a term that only becomes comparable once
dx is small enough. That is the shape of the question to ask next, and it is a much sharper one
than "why does π stall".

Two things bound how much this matters. It appears at dx = 0.031 fm; the shipped configs run at
0.3125 fm, nine times coarser, and the fv-vs-MUSIC comparison at the same. And `e` — which has
no node and no sign change — degrades from 1.58 to 1.12 rather than collapsing, so the fields a
training set actually stores are the least affected.

> **A warning about the elimination table in `test_gubser_viscous`'s History section.** Every
> row of it — exact spatial gradients "changed nothing", one-sided π reconstruction "changed
> nothing", the vacuum guards "bit-identical", an unsplit Heun "no better" — was measured
> *while `∂_τu` dominated*. "Changed nothing" then means "was not the dominant term then", not
> "is not the dominant term now". Those rows need re-running before any of them is trusted
> again. The guards row has been (it holds); the others have not.

### B1. Options, cheapest first — **rewritten for the actual target**

| | idea | cost | what it would fix |
|---|---|---|---|
| a | ~~**Localise the stall first.**~~ | — | **done — B0c.** 1.5 < r < 2.5 fm, and the error grows there under refinement |
| b | ~~**Re-run the History elimination table.**~~ | — | **done — B1b below. It is `minmod_slope`.** |
| c | **A limiter that does not clip smooth extrema.** `minmod_slope` returns zero wherever the one-sided differences disagree in sign — at *every* local extremum — so the reconstruction drops to first order on a set of cells whose position moves under refinement. Options, all standard: an extremum-preserving bound (Suresh–Huynh style), WENO reconstruction, or reconstructing the primitives rather than the conserved variables | medium | **the stall.** Must be measured on the ideal sector too, which currently converges at 1.74–1.88 and has nothing to gain and something to lose |
| d | ~~Decouple `∂_τu` from the substep / BDF2 / get ∂_τσ from the equations of motion~~ | — | **dropped.** The Δτ scan says there is nothing there to win in float64. Revisit only if `fast_data` ever runs the viscous sector in float32, where the recovery noise floor is 1e-7 rather than 1e-15 and the 1/Δτ amplification becomes real |
| e | The two History rows still not re-run: the **Strang split** (unsplit Heun) and the **interface treatment of π in the flux** (one-sided reconstruction) | small each | nothing expected — but both need a code variant rather than a flag, and (c) arrived first |

### B1b. The elimination table, re-run — **done, and it is the limiter**

Every row of `test_gubser_viscous`'s History table was measured while the pre-fix `∂_τu`
dominated, so each only ever established *"not the biggest term in 2025"*. Re-run against the
post-fix solver, at n = 256 → 512, node-free metric (baseline: π 4.31e-2 → 3.86e-2, order 0.16):

| probe | π order 256 → 512 | verdict |
|---|---|---|
| **`zero_slope`** — no limiter, first order | **1.46**, and 3.56e-2 at n = 512 | **this is the stall** |
| `∂_i u` to 4th order on the solver's own `u` | 0.17 | the gradient stencil is **not** it |
| doubled box at fixed dx | **bit-identical** | the boundary is not it — row confirmed exactly |
| vacuum guards off | **bit-identical** | the regulator is not it — row confirmed |
| *exact* `∂_i u`, as the row was written | **−3.03**, diverges | that row's **method** is invalid |

**A first-order scheme beating a second-order one at fine resolution is what a floor looks
like**, and per annulus it is exactly the two rings that were stalling that come back:
1.5–2.0 fm goes −0.19 → **1.34**, 2.0–2.5 fm goes 0.05 → **3.11**.

*Why the shear sector and not the ideal one.* `minmod_slope` returns zero at every local
extremum, so the reconstruction drops to first order on cells whose position moves as the grid
refines. The ideal sector only ever **integrates** that field; the shear sector
**differentiates** it, since `σ^{μν}` is built from `∂_μ u`. That also explains why a 150×
better gradient stencil changed nothing — a more accurate derivative of a roughened field is
still a derivative of a roughened field.

Hold that mechanism as the best reading of the evidence, not as proven: the fraction of cells
the limiter zeroes falls roughly as `dx` everywhere (1.5–2.0 fm: 16.3 / 8.6 / 5.6 % at
n = 128 / 256 / 512; 2.0–2.5 fm: 5.4 / 2.6 / 1.3 %), so it is *not* that the limiter fires more
and more as the grid refines. What is established by measurement is narrower and still decisive:
**removing the limiter removes the stall, and nothing else tried does.**

*Two cautions before anyone acts on this.* `zero_slope` is not the fix — it is first order, and
`e` and `u` pay for it everywhere (6.75e-2 and 3.21e-2 at n = 256, against 9.03e-3 and 6.97e-3
with minmod). And this appears at dx = 0.031 fm; the shipped configs run at 0.3125 fm, where
minmod is still comfortably the better choice. This is a ceiling on how far the viscous sector
can be refined, not a defect in what it currently produces.

### B2. How to measure it — instruments, and what each of them said

1. **`workflow_fastdata/gubser_ladder.py`** — the ladder and the Δτ scan, with `--no-guards`,
   `--rmask`, `--ideal` and `--pi-advection` for the controls above. `fv.test_gubser_viscous`
   stays the *gate* at n = 32/64; this is the study tool. n = 512 is ~5 minutes.
2. **The Δτ scan**, which the plan expected to show the four values disagreeing. They agree —
   see B0b. That expectation came from the crash, and the crash was §A's stub, not Δτ.
3. **The comparison itself.** Run, for `pi_advection`, which the plan proposed as the cheap
   discriminator:

   | leg 3 variant | pooled rel L2 of `e` | at freeze-out | FV energy drift |
   |---|---|---|---|
   | `centred` (shipped) | 7.60e-3 | 1.39e-2 | −8.78 % |
   | `upwind` | 6.93e-3 | 1.24e-2 | −8.72 % |
   | *(MUSIC's own drift)* | | | −9.96 % |

   **~11 % of the gap moves, without touching `∂_τu` at all.** Real, but it does not close it —
   and it is not that upwind is better physics: on Gubser, upwind π converges at **0.87 then
   0.55** against centred's 1.28 then 0.39, i.e. worse overall. It is a different truncation
   that lands nearer MUSIC on this one event. Treat the 11 % as a measurement of how much of
   the gap the π stencil can account for, not as an improvement to adopt.
   `fvmusic_run_fv.py --leg is_eos91 --pi-advection upwind` plus `fvmusic_compare.py`
   reproduces it in about 20 minutes.

**Honest caveat, updated.** The original caveat — "the gap may turn out to be π advection or π
regulation rather than `∂_τu`, in which case this work buys nothing" — was right to exist and
has now been settled by measurement: regulation is inert, advection is ~11 %, `∂_τu` is not the
term. What is left is real but unlocalised, and §C is now a genuine prerequisite: with one
resolution there is no way to tell whether the 1.4e-2 is convergent at 0.3125 fm or is itself
the same annulus effect seen through MUSIC.

---

## C. Still open on the comparison itself — **the convergence question is answered**

The ladder is run (`workflow_fastdata/fvmusic_ladder.sh`), refining each direction separately,
and it splits the two legs:

| | ideal, EOS 91 | Israel–Stewart |
|---|---|---|
| transverse dx halved | 1.007 | 0.892 |
| **longitudinal dη halved** | **0.336** (order 1.57) | 0.999 |
| FV Δτ halved | 1.002 | 1.001 |

**The ideal difference is truncation, entirely longitudinal, and improvable for free** — dη is by
far the least-resolved direction at 0.3125 fm. **The viscous difference is not truncation at
all**: nothing refines it away, so the two viscous sectors converge to different answers, and the
~5× excess over the ideal legs is real rather than numerical. Full numbers and what it leaves
open in [`RESULTS_fv_vs_music.md`](RESULTS_fv_vs_music.md).

That also settles what §B was for. The π stall found in B1(b) is a *fast_data* accuracy ceiling
at dx ≈ 0.03 fm; it is not what separates the codes at 0.3125 fm, because the transverse
direction is not what separates them. The two findings are independent.

The remaining items, and one new one:

- ~~**The τ_π regularisation**~~ — **tested, dead.** The clamps differ only where T < 7.89 MeV
  (e < 2.4e-7 GeV/fm³) and **no cell in the comparison mask is ever that cold** — the mask floor
  is three orders higher and `pi_e_min` four. The original "probably inert" call was right; it
  was promoted to leading suspect because it *fit the shape* of the plateau, which is not
  evidence. Same for the π regulator: it fires from τ ≈ 5 on, and 86 % of the disagreement is
  already there by τ = 2.58. Both written up in `RESULTS_fv_vs_music.md`.
- **The open question, narrowed again.** The η/s scan is run (0.02 → 0.16, both codes, τ_π
  matched): the excess over the ideal baseline goes as **(η/s)^0.96 at small η/s**, rolling off
  to 0.49 by η/s = 0.16. So it *is* the viscous physics, it is **first order in π**, and it is
  **not** a missing second-order coupling (that would be slope ≈ 2 — an independent confirmation
  of the term audit). Combined with the rest: resolution-independent, first order in π, not the
  guards, not τ_π, not ∂_τu, not the couplings. What is left is the *linear* IS structure —
  the NS source 2ησ, the relaxation, or π advection — of which only advection has been measured
  (~11 % of the gap). σ and τ_π are checked and match. Still unattributed.
- One event, one centrality, one η/s.
- **Bulk viscosity** untested on both sides.

Superseded: *"convergence is not demonstrated"* — it is now, and the answer was not the one this
plan assumed. It expected the ladder to validate the 0.3125 fm numbers; instead it showed the
ideal agreement is set by dη alone and the viscous disagreement by nothing resolvable at all.

## Not worth doing

- **Implementing adaptive CFL.** It already exists and is `evolve_event`'s default
  (`hydro_dtau=None`). It was never the fix for the crash — at `record_dtau = 0.1` it simply
  takes one 0.1 fm/c step per frame and so never generates a residual.
- **A viscous/parabolic CFL bound.** The failure got *worse* with smaller steps
  (1.68 → 1.58 → 1.48 fm at Δτ = 0.05 → 0.02 → 0.01), which is the opposite of a stability
  limit. No step-size controller addresses it.
