# FastData — standalone hydro evolutions with X-SCAPE jet sources

`glacierfno.fast_data` (`python/glacierfno/fast_data/`) generates 3+1D hydrodynamic evolutions in the FNO4d training format, from a
MC-Glauber initial state, optionally carrying jet energy–momentum deposition as a hydro source
term. It is pure Python: **no C++ build and no X-SCAPE runtime are involved.**

The command-line front end, `workflow_fastdata/` (`generate.py`, the example configs
below, `explore_fastdata.ipynb`, `gubser_ladder.py`), was removed in the glacier-ml-fno
cleanup; it is in the tag `fno4d-final`. The library remains and runs from Python, with a
config file from that tag:

```python
from glacierfno.fast_data.config import load_config
from glacierfno.fast_data.driver import run

cfg = load_config('config_dAu.yaml', overrides=['run.nevents=10'])   # validated
run(cfg)                       # dry_run=True prints grid, tau axis and size, writes nothing
```

| | |
|---|---|
| Initial state | tilted 3D MC-Glauber (Bozek–Wyskieł), or a smooth profile, or a stored IC file |
| Evolution | structure-preserving finite-volume Milne hydro, ideal or Israel–Stewart |
| Jet source | a pure-Python port of X-SCAPE's `CausalLiquefier` |
| Output | `arr (nevents, 4, nx, ny, neta, ntau)` float32 + a `source/` group |
| Speed | ~1.4 s/event (conformal) or ~3.2 s/event (hotQCD) on MPS at 65×65×33×39 |

## What it produces

`arr` holds **the evolution with the source already in it** — there is no separate background
run. The source itself is stored alongside in `source/S`, so the two can be used together.

The four channels are `(energy_density, vx, vy, vz)`: energy density in GeV/fm³ and **Cartesian
lab three-velocities**, matching X-SCAPE's `FastRootBulkWriter`. (The `'vη'` label in
`glacierfno/model_eval.py` is a misnomer for `vz`.) The grid, τ axis and attributes of
`config_dAu.yaml` match `data/dAu_25ev_mb.h5` exactly, so generated events load in the same
`EvolutionArray` as the existing MUSIC data:

```python
from glacierfno.data.evolution_array import EvolutionArray
a = EvolutionArray(['data/dAu_25ev_mb.h5', 'out/fastdata_dAu.h5'])
```

They are **not the same physics**, though — see [Differences from the MUSIC data](#differences-from-the-music-data).

## The shipped systems

(The config files are in the tag `fno4d-final`, under `workflow_fastdata/`.)

| config | system | grid x tau | notes |
|---|---|---|---|
| `config.yaml` | d+Au | 32x32x16 x 30 | the fast default; runs out of the box |
| `config_dAu.yaml` | d+Au 200 GeV | 65x65x33 x 39 | matches `data/dAu_25ev_mb.h5` |
| `config_dAu_jet.yaml` | d+Au 200 GeV | 65x65x33 x 39 | + a back-to-back parton pair |
| `config_AuAu200.yaml` | Au+Au 200 GeV | 65x65x33 x 105 | lattice EoS, min-bias |
| `config_AuAu200_jet.yaml` | Au+Au 200 GeV | 65x65x33 x 105 | + a back-to-back parton pair |
| `config_AuAu200_central.yaml` | Au+Au 200 GeV, b = 0 | 65x65x33 x 105 | the no-jet reference leg |
| `config_AuAu200_central_jet.yaml` | Au+Au 200 GeV, b = 0 | 65x65x33 x 105 | + a jet crossing the fireball; the Mach-cone pair |
| `config_AuAu200_tune_0_10.yaml` | Au+Au 200 GeV, 0-10% | 65x65x33 x 145 | tuned to 3D MC-Glauber + MUSIC (τ₀ 0.5, `target_T` 0.418, η/s 0.08, ζ/s 0.12); the no-jet reference |
| `config_AuAu200_tune_0_10_jet.yaml` | Au+Au 200 GeV, 0-10% | 65x65x33 x 145 | + the same jet; the wake pair on the tuned medium |

The Au+Au defaults were measured rather than assumed:

- The **transverse grid is unchanged** at 65x65 and 0.3125 fm. Checked at b = 2, 7 and 11 fm: the
  energy density on the x/y boundary faces stays at the vacuum floor, so the fireball is
  contained even peripherally.
- **`target_T = 0.30`** puts a b = 2 fm event at `e = 44.7 GeV/fm^3` and `T = 0.385 GeV` at tau0 --
  the right ballpark for central Au+Au at 200 GeV.
- **`choose_ntau = 105`** (tau to 11 fm) because a central event freezes out at **tau = 9.5 fm**
  with the lattice EoS. With the conformal EoS the same event freezes out at 4.1 fm, so
  `config_AuAu200.yaml` defaults to `hotqcd_smash` and fetches MUSIC's table on first use.
- **`tau_delay = 2.0`** in the jet config -- the X-SCAPE default, which d+Au cannot use (it
  freezes out too early, see below) but Au+Au comfortably can.

Centrality, from 3462 sampled min-bias events (`b` ranges by Npart):

| centrality | b [fm] | &lt;Npart&gt; |
|---|---|---|
| 0-5% | 0.1 - 3.7 | 353 |
| 0-10% | 0.1 - 5.1 | 329 |
| 10-20% | 4.0 - 7.0 | 239 |
| 20-30% | 6.0 - 8.5 | 168 |
| 30-40% | 7.6 - 9.9 | 117 |
| 40-50% | 8.6 - 11.1 | 77 |

Set a bin with `initial_state.b: [4.0, 7.0]`. Note that `choose_ntau = 105` differs from the
39-frame d+Au files: one `EvolutionArray` over both would pad the d+Au events with zero frames,
but the difference is a physical one, not a formatting one, so do not mix them.

## Looking at what you generated

```python
from glacierfno.fast_data import viz
br = viz.EventBrowser("out/fastdata_AuAu200_jet.h5")
print(br.describe())
br.plot_slice(event=0, itau=25, ieta=16)   # x-y + flow, x-eta, and the tau history
br.plot_evolution(event=0)                 # a filmstrip to freeze-out + an eta-tau map
br.plot_initial_state(event=0)             # the 3D scatter mc_glauber_tilted_hd5.py draws
```

`workflow_fastdata/explore_fastdata.ipynb` (removed; tag `fno4d-final`) wired these to sliders for **event**, **eta slice** and
**tau frame**, plus a channel picker and a toggle between `arr` and `source/S`. Everything reads
one frame at a time, so a multi-GiB file opens instantly.

### Seeing the jet: subtract the background

A jet's wake is a few tenths of a GeV/fm^3 on a fireball that starts near 30, so **in raw `e` it
is invisible**. That, not the jet's energy, is the usual reason a Mach cone "isn't there". The
parton draw has its own RNG stream, so a run with the source on and one with it off at the same
`run.seed` share their initial conditions bit for bit and can be differenced:

```python
run(load_config('config_AuAu200_central.yaml'))
run(load_config('config_AuAu200_central_jet.yaml'))
```

```python
d = viz.DiffBrowser("out/fastdata_AuAu200_central_jet.h5",
                    "out/fastdata_AuAu200_central.h5")
d.ic_matches          # True -- the two runs really do share the initial state
d.plot_mach(0, itau=80)
d.front_angle(0, 80)  # the measured half-angle of the compression front, in degrees
```

Red is compression (the front), blue the depletion dragged behind it -- the diffusion wake.
Three things that are easy to get wrong when reading an angle off the picture, all measured on
the shipped central pair:

- **A Mach cone is asymptotic.** The front leaves the source round and only tightens onto the
  cone as the source outruns it: **90 deg at tau = 3 fm, 50 at 5, 39 at 6, 33 by 8.** A short
  jet never gets there.
- **`asin(c_s)` is a lower bound, not the answer.** It gives 23-24 deg on the cold late medium.
  The fireball is expanding, so the transverse flow at the front (0.10-0.17) adds to `c_s`, and
  the front was launched when the medium was hotter (`e` ~ 1.5-3 GeV/fm^3, `c_s` ~ 0.46-0.49).
  Together those give 35-41 deg against a measured 33-39. `plot_mach` draws both lines.
- **Once the last droplet fires the angle stops meaning anything.** The apex is pinned to the
  terminal deposit and the pattern opens back up (53 deg by freeze-out). `source_active()` says
  when that happened and the legend labels it.

`DiffBrowser.live()` is the **overlap** of the two runs, not the union: past the reference's
freeze-out its frames are zeroed and `jet - ref` degenerates into the jet run's own energy
density, which is not a wake. A jet extends the lifetime (10.28 fm against 9.88 on the shipped
pair), so that range is real and is excluded.

The colour scale ignores a disc of twice the droplet spread radius around the source. The cell
being deposited into runs an order of magnitude above the wake and would otherwise set the scale
and leave the cone a saturated blob.

### Colour scales

`plot_evolution` is **logarithmic by default**, spanning `dynamic_range` (1e3) below the peak and
sharing one scale across the filmstrip. A central Au+Au fireball cools from `e_max` = 31.6 to
0.25 GeV/fm^3, so the obvious alternative -- one linear scale pinned to the peak -- renders every
frame after the first two as black, and the eta-tau map as a bright sliver at early tau over an
empty field. Pass `log=False` to see that. `per_frame=True` rescales each panel to its own
maximum: most legible frame by frame, but the cooling is then not readable off the picture.

`plot_slice` is linear by default, since it draws one frame and scales to that frame, but its
`log` flag now applies to **both** heatmaps -- it used to reach only the x-y panel, leaving the
x-eta panel beside it on a different scale.

A log floor is always taken relative to the peak, never down to the data minimum: the minimum of
a hydro field is the vacuum floor at 1e-6 GeV/fm^3, and stretching the colour map over ten
decades to reach it leaves the fireball itself in the top sliver of the bar.

Flow arrows are hidden in cells below `quiver_floor` (1e-3) of the frame's peak energy density:
in a near-vacuum cell the Landau match is ill-conditioned and `|v|` runs to the solver's cap, so
those arrows describe the reconstruction rather than the fluid -- and they vastly outnumber the
real ones.

## Configuration

One YAML file, in the style of `workflow_torch/`. Every key is checked against the schema and an
unknown one raises by name; an override `a.b.c=value` likewise refuses a path that does not already
exist, so a typo fails instead of silently doing nothing.

```python
cfg = load_config('config_dAu.yaml',
                  overrides=['run.nevents=100', 'transport.mode=israel_stewart'])
run(cfg, dry_run=True)
```

`dry_run=True` resolves and validates everything, prints the derived grid, τ axis, step count and
file size, and writes nothing. `run` also takes `shard` (contiguous events, each shard a valid
file) and `resume`. (The removed `generate.py` exposed these as `--set`, `--dry-run`, `--shard I/N`,
`--resume`, `--device`, `--print-config`, `--no-source`, `--selftest`.)

### The jet source

Each parton becomes one droplet, which deposits its four-momentum at
`tau_parton + tau_delay` through the Green's function of causal (telegraph) diffusion.

`source.partons` is **either one mapping or a list of mappings**. Per key, a scalar is explicit
and a two-element list is a uniform range:

| written as | meaning |
|---|---|
| `x: 2.5` | explicit |
| `x: [-5.0, 5.0]` | uniform on `[lo, hi]` |
| `x: {uniform: [lo, hi]}`, `{normal: [mu, sigma]}`, `{choice: [...]}` | long forms |

Momentum is either Cartesian `E, px, py, pz` or massless polar `E, phi, rapidity` (which gives
`E² = p²` exactly). Extra keys: `n:` (multiplicity, each copy drawing its own randoms),
`back_to_back: true` (adds the recoil partner), `label:`.

```yaml
# one parton, fully explicit
partons: {x: 2.5, y: 0.0, eta: 0.0, tau: 0.6, E: 20.0, px: 20.0, py: 0.0, pz: 0.0}

# one parton, randomly embedded
partons:
  x: [-5.0, 5.0]
  y: [-5.0, 5.0]
  eta: [-2.0, 2.0]
  tau: auto
  E: [10.0, 30.0]
  phi: [0.0, 6.283185307179586]
  rapidity: [-1.0, 1.0]

# a list: one explicit trigger plus eight random soft depositors
partons:
  - {label: trigger, x: 0.0, y: 0.0, eta: 0.0, tau: 0.6,
     E: 30.0, phi: 0.0, rapidity: 0.0, back_to_back: true}
  - label: soft
    n: 8
    x: [-6.0, 6.0]
    y: [-6.0, 6.0]
    eta: [-2.5, 2.5]
    tau: auto
    E: [2.0, 8.0]
    phi: [0.0, 6.283185307179586]
    rapidity: {normal: [0.0, 1.2]}
```

#### Trajectories: a source that moves

**One parton is not one droplet.** In X-SCAPE, `LiquefierBase::add_hydro_sources`
(`LiquefierBase.cc:157`) makes one droplet per call carrying only the four-momentum *lost in that
call*, and it is called from `JetEnergyLoss::DoExecTime` (`JetEnergyLoss.cc:377`) **once per
parton per shower time step** -- `Eloss/deltaT = 0.1` fm (`jetscape_main.xml:290`) out to
`maxT = 20` fm. A single hard parton therefore deposits *tens* of droplets along its path. That
moving source is what radiates a Mach cone in X-SCAPE; a single droplet is a point explosion and
radiates a spherical blast wave instead.

The single-droplet model this port defaults to (`parton_to_droplet`) is X-SCAPE's **other** case:
`filter_partons` (`LiquefierBase.cc:92`) marks a parton whose local-rest-frame energy has dropped
below `e_threshold = 2.0` GeV as `drop_stat`, and the medium swallows it whole. Correct for a soft
parton being absorbed; wrong for a jet crossing the fireball, and it cannot make a cone.

A `trajectory:` block reconstructs the per-time-step loop: a parton produced at
`(x, y, eta, tau)` travelling at the speed of light along `(phi, rapidity)`, shedding one droplet
every `ds` of path. Set `ds: 0.1` to match X-SCAPE's `deltaT` exactly.

```yaml
partons:
  - label: quenched_jet
    trajectory:
      x: -4.0, y: 0.0, eta: 0.0, tau: 0.58     # production vertex, Milne
      phi: 0.0, rapidity: 0.0                  # direction of travel
      dEdx: 2.0                                # GeV per fm  (or `E:` = total, split evenly)
      ds: 0.25                                 # fm between deposits
      length: 8.0                              # fm of path  (or `n:` = number of deposits)
    back_to_back: true                         # the recoil leg from the same vertex
```

Exactly one of `dEdx`/`E` and exactly one of `n`/`length`; anything else is an error naming the
key. Each deposit carries the **lightlike** four-momentum `dE*(1, v)` it shed there -- the forward
momentum kick, not just energy, which is what drives the wake. Positions are the Milne image of a
straight lab path, so a trajectory at finite rapidity correctly sweeps in `eta` as well as `tau`.

Three ways this idealises what X-SCAPE does, worth knowing before comparing numbers:

| | X-SCAPE | `trajectory:` |
|---|---|---|
| loss per step | from MATTER/LBT/Martini, fluctuating | constant `dEdx` |
| deposit direction | `p_in - p_out`, so it carries the transverse recoil of the splitting | exactly lightlike along the parton's own direction |
| how many partons | the whole shower, recoils included -- a spray, not a line | one straight line per `trajectory:` (two with `back_to_back`) |

`tau: auto` samples the production time so the *deposit* lands inside the fireball lifetime, and
`source.placement_weight: energy_weighted` samples `(x, y, eta)` from the initial energy density
so the parton starts inside the medium. Both matter — see
the **`tau_delay` versus freeze-out** caveat below.

The parton draw uses a seed stream **independent** of the initial state, so editing the `source:`
block cannot perturb the backgrounds: a with-source and a without-source dataset stay matched
event for event and can be differenced.

### Equation of state

`eos.kind` is `conformal` (default), `hotqcd`, `hotqcd_smash` or `music_check`. One `dof` key
feeds both the numpy EoS used by the Glauber initial state and the torch EoS used by the solver,
so the entropy→energy conversion and the evolution cannot drift apart.

The hotQCD tables are MUSIC's own. Fetch them with either

```bash
bash python/glacierfno/fast_data/download_hotQCD.sh binary ./eos     # MUSIC's script, shipped verbatim
python -c "from glacierfno.fast_data.eos import download_hotqcd; download_hotqcd('./eos/hotQCD')"
```

or point `eos.path` at an existing MUSIC `EOS/hotQCD` directory. `eos.download: true` fetches on
demand; it is off by default so a generation run never reaches the network unasked. The resampled
tables are written into the output file's `eos/` group, in the same layout
`glauber.save_events` uses, so `glauber.load_eos(output.h5)` rebuilds the exact EoS without the
`.dat`.

## Output schema

```
arr                (N, 4, nx, ny, neta, ntau) float32, lzf, chunks (1,4,...)
ntau_freezeout     (N,) int32        tau_freezeout (N,) float32
source/
  S                (N, 4, nx, ny, neta, ntau) float32   the window-integrated source
  P_cart           (N, ntau, 4)      four-momentum injected per frame, GeV
  droplets         (M, 8)            (tau, x, y, eta, E, px, py, pz)
  offsets          (N+1,)            droplets of event i = data[offsets[i]:offsets[i+1]]
eos/               the EoS tables, readable by glauber.load_eos
diag/              per-event b, Npart, Ncoll, e_max, steps, v_max, wall time, seeds, source stats
```

Root attributes carry the full `_SCALAR_KEYS` set plus provenance (`generator`, `eos_desc`,
`transport_mode`, `source_model`, the liquefier parameters, the master seed and the resolved
config as JSON). `EvolutionArray.attrs` returns `dict(hf.attrs)`, so all of it is available to
the training side for free.

`source/S[...,t]` is the source added during the step that produced frame `t`, in **contravariant
Milne** components with the mostly-plus metric, already integrated over the record interval and
**not** divided by `dtau` or multiplied by the cell volume — the same units as the conserved state
`q = τT^{τν}`. `S[...,0]` is zero because frame 0 is the initial condition. The exact injected
four-momentum is in `source/P_cart`, taken from the source's own bookkeeping; reconstructing it
from `S` is only accurate to O(dτ), because `S` sums contributions formed on different τ surfaces.

### Freeze-out

`ntau_freezeout = 1 + (last frame with peak T ≥ T_fo) + 1`, and every channel from index
`ntau_freezeout - 1` onward is exactly zero. This reproduces the convention measured on all 25
events of `data/dAu_25ev_mb.h5`, where `ntau_freezeout == (non-zero frames) + 1` and
`tau_freezeout == tau_min + (ntau_freezeout-1)·dtau`. It matters because
`glacierfno/data/dataset.py:live_tau_lengths` derives each event's lifetime from channel 0 rather
than from the dataset, so a non-zero tail makes every window look alive.

An event that never cools below `T_fo` within the τ range keeps all its frames and is counted in
the end-of-run warning; the run summary always prints the `ntau_freezeout` distribution, because
a `T_fo` set too high collapses the training set and one set too low silently disables the
windowing logic.

## Differences from the MUSIC data

These backgrounds are **not** MUSIC. Recorded here and in the file's attributes so the two are
never mixed by accident:

- **No strings.** The MC-Glauber initial state is a parametrised profile; MUSIC's dAu runs also
  carry string sources that keep feeding the fireball.
- **Shorter lifetimes.** With the conformal EoS these events live 4–12 frames against MUSIC's
  15–36; with hotQCD, 12–21. The gap is dominated by the **equation of state**, not by the
  missing viscosity — worth knowing before blaming the transport.
- **Ideal by default.** Israel–Stewart shear is available and validated; bulk runs (with
  `transport.Pi_p_bounds`) but is not validated. What that means, with numbers, is the next section.
- **Normalisation is a choice.** `config_dAu.yaml` calibrates to `target_T = 0.20`, which
  reproduces MUSIC's peak energy density (per-event `e_max` mean 6.0 / median 5.7 GeV/fm³ against
  6.9 / 5.7). Change it and the energy scale moves.

## What is validated, and what it is for

The short version: **the ideal sector and the Israel–Stewart shear sector work and are safe to
generate data with; use them for testing and for variant datasets, not as a replacement for MUSIC
in production.** The value of that sentence is in exactly where "work" stops, so here is the
boundary drawn by measurement rather than by intent.

### Established

| sector | validated against | status |
|---|---|---|
| ideal | Gubser (L1 order 1.88 to n = 256), Bjorken, exact telescoping conservation | production-ready; every shipped config already uses it |
| IS shear, transverse | Marrochio et al. semi-analytic Gubser: `e`, `u`, `π` converge *together* at orders 1.3–1.6 **to n = 256, and no further** | correct for the equations it implements; convergent over the resolutions anyone runs, stalling past them |
| IS shear, longitudinal | Bjorken with shear | passes |
| vacuum handling (`u` cap, π regulator, π freeze) | production Au+Au at η/s = 0.005 … 0.16 | stable; lifetime monotonic in η/s; `\|π\|/(e+p)` = 0.19 in the hot fluid |

The Gubser numbers, shipped defaults, L1 relative inside |r| < 4 fm over τ = 1 → 2 fm
(`fv.test_gubser_viscous` gates all three at 32/64; the full ladder is in its docstring):

| n | dx [fm] | e | u^x | π^xx |
|---|---|---|---|---|
| 64 | 0.250 | 7.99e-2 | 7.52e-2 | 3.57e-1 |
| 128 | 0.125 | 2.70e-2 | 2.12e-2 | 1.28e-1 |
| 256 | 0.062 | 9.03e-3 | 7.44e-3 | 5.26e-2 |
| 512 | 0.031 | 4.16e-3 | 4.35e-3 | 4.02e-2 |
| order 128 → 256 | | 1.58 | 1.51 | 1.28 |
| **order 256 → 512** | | **1.12** | **0.77** | **0.39** |

The 512 row is new, and it is the honest one. Read only to 256 this table says "π converges at
~1.3". It does not — π is stalling at 4.0e-2 and dragging `e` and `u` down with it.

**The substep is not what is left.** Holding the grid at n = 128 and refining only Δτ:

| Δτ | substeps | e | u^x | π^xx |
|---|---|---|---|---|
| 0.05 (= the CFL step here) | 20 | 2.696e-2 | 2.116e-2 | 1.282e-1 |
| 0.02 | 50 | 2.504e-2 | 1.986e-2 | 1.215e-1 |
| 0.01 | 100 | 2.462e-2 | 1.932e-2 | 1.251e-1 |
| 0.005 | 200 | 2.446e-2 | 1.904e-2 | 1.276e-1 |
| 0.002 | 500 | 2.437e-2 | 1.887e-2 | 1.296e-1 |

`e` and `u^x` fall onto a spatial floor ~10 % below their CFL values. **π moves by 6 % over a 25×
range of Δτ, non-monotonically, and settles near 1.3e-1** — so at this resolution π's error is
spatial, and the time integration is not what limits it. A 1/Δτ noise term from `∂_τu` (a
difference of Newton-recovered velocities *divided by the step*) would show up here as π
diverging as Δτ → 0. It does not, in float64. That mechanism is real, but it needs the ~1e-9 fm/c
residual step `evolve_event` used to leave behind — an amplification of 1e7, not of 25 — which is
the crash in `RESULTS_fv_vs_music.md`, now fixed.

**Where the stall is**, by elimination — four controls, each a separate run:

| control | result | rules out |
|---|---|---|
| Δτ = 0.0125 held for *every* n, so the ladder refines only dx | orders still collapse: **0.98 / 0.68 / 0.37** at 256 → 512 | the time step entirely — the stall is spatial |
| vacuum guards off (`pi_rho_max = pi_e_min = None`) | **bit-identical** at n = 128, 256, 512 | the π regulator and the velocity-cap freeze |
| ideal sector, same box / mask / τ window / CFL | orders 1.27 → 1.27 → **1.74** (`e`), 1.86 → 1.85 → **1.82** (`u^x`) | the box, the transverse boundary, the η direction, the reference, the recovery, the ideal flux |
| `pi_advection: upwind` | π orders **0.87 then 0.55** — stalls too, and worse | the advection stencil as the cause |
| mask tightened to \|r\| < 1 fm | π orders **1.71 then 1.64** through 512 | the core |

And a fifth control asks whether it is the *measurement*: `π^xx` and `u^x` both change sign
across the transverse plane, so an L1 error whose reference nearly cancels is suspect. Measured
instead on `Σ|π^{ab}|` over all ten components and on the transverse speed — neither of which
has a node — the 256 → 512 orders are **e 1.12, |u_T| 0.72, Σ|π| 0.16**: worse, not better.
**The stall is real.**

Per annulus, node-free metric, 256 → 512:

| r [fm] | order | share of the total \|π\| error |
|---|---|---|
| 0.0–1.5 | 2.75 / 1.54 / 0.97 | 3.1 % |
| **1.5–2.0** | **−0.30** | **32.7 %** |
| **2.0–2.5** | **0.10** | **47.1 %** |
| 2.5–4.0 | 1.38 / 0.65 / −1.38 | 17.0 % |

80 % of the error is in 1.5 < r < 2.5 fm, and over the *previous* refinement that same annulus
converged at 1.52. An absolute error that **grows** when the grid is refined is not a truncation
error — something switches on between those two resolutions.

**It is `minmod_slope`.** Reconstructing with `zero_slope` instead — no limiter, and only
first-order accurate — changes π's 256 → 512 order from 0.16 to **1.46**, at a *lower* absolute
error than minmod reaches (3.56e-2 vs 3.86e-2). A first-order scheme beating a second-order one
at fine resolution is what a floor looks like, and per annulus it is exactly the two stalling
rings that recover: 1.5–2.0 fm goes −0.19 → **1.34**, 2.0–2.5 fm goes 0.05 → **3.11**. Nothing
else moves it: a 150× more accurate (4th-order) `∂_i u` stencil gives order 0.17, and doubling
the box at fixed dx is bit-identical.

Minmod returns zero wherever the one-sided differences disagree in sign — at every local
extremum — so the reconstruction drops to first order on cells whose position moves as the grid
refines. **The ideal sector only integrates that field; the shear sector differentiates it**,
since `σ^{μν}` is built from `∂_μ u`. That is why the ideal ladder is untouched, and why a better
gradient stencil does not help.

None of this changes what the solver produces today: it appears at dx = 0.031 fm, and the shipped
configs run at 0.3125 fm, where minmod is comfortably the right choice and `zero_slope` would be
far worse (`e` 6.75e-2 against 9.03e-3 at n = 256). It is a ceiling on refinement, not a defect.
`PLAN_fv_vs_music_next.md` §B1 has the options.

All of this is `workflow_fastdata/gubser_ladder.py` (removed; tag `fno4d-final`), which exists so
the tables above can be re-measured rather than believed — `--no-guards`, `--ideal`, `--rmask`, `--pi-advection`,
`--metric`, `--r-bins` and `--dtau-max` are the switches that produced them.

### Not established — and why this is not MUSIC

- **Bulk viscosity runs, but it is not validated.** Π ≡ 0 at the default `zeta_over_s = 0`.
  The first nonzero use was 0–10% Au+Au (the tune in `config_AuAu200_tune_0_10*`, ζ/s = 0.12).
  Without a bound on Π/p, it diverges at τ = 5–6 fm/c, while the fireball is still hot:
  - within a couple of events at ζ/s = 0.04;
  - about 1 event in 30 at 0.12.

  The mechanism: a corona cell frozen below `pi_e_min` keeps its Π while its p falls, so Π/p runs
  to −6 and p + Π < 0. The `pi_rho_max·(e+p)` bound does not catch it, because near T_c
  e + p is 4–7·p. `transport.Pi_p_bounds` (default [−0.9, 0.3], the range the primitive recovery
  is validated for) now holds Π/p after every step.

  **It is a regulator, not only a guard.** At ζ/s = 0.12 the early near-T_c bulk overshoots it
  (unbounded Π/p down to −1.1 for τ < 3 fm/c). The bound trims 20–30% of the cells at
  e = 0.24–1 GeV/fm³ and 2% above that; later it acts almost only on the corona. The effect on
  the medium is small: at η = 0, removing it changes the total energy by +0.1% and the
  e-weighted ⟨v_T⟩ by +0.04%. It is inert at ζ = 0, bit for bit. Bulk still has no analytic
  benchmark, as shear has with Gubser.
- **The second-order couplings `tau_pipi`, `phi_7`, `lambda_piPi`, `lambda_Pipi` are omitted.**
  The Gubser comparison is like for like only because the reference omits them too. MUSIC can
  include them.
- **Non-conformal viscous evolution has no analytic benchmark.** The hotQCD-EoS Israel–Stewart
  runs are *stable and physically sensible*, not *validated* — Gubser requires conformality. That
  is true of every code, but MUSIC has years of comparisons to data standing in for it, and this
  solver has none.
- **π converges at ~1.3–1.5 only to n = 256; past that it stalls.** What is left is the lagged
  backward difference for ∂_τu — which MUSIC shares, so it is not a disadvantage against MUSIC,
  but it is not a strength, and it is now measured rather than asserted (table above). At the
  0.3125 fm of the shipped configs this is far from binding; it binds on a convergence study.
- **It is an evolution generator, not an event pipeline.** No freeze-out surface, no Cooper–Frye,
  no baryon diffusion, and no η-dependent viscous benchmark beyond Bjorken.
- **Relative accuracy against MUSIC at production resolution is unmeasured.** The two have not
  been run on an identical setup.

### The one test that would close the gap

If Israel–Stewart data from here is ever used for something that matters, run one identical Au+Au
event through both codes — same initial condition, same EoS, same η/s, MUSIC with
`include_second_order_terms = 0` — and compare the evolutions. The pieces exist: MUSIC's source
is the reference this solver was checked against, and `convert.py` already reads
`HydroinfoMUSIC`'s format.

## Caveats worth knowing before you trust a number

**Forward droplets.** The kernel diffuses at rest in the *lab* frame, so a droplet at large
`|eta_d|` deposits over a short lab interval while `dz = tau cosh(eta) deta` is huge there — the
entire causal support can be a fraction of a cell. Sampling the kernel at cell centres, which is
what the C++ does on MUSIC's much finer grid, then does not merely lose accuracy but loses the
deposit. Measured on the production grid (τ_d = 1, deposit at τ = 3):

| `eta_d` | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| point sampling (`mode: xscape`) | 1.000 | 1.009 | **2.561** | **0.000** | **0.000** |
| `mode: conservative` | 1.000 | 1.000 | 0.994 | 1.000 | 1.169 |

Conservative mode clips each cell's quadrature to the causal support before placing nodes, picks
the node count from the physical spacing needed to resolve the wave front, and falls back to a
trilinear scatter when the whole support fits in one cell. **Conservation, though, comes from
none of that**: it comes from one scalar renormalisation per droplet, which multiplies all four
components at once and so makes the Cartesian four-momentum exact (measured 1.7e-13 over random
droplets including `|eta_d|` up to 4.6 and negative energies) however badly the shape is resolved.
The residual shape error is stored as `n_raw` and flagged `UNDER_RESOLVED` / `SHELL_DOMINATED`.

**`tau_delay` versus freeze-out.** d+Au freezes out at 1.98–4.08 fm while the X-SCAPE default
`tau_delay` is 2.0 fm. With that default, a deposit inside the fireball would need a parton
produced at negative proper time, and `tau: auto` reports the conflict rather than clipping it.
`config_dAu_jet.yaml` therefore ships `tau_delay: 1.0`.

**Evolving past freeze-out.** A fireball taken far beyond freeze-out is essentially vacuum on the
grid, and the scheme is not stable there: a central Au+Au event freezes out at tau = 9.5 fm and
diverges around tau = 9 if it is made to keep going *(measured with the conformal EoS, which
freezes out at 4.1 fm)*. Since those frames are zeroed anyway, `output.stop_at_freezeout` (on by
default) ends the loop once the fireball is cold everywhere and every droplet has fired. This is
the most common cause of a divergence, and turning the switch off is rarely what you want.

**Vacuum deposits.** Separately, a hard parton dropped into a nearly empty cell has no subluminal
Landau solution: the energy–momentum tensor goes spacelike. Use `placement_weight:
energy_weighted`, lower the parton energy, or refine the grid.

In either case the generator stops with a diagnosis naming the likely cause rather than writing
NaN, because such a file would load, train, and poison a model without announcing itself.

**The velocity cap at large |η|.** A fluid at rest in the lab has Milne speed `tanh(eta)`, which
exceeds the solver's `V_CAP = 0.9999` beyond `|eta| ≈ 4.6`. The FNO grid runs to `|eta| = 5`, so
its outermost cells sit inside that regime — which is where large velocities in dilute edge cells
come from.

**η truncation.** The scheme telescopes the Milne per-component sums exactly but conserves
*Cartesian* energy only to truncation order — 2.5% at `deta = 0.3`, about ten times smaller at
half that. All exact-conservation claims here are about the deposit and the Milne sums.

**Boundaries** are replicate/outflow only.

## Provenance and layout

```
python/glacierfno/fast_data/
    fv.py          the FV solver          (promoted from addition_drafts/FastData/)
    glauber.py     MC-Glauber + EoS readers
    gubser.py      analytic benchmark, an independent check of the writer
    eos.py  config.py  partons.py  evolve.py  convert.py  writer.py  driver.py
    liquefier/     params, kernel, droplets, deposit, source
workflow_fastdata/ generate.py + the example configs   (removed; tag fno4d-final)
tests/test_fast_data_*.py
```

The three files under `addition_drafts/FastData/` are the **frozen record** of what was
originally validated; the copies in `python/glacierfno/fast_data/` are the live code and will drift from
them. Each promoted file keeps its own self-test suite, which `tests/test_fast_data_selftests.py`
runs, so a physics regression is caught by physics rather than by a diff.

Two bugs were fixed while promoting: `TabulatedEoS` pinned its tables to float64 and moved them
to the caller's device on every call, which made the hotQCD EoS unusable on MPS and pathologically
slow on CUDA; and `gubser.py` hardcoded `/mnt/project` and `/tmp`, so its HDF5 round-trip silently
took the ImportError fallback.

## Testing

```bash
python -m pytest tests/test_fast_data_*.py -v     # ~30 s, no data files, no network
FAST_DATA_FULL_SELFTEST=1 python -m pytest tests/test_fast_data_selftests.py
python -m glacierfno.fast_data.fv --selftest      # the solver's own ten physics gates
```

The kernel is validated against X-SCAPE's own unit tests
(`examples/unittests/causal_liquifier.cc`): the `TEST_CONSERVATION` radial integral comes out to
0.6% against its 5% tolerance, `TEST_CAUSALITY` gives exact zeros at the front, and the port
agrees with a literal evaluation of the C++ expression to 4e-14.

See `PLAN_fast_data.md` for the design and the measurements behind these choices.
