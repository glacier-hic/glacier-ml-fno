# FNO4d `fast_data` — standalone hydro generator with an X-SCAPE jet-source port

Status: plan approved 2026-09-19; implementation on branch `fast_data`.
Related: `PLAN_jet_source_xscape.md` (the MUSIC-based route this replaces for fast data),
`PLAN_jet_source.md` (the surrogate design this feeds).

Branch: `fast_data` off `main` in `/Users/du8478/FNO4d`.

## Context

FNO4d trains on HDF5 files whose payload is `arr (nevents, 4, nx, ny, neta, ntau)` float32 —
channels `(energy_density, vx, vy, vz)`, **Cartesian lab 3-velocities**. Those files exist only as
output of the full X-SCAPE/MUSIC C++ stack dumped through `FastRootBulkWriter`. That is slow, needs
a GPU build, and contains no jets.

`PLAN_jet_source_xscape.md` designs a jet-source channel for the surrogate, but routes it through
MUSIC and a large amount of C++ (a composite hydro source in music4gpu, new PyJetscape bindings,
paired two-instance events). Its own "Variant" section already concedes the pure-Python path is
viable.

Meanwhile `docs/addition_drafts/FastData/` holds three unwired drafts covering the same ground in Python.
I ran their self-tests in `fno_env` while planning — **both relevant drafts pass fully, as-is**:

- `structure_preserving_hydro_fv.py` — 10/10 (`telescoping 3.3e-16`, `Bjorken 3.8e-7`,
  `jet kick bookkeeping 7.6e-14`, `wake(2E)/wake(E) = 1.997`).
- `mc_glauber_tilted_hd5.py` — Glauber, both EoS paths, tilt, IC write/reload/regenerate all clean.
- `gubser_benchmark.py` — already writes the exact FNO4d `arr` schema; it is the writer template.

This plan wires those three into one YAML-driven generator and adds a from-scratch Python port of
X-SCAPE's `CausalLiquefier`, so jet source terms can be injected with **no X-SCAPE runtime
dependency**. Outcome: one YAML file in, training-ready HDF5 out, carrying the hydro evolution and
the source channel together.

## Decisions (settled with the user)

| | |
|---|---|
| Output | **Single evolution + source.** `arr` holds the evolution *with* the source in it, plus a `source/` group. No paired background/jet run. |
| Layout | `workflow_fastdata/` (CLI + yamls, mirroring `workflow_torch/`) + `loc_libs/fast_data/` (library). |
| EoS | Conformal default; hotQCD optional, with the MUSIC download script shipped. |
| Source model | The `CausalLiquefier` port only. The draft's continuous `JetSource` stays unexposed. |
| Grid | Match the dAu training files exactly, so generated events concatenate with `data/dAu_25ev_mb.h5`. |
| Transport | Ideal by default; Israel–Stewart opt-in. |
| Initial state | Inline, with an optional IC cache file. |

## Measured during planning (these settle the open questions)

| Question | Measurement |
|---|---|
| Wall time at the real 65×65×33 grid | CPU float64 **449 ms/step**; adaptive CFL τ 0.58→4.1 ≈ **~15–22 s/event** |
| MPS backend | float32 **28.9 ms/step** → **~1 s/event**, a 14× speedup. 25 events in well under a minute. |
| Is float32 safe? | After a full τ 0.58→3.58 evolution, float32 vs float64 on the conserved state `q`: **max rel err 9.1e-7**, no NaN. `arr` is stored float32 anyway, so **yes**. |
| Is the scaled-Bessel reformulation exact? | `ive(n,x)·exp(x−γt)` vs the C++ `iv(n,x)·exp(−γt)`: **max rel diff 7.9e-16**, and `exp(x−γt) ≤ 1` always, so it cannot overflow where the C++ can. |
| Does the ported kernel actually reproduce X-SCAPE? | I wrote a throwaway numpy `kernel_rho` from the formulas below and ran the C++ `TEST_CONSERVATION` gate verbatim (`dr=dt=0.005`, midpoint from `r=0.5·dr`, `t ∈ [0.3,3.0)`): **worst \|∫4πr²ρ dr − 1\| = 0.0058** against the C++ gate of 0.05 — ~10× inside it. `TEST_CAUSALITY` gives exactly 0.0 at `r = c·τ_delay·{1,2,3,4}`, and the `r→0` / `c·t ≤ width_delta` hazard stays finite with the guards. **The port is proven, not assumed.** |

MPS cannot do float64, so `device: mps` implies `dtype: float32` — which the measurement shows is
fine. That is the recommended production setting.

### Device portability — one real bug, found by testing

I ran the solver on MPS across every configuration the config exposes:

| Configuration | MPS | Note |
|---|---|---|
| Conformal EoS, ideal | **works** | 28.9 ms/step at 65×65×33 |
| Conformal EoS, Israel–Stewart | **works** | full `rollout` finite |
| **hotQCD `TabulatedEoS`, any mode** | **BROKEN** | `TypeError: Cannot convert a MPS Tensor to float64` |

Cause: `TabulatedEoS.__init__` pins its tables to `torch.float64`
([fv:139-142](../addition_drafts/FastData/structure_preserving_hydro_fv.py#L139-L142)) and `_interp`
does `self.loge.to(e.device)` **on every call**
([fv:149-151](../addition_drafts/FastData/structure_preserving_hydro_fv.py#L149-L151)). Moving a
float64 tensor to MPS raises; on CUDA it would *work* but perform four host→device copies of the
tables per EoS call — and `primitive_recovery` calls the EoS inside a 20-iteration Newton loop, so
that would dominate CUDA runtime.

An audit of the rest of the solver for `torch.tensor(`, `.cpu()`, `.numpy()`, hardcoded devices and
`float64` found **nothing else**: every tensor creation threads `dtype=`/`device=` from an existing
tensor (`like`, `grid`, `e`), and all `.item()` calls are in self-tests, not the hot loop. So
`TabulatedEoS` is the sole obstacle, and the solver is otherwise backend-agnostic by construction.

**Fix (a required P1 edit):** materialize the tables **once** on the target device/dtype in
`__init__`, and drop the per-call `.to()`:

```python
class TabulatedEoS:
    def __init__(self, e_tab, p_tab, T_tab, device=None, dtype=torch.float64):
        e64 = torch.as_tensor(e_tab, dtype=torch.float64)      # build in float64 on CPU
        p64 = torch.as_tensor(p_tab, dtype=torch.float64)
        cs2 = torch.gradient(p64, spacing=(e64,))[0].clamp(1e-4, 0.999)
        k = dict(device=device, dtype=dtype)
        self.loge, self.p_tab = torch.log(e64).to(**k), p64.to(**k)
        self.T_tab = torch.as_tensor(T_tab, dtype=torch.float64).to(**k)
        self.cs2_tab = cs2.to(**k)
    # _interp then indexes self.* directly, with no .to(e.device)
```

`glauber.to_fv_eos(eos, fv)` gains matching `device`/`dtype` arguments, and `resolve_eos` passes the
run's device and dtype through. **Prototyped and verified during planning:** with the fix, a full
viscous `rollout` with the real hotQCD table runs on MPS, and float32-on-MPS agrees with
float64-on-CPU to **1.0e-6 (p), 2.9e-7 (T), 2.3e-6 (cs²)** over `e ∈ [1e-3, 1e2]` GeV/fm³.

**CUDA is untested here** — this machine is Apple Silicon, so there is no CUDA device to run on. The
code is device-agnostic by the audit above and the same fix removes the only performance trap, but
the plan treats "CUDA verified" as an open item: the first CUDA run should re-run
`tests/test_fast_data_device.py` (below) on that box. `device: cuda` needs no other code path, and
float64 is available there, so `dtype` stays free.

---

## Verified conventions the code must honour

Checked against the real files and the C++. Getting any wrong produces data that loads but trains on
garbage.

**Channels.** `(energy_density, vx, vy, vz)` — Cartesian **lab** 3-velocities, not Milne
(`FastRootBulkWriter.cc:146-148`, `music4gpu/src/HydroinfoMUSIC.cpp:316-329`):

```
utau = sqrt(1 + ux^2 + uy^2 + ueta_orthonormal^2)
uz   = utau*sinh(eta) + ueta_orthonormal*cosh(eta)
ut   = utau*cosh(eta) + ueta_orthonormal*sinh(eta)
vx, vy, vz = ux/ut, uy/ut, uz/ut
```

The FV solver's `primitive_recovery` returns **contravariant** `u_eta` (u^η, 1/fm), so
`ueta_orthonormal = tau * u^eta`. The `'vη'` label at [model_eval.py:139](../../loc_libs/model_eval.py#L139)
is a misnomer for `vz`.

**Freeze-out indexing** (measured on all 25 events of `data/dAu_25ev_mb.h5`):
`tau_freezeout == tau_min + (ntau_freezeout - 1)*dtau` exactly, and
`ntau_freezeout == (non-zero frames) + 1`. Frames `[0, ntau_freezeout-1)` hold data;
`[ntau_freezeout-1, choose_ntau)` are **exactly zero**. This matters because
[live_tau_lengths](../../loc_libs/data/dataset.py#L173) derives each event's lifetime from
`abs(ev[0]).max(axis=(0,1,2)) > 0`, not from the dataset.

**HDF5 contract.** `arr` float32, `chunks=(1,4,nx,ny,neta,ntau)`, `compression='lzf'`.
`attrs['nevents']` **must** equal `arr.shape[0]` — [read_3d_hdf5.py:417](../../loc_libs/read_3d_hdf5.py#L417)
trusts the attribute while [MultiH5Array](../../loc_libs/read_3d_hdf5.py#L235) trusts the shape. Required
attrs are `_SCALAR_KEYS` ([read_3d_hdf5.py:41-46](../../loc_libs/read_3d_hdf5.py#L41-L46)) plus
`choose_ntau` and `nevents`. Multi-file consistency is checked only on
`('nFeatures','nx','ny','neta','choose_ntau')`. Extra root attributes ride along free —
`read_3d_data_hdf5` returns `dict(hf.attrs)`.

**FV source hook** ([structure_preserving_hydro_fv.py:623-625](../addition_drafts/FastData/structure_preserving_hydro_fv.py#L623-L625)):

```python
q_new, prim_old = ideal_step(q, pi, Pi, tau, dtau, grid, eos, slope_fn, speed)
if source is not None:
    q_new = q_new + source.step(tau, dtau, grid, prim_old)
```

A source is any object with `.step(tau, dtau, grid, prim) -> Δq (B,4,X,Y,Z)` in the units of
`q = τ·T^{τν}` **contravariant Milne**, plus `.last_dq`, which
[rollout](../addition_drafts/FastData/structure_preserving_hydro_fv.py#L651-L652) accumulates between
records.

**Liquefier basis mismatch — the single most important correctness point.** The C++ returns `jmu`
with the η component in the **orthonormal** Milne tetrad (`get_peta = pz·cosh η − E·sinh η`, no τ),
while FV `q` is **contravariant**. The conversion divides the η component by τ.

---

## Plan

### P0 — branch, save this plan, skeleton

Create branch `fast_data` off `main`, then **save this plan into the repo as `PLAN_fast_data.md`**
(the repo already keeps `PLAN_jet_source_xscape.md`, `PLAN_iterative_rollout.md`,
`PLAN_OmegaConf.md` etc. at the root) and commit it as the first commit on the branch, so the
design — including the measured numbers and the device-portability finding — is versioned alongside
the code it describes. Add a `docs/` stub + mkdocs nav entry for it in the P8 docs commit.

Then add `loc_libs/fast_data/` and `workflow_fastdata/`, plus a line in the
[loc_libs/__init__.py](../../loc_libs/__init__.py) module index. No packaging edit is needed —
`loc_libs/pyproject.toml` has `where=[".."]`, `include=["loc_libs*"]`, so a new subpackage is picked
up automatically. Add `scipy>=1.10` to its `dependencies`; **do not** add `torch` (it is
env-provided, and `loc_libs` has pure-numpy consumers). Add `eos/` to `.gitignore` (3.2 MB tables);
`workflow*/*/` is already ignored, so run outputs are covered.

`loc_libs/fast_data/__init__.py` uses a **PEP 562 `__getattr__`** so that `import fast_data` does not
drag in torch — eager numpy exports (`config`, `eos`, `partons`, `writer`, `glauber`), lazy torch
ones (`fv`, `evolve`, `convert`, `source`, `liquefier`). This follows the repo's existing convention
for heavy optional deps (`zarr` at [sources.py:366](../../loc_libs/data/sources.py#L366)).

### P1 — promote the drafts

Copy into `loc_libs/fast_data/`; do not import from `docs/addition_drafts/`. That directory has no
package anywhere, is wired into mkdocs as "Experimental Drafts", and `gubser_benchmark.py` carries a
hardcoded `sys.path.insert(0,'/mnt/project')` (:498) and `/tmp/_gubser_selftest.h5` (:495) that must
be fixed — and editing a draft in place destroys it as a frozen provenance record.

| New file | From | Edit |
|---|---|---|
| `fv.py` | `structure_preserving_hydro_fv.py` | **(a)** `TabulatedEoS(..., device=None, dtype=torch.float64)` materialising its tables once — the device-portability fix above, without which hotQCD cannot run on MPS at all and is pathologically slow on CUDA. **(b)** `__main__` → a real `argparse main(argv=None)`, with `--device` so the self-tests can run on any backend. Nothing else. |
| `glauber.py` | `mc_glauber_tilted_hd5.py` | **(a)** `to_fv_eos(eos, fv, device=None, dtype=None)` forwarding to the fixed `TabulatedEoS`. **(b)** `make_event(..., return_event=False)` optionally also returns the `glauber_event` dict (its `"coll"` positions enable N_coll-weighted parton placement). |
| `gubser.py` | `gubser_benchmark.py` | delegate `write_hdf5` to `writer.write_fno_h5`; fix both portability bugs; `selftest(tmpdir=None)`. |
| `eos.py` | new | thin re-export + resolution + download |
| `download_hotQCD.sh` | verbatim + optional `$2` destination | |

Divergence from the drafts is accepted deliberately and stated in the README: the promoted copies are
live code, the drafts are frozen provenance. It is managed by keeping each draft's own self-test
suite in the copy and running it from `tests/`.

**Gate P1:** `python -m loc_libs.fast_data.fv --selftest` prints 10 × PASS on **cpu and mps**; the
Glauber self-test round-trips; `import fast_data` does not import torch;
`test_fast_data_device.py` passes for both EoS kinds on every available backend.

### P2 — the CausalLiquefier port (`loc_libs/fast_data/liquefier/`)

Pure numpy + torch reimplementation. No GSL, no X-SCAPE.

| File | Contents |
|---|---|
| `params.py` | `LiquefierParams(dtau, tau_delay=2.0, time_relax=0.1, d_diff=0.08, width_delta=0.1)`, derived `c_diff = sqrt(d_diff/time_relax)`, `gamma_relax = 0.5/time_relax`, `to_attrs()`. Defaults from `jetscape_main.xml:426-435`. |
| `kernel.py` | `rho_smooth`, `j_smooth`, `rho_delta`, `j_delta`, `kernel_rho`, `kernel_j` |
| `droplets.py` | `(M,8) = (tau,x,y,eta,E,px,py,pz)` float64, parton→droplet, placement, validation |
| `deposit.py` | grid deposition and normalization |
| `source.py` | `CausalLiquefierSource`, duck-typed to the FV hook |
| `diagnostics.py` | per-droplet norms, `in_grid_fraction`, conservation report |

**Kernel formulas** (`CausalLiquefier.cc:147-212`), with `u = sqrt(c²t² − r²)`, `x = γu/c`:

```
dumping(t) = exp(-gamma*t) / (4*pi)
rho_smooth = (gamma^2/c) * [ I1(x)/(c*u) + I2(x)*t/u^2 ]   if r < c*t else 0
j_smooth   = (gamma^2/c) * [ I2(x)*r/u^2 ]                 if r < c*t else 0
rho_delta  = (1 + gamma*t + (gamma*t)^2/2) / (r_w * r^2)   on [c*t - r_w, c*t), else 0
             with r_w = min(width_delta, c*t)
j_delta    = c_diff * rho_delta
```

Three hazards the C++ leaves unguarded:

1. It uses **unscaled** `gsl_sf_bessel_I1/In`, which overflow. Since `u ≤ c·t` implies `x ≤ γt`,
   the product `exp(x − γt) ≤ 1` is always bounded, so compute with scipy's scaled `ive(n,x)` as
   `ive(n,x)·exp(x − γ·t)`. **Verified numerically during planning: identical to 7.9e-16, and it
   cannot overflow where the C++ can.**
2. `u → 0` at the light front makes `I1(x)/(c·u)` and `I2(x)·t/u²` look singular; the limits are
   finite (`I1 ~ x/2`, `I2 ~ x²/8`). Use the series below a threshold on `x`.
3. `rho_delta` has an **unguarded `1/r²`**, and when `c·t ≤ width_delta` the clamp makes the shell
   fill the whole ball, so `r → 0` gives `inf`. Guard it and record the clipped weight.

**numpy is the reference; torch mirrors it.** torch has no `iv`; use `torch.special.i0e`/`i1e` with
`I2(x) = I0(x) − (2/x)·I1(x)`, which loses precision at small `x` — hence the series fallback there.
One parametrized test asserts numpy/torch agreement.

**The per-droplet source** (`CausalLiquefier.cc:104-145`): the droplet converts to Cartesian
(`t_d = τ_d cosh η_d`, `z_d = τ_d sinh η_d`) and sits **at rest in the lab**. The half-open window
`τ − dτ/2 ≤ τ_d + tau_delay < τ + dτ/2` is the *only* "when" test. An outer causality cut
(`LiquefierBase.cc:30-48`) is applied first:
`ds² = τ² + τ_d² − 2ττ_d cosh(η−η_d) − Δx² − Δy² ≥ 0` and `τ ≥ τ_d`, using `τ_d` **not**
`τ_d + tau_delay`.

**The deposition problem — the core design decision.** The δ-shell is `width_delta = 0.1` fm,
**three times thinner than a 0.3125 fm cell**. Point-sampling at cell centres — what the C++ does on
MUSIC's much finer grid — loses most of the deposited momentum here. Two modes:

- `mode="conservative"` (**default**): sub-cell Gauss quadrature over a support box derived from the
  causal radius `c·Δt`, refined only where the δ-shell contributes; then a **single scalar
  renormalization per droplet** so `Σ τ·dV·K_τ = 1` over an extended lattice. One scalar fixes all
  four components at once, so Cartesian `ΔP` equals the droplet's `(E,px,py,pz)` to machine
  precision. The fraction of that norm landing inside the actual grid is reported as
  `in_grid_fraction` — never silently absorbed.
- `mode="xscape"`: bare point-sampling with an optional `emulate_float32` flag
  (`Jetscape::real` is `float`), for regression against the C++ only.

**The Δq formula**, once and unambiguously. FV `q` has units GeV/fm² (ν = τ,x,y) and GeV/fm³
(ν = η); the liquefier's `jmu` is GeV/fm⁴. The solver is already in GeV, so there is **no ħc
division** (MUSIC divides by `hbarC = 0.197327053` only to reach its own fm⁻⁵ units):

```
Δq^ν = τ · j^ν · dτ_step            for ν = τ, x, y      [fm · GeV/fm^4 · fm = GeV/fm^2 ✓]
Δq^η = τ · j^η_orthonormal · dτ_step / τ = j^η_orth · dτ_step   [GeV/fm^3 ✓]
```

The `1/τ` on the η component is the orthonormal→contravariant conversion. The conservation identity
`conservative` mode enforces is

```
Σ_cells  τ · dx · dy · dη · K_τ(cell)  =  1        per droplet
```

which is exactly the measure the C++ unit test `TEST_GRID_TAU_ETA_CONSERVATION` uses
(`dvolume = tau*dx*dy*deta`, inverse boost by cosh/sinh with no τ factor).

**Step-size independence, and the `xscape` exception.** The C++ assumes a *fixed* `dtau` used both
for the window half-width and for the `1/dtau` normalization; `rollout` takes an adaptive CFL step.
The rule: **a droplet fires in the unique step whose half-open `[τ, τ+dτ_step)` contains
`τ_dep = τ_d + tau_delay`, with `1/dtau` replaced by `1/dτ_step`.** That factor cancels against the
`·dτ_step` in Δq, so the deposited four-momentum is exactly independent of the step size — which is
what lets the conservation gate pass under adaptive stepping. Because the steps tile `[τ₀, τ_end)`
and the window is half-open, every `τ_dep` fires exactly once: no double-fire, no miss.

The kernel is evaluated at **`τ_eval = τ_dep`** rather than at a hydro node, which also makes the
deposit *shape* step-grid independent. `params.dtau` therefore only documents the X-SCAPE setting.
**`mode="xscape"` is the exception**: it snaps `τ_eval` to the hydro node as the C++ does, and so it
*requires* a fixed step (`time.hydro_dtau == params.dtau`), enforced at config time with a runtime
assertion in the stepping loop that every internal step equals `hydro_dtau` to 1e-12.

**`CausalLiquefierSource`** implements `.step(tau, dtau, grid, prim) -> Δq`, `.last_dq`, `.reset()`,
`.clone()`, `.supports_batch`, and accumulates bookkeeping: deposited Cartesian four-momentum,
per-droplet norm and `in_grid_fraction`, and flags (before τ₀, after freeze-out, out of grid,
shell-dominated, hole).

### P3 — parton / droplet input interface (`liquefier/droplets.py` + `config.py`)

One parton becomes one droplet. `partons` is **either a mapping (one parton) or a list of mappings**;
both normalise to a list. The value grammar — **a scalar is explicit, a two-element list is a uniform
range**:

| Written as | Meaning |
|---|---|
| `x: 2.5` | explicit |
| `x: [-5.0, 5.0]` | uniform on `[lo, hi]` |
| `x: {uniform: [lo, hi]}` / `{normal: [mu, sigma]}` / `{choice: [...]}` | explicit forms |
| anything else | `ValueError` at config time, naming the key |

Position keys `x, y, eta` (fm, fm, –) and `tau` (fm/c, the production time; the droplet deposits at
`tau + tau_delay`). Momentum — the four-momentum transferred to the medium, GeV — in exactly one of
two forms: Cartesian `E, px, py, pz`, or massless polar `E, phi, rapidity`
(`pT = E/cosh y`, giving `E² = px²+py²+pz²` by construction). Extra keys: `n:` (multiplicity, each
copy drawing its own randoms), `back_to_back: true` (partner at `phi + π`), `label:` (stored per
droplet).

```yaml
source:
  partons:                        # Case A — one parton, fully explicit
    x: 2.5, y: 0.0, eta: 0.0, tau: 0.6
    E: 20.0, px: 20.0, py: 0.0, pz: 0.0

  partons:                        # Case B — one parton, random placement
    x: [-5.0, 5.0]
    y: [-5.0, 5.0]
    eta: [-2.0, 2.0]
    tau: auto                     # see below
    E: 20.0
    phi: 0.0
    rapidity: 0.0

  partons:                        # Case C — an explicit back-to-back dijet
    - {label: near, x: 2.5, y: 0.0, eta: 0.0, tau: 0.6, E: 20.0, px:  20.0, py: 0.0, pz: 0.0}
    - {label: away, x: 2.5, y: 0.0, eta: 0.0, tau: 0.6, E: 20.0, px: -20.0, py: 0.0, pz: 0.0}

  partons:                        # Case D — mixed explicit + random, with multiplicity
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

**`tau: auto` matters.** dAu freeze-out runs 1.98–4.08 fm while the default `tau_delay` is 2.0 fm, so
a naively placed droplet very often deposits **at or after freeze-out**. `auto` samples `tau_d` such
that `tau_dep ∈ [τ₀ + 0.2, τ_fo − 0.5]` using the event's own freeze-out time (from a cheap
no-source pre-pass, or the previous event's value with a warning on the first). Out-of-range droplets
are **flagged, never silently dropped**.

Optional `placement_weight: ncoll` samples `(x,y)` from the event's binary-collision positions
(`glauber_event()["coll"]`, exposed by the P1 `return_event=True` edit).

**RNG streams — the parton draw does NOT share the IC stream:**

```python
ss = np.random.SeedSequence(cfg['run']['seed'])
ss_ic, ss_src = ss.spawn(2)
ic_seeds     = ss_ic.generate_state(nevents, dtype=np.uint64)   # matches glauber.save_events
source_seeds = ss_src.generate_state(nevents, dtype=np.uint64)
```

So editing the `source:` block cannot perturb the initial conditions — a with-source and a
without-source dataset stay event-for-event matched and differenceable. Both vectors are stored
per event (`event/seed`, `event/source_seed`), so any single event regenerates exactly, and
`glauber.regenerate_event` keeps working unchanged.

### P4 — evolution and conversion

**Do not use `fv.rollout` for production.** It stacks every record of `q` *and* `src` in solver
precision: at 65×65×33 float64 with 39 frames that is ~180 MB each per batch element, and ~500 MB
each at `choose_ntau=115`. `evolve.py` re-implements `rollout`'s ~25-line loop (identical
`min(dtau_cfl, dtau_max, tau_end - tau, next_rec - tau)` clipping, same `strang_step` call, same
`src_acc` accumulation) but converts each record to the float32 output frame immediately and drops
the float64 state:

```python
def evolve_event(q, pi, Pi, tau0, tau_grid, grid, eos, *, transport=None, source=None,
                 cfl=0.4, hydro_dtau=None, out=None, src_out=None) -> dict:
    """Step to tau_grid[-1], writing each record into preallocated float32 buffers.
    out, src_out : (B, 4, X, Y, Z, T) float32 numpy.  Returns per-event diagnostics."""
```

A test asserts it reproduces `rollout`'s records to 0 ULP on a tiny grid, so `rollout` stays
importable for parity checks and interactive use.

**`q → arr`** (`convert.py`):

```python
prim = fv.primitive_recovery(q_k, pi_k, Pi_k, tau_k, eos)
e      = prim['e']                       # GeV/fm^3
ux, uy = prim['u_x'], prim['u_y']
ueta   = tau_k * prim['u_eta']           # CONTRAVARIANT -> ORTHONORMAL
utau   = prim['u_tau']                   # == sqrt(1 + ux^2 + uy^2 + ueta^2)
ut = utau*cosh(eta) + ueta*sinh(eta)
uz = utau*sinh(eta) + ueta*cosh(eta)
arr[:, :, ..., k] = stack([e, ux/ut, uy/ut, uz/ut]).astype(float32)
```

The `ueta = tau * u_eta` line is where a wrong factor yields a plausible-looking but wrong dataset.
It gets its own test (P6).

**τ axis.** `tau_grid = [tau0 + k*record_dtau for k in range(choose_ntau)]`; the loop clips against
`next_rec - tau`, so records land exactly. Frame 0 is the initial condition. Attrs:
`tau_min = tau0`, `dtau = record_dtau`, `choose_ntau = len(tau_grid)`. `tau_min_MUSIC` is in
`_SCALAR_KEYS` so it must be written — there is no MUSIC stage here, so write
`tau_min_MUSIC = tau_min` plus an explanatory extra attr. (No repo consumer computes a difference
from it; it is carried as schema ballast.)

**Freeze-out.** `ntau_freezeout = 1 + (last frame index with max-over-cells T ≥ T_fo)`, or 1 if
never; `tau_freezeout = tau_grid[ntau_fo - 1]`. This reproduces the measured
`ntau_freezeout = live + 1` relation exactly. The max reduction (not central-cell) is right because a
tilted Glauber hot spot is not at the origin. Then **zero all four channels from `ntau_fo` onward**,
and `source/S` with them — the solver keeps evolving a cold fluid, so this is a deliberate
post-process that makes the file look like MUSIC output and satisfies `live_tau_lengths`. Events that
never freeze out get `ntau_fo = choose_ntau`, no zeroing, and a counted warning. `choose_ntau` is
fixed across events and short events are zero-padded — exactly as `dAu_25ev_mb.h5` does
(`ntau_freezeout` 15–39 of 39); trimming it is **not** supported, since `arr` chunks are one full
event and a variable τ axis breaks multi-file consistency.

### P5 — the writer (`loc_libs/fast_data/writer.py`)

Structural template: [write_downsampled_h5](../../loc_libs/downsample.py#L621-L757) — force guard, shape
probe, attrs block, streaming per-event write with `gc.collect()`. `gubser.py` is refactored to write
through it, so the Gubser self-test doubles as an independent writer cross-check.

```
arr                (N, 4, X, Y, Z, T) float32, lzf, chunks (1,4,X,Y,Z,T)
ntau_freezeout     (N,) int32
tau_freezeout      (N,) float32
source/
  S                (N, 4, X, Y, Z, T) float32, gzip-4 + shuffle (S is mostly zeros)
  P_cart           (N, T, 4) float64   deposited Cartesian (Pt,Px,Py,Pz) per frame, GeV
  droplets         (M, 8) float64      (tau,x,y,eta,E,px,py,pz)
  offsets          (N+1,) int64
  tau_deposit      (M,) float64 ; frame_index (M,) int32 ; in_grid (M,) float64 ; flags (M,) int32
eos/               same layout as glauber.save_events -> glauber.load_eos works on our output
diag/              per-event conservation, timing, step counts, |v|_max
```

**`source/S` alignment.** `rollout`/`evolve` accumulate `last_dq` between records, giving `R` entries
against `R+1` frames. Store `S` on the **same** τ axis as `arr` with `S[...,0] = 0` and
`S[...,k+1] = src[k]`. The invariant, stated in the group attribute verbatim: *`S[...,t]` is the
source added during the step that produced frame `t`, and `arr[...,t]` already contains it.*

`source/` attrs record the convention in full: contravariant Milne `(τ,x,y,η)`, mostly-plus
`g = diag(-1,1,1,τ²)`, already integrated over the record interval (**not** divided by `dtau`, **not**
multiplied by `dV`), same units as `q` — GeV/fm² for `ν ∈ (τ,x,y)`, GeV/fm³ for `ν = η` — plus
`model`, `mode`, and `params.to_attrs()`. Root attrs get `has_source` and `source_model` so a loader
can branch without opening the group.

`P_cart` is cheap and is the scalar a physicist checks conservation against
(`Σ_t P_cart[:,t,0]` vs `Σ` droplet `E × in_grid`).

**Resume/shard.** `arr` is created at full `nevents` up front with `attrs['nevents'] = nevents`
(schema validity), and progress lives in `nevents_written` + `complete`. `--shard I/N` takes a
contiguous block from the *global* seed vectors, so concatenating shards equals the unsharded run
event for event; each shard file is independently valid. An incomplete file logs a loud banner and
exits non-zero, and `inspect.py` refuses to bless it — **its tail events are structurally zero, do
not train on it.**

### P6 — config and CLI (`workflow_fastdata/`)

Follow the repo pattern exactly — stdlib PyYAML, **not** OmegaConf (which
[PLAN_OmegaConf.md](PLAN_OmegaConf.md) proposes but nothing implements; `fast_data` should not become
its first user): `argparse --config FILE` → `yaml.safe_load` → a `cfg.get(...)` unpack →
[RunLog](../../loc_libs/training_utils.py#L6) dump, modelled on
[workflow_torch/train.py:50-154](../../workflow_torch/train.py#L50-L154).

```
workflow_fastdata/
  README.md
  config.yaml              small/fast default (32x32x16, 2 events) — runs out of the box
  config_dAu.yaml          the 65x65x33 training geometry, no source
  config_dAu_jet.yaml      the same plus partons
  config_hotqcd_viscous.yaml
  _common.py               shared config resolution + RunLog setup
  make_ic.py               stage 1 only: YAML -> glauber.save_events (no torch)
  generate.py              stage 1+2 (or 2 from a cached IC) -> FNO h5
  inspect.py               print schema, attrs and per-event diagnostics of an output file
```

```
python generate.py [--config FILE] [--set KEY=VALUE]... [--out P] [--nevents N] [--seed N]
                   [--device {cpu,cuda,mps}] [--overwrite] [--no-source]
                   [--dry-run] [--print-config] [--shard I/N] [--resume] [--selftest]
```

`--set` takes dotted paths parsed as YAML and **errors if the path does not already exist** in the
resolved defaults, so `--set run.nevent=4` fails loudly instead of adding a dead key. `--dry-run`
validates, resolves, builds the EoS and droplets, and prints the derived grid, τ axis, step count,
file size and peak-memory estimate — without running hydro or touching the output.

Config skeleton (the `source.partons` sub-schema is P3):

```yaml
run:
  odir: ./out
  out:  ./out/fastdata_dAu.h5
  overwrite: false
  nevents: 25
  batch_size: 1          # >1 requires source.supports_batch
  seed: 20260919
  device: mps            # cpu | cuda | mps   (mps implies float32)
  dtype: float32         # float64 | float32; arr is ALWAYS float32 on disk
  log: true

grid:                    # matches data/dAu_25ev_mb.h5; x_min etc. are derived -(n-1)/2*d
  nx: 65
  ny: 65
  neta: 33
  dx: 0.3125
  dy: 0.3125
  deta: 0.3125

time:
  tau0: 0.58             # first recorded frame == the initial condition
  record_dtau: 0.1       # -> the `dtau` attribute
  choose_ntau: 39        # or give tau_end instead
  cfl: 0.4
  hydro_dtau: null       # null -> adaptive CFL (recommended; the deposit is step-independent)
                         # float -> fixed internal step; REQUIRED for source.mode: xscape
  dtau_max: null

initial_state:
  kind: mc_glauber       # mc_glauber | from_file | smooth
  cache: null            # optional IC .h5: written if absent, reused if present
  proj: d
  targ: Au
  sigma_nn_mb: 42.0
  b: null                # null = min-bias; 5.0 = fixed; [2.0, 6.0] = range
  require_collision: true
  quantity: entropy      # entropy (K*profile is s) | energy (K*profile is e)
  K: null                # exactly one of K / target_T / target_e / target_s
  target_T: 0.40
  calib_b: 0.0
  calib_events: null     # null -> 20, or 300 for d/p
  e_floor: 1.0e-6
  profile: {w: 0.4, alpha: 0.145, eta0: 1.5, sig_eta: 1.3, eta_m: 3.36,
            gamma_k: null, string_fluct: false, edge: 0.3}

eos:
  kind: conformal        # conformal | hotqcd | hotqcd_smash | music_check
  dof: 47.5              # ONE key feeds both the numpy (Glauber) and torch (solver) EoS
  path: ./eos/hotQCD     # table kinds: the .dat file or the directory holding it
  download: false        # opt-in network fetch
  store_table: true      # write (e,p,T) into the output's eos/ group
  n_points: 1500

transport:
  mode: ideal            # ideal | israel_stewart  (see the warning in the README)
  eta_over_s: 0.08
  zeta_over_s: 0.0
  tau_pi_coeff: 5.0

source:
  enabled: true
  model: causal_liquefier
  mode: conservative     # conservative | xscape
  per_event: resample    # resample | same
  params: {dtau: 0.02, tau_delay: 2.0, time_relax: 0.1, d_diff: 0.08, width_delta: 0.1}
  partons: ...           # P3

output:
  compression: lzf
  source_compression: gzip
  chunk_events: 1
  T_fo: 0.150
  zero_after_freezeout: true
  write_source: true
  write_diagnostics: true
  extra_attrs: {}
```

**Config-time validation** fails before any compute: exactly one of `K`/`target_*`; `tau_end` XOR
`choose_ntau`; unknown keys at any level rejected by name; `batch_size > 1` requires
`supports_batch`; `israel_stewart` logs the unvalidated-viscous warning; a table `eos.kind` requires
a resolvable path or `download: true`; `from_file` grid attrs must match `grid:` exactly. And for
`source.mode: xscape` only: `hydro_dtau` must be set, equal `params.dtau`, divide `record_dtau`, and
satisfy `hydro_dtau ≤ cfl·min(dx, dy, tau0·deta)` — the CFL bound is **tightest at τ₀** because
`τ·dη` grows, and the error message quotes the maximum.

**The `dof` mismatch.** `fv.ConformalEoS` defaults to 47.5, `glauber.IdealGasEoS` to 42.25.
`resolve_eos` builds **both from one config key**, so they cannot diverge; only the default is a
choice. Use **47.5** — it is the standard Nf = 2.5 counting (`16 + 31.5`) and the high-T limit the
hotQCD table asymptotes to (its own self-test prints `high-T limit p/e = 0.333`), so switching
`kind: conformal → hotqcd` changes the dataset least; and it is the default the FV solver's own
validated self-tests were run against. 42.25 is MUSIC's `EOS_to_use 0`, one config key away.

**EoS download is opt-in, not default.** `eos.download_hotqcd(dest, filetype='binary')` uses
`urllib.request` against the identical Bitbucket URL the MUSIC script uses, writes a `.part` file,
verifies `size % 32 == 0` and a plausible row count (MUSIC expects 100000 records —
confirmed: the on-disk SMASH table is exactly 3,200,000 bytes), then renames. No `curl`, no
subprocess, monkeypatchable in tests. With a table `kind` and a missing file and `download: false`,
the error names the exact remedy. Silent network access during a generation run is a bad default.
The shell script ships too, for parity.

### P7 — tests (`tests/test_fast_data_*.py`)

Flat in `tests/`, `python -m pytest tests/ -v` from the repo root, `sys.path.insert` idiom. **None
need a data file** — `glauber._write_toy_music_table` generates a thermodynamically consistent
MUSIC-format binary in `tmp_path`, so even the hotQCD reader is testable offline. Target: the default
set under 30 s.

`test_fast_data_kernel.py` — build first, seconds:
- **K1** `∫4πr²·kernel_rho dr == 1` within 5%, reproducing the C++ `TEST_CONSERVATION`
  (`dr = dt = 0.005`, midpoint rule from `r = 0.5·dr`, `t ∈ [0.3, 3.0)`). The midpoint rule matters
  at the 5% level.
- **K2** causality: exactly 0 at `r = c_diff·tau_delay·scale`, `scale = 1..4` (tests the strict `<`),
  and zero outside the half-open window.
- **K3** no NaN/inf at `r → 0` and `c·t ≤ width_delta`.
- **K4** numpy vs torch to 1e-12; scaled vs unscaled Bessel to 1e-15 where the latter is finite.

`test_fast_data_deposit.py`:
- **D1** Milne round-trip reproducing `TEST_GRID_TAU_ETA_CONSERVATION`: droplet at Milne `(1,0,0,1)`,
  Cartesian `p=(1,1,1,1)`, grid `dtau=0.1, dx=dy=deta=0.05`, recovering `(1,1,1,1)` within 5% with
  `dvolume = τ·dx·dy·dη`.
- **D2** exact discrete conservation in `conservative` mode: Cartesian `ΔP == (E,px,py,pz)` to 1e-12
  for random droplets, **including `|η_d|` up to 4–5, negative `E` (holes) and small `tau_delay`**.
- **D3** sub-cell quadrature convergence (L1 < 2% vs `n_sub = 32`).
- **D4** step-size independence: the same droplet deposited under three different `dτ_step` values
  gives the same Cartesian `ΔP` to 1e-12.
- **D5** `in_grid_fraction` is reported, not absorbed.

`test_fast_data_convert.py` — the sharpest physics tests, torch, tiny, no files:
- **C1 lab-rest fluid at η ≠ 0.** A fluid at rest in the lab has `u^τ = cosh η`, `u^η = sinh η/τ`.
  Build `q`, recover, convert → `vx = vy = vz = 0` to 1e-12 on every cell including `|η| = 5`. This
  catches any error in the `ueta = tau·u_eta` orthonormalisation, in the cosh/sinh mixing, or in a
  contravariant/covariant confusion — all of which otherwise give plausible but wrong data.
- **C2 Bjorken at η ≠ 0:** `u^η = 0` → `vz = tanh η` to 1e-12.
- **C3** `prim['u_tau'] == sqrt(1 + ux² + uy² + (τ·u_eta)²)` to 1e-12.
- **C4** freeze-out: a synthetic monotone `T_max` ramp gives the expected `ntau_fo`; after tail
  zeroing, the `live_tau_lengths` predicate verbatim counts exactly `ntau_fo - 1`.

`test_fast_data_writer.py`: a 2-event file round-trips through `read_3d_data_hdf5`, `MultiH5Array`,
`build_source` and `live_tau_lengths`; `attrs['nevents'] == arr.shape[0]`; chunks are one event;
`source/S[...,0] == 0`; `offsets[-1] == len(droplets)`; `eos/` round-trips through
`glauber.load_eos`; resume produces a byte-identical file; `extra_attrs` come back.

`test_fast_data_config.py` (stdlib only, fastest and highest value): defaults, unknown-key
rejection, `--set` overrides including a rejected nonexistent path, the mutually exclusive
normalisations, the `xscape` step contract, the parton grammar (all four cases, `back_to_back`,
`n:`, `E² == px²+py²+pz²` to 1e-12, malformed `x: [1,2,3]` raising by name), and **stream
separation**: changing the whole `source:` block leaves `ic_seeds` bit-identical.

`test_fast_data_evolve.py`: `evolve_event` reproduces `fv.rollout` to 0 ULP; conformal ideal Bjorken
`e ∝ τ^(-4/3)` to 1e-6; float32 vs float64 on `q` within 1e-5 (measured 9.1e-7).

`test_fast_data_e2e.py` — ~2 s, no data, no network: 16×16×8, 2 events, τ 0.6→1.1, ideal, conformal.
Asserts the file loads; `arr` finite; `e ≥ 0`; `|v| < 1`; tail zero past `ntau_freezeout`; same seed
twice is bit-identical. A second parametrisation with one explicit parton additionally asserts
`Σ_t P_cart[:,t,0] ≈ E_deposited × in_grid`.

`test_fast_data_device.py` — **the regression guard for the bug above.** Parametrized over every
available backend (`cpu`, and `mps`/`cuda` via `pytest.mark.skipif` on availability) × both EoS kinds
× {ideal, israel_stewart}: build the EoS, run 3 `strang_step`s, assert the result is finite and on
the requested device. Plus an accuracy check that the table EoS on the accelerator matches
float64-on-CPU to 1e-5 in `p`, `T`, `cs2`. This is the file to run first on the first CUDA box.

`test_fast_data_selftests.py`: the cheap promoted self-tests unconditionally; the full
`fv.run_selftests()` behind an env-var skipif; `gubser.selftest(tmpdir=tmp_path)` with both
portability bugs fixed.

### P8 — docs

`README_FastData.md` at the repo root, `docs/fastdata.md` as a one-line snippet include, a
`mkdocs.yml` nav entry **and** a `redirect_maps` entry, all in the **same commit** —
`mkdocs build --strict` runs in CI and a nav entry without a file breaks the build. Add a `fast_data`
line to `loc_libs/__init__.py`'s index and a pointer in `docs/addition_drafts/README.md` noting the
promotion.

Caveats to state plainly, not bury:

- **Forward droplets.** The kernel diffuses at rest in the *lab* frame, so a droplet at large `|η_d|`
  deposits over a short lab `Δt` and the thin δ-shell dominates. Point sampling can lose nearly all
  of it — hence `conservative` as the default and the stored `in_grid_fraction`.
- **Massless partons and holes.** A massless parton deposits a lightlike `T^{τμ}` that pushes
  `v → 1` in dilute cells; holes (negative `E`) can drive `e < 0`, which the solver floors. Both are
  flagged; place test partons inside the fireball.
- **η truncation.** The scheme telescopes the Milne per-component sums exactly but conserves
  *Cartesian* energy only to truncation order — **2.5% at dη = 0.3**, ~10× smaller at half dη.
  Conservation gates are stated against Milne sums.
- **Viscous mode is not production-ready.** The draft's docstring flags transverse-gradient viscous
  terms, `tau_pipi/phi_7/lambda_piPi/lambda_Pipi`, and viscous advection of π beyond uniform flow as
  unvalidated. Hence ideal by default.
- **Boundaries are replicate/outflow only**; `inspect.py` reports boundary-face energy density as a
  fraction of `e_max`.
- **Freeze-out tail zeroing is destructive.** Too high a `T_fo` collapses the training set; too low
  and nothing is ever zeroed and the windowing logic silently does nothing. The run summary prints
  the `ntau_freezeout` distribution.
- **Not MUSIC.** These backgrounds have no strings and a different EoS/viscosity from the dAu data.
  The file records `source_model` and the EoS so they are never silently mixed.

---

## Build order

P0 → P1 (promote, gates) → P5 writer → P4 convert (**C1 first**) → P6 config/CLI with
`source.enabled: false` → P2 kernel (K1–K4) → P2 deposit (D1–D5) → P3 partons → P7 e2e → P8 docs.

Everything through P6 is **independent of the liquefier**: a complete background-only generator
ships and is trainable before any jet physics exists. P2's kernel gates depend on nothing and can
run in parallel from the start.

## Verification

```bash
cd /Users/du8478/FNO4d
PY=/opt/homebrew/Caskroom/miniconda/base/envs/fno_env/bin/python

# 1. promoted drafts still self-test
$PY -m loc_libs.fast_data.fv --selftest            # expect 10 x PASS
$PY -m loc_libs.fast_data.glauber selftest

# 2. the new gates (test_fast_data_device.py covers cpu + mps here, cuda where present)
$PY -m pytest tests/test_fast_data_*.py -v

# 3. smoke: tiny grid, 2 events, no source
cd workflow_fastdata && $PY generate.py --config config.yaml

# 4. the real training geometry, with a jet, on MPS (~1 s/event)
$PY generate.py --config config_dAu_jet.yaml --device mps --nevents 5

# 4b. the combination that is broken today and must work after the P1 EoS fix
$PY generate.py --config config_hotqcd_viscous.yaml --device mps --nevents 2

# 5. the generated file loads through the training stack
$PY -c "
import sys; sys.path.insert(0,'../loc_libs')
from read_3d_hdf5 import read_3d_data_hdf5
d = read_3d_data_hdf5(['./out/fastdata_dAu.h5'])
print(d['arr'].shape, d['ntau_freezeout'], d['source_convention'])"

# 6. ACCEPTANCE: concatenation with the existing MUSIC data
$PY -c "
import sys; sys.path.insert(0,'../loc_libs')
from read_3d_hdf5 import MultiH5Array
a = MultiH5Array(['../data/dAu_25ev_mb.h5','./out/fastdata_dAu.h5'])
print(len(a), a[0].shape)"
```

Step 6 is the real acceptance test for the "match dAu training files" decision — if `MultiH5Array`'s
dimension check passes, the generated data is drop-in for training.

## Risks

- **Deposition accuracy is the main unknown.** A 0.1 fm δ-shell on a 0.3125 fm grid is a genuinely
  hard quadrature problem. Scalar renormalization guarantees exact conservation regardless, but the
  deposit *shape* on a coarse grid stays approximate. D3 measures it; if convergence is poor the
  honest response is to record `in_grid_fraction` and say so, not tune it away.
- **The η orthonormalisation is the highest-severity silent failure.** A wrong factor of τ produces
  finite, smooth, `|v| < 1` data that is simply wrong. C1 is the guard and should be written first.
- **`tau_delay = 2.0` vs dAu freeze-out at 1.98–4.08 fm.** Many placements deposit after freeze-out.
  `tau: auto` handles it, but the useful `(τ_d, η_d)` window for d+Au is narrow — this may argue for
  a smaller `tau_delay` in the shipped jet config.
- **CUDA is unverified.** The audit and the MPS results say the solver is backend-agnostic once
  `TabulatedEoS` is fixed, but no CUDA device exists on this machine. `test_fast_data_device.py` is
  the first thing to run on a CUDA box; budget for small surprises there rather than assuming none.
- **Draft divergence.** Promoted copies will drift from `docs/addition_drafts/`. Accepted deliberately and
  stated in the README; managed by carrying each draft's self-tests into `tests/`.
- **The FV backgrounds are not MUSIC.** Mixing them with the dAu files in one training run is
  mechanically possible (step 6) but is a physics decision, not a data-format one.
