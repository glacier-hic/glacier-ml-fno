# workflow_fastdata

Generate 3+1D hydro evolutions in the FNO4d training format, with optional jet source terms.

```bash
python generate.py --config config.yaml                    # smoke run, a few seconds
python generate.py --config config_dAu.yaml --device mps   # the real training geometry
python generate.py --config config_dAu_jet.yaml            # ... with jet source terms
```

| config | system | grid × τ | what it is |
|---|---|---|---|
| `config.yaml` | d+Au | 32×32×16 × 30 | the fast default; runs out of the box |
| `config_dAu.yaml` | d+Au 200 GeV | 65×65×33 × 39 | matches `data/dAu_25ev_mb.h5`, no jet source |
| `config_dAu_jet.yaml` | d+Au 200 GeV | 65×65×33 × 39 | the same plus a back-to-back parton pair; the full jet-source schema is documented inline |
| `config_AuAu200.yaml` | Au+Au 200 GeV | 65×65×33 × 105 | RHIC Au+Au, lattice EoS, min-bias |
| `config_AuAu200_jet.yaml` | Au+Au 200 GeV | 65×65×33 × 105 | the same plus a back-to-back parton pair |
| `config_AuAu200_central.yaml` | Au+Au 200 GeV, b = 0 | 65×65×33 × 105 | head-on; the no-jet reference leg |
| `config_AuAu200_central_jet.yaml` | Au+Au 200 GeV, b = 0 | 65×65×33 × 105 | the same plus a jet crossing the fireball — the **Mach-cone** pair |

Au+Au lives to ~9.5 fm with the lattice EoS (against 4.1 fm with the conformal one), hence the
105 τ frames and the `hotqcd_smash` default — which fetches MUSIC's table on first use. Those
files do **not** concatenate with the 39-frame d+Au files; the multi-file check compares
`choose_ntau`.

Useful flags:

```
--set KEY=VALUE      dotted override, repeatable; the path must already exist
--dry-run            resolve, validate and print the plan; write nothing
--device mps|cuda|cpu    (mps implies float32)
--shard I/N          contiguous events; each shard is an independently valid file
--resume             continue an incomplete output file
--no-source          background-only run
--selftest           the solver and Glauber physics self-tests
--compile            torch.compile the primitive recovery; ~2.2x/event, NOT bit-identical
```

`--compile` fuses `primitive_recovery`, which is ~95% of the kernel launches in a step -- the
solver is launch-bound, not compute-bound. It is worth 2.7x per event at steady state
(4.5 -> 2.1 s/event on central Au+Au here), but it compiles on first use (~16 s, cached in
`/tmp`, so cold again after a reboot) and the fused kernel reassociates in float32. Break-even
is **8 events on a cold cache, 2 on a warm one**, so leave it off for the 3-event viewing runs
and turn it on for the 25-event production ones. The hot fluid agrees to 1.5e-06 relative and
`ntau_freezeout` is unchanged, but the dilute tail moves by a few percent; `README_FastData.md`
and `fv.enable_compiled_recovery` have the numbers.

Run outputs land in `./out/`, and a downloaded EoS table in `./eos/`; `.gitignore` covers both.

## Looking at the result

```bash
jupyter lab explore_fastdata.ipynb
```

Sliders for **event**, **η slice** and **τ frame**, a channel picker, and a toggle between the
evolution and the jet source it carries.

If you add a cell, draw through the notebook's `render(fig)` helper rather than `plt.show()`.
ipywidgets runs `show_inline_matplotlib_plots()` both after a callback and before the next
update, so a figure left open in pyplot's registry is drawn by each of those *as well as* by
`plt.show()` — three copies in VS Code. `render` displays once and closes, which makes the other
two no-ops. Classic Jupyter hides the bug, because there `plt.show()` closes the figure itself.

The same plots are available from a script:

```python
from fast_data import viz
br = viz.EventBrowser("out/fastdata_AuAu200_jet.h5")
br.plot_slice(event=0, itau=25, ieta=16)
br.plot_evolution(event=0)
br.plot_initial_state(event=0)
```

## Seeing the jet wake

A jet's wake is a few tenths of a GeV/fm³ on a fireball that starts near 30, so in raw `e` it is
invisible. Run the pair — same `run.seed`, source on and off — and subtract. The parton draw has
its own RNG stream, so the two share their initial conditions bit for bit:

```bash
python generate.py --config config_AuAu200_central.yaml        # ~7.5 s/event
python generate.py --config config_AuAu200_central_jet.yaml    # ~11.6 s/event
```

```python
d = viz.DiffBrowser("out/fastdata_AuAu200_central_jet.h5",
                    "out/fastdata_AuAu200_central.h5")
d.plot_mach(0, itau=80)      # Δe: red = the Mach front, blue = the diffusion wake
d.front_angle(0, 80)         # the measured half-angle, in degrees
```

Section 7 of the notebook wires this to its own sliders and plots the front angle over τ. The
cone is asymptotic — it tightens from 90° at τ = 3 fm to 33° by τ = 8 — and it stops being a
Mach angle the moment the last droplet fires. `README_FastData.md` has the numbers.

## Viscous vs ideal

```bash
jupyter lab viscous_vs_ideal.ipynb
```

Four runs of the *same* central event — ideal and Israel-Stewart, each with and without the jet
— so that `jet - nojet` isolates the wake and `visc - ideal` isolates the viscosity. It
generates its own data into `out/` (about a minute on MPS; roughly 0.9 GB, and `out/` is
gitignored) and caches the reductions beside it.

It exists because the Gubser test in `fv.test_gubser_viscous` shows the viscous sector
*converges*, which is not the same as showing it behaves like viscosity on a real fireball.
Each difference is checked against an expectation stated from the sign of π^{μν} before the
number is read: slower early cooling and faster late dilution, entropy production above the
scheme's own numerical floor, enhanced radial flow, and a jet wake that is damped and
broadened. All ten hold, including the one that looks backwards at first — the viscous run
freezes out *earlier* without a jet but *later* with one, because once a jet is present the
hottest cell in the fireball is the jet's own deposit, and viscosity keeps it hotter.

## FV solver vs MUSIC

```bash
jupyter lab fv_vs_music.ipynb
```

The test `viscous_vs_ideal.ipynb` ends by naming: one central Au+Au event through **both** this
solver and MUSIC, from the *same* MC-Glauber initial condition, no jet source, so nothing is
left to differ except the hydro. Three legs — ideal with MUSIC's ideal-gas EoS, ideal with the
EOS 91 lattice table, and Israel-Stewart shear at η/s = 0.08.

**From an identical IC the two codes agree to ~0.3 % in energy density over the full lifetime
in both ideal legs, and to ~1–3 % with shear.** Energy-weighted velocity differences are 1e-4
to 1e-3.

Reproduction, end to end and in one command: [`../README_fv_vs_music.md`](../docs/README_fv_vs_music.md)
and `./fvmusic_run_all.sh`.

Unlike the other notebooks this one does **not** generate its own data: the MUSIC side needs an
X-SCAPE build and its EOS tables, so it runs as a script. The notebook prints the exact
commands for anything missing. The runners are `fvmusic_{eos_check,make_ic,run_fv,compare}.py`
here and `X-SCAPE/config/FVvsMUSIC/run_music_leg.py` there; design and numbers are in
[`../PLAN_fv_vs_music.md`](../docs/notes/PLAN_fv_vs_music.md) and
[`../RESULTS_fv_vs_music.md`](../docs/notes/RESULTS_fv_vs_music.md).

All three legs step at MUSIC's own Δτ = 0.02 fm/c, so time integration is not a variable.
Getting the viscous leg there turned up a real bug, written up in section 9: `evolve_event`
takes a remainder substep whenever the record grid does not divide `hydro_dtau` exactly, and
because ∂_τu is a difference of recovered velocities *divided by that step*, a ~1e-9 fm/c
remainder destroys the shear source — breaking the viscous sector only, while the ideal one
never notices. The harness snaps its τ axis to work around it; the fix belongs in the solver.

The caveat it does not hide: convergence has not been demonstrated, only agreement at one
resolution. That, the solver fixes above, and the one change that could actually move the
viscous number are scoped in [`../PLAN_fv_vs_music_next.md`](../docs/notes/PLAN_fv_vs_music_next.md).

The full reference — the YAML schema, the parton grammar, the output layout, and the caveats that
matter before trusting a number — is in [`README_FastData.md`](../docs/README_FastData.md).
The design and the measurements behind it are in [`PLAN_fast_data.md`](../docs/notes/PLAN_fast_data.md).
