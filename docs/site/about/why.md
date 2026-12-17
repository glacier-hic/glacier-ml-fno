# Why a neural-operator surrogate

The hydrodynamic stage is the most expensive part of a heavy-ion event in X-SCAPE, and it has to be
run again for every event. A neural operator that has learned the map from an initial condition to
the whole space-time evolution of the medium replaces that run by a forward pass of a network.
In 2+1D, an FNO trained on MUSIC evolutions reproduces them orders of magnitude faster
([Stewart and Putschke, Phys. Rev. C 113, 014904 (2026)](https://doi.org/10.1103/jsh8-6tm7),
arXiv:2507.23598). glacier-ml-fno carries this to 3+1D, on the evolutions GLACIER's productions
write. This page explains what the surrogate is meant to replace, what it would enable, why the
plain 4D FNO had to be extended, and what works today.

## What 3+1D hydro costs

MUSIC, the 3+1D second-order viscous hydro of X-SCAPE, takes minutes per event on a CPU.
GLACIER runs it on the GPU (MUSIC4GPU, CUDA and Metal), which brings a whole Au+Au event, hydro
included, to 11–32 s on one job alone, depending on the machine; the numbers per machine are on
GLACIER's [GPU acceleration](https://glacier-hic.github.io/glacier/about/gpu/) page. That makes
productions of many thousands of events possible, but every event still pays for its own hydro
run, and so does every change of the initial state.

The evolutions are also large. One event of GLACIER's Au+Au 0–10 % hydro test production, the
default training data of this repository, is an array of shape `(4, 64, 64, 32, 112)`: four
channels (energy density and three velocity components) on 64 × 64 cells in x and y, 32 in
η<sub>s</sub> and 112 frames in τ, from τ = 0.5 to 11.6 fm/c. That is 58.7 million float32
values, 224 MiB uncompressed, per event. The [data pipeline](../data/index.md) is built around
reading such arrays without holding them in memory more than once.

## What a fast surrogate enables

**One forward pass per event.** A model trained in the default `trajectory` mode learns
f(u<sub>0</sub>, τ<sub>k</sub>): from the initial condition u<sub>0</sub> to the state at every
later τ<sub>k</sub>, in one call. It needs nothing but the initial condition, which is what a
simulation has. A model trained on one-step windows learns u<sub>k</sub> → u<sub>k+1</sub>
instead and is run as a rollout from the initial condition
([Trajectory or autoregressive](../models/trajectory.md)).

**Many events at the cost of the initial states.** Once trained, the cost of a medium no longer
grows with the hydro's: event-by-event samples for jet-medium studies, for model comparisons or
for scans of the initial state can be made with the model in place of MUSIC. glacier-contrib's
[PyFnoHydro3d](https://glacier-hic.github.io/glacier/contribs/fno3d/) runs a trained model as the
hydro module of a full GLACIER job, so iSS, MATTER and LBT run on the predicted medium
as they would on MUSIC, and hadron and jet observables can be compared side by side with MUSIC.

**The jet's wake.** GLACIER's jet productions evolve every event twice on the same initial
condition: without the jet (`arr_bg`) and with the energy and momentum it deposits (`arr`).
`arr - arr_bg` is the jet's effect on the medium alone, the target of a deposition model. Both legs
are training data here ([The reader](../data/reader.md) picks them with `h5_key`). How a jet
source enters the surrogate is designed (operator splitting: an exact injection of the
window-integrated source plus a learned local correction, in
[`docs/notes/PLAN_jet_source.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_jet_source.md))
but not implemented. What exists is the rollout's seam for it: `rollout_from_ic` can start from
any state at any τ and calls a `perturb` function on every predicted slice, in physical units,
before it is fed back.

**A model you can change while you test it.** `PyFNOHydro` keeps a reference to a live
`torch.nn.Module`, so a model can be trained and tried in a full event in the same Python
session, with no export step ([How it fits with GLACIER](glacier.md)).

## Why the plain 4D FNO was extended

A 4D FNO takes one Fourier transform over (x, y, η<sub>s</sub>, τ) and keeps the same number of
low modes on every axis. For a heavy-ion evolution that assumption breaks in three places, and
each extension in this repository answers one of them:

| Problem | Why it matters | Answer | Page |
|---|---|---|---|
| The normalization removes the amplitude cues | The `etau75` family divides out the Bjorken cooling, e ∝ τ<sup>−4/3</sup>, and the fall-off in η<sub>s</sub>; after that the network no longer knows where along τ and η<sub>s</sub> it is | sinusoidal τ and η<sub>s</sub> embedding at the input and in every block | [FNOTauEta](../models/tau-eta.md) |
| τ is not periodic and not symmetric | The FFT wraps τ<sub>0</sub> onto freeze-out and lets later τ inform earlier τ; early gradients are orders of magnitude larger than late ones | 3D spectral convolution per τ step, a causal dilated convolution along τ | [CausalFNO4D](../models/causal.md) |
| Truncated modes cannot carry small structures | Everything above the mode cutoff is discarded, and a jet wake is a localized, high-k transverse structure | a local spectral branch on spatial patches that keeps every mode, and a high-frequency stream (LOGLO, arXiv:2504.04260) | [LogLoTauEta](../models/loglo.md) |

Which one to use for what is on [Choosing a model](../models/choosing.md).

## What works today, and what does not

| | Status |
|---|---|
| Training and evaluation in PyTorch on GLACIER's files, local or on the OSDF | works; the default config trains one epoch on the GB10's GPU in about 35 s (50 s for the whole run) ([Quick start](../start/quickstart.md)) |
| The four model types, the two training regimes, the rollout | implemented, with tests ([Models](../models/index.md)) |
| MLX on Apple Silicon | inference checked against PyTorch; training to be validated ([MLX and C++](../mlx/index.md)) |
| The best trained model so far | the plain `fno` with the vacuum velocity mask, test nRMSE 0.081 on Au+Au 0–10 %; hadrons within 1–3 % of MUSIC ([Choosing a model](../models/choosing.md#auau-the-larger-check)) |
| A 3+1D model inside X-SCAPE | works, in glacier-contrib's PyFnoHydro3d: as the hydro of a GLACIER job (3D MC-Glauber, the string stage, the FNO, SurfaceFinder, iSS), about 1.6 s per event for the prediction; jets (MATTER + LBT) run in its medium, not yet compared with MUSIC's ([GLACIER: 3+1D FNO hydro](https://glacier-hic.github.io/glacier/contribs/fno3d/)) |
| Jet energy deposition as a source in the surrogate | designed, not implemented |
| A publication of the 3+1D work | none yet |

## Next steps

- [How it fits with GLACIER](glacier.md): where the training data come from and where the models go.
- [Get started](../start/index.md): install, and train a first model on the test production.
- [Models](../models/index.md): the architectures, one page each.
