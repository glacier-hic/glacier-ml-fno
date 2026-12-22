# Choosing a model

**One route is validated: one forward pass from the initial condition** (`trajectory` training, the plain `fno` with the four-velocity target, the vacuum velocity mask), whose default run is `U800_s2`. It is the route highlighted in the decision below, and the only one checked from the fields to the hadrons and as GLACIER's hydro. The other models and training modes are built and tested in code but not yet validated at Au+Au size; the pages after this one explain them.

The main question is how the model will be run: one forward pass from the initial condition, or a rollout step by step. That fixes the training mode and excludes some models. The second is what the model has to resolve: the bulk evolution, or also short-wavelength structure such as a jet wake. This page gives the decision as a flow and a table, then what has been measured so far, with its limits.

The default run: U800_s2

For Au+Au 0–10 % at 200 GeV the default is `U800_s2`: the plain `fno` with the four-velocity target (`vz_target: four_velocity`), one-sided H1 differences and the vacuum velocity mask, trained on 800 events. It has the best fields on the 40 test events ([the four-velocity target and more data](#auau-the-four-velocity-target-and-more-data)), and its hadrons agree with MUSIC's within 1–3 % ([Hadrons against MUSIC](#hadrons-against-music)). Use a model inside the centralities it was trained on ([Centrality](#centrality-interpolation-not-extrapolation)). `glacierfno-fetch` offers it first ([The offered runs](https://glacier-hic.github.io/glacier-ml-fno/mlx/inference/#the-offered-runs-glacierfno-fetch)). `causal_fno4d_tau_eta`, best on the earlier d+Au study, has not yet been run at that size.

## The decision

```mermaid
flowchart TB
  Q1{"How will the model run?"}
  Q1 -->|"one forward pass from u(τ₀)<br/>(the main use)"| TR["windowing: trajectory<br/>(the default)"]
  Q1 -->|"step by step, rollout_from_ic<br/>(optional)"| AR{"Mix τ inside the model?"}
  TR --> F["fno + four-velocity target, one-sided H1,<br/>vacuum velocity mask<br/><b>validated: U800_s2</b>"]
  TR -.->|"to test at size"| CTE["causal_fno4d_tau_eta<br/>(best on d+Au; not validated at size)"]
  AR -->|"no: Markovian"| LLM["loglo_tau_eta, causal: false<br/>windowing: pair or window<br/>(not validated at size)"]
  AR -->|"yes"| LLC["causal_fno4d_tau_eta or<br/>loglo_tau_eta, causal: true<br/>windowing: autoregressive<br/>(not validated at size)"]
  classDef validated stroke:#e5484d,stroke-width:3px
  classDef untested stroke:#8c8c8c,stroke-width:1.5px,stroke-dasharray:5 4
  class Q1,TR,F validated
  class AR,CTE,LLM,LLC untested
  linkStyle 0,2 stroke:#e5484d,stroke-width:3px
```

### The validated route

The path drawn in red is the only one validated, from the fields to the hadrons:

1. **Training:** `trajectory` mode (no `windowing:`), the whole evolution from `$u(\tau_0)$` in one forward pass; the plain `fno` with `vz_target: four_velocity`, `h1_periodic: false` and `vacuum_velocity_mask: {e_min: 0.05}`; 800 Au+Au 0–10 % events. The run is `U800_s2`.
1. **The fields:** the best test nRMSE of all arms, 0.022 on 40 independent test events ([the four-velocity target and more data](#auau-the-four-velocity-target-and-more-data)).
1. **The hadrons:** through the same freeze-out as MUSIC, dNch/dη within about 1 %, v2, v3 within 1–3 %, event by event ([Hadrons against MUSIC](#hadrons-against-music)).
1. **Other centralities:** interpolation between trained centralities holds, extrapolation does not ([Centrality](#centrality-interpolation-not-extrapolation)).
1. **As GLACIER's hydro:** run live from the 3D MC-Glauber strings with the viscous stress rebuilt from the predicted evolution, it reproduces MUSIC's own viscous freeze-out within 0.5 % in yields and ⟨pT⟩ and about 3 % in v2{2}, v3{2} ([GLACIER's 3+1D FNO hydro](https://glacier-hic.github.io/glacier/contribs/fno3d/#against-music-from-the-same-strings)).

The dashed branches are implemented, tested in code and measured on smaller d+Au and smoke-test sets, but none has been trained and checked at Au+Au size: use them to develop, not to produce.

| Goal                                                                            | `model_type`                                                   | Settings                                                                                                                         | Run it with                                                                |
| ------------------------------------------------------------------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| One-shot surrogate, the main use                                                | `fno`                                                          | no `windowing:` (the only mode allowed); `vz_target: four_velocity`, `h1_periodic: false`, `vacuum_velocity_mask: {e_min: 0.05}` | `run_inference`, one call; `FnoPredictor` / `predict.py` in physical units |
| One-shot, the causal alternative                                                | `causal_fno4d_tau_eta`                                         | `n_layers: 7` (receptive field 128 ≥ `$T-1$`), no `windowing:`; the same three settings                                          | `run_inference`, one call                                                  |
| One-step operator, cheapest training                                            | `loglo_tau_eta`                                                | `causal: false`; `windowing: {mode: pair, per_sample_start: true}`                                                               | `rollout_from_ic`                                                          |
| One-step operator with `$\tau$` mixing                                          | `causal_fno4d_tau_eta`, or `loglo_tau_eta` with `causal: true` | `windowing: {mode: autoregressive}`                                                                                              | `rollout_from_ic` (growing prefix)                                         |
| Short-wavelength structure, e.g. a wake (built for it, not yet tested on wakes) | `loglo_tau_eta` with both branches                             | `patch_size` dividing the grid; `use_checkpoint: true` if memory is short                                                        | as above for its training mode                                             |
| Physical coordinates in your own loop                                           | `FNOTauEta` (Python)                                           | `tau_min`, `dtau`, `eta_min`, `deta` at construction                                                                             | your own code                                                              |

Combinations that are refused at config load, before any data is read:

- `fno` with an autoregressive window (`autoregressive`, `window`, `pair` with the default `loss_positions: all`): the joint FFT over `$\tau$` can read the target from the input;
- any causal model with a window of 1 (`pair`): the causal convolution would see only padding.

For the embedding models the embedding must cover the grid: `workflow_torch` takes a missing `eta_max` from the η grid's outer edge (5.0 on GLACIER's Au+Au test production) and warns when the τ span reaches 2 `tau_max` ([τ/η embedding](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/#the-construction)).

## What has been measured

### Au+Au: the larger check

Four arms of the plain `fno`, two seeds each, on GLACIER's Au+Au 0–10 % hydro production `AuAu_0_10_v1` (64 × 64 × 32 × 112): 160 training events, 40 validation events that pick the best checkpoint, and 40 test events from their own files that score it. 60 epochs, `etau75_3d`, hidden 16, `n_modes: [32, 32, 16, 16]`, the trajectory task. Mean ± half the spread over the two seeds, on the test events, with the mask of 0.3 GeV/fm³:

| arm    | what it adds                                    | test nRMSE        | nRMSE e | nRMSE vx | nRMSE vz   | vr at mid-rapidity | s/epoch (GH200) | GPU GB |
| ------ | ----------------------------------------------- | ----------------- | ------- | -------- | ---------- | ------------------ | --------------- | ------ |
| B0     | the baseline: raw vz, periodic H1               | 0.222 ± 0.017     | 0.039   | 0.42     | 0.023      | −7.1 %             | 100             | 31.3   |
| M      | vz − tanh(ηs), one-sided H1 on all axes         | 0.300 ± 0.017     | 0.041   | 0.59     | 0.012      | −10.2 %            | 107             | 31.3   |
| MP     | M + `domain_padding: {eta: 0.125, tau: 0.0625}` | 0.185 ± 0.001     | 0.041   | 0.34     | 0.0095     | −6.7 %             | 111             | 40.9   |
| **MV** | M + `vacuum_velocity_mask: {e_min: 0.05}`       | **0.081 ± 0.007** | 0.040   | **0.15** | **0.0017** | **−0.3 %**         | 107             | 31.9   |

- **The vacuum velocity mask wins.** The velocities of near-empty cells at the grid's edges are unconstrained and often superluminal; left in the loss, they dominate the vx and vy errors and pull the flow down. Without them the radial-flow deficit of the other arms is gone, and the vz error is seven times smaller than in M.
- **The energy density is the same in all arms** (nRMSE 0.039–0.041): the differences are in the velocities.
- **vz − tanh(ηs)** cuts the vz error in half against B0; one-sided H1 costs nothing; domain padding helps M a little but costs 30 % more memory.
- **Hadrons.** Through the same freeze-out and hadronization as MUSIC ([Hadronic validation](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/#hadronic-validation)), MV's hadrons are within 1–3 % of MUSIC's; its two seeds differ by about 3 % in every yield, an offset in the energy scale.

The configs, the commands and every metric per run are in [`experiments/larger_check/`](https://github.com/glacier-hic/glacier-ml-fno/tree/main/experiments/larger_check); the 32-event 2×2 smoke test that chose the arms in [`experiments/smoke_2x2/`](https://github.com/glacier-hic/glacier-ml-fno/tree/main/experiments/smoke_2x2). In the smoke test, `causal_fno4d_tau_eta` with the same vz target and loss (C1h) scored about like the plain `fno` (P1h) at 1.8 times the time per epoch.

### Au+Au: the four-velocity target and more data

The second group of arms predicts the four-velocity `$(u^x, u^y, \tau u^\eta)$` instead of the three-velocity, so `$|v| < 1$` holds by construction (`vz_target: four_velocity`, arm U, on top of MV). A learning curve of U follows: 160, 400 and 800 training events, validated on the same 40 events and scored on the same 40 test events. Test nRMSE (mask 0.3 GeV/fm³):

| run                  | training events                 | test nRMSE               | note                            |
| -------------------- | ------------------------------- | ------------------------ | ------------------------------- |
| MV (3 seeds)         | 160                             | 0.081 ± 0.007            | vz − tanh(ηs), the earlier best |
| U (2 seeds)          | 160                             | 0.033 ± 0.001            | four-velocity target            |
| U400_s1, U400_s2     | 400                             | 0.0255, 0.0248           |                                 |
| **U800_s1, U800_s2** | **800**                         | **0.0230, 0.0217**       | **`U800_s2` is the default**    |
| MX400_s1             | 400 + 400 of 0–10 % and 30–40 % | 0.0261 (0–10 % test set) | one model on two centralities   |

- **The four-velocity target** cuts the error by more than half against MV; the vx, vy errors fall from 0.14 to 0.05, and no cell is superluminal. A learned output gate (UG) and a Tucker factorization (UGT) add nothing measurable; the gate without the vacuum mask (UGN) fails.
- **More data helps the fields:** 0.033, 0.025, 0.022 for 160, 400, 800 events, and both U800 seeds beat both U400 seeds (energy error 1.9 % against 2.3 %, ux, uy 3.3–3.6 % against 3.8–4.0 %).
- **The hadrons do not separate them:** charged dN/dη 0.993 (U800_s2) and 0.996 (U400_s2) of MUSIC's, v3 about 1.00 for both; v2 (smooth Cooper–Frye) 0.975 for U800_s2, 1.021 for U800_s1, 0.993 for U400_s2: about ±2–3 % from the training seed alone.

### Hadrons against MUSIC

The same 40 test events of Au+Au 0–10 %, MUSIC's evolution and the FNO's through the same isothermal freeze-out (X-SCAPE's SurfaceFinder at 150 MeV) and hadronization, 100 iSS samples per event ([Hadronic validation](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/#hadronic-validation)):

40 independent test events (never trained on), the same initial conditions for MUSIC and the FNO; 100 iSS samples per event (uncorrelated sampling) and a smooth Cooper–Frye pass for vn; isothermal SurfaceFinder at 150 MeV and ideal hadronization (no δf) on both sides; GLACIER build 7e05490, before the interpolation of the flow velocity in Milne components became X-SCAPE's default. Bands: the standard error over the 40 events, ratios paired event by event. A validation of the surrogate, not a physics result.

- **The four-velocity runs agree with MUSIC** within about 1 % in dN/dη up to |η| ≈ 4 and within 1–3 % in v2(pT), v3(pT); the baseline B0 (raw vz) misses the forward region and the flow by 20–30 %.
- **Event by event**, not only on average: the multiplicities and the vn of each event follow MUSIC's, so the FNO's events are the same events.
- **With δf:** the FNO predicts the ideal fields only. GLACIER rebuilds the shear stress and the bulk pressure from the predicted evolution with the relaxation equations ([Viscous corrections](https://glacier-hic.github.io/glacier/contribs/fno3d/#viscous-corrections-the-default)), and with them the live FNO route reproduces MUSIC's own viscous freeze-out from the same strings within 0.5 % in yields and ⟨pT⟩ and about 3 % in v2{2}, v3{2} (200 events, U400_s2).

### Centrality: interpolation, not extrapolation

A model learns the range of event sizes it was trained on. Six test sets of 40 events each, 0–10 % to 60–70 %, the shaded band beyond the trained range of the mixed models:

A model on the centrality it was not trained on, dN/dη and vn(pT) against MUSIC (both seeds of U800 and U800_30_40):

The same setup as above, 40 events per set. One seed for the mixed models; MX400E_s1 (trained with a since-fixed bug) and MX400EM_s1 are left out here and are in the notebook.

- **Interpolation between trained centralities is safe:** MX400_s1 (trained on 0–10 % and 30–40 %) gives 10–30 % within about 1 % in dNch, up to 50 % within about 1 %. Its v2 at 0–10 % is 0.935 ± 0.013 of MUSIC's, though: for 0–10 % alone, `U800_s2` (0.975 ± 0.009) is the better model.
- **Extrapolation is not:** one 10 % class beyond the trained edge costs 1–4 % in dNch, two or more cost 9–18 % (MX400_s1: +9 % at 60–70 %). A single-centrality model puts out its training set's energy: U800 (0–10 %) gives 18 % too many charged hadrons at 30–40 %, U800_30_40 about 22 % too few at 0–10 %.
- **The criterion is the overlap in event size, not the centrality label.** The per-event energy scale ([`event_scale`](https://glacier-hic.github.io/glacier-ml-fno/norm/#the-per-event-energy-scale)) brings MX400EF's 0–10 % v2 to 0.993, but its scale channel does not extrapolate (0.66 of MUSIC's dNch at 60–70 %), so it stays opt-in.
- **Judge a model by the per-event scatter too:** a mean ratio near 1 can hide a large spread (MX400E at 60–70 %: a mean of 0.986 with about 29 % per-event scatter).

`MX400_s1` is offered for 0–40 % ([The offered runs](https://glacier-hic.github.io/glacier-ml-fno/mlx/inference/#the-offered-runs-glacierfno-fetch)); the centrality range comes from the training data.

### Super-resolution: a finer grid adds no structure

An FNO is an operator on functions, so in principle it predicts on any grid. Does a prediction on a finer grid than the training's, or a model with more Fourier modes, carry structure below the grid's 0.39 fm? The test is v2: refining MUSIC's own evolution 2× in x, y and ηs before the freeze-out surface is found raises v2{2} by 1.9 %.

100 events of Au+Au 0–10 % (MUSIC's grid-check production, not trained on), background leg, predicted from MUSIC's τ = 0.5 fm/c frame; GLACIER's viscous freeze-out (the rebuilt π, Π) and the same iSS seeds for every variant; paired errors over the 100 events. "Refined − coarse" is the prediction refined spectrally 2,2,2 before the surface is found, against the prediction on the training grid; for MUSIC, its evolution on the same coarse grid refined the same way. Power: the transverse power of e at 17 ≤ |n| ≤ 31 (wavelengths 0.8–1.5 fm) as a fraction of MUSIC's, at τ = 0.6, 1.6 and 3.6 fm/c. GLACIER main 9b6f392, 2026-12-21/22.

|               | Fourier modes (x, y, η, τ) | v2{2}: refined − coarse | power at 17–31 / MUSIC |
| ------------- | -------------------------- | ----------------------- | ---------------------- |
| MUSIC         |                            | **+1.90 ± 0.44 %**      | 1                      |
| `U800_s2`     | 32, 32, 16, 16             | +0.24 ± 0.39 %          | 0.70, 0.59, 0.25       |
| `U400_s1`     | 32, 32, 16, 16             | +0.36 ± 0.50 %          | 0.78, 0.54, 0.30       |
| `U400M48T_s1` | 48, 48, 24, 16 (Tucker)    | −0.57 ± 0.51 %          | 0.96, 0.80, 0.53       |
| `U400M64T_s1` | 64, 64, 32, 16 (Tucker)    | +0.57 ± 0.46 %          | 0.96, 0.81, 0.51       |

- **Zero-shot super-resolution is interpolation.** `U800_s2` run directly on the refined grid ([`refine=(2, 2, 2)`](https://glacier-hic.github.io/glacier-ml-fno/api/eval/#on-a-finer-grid-refine-zero-shot-super-resolution)) puts 1e-7 to 1e-6 of its power above the training grid's modes and agrees with the refined prediction in every observable (v2 within 0.03 %), at 19× the GPU time.
- **More modes restore power, not v2.** With 48 or 64 modes the power near the grid scale rises to 0.5–0.96 of MUSIC's and the test error drops a little (nRMSE 0.021 with 64 modes, 0.025 for U400), but refining the prediction still moves v2 by less than its error. On the 40 test events the more-modes runs' hadrons are within the seed spread of U400 (v2 0.96–0.99 of MUSIC's).
- **The refinement's other shifts are geometric:** +0.25 % in dNch/dη and +0.12 % in ⟨pT⟩π, for MUSIC and every model alike.
- **The limit is the training data's grid.** The models learn MUSIC's evolution stored on the 64 × 64 × 32 grid; structure finer than that is not in the data. A finer resolution needs training data on a finer grid.

These are validation numbers, not physics results. The study is in glacier-analysis, [`validation/hydro_hist_vs_surface/viscous_corr`](https://github.com/glacier-hic/glacier-analysis/tree/main/validation/hydro_hist_vs_surface/viscous_corr) (steps 1, 2a and 2c of its README).

### Earlier: d+Au, model types

The comparisons recorded in the repository are in [`PLAN_LogLo_CNO_deviations.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_LogLo_CNO_deviations.md) and summarized in [`README_Iter_LogLo.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_Iter_LogLo.md) §10. They are one run per configuration on 50 events of the d+Au files `dAu_25ev_mb.h5` and `dAu_25ev_mb_2.h5` (40 for training, 10 held out), grid `4 × 64 × 64 × 32 × 38`, `hidden_channels: 16`, `n_modes: [32, 32, 16, 16]`, all on the `trajectory` task. Scored on the held-out events in physical units, with a mask of 0.3 GeV/fm³ that keeps about 1 % of the cells:

| Model                                          | Normalization | Epochs | nRMSE     | RMSE       | fRMSE_high |
| ---------------------------------------------- | ------------- | ------ | --------- | ---------- | ---------- |
| `causal_fno4d_tau_eta`                         | none          | 100    | **0.269** | **0.0418** | **0.299**  |
| `loglo_tau_eta`, `causal: true`, branches off  | none          | 40     | 0.410     | 0.0430     | 0.508      |
| `loglo_tau_eta`, `causal: true`, branches on   | none          | 40     | 0.421     | 0.0454     | 0.472      |
| `fno`                                          | `etau75_3d`   | 100    | 0.448     | 0.0500     | 0.515      |
| `fno`                                          | none          | 100    | 0.871     | 0.0475     | 0.620      |
| `loglo_tau_eta`, `causal: false`, branches on  | none          | 40     | 0.953     | 0.0751     | 1.030      |
| `loglo_tau_eta`, `causal: false`, branches off | none          | 40     | 1.522     | 0.0819     | 1.522      |

What these runs support:

- **The causal trunk beats the 4D FNO** at the same normalization, in all four fields and on every metric but one (the conservation metric `cRMSE_e0` at the two loosest mask thresholds), with about 1/160 of the parameters. The gain comes from taking `$\tau$` out of the spectral domain plus the τ/η embedding.
- **Some mixing in `$\tau$` is needed on the one-shot task.** The Markovian LOGLO trunk is last: with `$u_0$` repeated, every input slice is identical, and it has to build the whole evolution from the `$\tau$` embedding alone. Its local and high-frequency branches help it (0.95 against 1.52) but do not close the gap, and on top of the causal convolution they add nothing measurable.

What they do not support: a statement about the one-step regime, where every input slice carries a distinct state and the Markovian trunk's handicap largely disappears (that 2×2 has not been run); a statement about accuracy rather than ranking (40 training events, and both FNO runs overfit before epoch 100); and the differences between the LOGLO rows with branches on and off under `causal: true`, which are within what one run per cell can resolve. The LOGLO rows ran 40 epochs, the others 100, with the best checkpoint taken over the whole run. The metrics are defined on [Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/index.md).

## Size and speed

Counted with `sum(p.numel() for p in model.parameters())` in PyTorch (a complex weight counted once; MLX stores real and imaginary parts separately and counts the spectral weights twice), at `hidden_channels: 16`, `n_modes: [32, 32, 16, 16]` and the default depths:

| Model                                                           | Parameters                                 | Recorded cost                                                                                                   |
| --------------------------------------------------------------- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| `fno` (4 layers, dense)                                         | 150,998,708 (1152 MiB of spectral weights) | 56 s/epoch, 13.2 GB peak (40 events, full grid)                                                                 |
| `causal_fno4d` / `causal_fno4d_tau_eta` (7 layers, Tucker 0.05) | 935,067 / 935,579                          | 110 s/epoch, 10.5 GB peak (same data)                                                                           |
| `loglo_tau_eta`, branches off / on (7 layers)                   | 935,803 / 1,087,465                        | with `causal: true`: 123 s / 341 s per epoch; branches on needed gradient checkpointing to fit (44.9 → 13.9 GB) |
| `loglo_tau_eta`, `causal: true`                                 | + 3,696                                    |                                                                                                                 |

The causal and LOGLO models are small but not fast: seven layers of 3D FFTs over every `$\tau$` slice cost more than one joint 4D FFT. The LOGLO runs and their memory problems on an NVIDIA GB10 are described on [Memory on unified-memory GPUs](https://glacier-hic.github.io/glacier-ml-fno/train/memory/index.md).
