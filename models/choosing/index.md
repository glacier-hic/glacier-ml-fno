# Choosing a model

The main question is how the model will be run: one forward pass from the initial condition, or a rollout step by step. That fixes the training mode and excludes some models. The second is what the model has to resolve: the bulk evolution, or also short-wavelength structure such as a jet wake. This page gives the decision as a flow and a table, then what has been measured so far, with its limits.

The best setup measured on Au+Au

On GLACIER's Au+Au 0–10 % production (160 training events, scored on 40 independent test events) the best setup is the plain `fno` with `vz_target: minus_tanh_eta`, one-sided H1 differences (`h1_periodic: false`) and the vacuum velocity mask (`vacuum_velocity_mask: {e_min: 0.05}`): the arm MV of the [larger check](#auau-the-larger-check). Its trained runs are on the OSDF ([Trained runs](https://glacier-hic.github.io/glacier-ml-fno/data/remote/#trained-runs-on-the-osdf)). `causal_fno4d_tau_eta`, best on the earlier d+Au study, has not yet been run at that size.

## The decision

```mermaid
flowchart TB
  Q1{"How will the model run?"}
  Q1 -->|"one forward pass from u(τ₀)<br/>(the main use)"| TR["windowing: trajectory<br/>(the default)"]
  Q1 -->|"step by step, rollout_from_ic<br/>(optional)"| AR{"Mix τ inside the model?"}
  TR --> F["fno + vz − tanh η, one-sided H1,<br/>vacuum velocity mask<br/>(best measured on Au+Au)"]
  TR -.->|"to test at size"| CTE["causal_fno4d_tau_eta<br/>(best on d+Au)"]
  AR -->|"no: Markovian"| LLM["loglo_tau_eta, causal: false<br/>windowing: pair or window"]
  AR -->|"yes"| LLC["causal_fno4d_tau_eta or<br/>loglo_tau_eta, causal: true<br/>windowing: autoregressive"]
```

| Goal                                                                            | `model_type`                                                   | Settings                                                                                                                          | Run it with                                                                |
| ------------------------------------------------------------------------------- | -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| One-shot surrogate, the main use                                                | `fno`                                                          | no `windowing:` (the only mode allowed); `vz_target: minus_tanh_eta`, `h1_periodic: false`, `vacuum_velocity_mask: {e_min: 0.05}` | `run_inference`, one call; `FnoPredictor` / `predict.py` in physical units |
| One-shot, the causal alternative                                                | `causal_fno4d_tau_eta`                                         | `n_layers: 7` (receptive field 128 ≥ `$T-1$`), no `windowing:`; the same three settings                                           | `run_inference`, one call                                                  |
| One-step operator, cheapest training                                            | `loglo_tau_eta`                                                | `causal: false`; `windowing: {mode: pair, per_sample_start: true}`                                                                | `rollout_from_ic`                                                          |
| One-step operator with `$\tau$` mixing                                          | `causal_fno4d_tau_eta`, or `loglo_tau_eta` with `causal: true` | `windowing: {mode: autoregressive}`                                                                                               | `rollout_from_ic` (growing prefix)                                         |
| Short-wavelength structure, e.g. a wake (built for it, not yet tested on wakes) | `loglo_tau_eta` with both branches                             | `patch_size` dividing the grid; `use_checkpoint: true` if memory is short                                                         | as above for its training mode                                             |
| Physical coordinates in your own loop                                           | `FNOTauEta` (Python)                                           | `tau_min`, `dtau`, `eta_min`, `deta` at construction                                                                              | your own code                                                              |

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
