# Choosing a model

The main question is how the model will be run: one forward pass from the initial condition, or a rollout step by step. That fixes the training mode and excludes some models. The second is what the model has to resolve: the bulk evolution, or also short-wavelength structure such as a jet wake. This page gives the decision as a flow and a table, then what has been measured so far, with its limits.

## The decision

```mermaid
flowchart TB
  Q1{"How will the model run?"}
  Q1 -->|"one forward pass from u(τ₀)<br/>(the main use)"| TR["windowing: trajectory<br/>(the default)"]
  Q1 -->|"step by step, rollout_from_ic<br/>(optional)"| AR{"Mix τ inside the model?"}
  TR --> CTE["causal_fno4d_tau_eta<br/>(best measured)"]
  TR -.->|"reference"| F["fno"]
  AR -->|"no: Markovian"| LLM["loglo_tau_eta, causal: false<br/>windowing: pair or window"]
  AR -->|"yes"| LLC["causal_fno4d_tau_eta or<br/>loglo_tau_eta, causal: true<br/>windowing: autoregressive"]
```

| Goal                                                                            | `model_type`                                                   | Settings                                                                  | Run it with                        |
| ------------------------------------------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------- | ---------------------------------- |
| One-shot surrogate, the main use                                                | `causal_fno4d_tau_eta`                                         | `n_layers: 7` (receptive field 128 ≥ `$T-1$`), no `windowing:`            | `run_inference`, one call          |
| A reference to compare with                                                     | `fno`                                                          | no `windowing:` (the only mode allowed)                                   | `run_inference`                    |
| One-step operator, cheapest training                                            | `loglo_tau_eta`                                                | `causal: false`; `windowing: {mode: pair, per_sample_start: true}`        | `rollout_from_ic`                  |
| One-step operator with `$\tau$` mixing                                          | `causal_fno4d_tau_eta`, or `loglo_tau_eta` with `causal: true` | `windowing: {mode: autoregressive}`                                       | `rollout_from_ic` (growing prefix) |
| Short-wavelength structure, e.g. a wake (built for it, not yet tested on wakes) | `loglo_tau_eta` with both branches                             | `patch_size` dividing the grid; `use_checkpoint: true` if memory is short | as above for its training mode     |
| Physical coordinates in your own loop                                           | `FNOTauEta` (Python)                                           | `tau_min`, `dtau`, `eta_min`, `deta` at construction                      | your own code                      |

Combinations that are refused at config load, before any data is read:

- `fno` with an autoregressive window (`autoregressive`, `window`, `pair` with the default `loss_positions: all`): the joint FFT over `$\tau$` can read the target from the input;
- any causal model with a window of 1 (`pair`): the causal convolution would see only padding.

For the embedding models the embedding must cover the grid: `workflow_torch` takes a missing `eta_max` from the η grid's outer edge (5.0 on GLACIER's Au+Au test production) and warns when the τ span reaches 2 `tau_max` ([τ/η embedding](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/#the-construction)).

## What has been measured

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
