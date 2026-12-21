# Models

Every model here learns the same thing: the operator that takes the state of the fluid at the start of hydrodynamics, `$\tau_0$`, to its evolution at later proper times. The state is the energy density and the Cartesian lab-frame flow velocity, `$u = (e, v_x, v_y, v_z)$`, on GLACIER's grid in `$(x, y, \eta_s)$`, and every model maps a tensor of shape `(B, 4, X, Y, Z, T)` (`Z` is `$\eta_s$`, `T` is `$\tau$`) to one of the same shape. The models differ in how they treat the `$\tau$` axis and the short wavelengths. This section explains the baseline 4D FNO and each extension: what in the physics motivated it, how it is built, how to use it, and how to choose.

Start with [Choosing a model](https://glacier-hic.github.io/glacier-ml-fno/models/choosing/index.md)

It shows the one validated route, one forward pass with the plain `fno` and the four-velocity target (the default run `U800_s2`), and what has been measured. The pages after it explain each model.

## The operator

In the default `trajectory` mode the model learns

`$\mathcal{G}:\ u(x, y, \eta_s;\ \tau_0)\ \longmapsto\ u(x, y, \eta_s;\ \tau_k), \qquad k = 1, \ldots, T-1,$`

all `$k$` in one forward pass: the input is `$u(\tau_0)$` repeated `$T-1$` times along the `$\tau$` axis and the output is the evolution. Trained on one-step windows, the same architectures learn `$u(\tau_k) \to u(\tau_{k+1})$` instead and are run as a rollout. Which of the two a model learns is a training choice ([Trajectory or autoregressive](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/index.md)).

## The model family

| `model_type`           | Class                  | What it adds                                                                                                                                                                        | Use it when                                                                                                                                                                                                                                                            |
| ---------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fno`                  | `FNO` (neuraloperator) | the baseline: one spectral convolution over all four axes, dense weights                                                                                                            | the one-shot surrogate on Au+Au, **the validated route**: with the four-velocity target, one-sided H1 and the vacuum velocity mask ([Choosing a model](https://glacier-hic.github.io/glacier-ml-fno/models/choosing/#the-validated-route)); `trajectory` training only |
| (Python only)          | `FNOTauEta`            | sinusoidal physical `$\tau$` and `$\eta_s$` channels at the input, and a learned bias from them after every layer                                                                   | the data are normalized with the `etau75` family; not a `workflow_torch` model type                                                                                                                                                                                    |
| `causal_fno4d`         | `CausalFNO4D`          | `$\tau$` leaves the spectral domain: a 3D spectral convolution per `$\tau$` slice, then a dilated causal convolution along `$\tau$`                                                 | a causal trunk without coordinates                                                                                                                                                                                                                                     |
| `causal_fno4d_tau_eta` | `CausalFNO4DTauEta`    | the causal trunk with the τ/η embedding                                                                                                                                             | the best on the earlier d+Au study; not yet run on Au+Au at size                                                                                                                                                                                                       |
| `loglo_tau_eta`        | `LogLoTauEta`          | per `$\tau$` slice: the global 3D spectral branch, a local branch on spatial patches with all their modes, and a high-frequency stream; Markovian in `$\tau$` unless `causal: true` | one-step training and rollout; short-wavelength structure such as a jet wake                                                                                                                                                                                           |

The `model_type` key is read by `build_model` (`glacierfno.model_builder`, re-exported by `workflow_torch/_model.py`), which builds the same model for `train.py`, `resume.py` and `evaluate.py`.

```mermaid
flowchart TB
  FNO["FNO<br/>joint 4D spectral convolution<br/>(neuraloperator)"]
  TE["FNOTauEta<br/>+ τ/η embedding"]
  C["CausalFNO4D<br/>3D spectral conv per τ<br/>+ causal Conv1d along τ"]
  CTE["CausalFNO4DTauEta<br/>+ τ/η embedding"]
  LL["LogLoTauEta<br/>global + local patches + high-frequency stream<br/>τ a batch axis; causal Conv1d optional"]
  FNO -->|"add coordinates"| TE
  FNO -->|"take τ out of the FFT"| C
  C -->|"add coordinates"| CTE
  TE -. "same embedding" .-> CTE
  CTE -->|"same global branch,<br/>add short wavelengths"| LL
```

## What all models share

- **The layout** `(B, C, X, Y, Z, T)`, channels `$(e, v_x, v_y, v_z)$` (the `feature_names` of the files), as read from GLACIER's evolution files ([The data](https://glacier-hic.github.io/glacier-ml-fno/start/data/index.md)).
- **One `n_modes` key**, `[x, y, eta, tau]`: `fno` uses all four entries, the causal and LOGLO models the first three, so `model_type` can be switched without touching it.
- **The physical grid in the checkpoint.** The τ/η models take `tau_min`, `dtau`, `eta_min`, `deta` as constructor arguments; neuralop's `BaseModel` saves them with the weights, and `Class.from_checkpoint(model_dir, "best_model")` rebuilds the model with its grid.
- **Forwards that ignore extra keys**, because the neuralop `Trainer` calls `model(**sample)` with the target in the batch (`FNOTauEta` is the exception).

## In which backend

| Class                              | PyTorch (`neuralop`) | MLX (`neuralop_mlx`) | C++ / Metal |
| ---------------------------------- | -------------------- | -------------------- | ----------- |
| `FNO`                              | yes                  | yes                  | yes         |
| `FNOTauEta`                        | yes                  | yes                  | yes         |
| `CausalFNO4D`, `CausalFNO4DTauEta` | yes                  | yes                  | no          |
| `LogLoTauEta`                      | yes                  | yes                  | no          |

PyTorch is the production stack. The MLX classes are checked against PyTorch, and trained PyTorch weights transfer to them; MLX training is a test that covers only `fno` for now ([MLX and C++](https://glacier-hic.github.io/glacier-ml-fno/mlx/index.md)).

## Pages

- [The 4D FNO and what the fork changes](https://glacier-hic.github.io/glacier-ml-fno/models/fno4d/index.md): the baseline, mode counts and memory, the changes to neuraloperator, credits.
- [τ/η positional embedding: FNOTauEta](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/index.md): giving the network physical coordinates.
- [Causal FNO: CausalFNO4D](https://glacier-hic.github.io/glacier-ml-fno/models/causal/index.md): proper time as a causal axis.
- [LOGLO trunk: LogLoTauEta](https://glacier-hic.github.io/glacier-ml-fno/models/loglo/index.md): short wavelengths, and a Markovian trunk for rollouts.
- [Trajectory or autoregressive](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/index.md): the two operators and how each is run.
- [Choosing a model](https://glacier-hic.github.io/glacier-ml-fno/models/choosing/index.md): a decision table and what has been measured.
