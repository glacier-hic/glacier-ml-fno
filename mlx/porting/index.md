# Porting status

What of the PyTorch stack runs in MLX, how closely it agrees, what is missing, and what the full MLX workflow still needs. The developer's reference is [`docs/PORTING_NOTES.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/PORTING_NOTES.md), the user's guide to the package [`docs/README_mlx.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_mlx.md), and the workflow plan [`workflow_mlx/PLAN_train_mlx.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/workflow_mlx/PLAN_train_mlx.md).

## Ported and tested

| component                                                                            | MLX file (`python/neuralop_mlx/`)                                                | PyTorch source             |
| ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- | -------------------------- |
| `FNO` (dense weights, N-dimensional)                                                 | `models/fno.py`                                                                  | `models/fno.py`            |
| `SpectralConvND`, `FNOBlocks`, `ChannelMLP`                                          | `layers/spectral_convolution.py`, `layers/fno_block.py`, `layers/channel_mlp.py` | `layers/`                  |
| `GridEmbeddingND`, skip connections (`LinearSkip`, `SoftGatingSkip`, `IdentitySkip`) | `layers/embeddings.py`, `layers/skip_connections.py`                             | `layers/`                  |
| `FNOTauEta`, `TauBias`, `EtaBias`                                                    | `models/fno_tau_eta.py`, `layers/embeddings.py`                                  | `models/fno_tau_eta.py`    |
| `CausalFNO4D`, `CausalFNO4DTauEta`, `CausalTemporalConv1d`                           | `models/causal_fno_4d.py`, `layers/causal_temporal.py`                           | `models/causal_fno_4d.py`  |
| `LogLoTauEta`, `LogLoBlock`, `HFPExtractor3D`                                        | `models/loglo_tau_eta.py`, `layers/loglo_block.py`                               | `models/loglo_tau_eta.py`  |
| `Trainer`, `AdamW`, `LpLoss`, `H1Loss`                                               | `training/`                                                                      | `training/`, `losses/`     |
| `CombinedTemporalLoss`                                                               | `training/losses.py`                                                             | `glacierfno/LossFn.py`     |
| `load_from_torch`, `load_causal_fno4d_from_torch`, `load_loglo_from_torch`           | `weight_transfer.py`                                                             | new                        |
| `build_model` (the model factory)                                                    | `workflow_mlx/_model.py`                                                         | `workflow_torch/_model.py` |

How closely they agree, from the tests:

| check                                                                            | test file                                | result                                      |
| -------------------------------------------------------------------------------- | ---------------------------------------- | ------------------------------------------- |
| the three 4D models vs PyTorch, from dense and from Tucker weights               | `test_compare_causal_loglo_torch_mlx.py` | relative difference < 1e-5 (measured ~5e-7) |
| Tucker (TFNO) weights into the dense MLX FNO, 2D/3D/4D                           | `test_weight_transfer.py`                | max difference < 1e-3                       |
| `CausalFNO4D(TauEta)`: causality, prefix truncation, T-independence              | `test_causal_fno_4d_mlx.py`              | 34 passed                                   |
| `LogLoTauEta`: Markovian in τ, η band, patch modes, gradient checkpointing       | `test_loglo_tau_eta_mlx.py`              | 39 passed                                   |
| every `model_type` builds and runs; `tau_grid_origin` equals the torch factory's | `test_workflow_model_mlx.py`             | 32 passed                                   |
| one training step updates every parameter; the checkpoint holds every parameter  | `test_training_mlx.py`                   | passed                                      |
| a mismatched architecture raises instead of transferring partially               | `test_weight_transfer.py`                | passed                                      |

All MLX test modules together: 219 passed ([MLX and C++](https://glacier-hic.github.io/glacier-ml-fno/mlx/#install-and-test)). Training on real data has run to completion with a decreasing loss; **no physics validation has been done**: the output has not been compared with reference hydro or checked for conservation.

## Not ported

| model or feature                                                                         | why                                                                                                                                             |
| ---------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| training a factorized model (TFNO: Tucker, CP, TT)                                       | needs `tltorch`'s `FactorizedTensor`, which has no MLX equivalent. A *trained* Tucker checkpoint loads exactly: the loaders densify the factors |
| `UNO`, `output_scaling_factor`                                                           | need `resample`; no longer blocked (`mlx.nn.Upsample` matches trilinear interpolation to 2.4e-7), not done                                      |
| `RNO`                                                                                    | needs `RNOBlock`; MLX has `nn.LSTM` and `nn.GRU`                                                                                                |
| `SFNO`, `SphericalConv`, DISCO layers (`LocalNO`)                                        | need `torch_harmonics`, which has no MLX port                                                                                                   |
| `FNOGNO`, `GINO`, `CODANO`, `GNOBlock`                                                   | need scatter operations, which MLX lacks                                                                                                        |
| normalization layers (`AdaIN`, `InstanceNorm`), `preactivation` blocks, `domain_padding` | not done; no blocker                                                                                                                            |
| `H1Loss` for d > 4                                                                       | the MLX `H1Loss` stops at d = 4                                                                                                                 |

## Known gaps

- **Dense weights only.** All MLX spectral layers are dense: `factorization="tucker"` raises instead of being ignored. At the production setting (`hidden_channels=16`, `n_modes_spatial=(32, 32, 16)`, `patch_size=(16, 16, 8)`, `n_layers=7`) a dense `LogLoTauEta` has about 17.5 times the parameters of a `rank=0.05` PyTorch one (~150 MB of weights, ~300 MB of AdamW state). Scale `hidden_channels` or `n_modes_spatial` down for MLX training. A fresh MLX 4D model is therefore not comparable with a fresh PyTorch one; compare from transferred weights.
- **The LR schedule is per epoch.** `Trainer.train(scheduler=...)` takes a callable `lr(epoch)`, such as `neuralop_mlx.training.cosine_annealing(lr, T_max)` (PyTorch's `CosineAnnealingLR`), or an object with `.step()`. An MLX schedule set as the optimizer's learning rate (`mlx.optimizers.cosine_decay`) counts batches instead ([MLX training](https://glacier-hic.github.io/glacier-ml-fno/mlx/training/#the-learning-rate)).
- **No float16.** `Trainer(mixed_precision=True)` does nothing: MLX's float16 has no complex type, so the spectral contraction stays float32.
- **No wandb, no distributed training.** Both flags print a warning and are ignored.
- **`H1Loss` boundaries.** Periodic finite differences (`mx.roll`) by default; the non-periodic case uses a replicated boundary that differs slightly from PyTorch's.
- **An MLX bug worked around.** In MLX 0.31.2, `array.at[...].add` with two or more multi-element slices writes to the wrong places; `SpectralConvND` uses `mx.pad` instead.
- **A changed projection width.** The MLX `FNO` sized its projection MLP as `out_channels * projection_channel_ratio`; it is now `hidden_channels * projection_channel_ratio`, as in PyTorch. Transfers were never affected. An MLX-native checkpoint trained before the fix needs `projection_channels=round(out_channels * projection_channel_ratio)`.

## Traps found during the port

Each of these produced wrong results without an error. The fixes are in the code and most are guarded by a test; they matter for anyone porting a new model.

| trap                            | what happened                                                                                                                | what the port does                                                                            |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| complex weights in AdamW        | MLX's AdamW computes `g * g`, which for a complex gradient is not                                                            | g                                                                                             |
| lazy evaluation                 | MLX evaluates on demand; a branch on an unevaluated array goes wrong silently                                                | `mx.eval(...)` before reading a value                                                         |
| `mx.checkpoint`                 | differentiates only with respect to its inputs: the parameters got zero gradients and identical loss                         | `mlx.nn.utils.checkpoint`; guarded by `test_checkpointed_gradients_match`                     |
| underscore attributes           | `parameters()` skips attributes named `_...`: a submodule stored as `self._fno` was neither trained nor saved                | never an underscore for a submodule; a test compares checkpoint and parameter counts          |
| fresh initialization            | the MLX `SpectralConvND` started 48 times smaller than torch's                                                               | `init_std="torch"`, the default of the three 4D models                                        |
| `mx.std`                        | `ddof=0` by default, torch's `std` `ddof=1`                                                                                  | `mx.std(..., ddof=1)` where torch code is ported                                              |
| permissive weight transfer      | assigning a differently shaped array rebuilds an MLX `nn.Linear` instead of failing                                          | the 4D loaders assert shapes and list unused keys; verify architectures by constructed shapes |
| activation order in `FNOBlocks` | both skips must take the block's original input, and the last layer has no nonlinearity; otherwise outputs differ by 0.1–0.4 | as PyTorch's `forward_with_postactivation`                                                    |

## The MLX workflow to come

`workflow_mlx/train.py` today is a plain-FNO, trajectory-only test ([MLX training (test)](https://glacier-hic.github.io/glacier-ml-fno/mlx/training/index.md)). The full workflow mirrors `workflow_torch`. Most of the shared code is already backend-aware: `build_dataloaders(backend="mlx")`, the collate in all four windowing modes, the normalizers, downsampling, `run_inference(backend="mlx")`, the metrics of `model_eval`, the run log, the checkpoint helpers (`save_last_checkpoint` writes safetensors for MLX) and the memory reports. The one shared module that is PyTorch only is `glacierfno/rollout.py`.

| phase | deliverable                                                                                                                           | gate                                                                                              |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| 0     | the `_model` import collision (both workflow folders have a `_model.py`; whichever is first on `sys.path` wins); a `backend: mlx` key | `test_workflow_model_mlx.py` green; both factories importable in one process                      |
| 1     | the learning-rate schedule                                                                                                            | loss decreases over ≥ 3 epochs with a decaying LR                                                 |
| 2     | `workflow_mlx/train.py` for every model type and windowing mode                                                                       | one epoch in each of the four windowing modes; `embedding_grid.json` equal to the torch run's     |
| 3     | `workflow_mlx/resume.py`                                                                                                              | the loss continues from the recorded value                                                        |
| 4     | `rollout.py` backend-aware                                                                                                            | MLX and torch rollouts from transferred weights agree to ~1e-5 relative; `rollout_gap` reproduces |
| 5     | `workflow_mlx/evaluate.py`, including evaluation of a PyTorch-trained checkpoint on MLX                                               | metrics match the torch run within the tolerances of `README_eval_metric.md`                      |

Phase 4 carries the real correctness risk: a rollout compounds a per-step difference, so it is to be tested as a whole trajectory, not as one step.

## The neuralop_mlx API

`import neuralop_mlx` exports the models (`FNO`, `FNOTauEta`, `CausalFNO4D`, `CausalFNO4DTauEta`, `LogLoTauEta`), their helpers (`make_tau_tensor`, `make_eta_tensor`, `verify_causality`, `eta_band_limit`), `Trainer`, `AdamW`, `LpLoss`, `H1Loss`, `CombinedTemporalLoss` and the three weight loaders.

```python
import mlx.core as mx
from neuralop_mlx import FNO, LogLoTauEta, load_from_torch, load_loglo_from_torch

model = FNO(n_modes=[32, 32, 16, 16], in_channels=4, out_channels=4,
            hidden_channels=16, projection_channel_ratio=2)
load_from_torch("best_model_state_dict.pt", model)   # a checkpoint path or a live torch module
out = model(x)                                        # x: mx.array (B, 4, X, Y, Z, T)
mx.eval(out)                                          # MLX is lazy

loglo = LogLoTauEta(in_channels=4, out_channels=4, hidden_channels=16,
                    n_modes_spatial=(32, 32, 16), patch_size=(16, 16, 8),
                    tau_min=0.58, dtau=0.1, eta_min=-5.0, deta=0.3125)
load_loglo_from_torch("best_model_state_dict.pt", loglo)   # Tucker densified on the way in
```

### Weight transfer

### `neuralop_mlx.weight_transfer`

Load weights from a trained PyTorch FNO into an MLX FNO.

Typical usage

From a live PyTorch model object::

```text
from neuralop_mlx.weight_transfer import load_from_torch
mlx_model = load_from_torch(pt_model, mlx_model)
```

From a saved checkpoint (.pt / .pth)::

```text
mlx_model = load_from_torch("best_model.pt", mlx_model)
```

The function returns the same mlx_model with weights updated in place and calls mx.eval() so the arrays are immediately materialised.

Architecture constraints

Both models must have been constructed with the same hyperparameters: n_modes, in_channels, out_channels, hidden_channels, n_layers, lifting_channel_ratio, projection_channel_ratio, use_channel_mlp.

Weight layout differences handled automatically

| PyTorch                                  | MLX                                    |
| ---------------------------------------- | -------------------------------------- |
| convs[i].weight.tensor (complex64)       | convs[i].weight_r + weight_i (float)   |
| convs[i].bias shape (C,1,..,1)           | convs[i].bias shape (1,C,1,..,1)       |
| fno_skips[i].conv.weight (out,in,1)      | fno_skips[i].linear.weight (out,in)    |
| channel_mlp[i].fcs[j].weight (out,in,1)  | channel_mlps[i].fcs[j].weight (out,in) |
| channel_mlp_skips[i].weight (1,C,1,..)   | mlp_skips[i].alpha (C,)                |
| lifting/projection fcs[j].weight (o,i,1) | same but (o,i) — Conv1d→Linear         |

#### `load_from_torch(source, mlx_model, map_location='cpu')`

Transfer weights from a PyTorch FNO to an MLX FNO.

Parameters:

- **`source`** (`str | Path | dict | Module`) – A path to a checkpoint (torch.save(model.state_dict(), path) or a dict with model_state_dict), such a dict itself, or a live PyTorch model object.
- **`mlx_model`** (`FNO`) – The target MLX model (already constructed with matching architecture).
- **`map_location`** (`str`, default: `'cpu'` ) – Passed to torch.load when loading from a file. Default "cpu".

Returns:

- **`mlx_model`** ( `FNO` ) – Same object, weights updated in place.

#### `load_causal_fno4d_from_torch(source, mlx_model, map_location='cpu')`

Transfer a torch `CausalFNO4D` or `CausalFNO4DTauEta` into its MLX twin.

Tucker-factorized spectral weights are densified on the way in (the MLX `SpectralConvND` is dense-only), which is exact — the reconstructed tensor is the same operator.

Parameters:

- **`source`** (`str | Path | Module`) – Checkpoint path or a live torch model.
- **`mlx_model`** (`CausalFNO4D | CausalFNO4DTauEta`) – Target, already constructed with matching hyperparameters.

#### `load_loglo_from_torch(source, mlx_model, map_location='cpu')`

Transfer a torch `LogLoTauEta` into its MLX twin.

Tucker-factorized spectral weights (the torch default, `rank=0.05`) are densified on the way in, which is exact — the reconstructed tensor is the same operator. The MLX `SpectralConvND` has no factorized path.

The one mapping worth reading twice: torch's branch MLPs are `nn.Sequential(Pointwise, GELU, Pointwise)`, so their Linears live at `net.0` and `net.**2**` — index 1 is the GELU. The MLX side names them `fc1`/`fc2` precisely so this cannot be misread as 0/1.

Parameters:

- **`source`** (`str | Path | Module`) – Checkpoint path or a live torch model.
- **`mlx_model`** (`LogLoTauEta`) – Target, already constructed with matching hyperparameters.

### Models

### `neuralop_mlx.models.fno`

MLX FNO model — mirrors neuralop/models/fno.py (FNO class).

Supports arbitrary spatial dimensionality (1D–4D+) via n_modes tuple length. Dense weights only (no Tucker/CP/TT factorization).

#### `FNO(n_modes, in_channels: int, out_channels: int, hidden_channels: int, n_layers: int = 4, lifting_channel_ratio: float = 2, projection_channel_ratio: float = 2, projection_channels: int = None, positional_embedding: str = 'grid', non_linearity=None, fno_skip: str = 'linear', channel_mlp_skip: str = 'soft-gating', use_channel_mlp: bool = True, channel_mlp_expansion: float = 0.5, channel_mlp_dropout: float = 0.0)`

Bases: `Module`

Fourier Neural Operator (N-dimensional, real-data path).

Architecture: GridEmbeddingND → Lifting MLP → n_layers × FNOBlock → Projection MLP

Parameters:

- **`n_modes`** (`tuple/list of int`) – Fourier modes per spatial dimension. len(n_modes) determines n_dim.
- **`in_channels`** (`int`) –
- **`out_channels`** (`int`) –
- **`hidden_channels`** (`int`) – Width of the FNO layers.
- **`n_layers`** (`int`, default: `4` ) –
- **`lifting_channel_ratio`** (`float`, default: `2` ) – Lifting MLP hidden width = hidden_channels * lifting_channel_ratio.
- **`projection_channel_ratio`** (`float`, default: `2` ) – Projection MLP hidden width = hidden_channels * projection_channel_ratio, matching the PyTorch FNO. (Before this was fixed, the MLX port used out_channels * ratio, giving a much narrower head whenever out_channels < hidden_channels.)
- **`projection_channels`** (`int`, default: `None` ) – Explicit projection MLP hidden width; overrides the ratio. Pass round(out_channels * projection_channel_ratio) to reproduce a model built by a pre-fix version of this file.
- **`positional_embedding`** (`str or None`, default: `'grid'` ) – "grid" to append coordinate grids, None to skip.
- **`non_linearity`** (`callable`, default: `nn.gelu` ) –
- **`fno_skip`** (`str`, default: `"linear"` ) –
- **`channel_mlp_skip`** (`str`, default: `"soft-gating"` ) –
- **`use_channel_mlp`** (`bool`, default: `True` ) –
- **`channel_mlp_expansion`** (`float`, default: `0.5` ) –

### `neuralop_mlx.models.fno_tau_eta`

FNOTauEta (MLX) — FNO extended with sinusoidal τ/η positional embeddings.

Mirrors external/neuraloperator-4d-2.0.0/neuralop/models/fno_tau_eta.py in the MLX backend. See that file for full design notes.

Tensor layout: (B, C, X, Y, Z, T) Z — spacetime rapidity η_s (axis 4) T — proper time τ (axis 5)

#### `FNOTauEta(in_channels: int, out_channels: int, hidden_channels: int, n_modes, n_layers: int = 6, tau_max: float = 12.4, eta_max: float = 4.0, tau_min: float = None, dtau: float = None, eta_min: float = None, deta: float = None, **fno_kwargs)`

Bases: `Module`

FNO with sinusoidal τ/η positional embeddings for Milne-coordinate hydro.

Parameters:

- **`in_channels`** (`int`) – Physical input channels (e.g. 4 for ed, vx, vy, vz).
- **`out_channels`** (`int`) – Physical output channels.
- **`hidden_channels`** (`int`) – FNO hidden width.
- **`n_modes`** (`tuple/list of 4 ints`) – Fourier mode cutoffs (mx, my, m_eta, m_tau).
- **`n_layers`** (`int`, default: `6` ) – Number of FNO layers.
- **`tau_max`** (`float`, default: `12.4` ) – Reference proper time [fm/c].
- **`eta_max`** (`float`, default: `4.0` ) – |η| range.
- **`tau_min`** (`float`, default: `None` ) – Physical τ grid origin and spacing (NormFn3d metadata). When set, a τ grid is built from them via make_tau_tensor() whenever the model is called without an explicit tau.
- **`dtau`** (`float`, default: `None` ) – Physical τ grid origin and spacing (NormFn3d metadata). When set, a τ grid is built from them via make_tau_tensor() whenever the model is called without an explicit tau.
- **`eta_min`** (`float`, default: `None` ) – Physical η grid origin and spacing. Used the same way for eta.
- **`deta`** (`float`, default: `None` ) – Physical η grid origin and spacing. Used the same way for eta.
- **`**fno_kwargs`** – Forwarded to the underlying FNO.

Notes

tau_max and eta_max are stored as plain attributes. The MLX trainer's checkpoint() method saves them as rank-0 tensors (keys "\_tau_max" / "\_eta_max") alongside the model weights so they are available at load time. The grid params (tau_min, dtau, eta_min, deta) are persisted via the embedding_grid.json sidecar written by the training script.

### `neuralop_mlx.models.causal_fno_4d`

causal_fno_4d (MLX) — 4D FNO with a structurally causal time axis.

MLX transcription of `external/neuraloperator-4d-2.0.0/neuralop/models/causal_fno_4d.py`. See that file for the full design notes; the physics argument in one paragraph:

The standard FNO applies a single FFT-based spectral convolution jointly over all four axes (X, Y, Z, T). That assumes periodicity and a two-sided receptive field along T, neither of which fits an initial-value problem like viscous relativistic hydrodynamics. This module replaces the joint 4D spectral convolution with a 3D spectral convolution over (X, Y, Z) applied at each τ independently, plus an explicit dilated causal Conv1d along T at each spatial point. With K=2 and a doubling dilation schedule, L layers give a causal receptive field of 2^L τ-steps.

Tensor layout throughout: `(B, C, X, Y, Z, T)`.

Two classes are provided:

CausalFNO4D — base model (no coordinate embeddings). CausalFNO4DTauEta — adds sinusoidal τ/η positional embeddings using the same two-part injection as FNOTauEta: 4 sinusoidal input channels + per-block TauBias/EtaBias.

Porting notes

- `SpectralConv` becomes `neuralop_mlx.layers.spectral_convolution.SpectralConvND`, which is **dense only**. Tucker-factorized torch checkpoints are densified at load time by `weight_transfer._get_complex_weight`; a freshly constructed MLX model therefore has more parameters than its `rank=0.05` torch counterpart.
- The torch `nn.Conv3d(kernel_size=1)` spatial skip becomes an `nn.Linear` applied pointwise. It is the same map, avoids two 5D transposes per block, and sidesteps the batch-shape kernel-selection instability recorded in `PLAN_LogLo_CNO_deviations.md` D2.
- Submodules are **never** stored under a leading-underscore attribute name: `mlx.nn.Module.parameters()` silently omits those, which would leave the trunk untrainable and absent from checkpoints.

#### `CausalFNO4D(in_channels: int, out_channels: int, hidden_channels: int, n_modes_spatial, n_layers: int = 7, t_kernel_size: int = 2, dilation_schedule: str = 'double', factorization=None, rank: float = 1.0, init_std='torch')`

Bases: `Module`

4D Fourier Neural Operator with a structurally causal time axis.

Parameters:

- **`in_channels`** (`int`) – Channel widths of the model input / output.
- **`out_channels`** (`int`) – Channel widths of the model input / output.
- **`hidden_channels`** (`int`) – Width of the latent representation between lift and projection.
- **`n_modes_spatial`** (`tuple of int, length 3`) – Spectral modes along (X, Y, Z) in every block.
- **`n_layers`** (`int`, default: `7` ) – Number of CausalTimeFNOBlocks. With K=2 and dilation_schedule="double" the temporal receptive field is 2\*\*n_layers.
- **`t_kernel_size`** (`int`, default: `2` ) – Kernel size of the causal temporal convolution in every block (K).
- **`dilation_schedule`** (`str`, default: `'double'` ) – "double" — dilations 1, 2, 4, …, 2^(n_layers-1). RF = 2^n_layers. "constant" — all dilations = 1. RF = n_layers·(K-1) + 1.

Notes

`factorization` and `rank` are accepted for signature compatibility with the torch model and with YAML configs written for it, but the MLX `SpectralConvND` is dense-only, so anything other than `None`/`"dense"` raises rather than silently ignoring the request.

#### `CausalFNO4DTauEta(in_channels: int, out_channels: int, hidden_channels: int, n_modes_spatial, n_layers: int = 7, t_kernel_size: int = 2, dilation_schedule: str = 'double', factorization=None, rank: float = 1.0, tau_max: float = 12.4, eta_max: float = 4.0, tau_min: float = None, dtau: float = None, eta_min: float = None, deta: float = None, init_std='torch')`

Bases: `Module`

CausalFNO4D extended with sinusoidal τ/η positional embeddings.

Follows the same two-part injection pattern as FNOTauEta:

1. INPUT CONCATENATION: 4 sinusoidal channels (2 τ + 2 η) are appended to the physical input before the lifting MLP.
1. PER-BLOCK ADDITIVE BIAS: a small `Linear(2→C)` refreshes the positional signal after every block, preventing it from decaying with depth.

Parameters:

- **`in_channels`** (`int`) – Physical channel widths (τ/η channels are added internally).
- **`out_channels`** (`int`) – Physical channel widths (τ/η channels are added internally).
- **`hidden_channels`** (`int`) – FNO hidden width.
- **`n_modes_spatial`** (`tuple of int, length 3`) – Spectral modes along (X, Y, Z).
- **`n_layers`** (`int`, default: `7` ) – See CausalFNO4D.
- **`t_kernel_size`** (`int`, default: `7` ) – See CausalFNO4D.
- **`dilation_schedule`** (`int`, default: `7` ) – See CausalFNO4D.
- **`tau_max`** (`float`, default: `12.4` ) – Sinusoidal embedding normalisation scales.
- **`eta_max`** (`float`, default: `12.4` ) – Sinusoidal embedding normalisation scales.
- **`tau_min`** (`float`, default: `None` ) – Physical grid metadata. When set, __call__ builds the coordinate vectors from them if none are passed; without either it raises rather than inventing a grid.
- **`dtau`** (`float`, default: `None` ) – Physical grid metadata. When set, __call__ builds the coordinate vectors from them if none are passed; without either it raises rather than inventing a grid.
- **`eta_min`** (`float`, default: `None` ) – Physical grid metadata. When set, __call__ builds the coordinate vectors from them if none are passed; without either it raises rather than inventing a grid.
- **`deta`** (`float`, default: `None` ) – Physical grid metadata. When set, __call__ builds the coordinate vectors from them if none are passed; without either it raises rather than inventing a grid.

#### `make_tau_tensor(tau_min: float, dtau: float, n_tau: int, dtype=mx.float32) -> mx.array`

Physical τ values `(n_tau,)` matching NormFn3d grid metadata.

#### `make_eta_tensor(eta_min: float, deta: float, n_eta: int, dtype=mx.float32) -> mx.array`

Physical η values `(n_eta,)` matching NormFn3d grid metadata.

#### `verify_causality(model, shape=(1, 4, 8, 8, 8, 32), perturbation_step: int = None, tol: float = 1e-06, verbose: bool = True) -> bool`

Confirm that the model's output at τ is unaffected by input changes at τ' > τ.

Because causality is enforced by left-only padding in Conv1d, the violation should be at machine precision, not merely small. This is the empirical guard against an `mx.pad` width list written in the wrong order, which would produce an anti-causal model that still trains happily.

Returns:

- **`bool`** ( `True if causal, False otherwise.` ) –

### `neuralop_mlx.models.loglo_tau_eta`

LOGLO-FNO with τ/η coordinate conditioning (MLX) — a **spatial** 3+1D operator.

MLX transcription of `external/neuraloperator-4d-2.0.0/neuralop/models/loglo_tau_eta.py`. See that file for the full argument; the short version:

I/O stays `(B, C, X, Y, Z, T)` for collate/loss compatibility, but **T is purely a batch axis** — folded in at lifting, never mixed, unfolded at projection. A joint 4D `rfftn` assumes periodicity on τ, which is not periodic, and makes one set of spectral weights compromise between the early- and late-τ regimes.

`causal=False` (the default) has **no temporal stage at all**: position k of the output depends only on position k of the input. That is the right default for iterative rollout, and it is leak-proof under autoregressive windowing by construction. A *non-causal* temporal conv is the one configuration that leaks, so it is never offered. `causal=True` restores the dilated left-padded Conv1d of `CausalFNO4D`.

One trap this file inherits, and keeps handled

`SpectralConvND.n_modes` is the *total* mode count centred on DC and the constructor halves the last axis itself, so `n_modes_local` defaults to `patch_size` — passing `patch_size // 2` halves twice and leaves the local branch band-limited to roughly what the global branch already covers.

MLX-specific departures from the torch file

- `use_checkpoint` maps to `mlx.nn.utils.checkpoint`, **not** `mx.checkpoint`: the latter differentiates only w.r.t. its callable's inputs, so with a module's parameters closure-captured it returns an unchanged loss and exactly zero parameter gradients.
- The HFP noise uses `mx.std(..., ddof=1)`; MLX defaults to `ddof=0` where torch's `Tensor.std` defaults to `ddof=1`.
- Spectral weights are dense (`SpectralConvND` has no factorized path). Tucker torch checkpoints still load — `weight_transfer` densifies them, which is exact — but a fresh MLX model carries more parameters than a `rank=0.05` torch one.

#### `LogLoTauEta(in_channels: int, out_channels: int, hidden_channels: int, n_modes_spatial, patch_size=(16, 16, 8), local_branch: str = 'spectral', n_modes_local=None, n_layers: int = 7, factorization=None, rank: float = 1.0, tau_max: float = 12.4, eta_max: float = 4.0, tau_min: float = None, dtau: float = None, eta_min: float = None, deta: float = None, causal: bool = False, t_kernel_size: int = 2, dilation_schedule: str = 'double', use_delta_tau: bool = False, use_local_branch: bool = True, use_hfp_branch: bool = True, branch_sum: str = 'mean', hfp_pool: int = 4, hfp_noise_alpha: float = 0.025, use_checkpoint: bool = False, cno_cfg: dict = None, init_std='torch')`

Bases: `Module`

LOGLO-FNO over (X, Y, Z) with sinusoidal τ/η conditioning.

Parameters:

- **`in_channels`** (`int`) – Physical channel widths. Coordinate channels are added internally.
- **`out_channels`** (`int`) – Physical channel widths. Coordinate channels are added internally.
- **`hidden_channels`** (`int`) – Latent width C.
- **`n_modes_spatial`** (`tuple of int, length 3`) – Global-branch modes over (X, Y, Z). The third entry is stored halved by the rfft but resolves the same |k_eta| \<= n // 2 a 4D FNO does for the same entry — see eta_band_limit.
- **`patch_size`** (`tuple of int, length 3`, default: `(16, 16, 8)` ) – Local-branch patch (Px, Py, Pz). Must divide the grid exactly.
- **`local_branch`** (`('spectral', 'cno')`, default: `'spectral'` ) – 'cno' is reserved for the alias-free local convolution spike and is not implemented; it raises rather than silently falling back.
- **`n_modes_local`** (`tuple of int or None`, default: `None` ) – Modes kept per patch. None (default) means patch_size, i.e. every mode in the patch — LOGLO's defining property.
- **`n_layers`** (`int`, default: `7` ) – Spatial depth only. With causal=False there is no temporal receptive field.
- **`tau_max`** (`float`, default: `12.4` ) – Sinusoidal embedding scales.
- **`eta_max`** (`float`, default: `12.4` ) – Sinusoidal embedding scales.
- **`tau_min`** (`float`, default: `None` ) – Physical grid metadata. When set, __call__ builds the coordinate vectors from them if none are passed; without either, it raises rather than inventing a grid.
- **`dtau`** (`float`, default: `None` ) – Physical grid metadata. When set, __call__ builds the coordinate vectors from them if none are passed; without either, it raises rather than inventing a grid.
- **`eta_min`** (`float`, default: `None` ) – Physical grid metadata. When set, __call__ builds the coordinate vectors from them if none are passed; without either, it raises rather than inventing a grid.
- **`deta`** (`float`, default: `None` ) – Physical grid metadata. When set, __call__ builds the coordinate vectors from them if none are passed; without either, it raises rather than inventing a grid.
- **`causal`** (`bool`, default: `False` ) – False (default) — no temporal stage at all, T is a pure batch axis. True — a dilated left-padded Conv1d per block.
- **`t_kernel_size`** (`(int, str)`, default: `2` ) – Temporal conv parameters; used only when causal=True.
- **`dilation_schedule`** (`(int, str)`, default: `2` ) – Temporal conv parameters; used only when causal=True.
- **`use_local_branch`** (`bool`, default: `True` ) – The two branches LOGLO adds on top of the global spectral convolution. Both default True. Turning both off leaves a pure 3D spatial operator with τ/η conditioning — what PLAN_LogLo_CNO.md §5a calls "branches off", and what lets all four cells of that 2x2 run inside one class.
- **`use_hfp_branch`** (`bool`, default: `True` ) – The two branches LOGLO adds on top of the global spectral convolution. Both default True. Turning both off leaves a pure 3D spatial operator with τ/η conditioning — what PLAN_LogLo_CNO.md §5a calls "branches off", and what lets all four cells of that 2x2 run inside one class.
- **`branch_sum`** (`('mean', 'sum')`, default: `'mean'` ) – How the branches combine before entering the residual stream. 'mean' (default) averages them; 'sum' is the paper's Eq. 2 and this port's original behaviour. The sum is a defect at depth: the caller adds the result to a residual stream, so an unnormalised sum makes the increment scale with the branch count and compound over n_layers. Measured at n_layers=7: output std at init 28.7 with the global branch alone against 657 with all three. The three-branch cells then start ~100x worse in loss and cannot be compared with the others at a shared learning rate. 'mean' is exactly the identity when only the global branch is active. See PLAN_LogLo_CNO_deviations.md D5.
- **`use_delta_tau`** (`bool`, default: `False` ) – Add 2 channels embedding the local Δτ. A constructor kwarg, not a forward one: it changes the lift width and therefore the state dict. Inert on a uniform τ grid, where Δτ is a constant the lift absorbs.
- **`hfp_pool`** (`int`, default: `4` ) – AvgPool3d kernel/stride for the high-frequency extractor.
- **`hfp_noise_alpha`** (`float`, default: `0.025` ) – HF-adaptive input noise during training (Appendix E). 0 disables it.
- **`use_checkpoint`** (`bool`, default: `False` ) – Gradient-checkpoint each block, trading recompute for activation memory.

#### `eta_band_limit(n_modes)`

Highest `|k|` a `SpectralConvND` retains on an axis asked for `n` modes.

The same on every axis, whether or not the rfft lands on it: a full-FFT axis keeps `n` signed coefficients spanning `-n/2 .. n/2-1`, and the rfft axis keeps `n//2+1` non-negative ones spanning `0 .. n/2`. Both are `|k| <= n // 2`.

Use it to check that a 3D spatial config resolves the same η wavelengths as a 4D one, instead of comparing stored coefficient counts, which differ by the redundant half and say nothing about resolution.

### Training

### `neuralop_mlx.training.trainer`

Minimal MLX Trainer — mirrors the public interface of neuralop Trainer.

Key differences from PyTorch version:

- Uses mlx.nn.value_and_grad for gradient computation (no .backward())
- mx.eval() must be called to materialise lazy computations
- Checkpoint via mx.save_safetensors / mx.load
- No DDP or wandb (minimal scope)
- Mixed precision: model runs in float32; SpectralConv weight contraction can be optionally cast to float16 (handled in SpectralConvND if requested)

#### `Trainer(*, model, n_epochs: int, device: str = 'gpu', eval_interval: int = 1, verbose: bool = True, mixed_precision: bool = False, wandb_log: bool = False, use_distributed: bool = False, log_fn=None)`

##### `train(train_loader, test_loaders: Dict, optimizer, scheduler=None, regularizer=False, training_loss=None, eval_losses: Dict = None, save_dir: Union[str, Path] = './ckpt', save_best: Optional[str] = None, min_save_epoch: int = 0, start_epoch: int = 0, **kwargs)`

Train for `n_epochs` epochs.

`scheduler`: the learning-rate schedule, stepped once per epoch as in PyTorch. Either a callable `epoch -> lr` (e.g. `neuralop_mlx.training.cosine_annealing`), evaluated at the start of every epoch and written into `optimizer.learning_rate`, or an object with `.step()`, called after every epoch. `None` keeps the optimizer's rate. `start_epoch`: the epoch the schedule starts from (a resumed run continues it).

### `neuralop_mlx.training.losses`

LpLoss, H1Loss, CombinedTemporalLoss — MLX loss functions for FNO training.

LpLoss / H1Loss are ports of neuralop/losses/data_losses.py (d=1..4). CombinedTemporalLoss is an MLX port of glacierfno/LossFn.py for 3+1D tensors.

#### `LpLoss(d: int = 1, p: float = 2, reduction: str = 'sum', eps: float = 1e-08)`

Relative Lp norm loss.

Matches neuralop LpLoss with reduction="sum".

Parameters:

- **`d`** (`int`, default: `1` ) – Number of spatial dimensions to include in the norm (last d dims).
- **`p`** (`int or float`, default: `2` ) –
- **`reduction`** (`(str, 'sum' or 'mean')`, default: `'sum'` ) –
- **`eps`** (`float, small constant to avoid division by zero`, default: `1e-08` ) –

##### `abs(x, y)`

Absolute Lp norm.

##### `rel(x, y)`

Relative Lp norm: ||x-y||\_p / (||y||\_p + eps).

#### `H1Loss(d: int = 1, reduction: str = 'sum', eps: float = 1e-08, periodic_in_x: bool = True, periodic_in_y: bool = True, periodic_in_z: bool = True, periodic_in_t: bool = True)`

Relative H1 Sobolev norm loss (function + all first-order derivatives).

Matches neuralop H1Loss. Supports d=1,2,3,4.

Derivatives are computed via finite differences (periodic by default).

##### `abs(x, y)`

Absolute H1 norm.

##### `rel(x, y)`

Relative H1 norm: ||x-y||\_H1 / (||y||\_H1 + eps).

#### `CombinedTemporalLoss(alpha: float = 1.0, beta: float = 1.0, preset: str = 'h1', mode: Mode = 'relative', l2_mode: Optional[Mode] = None, grad_mode: Optional[Mode] = None, tau_weights: Optional[mx.array] = None, eps: float = 1e-08, reduction: str = 'mean')`

Combined temporally-weighted L² + spatial-gradient loss for 3+1D FNO.

MLX port of glacierfno/LossFn.CombinedTemporalLoss. Tensor layout: (B, C, X, Y, Z, T).

Loss

```text
L = α · L_value  +  β · L_grad
```

where each component is computed per τ-slice and weighted-summed over T:

```text
Relative:   L_value(t) = Σ |û_t - u_t|²  /  Σ |u_t|²
Absolute:   L_value(t) = mean |û_t - u_t|²

Relative:   L_grad(t)  = Σ |∇(û_t-u_t)|²  /  Σ |∇u_t|²
Absolute:   L_grad(t)  = mean |∇(û_t-u_t)|²
```

Parameters:

- **`alpha`** (`float`, default: `1.0` ) – Weights on the L² and gradient components respectively.
- **`beta`** (`float`, default: `1.0` ) – Weights on the L² and gradient components respectively.
- **`preset`** (`str`, default: `'h1'` ) – Named (α, β) pair — 'l2', 'h1', 'grad_focus', 'smooth', 'boundary', 'custom'.
- **`mode`** (`('relative', 'absolute')`, default: `'relative'` ) – Applied to both components; overridden per-component by l2_mode/grad_mode.
- **`l2_mode`** (`('relative', 'absolute')`, default: `'relative'` ) – Per-component mode overrides.
- **`grad_mode`** (`('relative', 'absolute')`, default: `'relative'` ) – Per-component mode overrides.
- **`tau_weights`** (`mx.array of shape (T,)`, default: `None` ) – L1-normalised temporal quadrature weights. Uniform 1/T by default.
- **`eps`** (`float`, default: `1e-08` ) – Denominator stabiliser for relative mode.
- **`reduction`** (`('mean', 'sum')`, default: `'mean'` ) – Aggregation over the batch dimension.

##### `forward_dict(pred: mx.array, target: mx.array) -> Dict[str, mx.array]`

Full forward pass returning all loss components.

Parameters:

- **`pred`** (`(array, shape(B, C, X, Y, Z, T))`) –
- **`target`** (`(array, shape(B, C, X, Y, Z, T))`) –

Returns:

- `dict with keys 'total', 'l2', 'grad', 'h1'` –

##### `as_eval_dict() -> Dict[str, object]`

Per-component callables for logging 'l2', 'grad', 'h1' per epoch.

### `neuralop_mlx.training.adamw`

Thin wrapper around mlx.optimizers.AdamW with a PyTorch-compatible interface.

#### `AdamW(params=None, lr: float = 0.001, weight_decay: float = 0.01, betas=(0.9, 0.999), eps: float = 1e-08)`

Create an MLX AdamW optimizer.

The `params` argument is accepted for API compatibility with the PyTorch version but is ignored (MLX optimizers receive parameters at update time).
