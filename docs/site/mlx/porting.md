# Porting status

What of the PyTorch stack runs in MLX, how closely it agrees, what is missing, and what the
full MLX workflow still needs. The developer's reference is
[`docs/PORTING_NOTES.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/PORTING_NOTES.md),
the user's guide to the package
[`docs/README_mlx.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_mlx.md),
and the workflow plan
[`workflow_mlx/PLAN_train_mlx.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/workflow_mlx/PLAN_train_mlx.md).

## Ported and tested

| component | MLX file (`python/neuralop_mlx/`) | PyTorch source |
|---|---|---|
| `FNO` (dense weights, N-dimensional) | `models/fno.py` | `models/fno.py` |
| `SpectralConvND`, `FNOBlocks`, `ChannelMLP` | `layers/spectral_convolution.py`, `layers/fno_block.py`, `layers/channel_mlp.py` | `layers/` |
| `GridEmbeddingND`, skip connections (`LinearSkip`, `SoftGatingSkip`, `IdentitySkip`) | `layers/embeddings.py`, `layers/skip_connections.py` | `layers/` |
| `FNOTauEta`, `TauBias`, `EtaBias` | `models/fno_tau_eta.py`, `layers/embeddings.py` | `models/fno_tau_eta.py` |
| `CausalFNO4D`, `CausalFNO4DTauEta`, `CausalTemporalConv1d` | `models/causal_fno_4d.py`, `layers/causal_temporal.py` | `models/causal_fno_4d.py` |
| `LogLoTauEta`, `LogLoBlock`, `HFPExtractor3D` | `models/loglo_tau_eta.py`, `layers/loglo_block.py` | `models/loglo_tau_eta.py` |
| `Trainer`, `AdamW`, `LpLoss`, `H1Loss` | `training/` | `training/`, `losses/` |
| `CombinedTemporalLoss` | `training/losses.py` | `glacierfno/LossFn.py` |
| `load_from_torch`, `load_causal_fno4d_from_torch`, `load_loglo_from_torch` | `weight_transfer.py` | new |
| `build_model` (the model factory) | `workflow_mlx/_model.py` | `workflow_torch/_model.py` |

How closely they agree, from the tests:

| check | test file | result |
|---|---|---|
| the three 4D models vs PyTorch, from dense and from Tucker weights | `test_compare_causal_loglo_torch_mlx.py` | relative difference < 1e-5 (measured ~5e-7) |
| Tucker (TFNO) weights into the dense MLX FNO, 2D/3D/4D | `test_weight_transfer.py` | max difference < 1e-3 |
| `CausalFNO4D(TauEta)`: causality, prefix truncation, T-independence | `test_causal_fno_4d_mlx.py` | 34 passed |
| `LogLoTauEta`: Markovian in τ, η band, patch modes, gradient checkpointing | `test_loglo_tau_eta_mlx.py` | 39 passed |
| every `model_type` builds and runs; `tau_grid_origin` equals the torch factory's | `test_workflow_model_mlx.py` | 32 passed |
| one training step updates every parameter; the checkpoint holds every parameter | `test_training_mlx.py` | passed |
| a mismatched architecture raises instead of transferring partially | `test_weight_transfer.py` | passed |

All MLX test modules together: 219 passed ([MLX and C++](index.md#install-and-test)).
Training on real data has run to completion with a decreasing loss; **no physics validation
has been done**: the output has not been compared with reference hydro or checked for
conservation.

## Not ported

| model or feature | why |
|---|---|
| training a factorized model (TFNO: Tucker, CP, TT) | needs `tltorch`'s `FactorizedTensor`, which has no MLX equivalent. A *trained* Tucker checkpoint loads exactly: the loaders densify the factors |
| `UNO`, `output_scaling_factor` | need `resample`; no longer blocked (`mlx.nn.Upsample` matches trilinear interpolation to 2.4e-7), not done |
| `RNO` | needs `RNOBlock`; MLX has `nn.LSTM` and `nn.GRU` |
| `SFNO`, `SphericalConv`, DISCO layers (`LocalNO`) | need `torch_harmonics`, which has no MLX port |
| `FNOGNO`, `GINO`, `CODANO`, `GNOBlock` | need scatter operations, which MLX lacks |
| normalization layers (`AdaIN`, `InstanceNorm`), `preactivation` blocks, `domain_padding` | not done; no blocker |
| `H1Loss` for d > 4 | the MLX `H1Loss` stops at d = 4 |

## Known gaps

- **Dense weights only.** All MLX spectral layers are dense: `factorization="tucker"` raises
  instead of being ignored. At the production setting (`hidden_channels=16`,
  `n_modes_spatial=(32, 32, 16)`, `patch_size=(16, 16, 8)`, `n_layers=7`) a dense `LogLoTauEta`
  has about 17.5 times the parameters of a `rank=0.05` PyTorch one (~150 MB of weights,
  ~300 MB of AdamW state). Scale `hidden_channels` or `n_modes_spatial` down for MLX training.
  A fresh MLX 4D model is therefore not comparable with a fresh PyTorch one; compare from
  transferred weights.
- **The LR schedule is per epoch.** `Trainer.train(scheduler=...)` takes a callable
  `lr(epoch)`, such as `neuralop_mlx.training.cosine_annealing(lr, T_max)` (PyTorch's
  `CosineAnnealingLR`), or an object with `.step()`. An MLX schedule set as the optimizer's
  learning rate (`mlx.optimizers.cosine_decay`) counts batches instead
  ([MLX training](training.md#the-learning-rate)).
- **No float16.** `Trainer(mixed_precision=True)` does nothing: MLX's float16 has no complex
  type, so the spectral contraction stays float32.
- **No wandb, no distributed training.** Both flags print a warning and are ignored.
- **`H1Loss` boundaries.** Periodic finite differences (`mx.roll`) by default; the
  non-periodic case uses a replicated boundary that differs slightly from PyTorch's.
- **An MLX bug worked around.** In MLX 0.31.2, `array.at[...].add` with two or more
  multi-element slices writes to the wrong places; `SpectralConvND` uses `mx.pad` instead.
- **A changed projection width.** The MLX `FNO` sized its projection MLP as
  `out_channels * projection_channel_ratio`; it is now
  `hidden_channels * projection_channel_ratio`, as in PyTorch. Transfers were never affected.
  An MLX-native checkpoint trained before the fix needs
  `projection_channels=round(out_channels * projection_channel_ratio)`.

## Traps found during the port

Each of these produced wrong results without an error. The fixes are in the code and most
are guarded by a test; they matter for anyone porting a new model.

| trap | what happened | what the port does |
|---|---|---|
| complex weights in AdamW | MLX's AdamW computes `g * g`, which for a complex gradient is not \|g\|²: NaN at the first step | every complex weight is stored as two float32 arrays, `weight_r` and `weight_i` |
| lazy evaluation | MLX evaluates on demand; a branch on an unevaluated array goes wrong silently | `mx.eval(...)` before reading a value |
| `mx.checkpoint` | differentiates only with respect to its inputs: the parameters got zero gradients and identical loss | `mlx.nn.utils.checkpoint`; guarded by `test_checkpointed_gradients_match` |
| underscore attributes | `parameters()` skips attributes named `_...`: a submodule stored as `self._fno` was neither trained nor saved | never an underscore for a submodule; a test compares checkpoint and parameter counts |
| fresh initialization | the MLX `SpectralConvND` started 48 times smaller than torch's | `init_std="torch"`, the default of the three 4D models |
| `mx.std` | `ddof=0` by default, torch's `std` `ddof=1` | `mx.std(..., ddof=1)` where torch code is ported |
| permissive weight transfer | assigning a differently shaped array rebuilds an MLX `nn.Linear` instead of failing | the 4D loaders assert shapes and list unused keys; verify architectures by constructed shapes |
| activation order in `FNOBlocks` | both skips must take the block's original input, and the last layer has no nonlinearity; otherwise outputs differ by 0.1–0.4 | as PyTorch's `forward_with_postactivation` |

## The MLX workflow to come

`workflow_mlx/train.py` today is a plain-FNO, trajectory-only test
([MLX training (test)](training.md)). The full workflow mirrors `workflow_torch`. Most of
the shared code is already backend-aware: `build_dataloaders(backend="mlx")`, the collate in
all four windowing modes, the normalizers, downsampling, `run_inference(backend="mlx")`, the
metrics of `model_eval`, the run log, the checkpoint helpers (`save_last_checkpoint` writes
safetensors for MLX) and the memory reports. The one shared module that is PyTorch only is
`glacierfno/rollout.py`.

| phase | deliverable | gate |
|---|---|---|
| 0 | the `_model` import collision (both workflow folders have a `_model.py`; whichever is first on `sys.path` wins); a `backend: mlx` key | `test_workflow_model_mlx.py` green; both factories importable in one process |
| 1 | the learning-rate schedule | loss decreases over ≥ 3 epochs with a decaying LR |
| 2 | `workflow_mlx/train.py` for every model type and windowing mode | one epoch in each of the four windowing modes; `embedding_grid.json` equal to the torch run's |
| 3 | `workflow_mlx/resume.py` | the loss continues from the recorded value |
| 4 | `rollout.py` backend-aware | MLX and torch rollouts from transferred weights agree to ~1e-5 relative; `rollout_gap` reproduces |
| 5 | `workflow_mlx/evaluate.py`, including evaluation of a PyTorch-trained checkpoint on MLX | metrics match the torch run within the tolerances of `README_eval_metric.md` |

Phase 4 carries the real correctness risk: a rollout compounds a per-step difference, so it is
to be tested as a whole trajectory, not as one step.

## The neuralop_mlx API

`import neuralop_mlx` exports the models (`FNO`, `FNOTauEta`, `CausalFNO4D`,
`CausalFNO4DTauEta`, `LogLoTauEta`), their helpers (`make_tau_tensor`, `make_eta_tensor`,
`verify_causality`, `eta_band_limit`), `Trainer`, `AdamW`, `LpLoss`, `H1Loss`,
`CombinedTemporalLoss` and the three weight loaders.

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

::: neuralop_mlx.weight_transfer
    options:
      members: [load_from_torch, load_causal_fno4d_from_torch, load_loglo_from_torch]

### Models

::: neuralop_mlx.models.fno
    options:
      members: [FNO]

::: neuralop_mlx.models.fno_tau_eta
    options:
      members: [FNOTauEta]

::: neuralop_mlx.models.causal_fno_4d
    options:
      members: [CausalFNO4D, CausalFNO4DTauEta, make_tau_tensor, make_eta_tensor, verify_causality]

::: neuralop_mlx.models.loglo_tau_eta
    options:
      members: [LogLoTauEta, eta_band_limit]

### Training

::: neuralop_mlx.training.trainer
    options:
      members: [Trainer]

::: neuralop_mlx.training.losses
    options:
      members: [LpLoss, H1Loss, CombinedTemporalLoss]

::: neuralop_mlx.training.adamw
    options:
      members: [AdamW]
