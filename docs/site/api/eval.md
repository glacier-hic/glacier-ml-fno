# Evaluation

Scoring a trained model: inference through the training data path, the metric battery of
`ModelEval`, the growing-prefix rollout and its teacher-forced comparison, and the helpers the
training scripts share (run log, checkpoints, the τ/η embedding grid, memory). The guides are
[Evaluation and metrics](../train/evaluation.md), [Trajectory or autoregressive](../models/trajectory.md)
and [Training: workflow_torch](../train/training.md).

| module | what it holds |
|---|---|
| `glacierfno.eval` | `run_inference` (the collate and normalizer of training, batched), `compute_grid_coords`, `load_torch_model` |
| `glacierfno.model_eval` | `ModelEval`: pointwise, spectral and temporal metrics on numpy arrays, with no dependency on PyTorch or MLX (`backend="torch"` moves the FFTs to a GPU) |
| `glacierfno.rollout` | `rollout_from_ic`, `growing_prefix_rollout`, `teacher_forced`, `rollout_gap`; PyTorch only for now |
| `glacierfno.training_utils` | `RunLog`, checkpoint saving and loading, `LastPositionLoss`, the embedding-grid file and its check |
| `glacierfno.memory_utils` | peak memory of the process and the GPU, model size |

## Examples

### Score a checkpoint

`workflow_torch/evaluate.py` does this for a config ([Evaluation and metrics](../train/evaluation.md)).
The core of it:

```python
from glacierfno.norm_utils import Normalizer
from glacierfno.eval import run_inference, compute_grid_coords, load_torch_model
from glacierfno.model_eval import ModelEval

load_torch_model(model, "checkpoints/best_model_state_dict.pt", device)
nz = Normalizer.load("checkpoints/normalizer.npz")

# data_test: (N, 4, nx, ny, neta, T), physical units; the outputs drop the initial condition
pred, true = run_inference(model, "torch", device, data_test, nz, batch_size=8)
coords = compute_grid_coords(data_test, grid_params)

ev = ModelEval(pred, true, tau_coords=coords["tau_out_coords"],
               eta_coords=coords["eta_coords"], active_threshold=0.3,
               channel_names=["e", "vx", "vy", "vz"])
ev.summary()                         # nRMSE, MaxError, bRMSE, cRMSE_e0, fRMSE_*, MELR, WLR, ...
ev.plot_dashboard(channel=0, ieta=0).savefig("dashboard.pdf")
```

A model trained on autoregressive, window or pair windowing is scored with
`windowing={"mode": "autoregressive"}` (teacher forcing over the whole trajectory), as
`evaluate.py` does.

!!! warning "Set `active_threshold`"
    Events are zero-padded after their own freeze-out. Without a mask the relative metrics
    divide by those zeros: `evaluate.py` measured nRMSE ~700 and cRMSE_e0 ~1e11 without it,
    0.448 and 0.039 at 0.3 GeV/fm³. `evaluate.py` defaults to 0.3; `ModelEval` itself
    defaults to `None`.

### Rollout

A one-step model in a simulation has the initial condition and then only its own output.
`rollout_from_ic` grows the prefix one step at a time:

```python
from glacierfno.rollout import rollout_from_ic

pred = rollout_from_ic(model, ic, n_steps=37, normalizer=nz, device=device,
                       tau_min=0.58, dtau=0.1)            # ic: (N, 4, X, Y, Z, 1)
# -> (N, 4, X, Y, Z, 37) in physical units
```

To start from a state at τ index k, pass its physical `tau_min` and `tau_index0=k`; `perturb`
changes each new slice in physical units before it is fed back. `rollout_gap` compares the
rollout with `teacher_forced` on the same events; the difference is the exposure bias.

## glacierfno.eval

::: glacierfno.eval
    options:
      members: [run_inference, compute_grid_coords, load_torch_model, load_torch_state_dict]

## glacierfno.model_eval

The data's four channels are (e, vx, vy, vz), Cartesian lab-frame three-velocities.
`ModelEval`'s default `channel_names` label the fourth channel `vη`; pass
`channel_names=["e", "vx", "vy", "vz"]` for correct plot labels. The module's own
description of its metrics is in
[`model_eval.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/model_eval.py)
and [`docs/README_eval_metric.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_eval_metric.md).

::: glacierfno.model_eval.ModelEval

## Rollout

::: glacierfno.rollout
    options:
      members: [rollout_from_ic, growing_prefix_rollout, teacher_forced, rollout_gap]

## Training helpers

::: glacierfno.training_utils
    options:
      members: [RunLog, save_last_checkpoint, load_last_checkpoint, patch_trainer_logging, patch_trainer_checkpoint, LastPositionLoss, save_embedding_grid, load_embedding_grid, verify_embedding_grid]

::: glacierfno.memory_utils
    options:
      members: [reset_peak_memory, log_peak_memory, calculate_model_memory, MemoryPrinter]
