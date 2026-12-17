# Evaluation

Scoring a trained model: inference through the training data path, the metric battery of
`ModelEval`, the growing-prefix rollout and its teacher-forced comparison, and the helpers the
training scripts share (run log, checkpoints, the τ/η embedding grid, memory). The guides are
[Evaluation and metrics](../train/evaluation.md), [Trajectory or autoregressive](../models/trajectory.md)
and [Training: workflow_torch](../train/training.md).

| module | what it holds |
|---|---|
| `glacierfno.eval` | `run_inference` (the collate and normalizer of training, batched), `iter_inference` (the same, yielded batch by batch), `compute_grid_coords`, `load_torch_model` |
| `glacierfno.model_eval` | `ModelEval`: pointwise, spectral and temporal metrics on numpy arrays, with no dependency on PyTorch or MLX (`backend="torch"` moves the FFTs to a GPU); `StreamingModelEval`: the same metrics accumulated batch by batch, memory independent of the number of events |
| `glacierfno.rollout` | `rollout_from_ic`, `growing_prefix_rollout`, `teacher_forced`, `rollout_gap`; PyTorch only for now |
| `glacierfno.eval_store` | `save_predictions` and `PredictionsWriter` (batch by batch), `compute_error_summary` and `ErrorSummaryAccumulator`, `EvalPredictions` (a stored or in-memory evaluation, read by slices), `worst_cells`, `abs_error_map`, `event_table` |
| `glacierfno.eval_plots` | figures of one or several evaluations: `plot_planes`, `plot_contours`, `plot_eta_profile`, `plot_error_map`, `plot_diag`, `plot_vz_bias`, `summary_rows` ([Looking at predictions](../train/viewer.md)) |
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
      members: [run_inference, iter_inference, compute_grid_coords, load_torch_model, load_torch_state_dict, limit_speed, fill_vacuum, SpeedCheck]

## glacierfno.model_eval

The data's four channels are (e, vx, vy, vz), Cartesian lab-frame three-velocities, and
`ModelEval`'s default `channel_names` are `ε, vx, vy, vz`. The module's own
description of its metrics is in
[`model_eval.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/model_eval.py)
and [`docs/README_eval_metric.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_eval_metric.md).

::: glacierfno.model_eval.ModelEval

::: glacierfno.model_eval.StreamingModelEval

## Rollout

::: glacierfno.rollout
    options:
      members: [rollout_from_ic, growing_prefix_rollout, teacher_forced, rollout_gap]

## Viewing predictions

`evaluate.py` with `save_predictions: true` writes `predictions.h5`; these read it, or arrays in
memory, and draw it. The guide, with the viewer notebook, is
[Looking at predictions](../train/viewer.md).

```python
from glacierfno.eval_store import EvalPredictions
from glacierfno import eval_plots

with EvalPredictions.open("runs/A/eval") as a:
    fig = eval_plots.plot_contours(a, event=0, channel="ε", plane=("x", "y"),
                                   at={"eta": 0.0}, sweep=("tau", [0.6, 3.0, 6.0]))
    fig.savefig("contours.pdf")
```

::: glacierfno.eval_store
    options:
      members: [save_predictions, PredictionsWriter, save_predictions_count, compute_error_summary, ErrorSummaryAccumulator, save_error_summary, load_error_summary, EvalPredictions, worst_cells, abs_error_map, event_table, same_events]

::: glacierfno.eval_plots
    options:
      members: [plot_planes, plot_contours, plot_eta_profile, eta_profiles, eta_profile, plot_error_map, plot_diag, plot_vz_bias, summary_rows, cdf_level, sweep_values, default_sweep]

## Training helpers

::: glacierfno.training_utils
    options:
      members: [RunLog, save_last_checkpoint, load_last_checkpoint, patch_trainer_logging, patch_trainer_checkpoint, LastPositionLoss, save_embedding_grid, load_embedding_grid, verify_embedding_grid]

::: glacierfno.memory_utils
    options:
      members: [reset_peak_memory, log_peak_memory, calculate_model_memory, MemoryPrinter]
