# Evaluation

Scoring a trained model: inference through the training data path, the metric battery of
`ModelEval`, the growing-prefix rollout and its teacher-forced comparison, and the helpers the
training scripts share (run log, checkpoints, the τ/η embedding grid, memory). The guides are
[Evaluation and metrics](../train/evaluation.md), [Trajectory or autoregressive](../models/trajectory.md)
and [Training: workflow_torch](../train/training.md).

| module | what it holds |
|---|---|
| `glacierfno.eval` | `run_inference` (the collate and normalizer of training, batched), `iter_inference` (the same, yielded batch by batch), `compute_grid_coords`, `load_torch_model` |
| `glacierfno.inference` | `FnoPredictor`: a trained run as a predictor, the physical initial frame in and the physical evolution out (normalization and vz target undone inside); `load_normalizer`, `load_run_model`, `physical_prediction`, shared with `evaluate.py` |
| `glacierfno.hadronic` | per-event observables of the hadronic validation's hadron and smooth Cooper–Frye files (`file_observables`, `load_source`, `paired`) |
| `glacierfno.model_builder` | `build_model`, the model selector of training, evaluation and `FnoPredictor` (re-exported by `workflow_torch/_model.py`) |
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

### Predict from an initial frame

`FnoPredictor` loads a run as `evaluate.py` does and needs no truth: give it the τ<sub>0</sub>
frame in physical units (e in GeV/fm³, the Cartesian lab velocities) and it returns the whole
evolution in physical units, frame 0 the input. The normalization, the `minus_tanh_eta` vz
target, the domain padding and the trajectory input stay inside; the inverse adds tanh η<sub>s</sub>
back to vz and clips vz to [−1, 1]. It works for every `model_type` and normalization, with
the training's xy/η/τ slices (`predict_source` crops the events and checks the cropped grid),
and reads the run's config from `checkpoints/config.yaml` or `train.yaml` next to
`checkpoints/`. Only trajectory-trained models predict this way (a one-step model needs a
rollout, `glacierfno.rollout`), and runs trained on `downsample:` data are refused for now.

```python
from glacierfno.data import build_source
from glacierfno.inference import FnoPredictor

p = FnoPredictor.from_run("runs/larger_check/MV_s2", checkpoint="best")
src, grid = build_source(["AuAu_0_10_v1_test_0001.h5"])
for rows, evo in p.predict_source(src, grid=grid, batch_size=2):
    ...                                   # evo: (b, 4, 64, 64, 32, 112), physical units
evo = p.predict(ic, grid=grid, n_tau=112)   # ic: (4, nx, ny, neta) or (B, 4, nx, ny, neta)
p.info                                      # run, checkpoint, transforms applied, versions
```

The grid's τ and η axes are checked against the training's. `v_max=` (`limit_speed`) and
`vacuum_e_min=` (`fill_vacuum`) are off unless given. A prediction equals `evaluate.py`'s for
the same events batched the same way; another batch size moves single cells by up to about
1e-2 relative (GPU arithmetic), far below the model error.

A source that reads the initial frame itself (glacier-contrib's PyFnoHydro3d, which runs the
FNO live inside a GLACIER job) gets the training's crops, the cropped grid and the number of
frames from `training_view`, then calls `predict`; with the same batching that gives
`predict_source`'s numbers:

```python
slices, grid_c, n_tau = p.training_view(grid, src.shape)   # slices: xyslice, etaslice, tauslice
t0 = range(*slices["tauslice"].indices(src.shape[-1]))[0]
ic = ev[:, slices["xyslice"], slices["xyslice"], slices["etaslice"], t0]
evo = p.predict(ic, grid=grid_c, n_tau=n_tau)
```

### On a finer grid: `refine=` (zero-shot super-resolution)

A plain FNO (`model_type: fno`) is defined on any grid of the same box, so `FnoPredictor` can
predict on an integer refinement of the training grid, opt-in:

```python
p = FnoPredictor.from_run("runs/larger_check/U800_s2", checkpoint="best", refine=(2, 2, 2))
evo = p.predict(ic_fine, grid=grid_fine, n_tau=112)   # ic_fine: the tau_0 frame on the fine grid
```

Only that grid is accepted: the same box edges, cells centred at spacing d / k, τ from the same
τ<sub>0</sub> in steps dτ / k<sub>τ</sub>; the positional embedding is shifted so each fine cell
gets the coordinate its centre has on the training grid. The initial frame has to be on the fine
grid already (for example the coarse frame refined spectrally). The Fourier layers keep their
modes, so what lies above them on the fine grid comes from the pointwise layers alone.

**It adds no physics.** The prediction is the coarse one interpolated, at many times the cost
(2,2,2: 19× the GPU time and 7× the memory). Neither it nor more Fourier modes bring back the
v<sub>2</sub> that refining MUSIC's own fields gives:
[Super-resolution](../models/choosing.md#super-resolution-a-finer-grid-adds-no-structure).

## glacierfno.inference

::: glacierfno.inference
    options:
      members: [FnoPredictor, training_slices, load_normalizer, load_run_model, checkpoint_path, resolve_model_dir, physical_prediction]

## glacierfno.hadronic

::: glacierfno.hadronic
    options:
      members: [file_observables, load_source, paired, smooth_observables]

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
