# FNO Evaluation

A trained PyTorch checkpoint is scored by
[`workflow_torch/evaluate.py`](../workflow_torch/evaluate.py), a command-line script
(no notebook) configured by
[`workflow_torch/config_eval.yaml`](../workflow_torch/config_eval.yaml). It reuses the
run's training config for the architecture and the data preparation, runs batched
inference through the training collate
([`glacierfno/eval.py`](../python/glacierfno/eval.py)), and scores the result with
`ModelEval` ([`glacierfno/model_eval.py`](../python/glacierfno/model_eval.py)).
See the main README for environment setup and dependencies.

The six marimo notebooks this guide used to describe (`train/eval_model_test_torch.py`,
`_mlx.py`, `_cont_torch.py`, `_cont_mlx.py`, `_metric_torch.py`, `_metric_mlx.py`) and the
GCS notebooks in `eval_model/` were removed in the glacier-ml-fno cleanup; they are in
the tag `fno4d-final`.

For full documentation of the metric suite see **[README_eval_metric.md](README_eval_metric.md)**.

---

## Installing marimo (optional)

Marimo is not installed by the base `tools/install/install.sh` so that headless or batch
setups are not forced to carry the dependency.  If you want the interactive
notebook UI for your own notebooks, run the helper script **after** activating the
environment:

```bash
source venv/bin/activate          # or: conda activate <env>
bash tools/install_marimo.sh
```

The script is idempotent: it skips the install if marimo is already present and
prints the resolved binary path on success.

---

## Quick start

```bash
cd workflow_torch
python evaluate.py --config config_eval.yaml
#    -> out_eval/metrics_eval.json, dashboard.png, nrmse_heatmap.png
```

Paths in the config resolve relative to the working directory. Training, resuming and
the shared eval helpers are described in
[`workflow_torch/README.md`](../workflow_torch/README.md).

---

## Config keys

`config_eval.yaml` documents every key inline. The essentials:

### Training config
`train_config` (default `./config.yaml`) is the training config of the run being
evaluated. The architecture (`model_type`, `hidden_channels`, `n_modes`, …) and all
data-preparation parameters (`train_ratio`, `xyslice`, `etaslice`, `tauslice`,
`normalization`, `downsample`, `input_dir`, `input_files`) are read from it, so the
eval pipeline is guaranteed to be consistent with training.

### Model directory
**Default:** `./checkpoints`

Directory that contains the saved checkpoint files and `normalizer.npz`
(default: the training config's `model_dir`).
Must match the `model_dir` used during training. (The MLX files below are written by
the MLX trainer; `evaluate.py` reads the PyTorch ones.)

```
checkpoints/
├── best_model_state_dict.pt      # PyTorch best model (neuralop trainer)
├── last_model.pt                 # PyTorch last epoch  (save_last_checkpoint)
├── best_model.safetensors        # MLX best model
├── last_model.safetensors        # MLX last epoch
├── last_optimizer.safetensors    # MLX optimizer state
├── last_state.json               # MLX epoch metadata
├── normalizer.npz                # normalizer state (written for every run)
└── checkpoint_10/                # periodic checkpoint at epoch 10
    ├── best_model_state_dict.pt  # PyTorch
    └── best_model.safetensors    # MLX
```

### Checkpoint type

| `checkpoint_type` | File loaded | When to use |
|---|---|---|
| `best` | `best_model_state_dict.pt` | Best validation-loss model saved by neuralop `Trainer` |
| `last` | `last_model.pt` | Final epoch (`save_last: true` in the training config) |
| `checkpoint_N` | `checkpoint_N/best_model_state_dict.pt` | Periodic intermediate checkpoint (set `checkpoint_epoch: N`) |

MLX checkpoints (`*.safetensors`) and the PyTorch → MLX weight transfer
(`neuralop_mlx.weight_transfer.load_from_torch`) are covered in
[README_mlx.md](README_mlx.md).

### Which events
- `use_train_split: true` (default) — load the training files, apply the same
  `train_ratio` split, and evaluate on the **held-out portion only**.
- `eval_input_files` (with `eval_input_dir`, a directory or a remote URI such as
  `osdf:///...` or `gs://...`) — score these files instead, all events in them.
  `data_source`, `remote_mode` and `cache_dir` default to the training run's.
- `nevents` caps the events read (`-1` = all; e.g. `20` for a fast smoke test).
- `eval_overlap` (`exclude` default | `report` | `error` | `off`) handles events that
  are the same collision as a training event of the run; see
  [README_data_overlap.md](README_data_overlap.md).

### Metrics
`active_threshold` (ε mask in GeV/fm³ for normalized metrics, default 0.3),
`eval_batch_size`, `metric_backend` (`numpy` | `torch`), and the optional `rollout:`
block, which scores an autoregressive rollout against teacher forcing (see
[`workflow_torch/README.md`](../workflow_torch/README.md)).

### Channel
**Default:** `0`

Which field component to plot.

| Index | Field | Units |
|---|---|---|
| 0 | Energy density *e* | GeV/fm³ |
| 1 | *v*x (transverse velocity) | dimensionless |
| 2 | *v*y (transverse velocity) | dimensionless |
| 3 | *v*η (longitudinal velocity) | dimensionless |

---

## Output

Written to `odir` (default `./out_eval`):

- `metrics_eval.json` — the `ModelEval` summary, plus the checkpoint, the events scored
  and the overlap check.
- `dashboard.png`, `nrmse_heatmap.png` — if `save_figures: true`.

The imshow and skinnycontour figures of the removed notebooks are not produced; the
contour routine itself is still in `glacierfno.skinnycontour`.

---

## Physical coordinate conventions

All grid parameters are read directly from the HDF5 data file.

| Quantity | Formula | Typical range |
|---|---|---|
| x | x_min + i × Δx | −15 … +15 fm |
| y | y_min + j × Δy | −15 … +15 fm |
| η (space-time rapidity) | η_min + k × Δη | −2 … +2 |
| τ (initial condition) | τ_min | ≈ 0.6 – 0.7 fm/c |
| τ (output step t) | τ_min + (t + 1) × Δτ | τ_min … τ_freeze |

The spatial slicing applied during training (`xyslice`, `tauslice` in the YAML)
drops the last x, y, and η bin respectively and is reproduced identically here.

---

## Normalisation

`normalizer.npz` is loaded from the model directory and the **inverse transform** is
applied to both the model output and the ground truth before scoring, so all metrics
and figures are in physical units (GeV/fm³ for energy density).

`workflow_torch/train.py` writes `normalizer.npz` for every run (also for
`normalization.name: none`), so `evaluate.py` refuses to run without one: a missing
file means `model_dir` points at the wrong directory.

Supported normalisation schemes (set at training time via the `normalization.name`
YAML key):

| Name | Description |
|---|---|
| `none` | Identity — no normalisation |
| `etau75_3d` | *e*^0.75 × τ (Bjorken tau scaling) |
| `etau75_eta_3d` | Above ÷ data-driven per-(η, τ) reference |
| `etau75_eta_shape_3d` | Above with shape-only η correction |
| `cosh_etau75_3d` | (*e* × cosh(η)^α)^0.75 × τ (analytic η correction) |

---

## Using the pieces in your own code

For a scripted evaluation outside `evaluate.py`, use the functions it is built from:
`glacierfno.eval.run_inference` (batched inference through the training collate),
`glacierfno.eval.compute_grid_coords`, `glacierfno.eval.load_torch_model`, and
`glacierfno.model_eval.ModelEval` (see [README_eval_metric.md](README_eval_metric.md)).
They are described in the "Shared eval helpers" section of
[`workflow_torch/README.md`](../workflow_torch/README.md).
