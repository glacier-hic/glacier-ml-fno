# FNO4d Training

Trains a 4-D Fourier Neural Operator (FNO) on heavy-ion fluid-dynamics simulation
data stored in glacier's evolution HDF5 files. The model learns to evolve the hydrodynamic fields
(energy density, transverse velocities, longitudinal velocity) from an initial
τ-slice forward in proper time.

> **Setup and environment** — see the main [README.md](../README.md) for installation
> instructions, environment activation, pre-flight checks, and cloud storage setup.

---

## Training scripts

The trainer is [`workflow_torch/`](../workflow_torch/README.md) (PyTorch, CUDA / CPU):

| Script | Config | Purpose |
|--------|--------|---------|
| `train.py` | `config.yaml` | train an FNO (`fno`, `causal_fno4d*`, `loglo_tau_eta`) |
| `resume.py` | `config_resume.yaml` | resume a run to a higher epoch target |
| `evaluate.py` | `config_eval.yaml` | score a checkpoint ([README_eval.md](README_eval.md)) |
| `_model.py` | — | shared model selector (`build_model`) |

The six `train/test_train*.py` scripts (hardcoded / YAML / YAML + normalisation, each
for PyTorch and MLX) and the other training directories (`train_torch/`,
`train_generic/`, `train_gcs/`) were removed in the glacier-ml-fno cleanup; they are in
the tag `fno4d-final`. An MLX trainer is planned in
[`workflow_mlx/PLAN_train_mlx.md`](../workflow_mlx/PLAN_train_mlx.md); see
[README_mlx.md](README_mlx.md).

---

## Running

```bash
cd workflow_torch

python train.py --config config.yaml              # train
python resume.py --config config_resume.yaml      # resume to total_epochs
python evaluate.py --config config_eval.yaml      # score the checkpoint
```

`odir` and `model_dir` are created if they do not exist. Paths in the configs
resolve relative to the working directory.

---

## Input data

The input is glacier's evolution HDF5 files (ROOT input was removed; tag
`fno4d-final`). `glacierfno.data.build_source` reads them with `EvolutionArray`
(`reader: pyglacier`, the default), which reads only the slices, fills each batch in place
and takes files of different τ length, padded with zero frames up to `ntau:`. The legacy
reader (`reader: legacy`, `MultiH5Array`) was retired; it is in the tag `fno4d-final`, and
kept in `tests/_reference_reader.py` as the test oracle. Old files with a whole
event per HDF5 chunk can be rewritten once with
`python -m pyglacier.rechunk_h5 FILES -o DIR`. The files are on disk
(`data_source: local`), on the OSDF (`osdf`) or on Google Cloud Storage (`gcs`); see
[README_train_gcs.md](README_train_gcs.md).

Each file holds a 6-D evolution array of shape

```
(n_events, n_features, nx, ny, n_eta, n_tau)
```

| axis | meaning |
|------|---------|
| 0 | events |
| 1 | features: `ed`, `vx`, `vy`, `vz` |
| 2–3 | transverse x / y bins |
| 4 | η (spatial rapidity) bins |
| 5 | τ (proper time) bins |

`xyslice`, `etaslice` and `tauslice` (default: the full axis) crop the grid before training.
glacier's files are even-sized (64×64×32), so they need no crop. `[null, -1]` drops the last bin:
use it for odd MUSIC-style grids such as FNO4d's 65×65×33 dAu files, to train on 64×64×32.

### Memory diagnostics during loading

`build_source(..., verbose=True)` (as the training scripts call it) prints the source and
the files' τ lengths; `memory_utils.MemoryPrinter` prints the resident memory wherever you
call it:

```python
from glacierfno.data import build_source
src, grid = build_source(paths, nevents=nevents_in, verbose=True)
```

---

## Training parameters

All parameters live in the YAML config (`workflow_torch/config.yaml`, or a custom
file passed via `--config`), which documents every key inline.

| parameter | default | description |
|-----------|---------|-------------|
| `odir` | `./out` | output directory for logs, metrics, and training curves (created if missing) |
| `model_dir` | `./checkpoints` | output directory for the best model, `normalizer.npz` and checkpoints (created if missing) |
| `data_source` | `osdf` (unset: `local`) | `local` \| `osdf` \| `gcs` (the former `gcs_download` = `gcs`); `remote_mode` `download` \| `stream`, `cache_dir`, `output_prefix` — see [README_train_gcs.md](README_train_gcs.md) |
| `input_dir` | `osdf:///fno4hic/test/glacierfno/AuAu_0_10_hydro` | directory containing the HDF5 files, or a remote URI such as `osdf:///fno4hic/RHIC/AuAu_dijet_viz` |
| `input_files` | the two test files `AuAu_0_10_glacierfno_test_000{1,2}.h5` | list of HDF5 files to load |
| `reader` | `pyglacier` | `pyglacier` (`EvolutionArray`), the only reader; `ntau` sets the τ length |
| `nevents_in` | `-1` | events to load; `-1` = all |
| `n_epochs` | `1` | number of training epochs |
| `batch_size` | `1` | events per mini-batch |
| `train_ratio` | `0.8` | fraction of events used for training |
| `hidden_channels` | `16` | FNO channel width |
| `n_modes` | `[32,32,16,16]` | Fourier modes per spatial/time dimension `[x, y, η, τ]`. One key shared by every `model_type`: `fno` uses all four, `causal_fno4d*` and `loglo_tau_eta` only the first three (τ leaves the spectral domain, so the 4th is inert for them). Keeping the 4th lets you switch `model_type` without editing this key — what keeps an `fno`-vs-LOGLO A/B controlled. A 3-entry list builds an identical causal/LOGLO model, but `FNO` accepts three entries and silently becomes a 3D operator, so don't drop it if you may switch back |
| `model_type` | `fno` | architecture: `fno` (default) \| `causal_fno4d` \| `causal_fno4d_tau_eta` \| `loglo_tau_eta` — see [Causal FNO](#causal-fno--causalfno4d--causalfno4dtaueta) and [LOGLO trunk](#loglo-trunk--loglotaueta) in README.md |
| `causal_fno4d` | _(map)_ | extra kwargs for `CausalFNO4D` / `CausalFNO4DTauEta` when `model_type` is `causal_fno4d*`; see config.yaml comments for available keys |
| `loglo_tau_eta` | _(map)_ | extra kwargs for `LogLoTauEta` (`patch_size`, `n_layers`, `causal`, `n_modes_spatial`, …). `n_modes_spatial` defaults to the first three entries of `n_modes`, which already resolves the same η band as the 4D `fno` — the rfft halving removes redundancy, not resolution |
| `windowing` | _(map)_ | how `x`/`y` are cut from each event: `mode` (`trajectory` default \| `autoregressive` \| `window` \| `pair`), `window`, `start`, `loss_positions`. Every mode but `trajectory` is rejected for τ-mixing model types, which could read the target out of their own input. **It also decides which operator is learned and how the model can be deployed — see below** |
| `lr` | `8e-3` | AdamW learning rate |
| `weight_decay` | `1e-4` | AdamW weight decay |
| `test_batch_sizes` | `[2]` | eval batch size per test resolution |
| `eval_interval` | `2` | run evaluation every N training epochs |
| `checkpoint_freq` | `None` | save a periodic checkpoint every N epochs; `None` disables |
| `min_save_epoch` | `None` | skip `best_model` and periodic checkpoint saves until this epoch is reached; `None` saves from epoch 0; `save_last` is unaffected |
| `save_last` | `True` | save a full resumable checkpoint after the last epoch |
| `log_directly` | `True` | mirror all output to a log file (see Logging) |
| `xyslice` | `[null, null]` | crop x and y, YAML form of a slice; `[null, -1]` drops the last bin (odd grids) |
| `etaslice` | `[null, null]` | crop η, the same way |
| `tauslice` | `[null, null]` | crop τ, the same way |
| `normalization` | `{name: none}` | data normalisation (see below) |

`test_resolutions` is not a parameter — it is derived automatically from
`arr.shape[2]` (the x-dimension of the loaded, sliced data) so the eval metric
keys always match the actual grid size.

---

## Data normalisation

`train.py` normalises the raw energy-density field before it reaches the network
(in the batched collate) and saves a `normalizer.npz` file alongside the model — for
every run, also with `name: none` — so predictions can be inverted back to physical
units.

Normalisation is always fit on the **training split only**; the same parameters
are then applied to the validation split — preventing data leakage from
data-driven schemes.

### Selecting a normalisation

Add a `normalization:` block to the YAML config:

```yaml
normalization:
  name: none              # default — identity, no change in behaviour
```

Available names:

| name | transform | notes |
|------|-----------|-------|
| `none` | identity | default |
| `etau75_3d` | ed → ed^0.75 · τ | tau scaling only; motivated by ideal Bjorken flow |
| `etau75_eta_3d` | ed → (ed^0.75 · τ) / ref[η, τ] | data-driven per-(η,τ) rescaling; ref computed from training data |
| `etau75_eta_shape_3d` | ed → (ed^0.75 · τ) / shape\_ref[η, τ] | shape-only η correction; preserves Bjorken tau evolution |
| `cosh_etau75_3d` | ed → (ed · cosh(η)^α)^0.75 · τ | analytic η correction; no training data needed |

For the `cosh_etau75_3d` variant, set the exponent via:

```yaml
normalization:
  name: cosh_etau75_3d
  alpha: 1.0              # default 1.0; physically motivated alternatives: 4/3
```

Grid parameters (`tau_min`, `dtau`, `eta_min`, `deta`) are read automatically
from the data file — they do not need to be repeated in the YAML.

### Saved normalizer

After training, `{model_dir}/normalizer.npz` contains everything needed to
invert predictions:

```python
from glacierfno.norm_utils import Normalizer

normalizer = Normalizer.load('checkpoints/normalizer.npz')
pred_physical = normalizer.inverse(model_output_array)
```

The `.npz` stores: `name`, `tau_min`, `dtau`, `alpha`, and (for data-driven
schemes) the `ref` array computed from training data.

### Normalisation math

See `python/glacierfno/NormFn3d.py` ([README_NormFn3d.md](README_NormFn3d.md)) for full derivations and docstrings. All families
operate only on feature 0 (energy density `ed`); velocity channels are passed
through unchanged.

---

### Windowing: which operator you are training

`windowing:` changes no shapes and no weights — `trajectory` and `autoregressive`
produce identical `x`/`y` tensors — but it changes what the model learns:

* **`trajectory`** (default): every input slice is `τ₀`, so the model learns the
  one-shot map `f(u₀, τ_k)`. Deploy with
  `run_inference(windowing={'mode': 'trajectory'})`. **Cannot be rolled out** —
  it has only ever seen a constant input field.
* **`autoregressive` / `window` / `pair`**: input position `k` holds the real
  state `u_k`, so the model learns the one-step operator `u_k → u_{k+1}`. Deploy
  with `rollout.rollout_from_ic`, which needs only `u₀`. **Cannot do the one-shot
  jump.**

**The model cannot detect a mode mismatch.** No layer, parameter or code path in
it depends on the windowing mode; the shapes are identical, so feeding a
trajectory-trained model an autoregressive batch runs cleanly and returns numbers
for a task it never learned. Every guard is therefore external —
`validate_windowing` at config load, `verify_embedding_grid` at model build, and
`evaluate.py`'s mode mapping at eval.

Training is teacher-forced in every mode — the inputs always come from ground
truth, never from the model's own output. Deployment of a one-step operator is
not, and that mismatch is the exposure bias; `rollout_gap` measures it. Nothing
in `PLAN_iterative_rollout.md` §8 E (input noise, pushforward, unrolled training)
is implemented yet, so that gap is currently measured, not reduced.

`teacher_forced` and `run_inference(…'autoregressive')` require the *true*
trajectory as input and are diagnostics only — they cannot run in a simulation.

`windowing.per_sample_start: true` (Tier 2) makes `(event, start)` the index
space so an epoch covers every window rather than one per batch, and
`windowing.skip_freezeout` (default true) drops windows whose target is
freeze-out padding. Full detail, with the LOGLO settings and worked recipes, in
[`README_Iter_LogLo.md`](README_Iter_LogLo.md).

## Model

```python
FNO(in_channels=4, out_channels=4,
    n_modes=[32,32,16,16], hidden_channels=16,
    projection_channel_ratio=2)
```

`workflow_torch/_model.py` (`build_model`) builds it from `model_type`;
`in_channels` / `out_channels` correspond to the 4 hydrodynamic features.
`n_modes` sets how many low-frequency Fourier coefficients are kept per dimension;
reducing these lowers memory at the cost of representational capacity.

### Optimizer and scheduler

| backend | optimizer | scheduler |
|--------|-----------|-----------|
| PyTorch (`train.py`) | `AdamW(lr, weight_decay)` | from `lr_schedule`: `CosineAnnealingLR(T_max=n_epochs)` by default |
| MLX (`workflow_mlx`) | `AdamW(lr, weight_decay)` | the same curve per epoch, `glacierfno.lr_schedule.make_lr_fn` |

`lr_schedule.name` is `cosine` (one decay over `n_epochs`, the default), `cosine_restarts`
(`CosineAnnealingWarmRestarts(T_0=period, T_mult=period_mult)`) or `cosine_fixed` (the old
`CosineAnnealingLR(T_max=30)`); the website's Training page compares them.

### Loss functions

| loss | used for | description |
|------|----------|-------------|
| `H1Loss(d=4)` | training | Sobolev H¹ loss — penalises value and gradient errors |
| `LpLoss(d=4, p=2)` | evaluation | relative L² loss |

`d=4` evaluates the loss across all four spatial+time dimensions.

---

## Datasets (`glacierfno.data`)

`glacierfno.data.build_dataloaders` builds the train and validation loaders from the
source: `FluidDataset` ([`dataset.py`](../python/glacierfno/data/dataset.py)) returns
raw numpy events, and the batched collate
([`collate.py`](../python/glacierfno/data/collate.py)) normalises them, cuts `x`/`y`
by the `windowing:` mode and converts to tensors (numpy for MLX). In the default
`trajectory` mode the first τ-slice is repeated as input and τ-steps 1…T−1 are the
target:

```
x  : initial τ-slice repeated (n_tau−1) times  →  shape (4, nx, ny, n_eta, n_tau−1)
y  : τ-slices 1 … n_tau−1                       →  shape (4, nx, ny, n_eta, n_tau−1)
```

It replaces the dataset classes of the former `fluid_datasets.py`. Details in
[README_data_pipeline.md](README_data_pipeline.md).

---

## Logging

All scripts use `RunLog` from `glacierfno/training_utils.py`:

```python
log = RunLog(f'{odir}/training.log' if log_directly else None)
```

- `log_directly=True` — every `log(...)` call prints to the terminal **and**
  appends the same line to the log file.
- `log_directly=False` — plain `print` only, no file written.

`patch_trainer_logging(trainer, log, history=history)` routes the Trainer's
per-epoch output through the same `log` object and into the `TrainingHistory`
collector, so all metrics appear in the log file alongside the configuration
summary.

---

## Metrics and visualisation

Per-epoch metrics are collected into a `TrainingHistory` object
(from `glacierfno/parse_training_log.py`) and saved automatically after training:

```python
history = TrainingHistory()
patch_trainer_logging(trainer, log, history=history)
trainer.train(...)
history.save(f'{odir}/metrics.json')
history.plot(save_path=f'{odir}/training_curves.svg', title='FNO Training')
```

### `metrics.json` structure

```json
{
  "train": {"epoch": [...], "time": [...], "avg_loss": [...], "train_err": [...]},
  "eval":  {"epoch": [...], "<nx>_h1": [...], "<nx>_l2": [...]}
}
```

where `<nx>` is the x-dimension bin count derived from the data.

### Reloading and replotting

```python
from glacierfno.parse_training_log import TrainingHistory
history = TrainingHistory.load('metrics.json')
history.plot(save_path='training_curves.svg', title='My run')
```

### Legacy text-log plotting

The existing `plot_training_log` function in `parse_training_log.py` still
works for plotting directly from `training.log` text files produced by earlier
runs.

---

## Memory and runtime reporting

After training completes, all scripts log:

```
peak CPU memory (RSS): 4.32 GB
peak Metal memory:     2.18 GB   # MLX training
peak CUDA memory:      6.07 GB   # PyTorch (n/a if no CUDA device)
total time: 142.3s
```

Peak counters are reset just before `trainer.train()` so they reflect training
only (not data loading). Reading the counters has no measurable impact on
training performance — they are maintained as a side-effect of normal
allocation.

---

## Resuming training

When `save_last=True` (default), a full resumable checkpoint is written to
`model_dir` after the last epoch. The model architecture and hyperparameters
are **not** stored in the checkpoint — the same config used for the original run
must be used when resuming.

`workflow_torch/resume.py` does this:

```bash
cd workflow_torch
python resume.py --config config_resume.yaml
```

`config_resume.yaml` is the training config plus `total_epochs` (the **total** number
of epochs you want in the end, not the remaining count), `resume_model_source`
(`local` | `remote`), `resume_model_dir` and `checkpoint_type` (`last` | `periodic`).
The normalizer is loaded from the checkpoint dir and reused verbatim, never refit.
See [`workflow_torch/README.md`](../workflow_torch/README.md).

The snippets below show what it does, for use in your own training loop.

### PyTorch — resume from last epoch

```python
from glacierfno.training_utils import load_last_checkpoint

total_epochs = 200       # final target — must be > epochs already trained

model = FNO(
    in_channels=4, out_channels=4,
    n_modes=n_modes, hidden_channels=hidden_channels,
    projection_channel_ratio=2,
).to(device)

optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

trainer = Trainer(model=model, n_epochs=total_epochs,
                  device=device, wandb_log=False,
                  eval_interval=eval_interval,
                  use_distributed=False, verbose=True)

patch_trainer_logging(trainer, log, history=history)

# --- resume ---
resume_epoch = load_last_checkpoint(trainer, optimizer, scheduler, model_dir)
trainer.n_epochs = total_epochs - resume_epoch   # remaining epochs only

trainer.train(train_loader=train_loader,
              test_loaders=test_loaders,
              optimizer=optimizer, scheduler=scheduler,
              regularizer=False, save_dir=model_dir,
              save_best=save_best_key,
              training_loss=train_loss, eval_losses=eval_losses)
```

`load_last_checkpoint` reads `model_dir/last_model.pt` and restores model
weights, AdamW moments, and the cosine LR schedule position into the objects
already constructed above.

To resume from a **periodic checkpoint** instead, pass the subdirectory:

```python
resume_epoch = load_last_checkpoint(trainer, optimizer, scheduler,
                                    f'{model_dir}/checkpoint_50')
trainer.n_epochs = total_epochs - resume_epoch
```

---

### MLX — resume from last epoch

For an MLX training loop (`neuralop_mlx.Trainer`):

```python
from glacierfno.training_utils import load_last_checkpoint

total_epochs = 200       # final target — must be > epochs already trained

model = FNO(
    in_channels=4, out_channels=4,
    n_modes=n_modes, hidden_channels=hidden_channels,
    projection_channel_ratio=2,
)

optimizer = AdamW(lr=lr, weight_decay=weight_decay)
scheduler = optim_mlx.cosine_decay(lr, T_max := 30)

trainer = Trainer(
    model=model, n_epochs=total_epochs,
    device=device, wandb_log=False,
    eval_interval=eval_interval,
    use_distributed=False, verbose=True,
)

patch_trainer_logging(trainer, log, history=history)

# --- resume ---
resume_epoch = load_last_checkpoint(trainer, optimizer, scheduler, model_dir)
trainer.n_epochs = total_epochs - resume_epoch   # remaining epochs only

trainer.train(
    train_loader=train_loader, test_loaders=test_loaders,
    optimizer=optimizer, scheduler=scheduler,
    regularizer=False, save_dir=model_dir,
    save_best=save_best_key,
    training_loss=train_loss, eval_losses=eval_losses,
)
```

`load_last_checkpoint` reads `model_dir/last_model.safetensors` (model
weights) and `model_dir/last_optimizer.safetensors` (AdamW state), and
returns the next epoch number from `model_dir/last_state.json`.

To resume from a **periodic checkpoint**:

```python
resume_epoch = load_last_checkpoint(trainer, optimizer, scheduler,
                                    f'{model_dir}/checkpoint_50')
trainer.n_epochs = total_epochs - resume_epoch
```

### Files written by `save_last`

| framework | file | contents |
|-----------|------|---------|
| PyTorch | `last_model.pt` | model, optimizer, scheduler state dicts + epoch number |
| MLX | `last_model.safetensors` | model weights |
| MLX | `last_optimizer.safetensors` | optimizer state |
| MLX | `last_state.json` | epoch number and total epochs |

### Periodic checkpoints (`checkpoint_freq`)

Both frameworks write a subdirectory `checkpoint_<epoch>/` in `model_dir`
every `checkpoint_freq` epochs. Contents are fully resumable:

| framework | files in `checkpoint_<epoch>/` |
|-----------|-------------------------------|
| PyTorch | neuralop standard save — model weights, optimizer, scheduler, metadata |
| MLX | `model.safetensors`, `optimizer.safetensors`, `state.json` |

---

## Output files

Outputs are split between `odir` (logs and metrics) and `model_dir` (weights).

### PyTorch

| file | location | description |
|------|----------|-------------|
| `training.log` | `odir` | config summary + per-epoch train/eval metrics |
| `metrics.json` | `odir` | structured JSON of all per-epoch metrics |
| `training_curves.svg` | `odir` | figure: avg_loss, train_err, H¹, L² per epoch |
| `best_model_state_dict.pt` | `model_dir` | best checkpoint (lowest L² eval loss) |
| `last_model.pt` | `model_dir` | last-epoch resumable checkpoint (when `save_last=True`) |
| `normalizer.npz` | `model_dir` | normalizer state for inverse transform |
| `data_manifest.json` | `model_dir` | train/val events with fingerprints ([README_data_overlap.md](README_data_overlap.md)) |
| `checkpoint_<epoch>/` | `model_dir` | periodic resumable checkpoints (when `checkpoint_freq` is set) |

### MLX

Written by the MLX `Trainer` with the `glacierfno.training_utils` helpers:

| file | location | description |
|------|----------|-------------|
| `training_mlx.log` | `odir` | config summary + per-epoch train/eval metrics |
| `metrics_mlx.json` | `odir` | structured JSON of all per-epoch metrics |
| `training_curves_mlx.svg` | `odir` | figure: avg_loss, train_err, H¹, L² per epoch |
| `best_model.safetensors` | `model_dir` | best checkpoint (lowest L² eval loss) |
| `last_model.safetensors` | `model_dir` | last-epoch model weights (when `save_last=True`) |
| `last_optimizer.safetensors` | `model_dir` | last-epoch optimizer state (when `save_last=True`) |
| `last_state.json` | `model_dir` | epoch metadata for resuming (when `save_last=True`) |
| `normalizer.npz` | `model_dir` | normalizer state for inverse transform |
| `checkpoint_<epoch>/` | `model_dir` | periodic resumable checkpoints (when `checkpoint_freq` is set) |

---

## glacierfno modules used

| module | symbol | purpose |
|--------|--------|---------|
| `remote` | `resolve_inputs`, `upload_dir` | local / OSDF / GCS inputs; upload of logs and checkpoints |
| `data` | `build_source` | lazy HDF5 source (`EvolutionArray`) |
| `data` | `build_dataloaders` | split, normaliser fit, `FluidDataset` + collate, DataLoaders |
| `memory_utils` | `calculate_model_memory` | parameter count and MB footprint |
| `memory_utils` | `MemoryPrinter` | callable RSS printer for ad-hoc profiling |
| `memory_utils` | `reset_peak_memory` | reset CPU/GPU peak counters before training |
| `memory_utils` | `log_peak_memory` | log peak CPU RSS and GPU memory after training |
| `training_utils` | `RunLog` | unified terminal + file logger |
| `training_utils` | `patch_trainer_logging` | route Trainer output through `RunLog` and `TrainingHistory` |
| `training_utils` | `patch_trainer_checkpoint` | periodic checkpoint saving via `on_epoch_start` |
| `training_utils` | `save_last_checkpoint` | save full resumable state after last epoch |
| `training_utils` | `load_last_checkpoint` | load saved state and return resume epoch |
| `parse_training_log` | `TrainingHistory` | in-memory metrics collection, JSON save/load, SVG plot |
| `parse_training_log` | `plot_training_log` | legacy text-log plotter |
| `NormFn3d` | `NormFn3d` | physics-motivated normalisation functions and their inverses |
| `norm_utils` | `build_normalizer`, `Normalizer` | stateful normalizer — fit/transform/inverse/save/load |

---

## Platform notes

| platform | status |
|----------|--------|
| Dell DGX GB10 (ARM + CUDA) | working |
| Mac M3 — MLX | worked (full Metal GPU via the removed `test_train_mlx.py`; see [README_mlx.md](README_mlx.md)) |
| Mac M3 — PyTorch | CPU only — MPS FFT not yet supported upstream |
| rhicML / Lambda instances | to be verified |
