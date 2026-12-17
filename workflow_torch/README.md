# workflow_torch — end-to-end PyTorch FNO workflow on the new data pipeline

A self-contained example of the full lifecycle — **train → resume → eval** —
for the 3+1D heavy-ion FNO surrogate, built entirely on the unified data
pipeline in [`glacierfno.data`](../python/glacierfno/data)
([`DATA_PIPELINE_PLAN.md`](../docs/notes/DATA_PIPELINE_PLAN.md)).

It is PyTorch-only and deliberately small: three CLI scripts, one shared model
selector, and YAML configs.  The input is glacier's evolution HDF5 files, on
disk, on the OSDF or on Google Cloud Storage; everything downstream (split,
normalisation, first-tau windowing, DataLoaders) is the same for all three.

## Why this exists

The older `train_torch/*` scripts (removed; in the tag `fno4d-final`) hand-rolled the dataset, normalizer fit, and
DataLoaders, and had separate code paths per input type. This workflow replaces
all of that with two shared entry points:

| Concern | Old | Here |
|---|---|---|
| Input source | per-type branches | `data.build_source(paths)` — `EvolutionArray` (`reader: pyglacier`) |
| Split + norm + window + loaders | inline per script | `data.build_dataloaders(...)` (normalisation + windowing in a batched collate) |
| Inference (eval) | per-event Python loop | `glacierfno.eval.run_inference` — batched, reuses the *training* collate |
| Model construction | duplicated 3× | `_model.build_model(...)` shared by train/resume/eval |

## Files

```
workflow_torch/
  train.py          train an FNO on the new pipeline
  resume.py         resume training from a checkpoint
  evaluate.py       score a checkpoint with model_eval.ModelEval (CLI, no notebook)
  predict.py        write a run's predictions as hydro-evolution files (production layout)
  _model.py         re-exports glacierfno.model_builder (the shared model selector)
  config.yaml       train config
  config_resume.yaml
  config_eval.yaml
  README.md         this file
```

## Usage

```bash
cd workflow_torch

# 1) train
python train.py --config config.yaml

# 2) resume to a higher epoch target (reuses the checkpoint's normalizer)
python resume.py --config config_resume.yaml

# 3) evaluate the trained checkpoint
python evaluate.py --config config_eval.yaml
#    -> out_eval/metrics_eval.json, dashboard.png, nrmse_heatmap.png
```

The helpers come from the installed `glacierfno` package
(`bash tools/install/install.sh`); the scripts put only their own directory on
`sys.path` (for `_model`), so run them from anywhere — paths in the configs
resolve relative to your working directory.

## Input: local, OSDF or GCS

The input is glacier's evolution HDF5 files (`.h5` / `.hdf5`; ROOT input was
removed, it is in the tag `fno4d-final`). Where they come from is
`data_source` ([`glacierfno/remote.py`](../python/glacierfno/remote.py)):

* `local` — `input_dir` + `input_files` on disk.
* `osdf` — `input_dir` an OSDF URI, e.g. `osdf:///fno4hic/RHIC/AuAu_dijet_viz`
  (glacier's productions; a public namespace reads without credentials).
* `gcs` — `input_dir` a `gs://bucket/path` (`gcs_key_file` names a
  service-account key; the former `gcs_download` is still accepted).

For a remote source `remote_mode: download` (default) copies each file once into
`cache_dir`, mirroring its remote path, and reads it from disk;
`remote_mode: stream` reads byte ranges over HTTP without a local copy.
`output_prefix` (`osdf:///<namespace>/...` via glacier's `js_osdf.py`, or
`gs://...`) uploads `odir` (logs) and `model_dir` (checkpoints) after the run.

`build_source` reads the files with `EvolutionArray` (`reader: pyglacier`, the
default; [`glacierfno/data/evolution_array.py`](../python/glacierfno/data/evolution_array.py)):
it reads only the slices, fills each batch in place, takes files of different τ
length padded with zero frames up to `ntau:`. The legacy reader (`reader: legacy`,
`MultiH5Array`) was retired; it is in the tag `fno4d-final`, and kept in
`tests/_reference_reader.py` as the test oracle. Old files with a whole event per HDF5
chunk can be rewritten once with `python -m pyglacier.rechunk_h5 FILES -o DIR`.

## Config keys

`config.yaml` documents every key inline. The essentials:

* **`data_source`** — `local` | `osdf` | `gcs`; with **`remote_mode`**
  (`download` | `stream`), `cache_dir`, `output_prefix` (see above).
* **`reader`** — `pyglacier` (default, the only reader); `ntau` sets the τ length.
* **`model_type`** — `fno` | `causal_fno4d` | `causal_fno4d_tau_eta` |
  `loglo_tau_eta` (causal variants take extra kwargs under `causal_fno4d:`,
  the LOGLO trunk under `loglo_tau_eta:`).
* **`windowing:`** — `mode` (`trajectory` default | `autoregressive` | `window` |
  `pair`), `window`, `start`, `loss_positions`. Anything but `trajectory` is
  rejected for a τ-mixing `model_type`: the target sits at τ index `k+1` of the
  input, which such a model can read.
* **`normalization.name`** — `none` | `etau75_3d` | `etau75_eta_3d` |
  `etau75_eta_shape_3d` | `cosh_etau75_3d`. Data-driven variants are fitted
  chunked on the train split by `build_dataloaders`.
* **`downsample:`** — optional grid coarsening, auto-applied before the
  `xy/eta/tau` slices.
* **`loader:`** — `num_workers`, `prefetch_factor`, `locality_block`.

### Resume

`config_resume.yaml` adds `total_epochs`, `resume_model_source`,
`resume_model_dir`, `checkpoint_type` (`last`/`periodic`). The normalizer is
loaded from the checkpoint dir and passed straight into `build_dataloaders`
(`normalizer=`), so it is reused verbatim — never refit. `save_last: true` in
the original run is required for `checkpoint_type: last`.

### Eval

`config_eval.yaml` points at the run's `train_config` for architecture + data
prep, plus a `model_dir` and `checkpoint_type` (`best`/`last`/`checkpoint_N`).
By default it scores the held-out val split of the training files
(`use_train_split: true`); set `eval_input_files` to score a separate hold-out
set instead. Outputs `metrics_eval.json` and (if `save_figures`) a dashboard +
nRMSE heatmap.

### Windowing — and what it means for inference

`windowing:` decides how `x`/`y` are cut from each event. The shapes and the model
are identical between `trajectory` and `autoregressive`; what changes is **which
operator gets learned**, and therefore how the model can be run afterwards:

| `windowing.mode` | learns | deploy with | needs at inference |
|---|---|---|---|
| `trajectory` (default) | `f(u₀, τ_k)` — IC → τ_k in one shot | `run_inference(windowing={'mode':'trajectory'})` | `u₀` only |
| `autoregressive` / `window` / `pair` | `u_k → u_{k+1}` — one step | `rollout.rollout_from_ic` | `u₀` only |

The two do not cross: a trajectory-trained model never saw a non-constant input,
so it cannot be rolled; an autoregressive one never saw a constant input, so it
cannot do the one-shot jump.

**`teacher_forced` / `run_inference(…'autoregressive')` is a diagnostic, not a
deployment path.** It feeds the model the *true* `u₀…u_{T−2}`, which a simulation
does not have — give it an initial condition alone and the output is all `NaN`.
It is the evaluation *ceiling* (one-step accuracy given perfect history); the gap
between it and a rollout on the same events is the exposure bias, reported by
`rollout_gap` under the `rollout:` key of `config_eval.yaml`.

`evaluate.py` therefore scores the one-pass metrics with the windowing the model
was **trained** with (any windowed mode maps to `autoregressive`, since one short
window cannot be assembled into a trajectory). Scoring an autoregressive model
with the trajectory collate would measure a task it never trained on.

See the "Trajectory vs. autoregressive" section of the top-level
[README.md](../README.md) for the full table, including what `x` contains at each
rollout step, and [`README_Iter_LogLo.md`](../docs/README_Iter_LogLo.md) for the LOGLO
settings, the Tier 1 / Tier 2 sampling tiers (`per_sample_start`,
`skip_freezeout`) and worked config recipes.

## Shared eval helpers

The reusable, backend-agnostic eval pieces live in
[`glacierfno/eval.py`](../python/glacierfno/eval.py), usable from this CLI and
from a notebook alike:

* `run_inference(model, backend, device, data_test, normalizer, batch_size,
  windowing)` — batched one-pass inference through `FluidDataset` + the training
  collate, so eval preprocessing is bit-identical to training. `windowing`
  selects the input: `trajectory` (the default — `u₀` repeated) or
  `autoregressive` (the true prefix, i.e. teacher forcing, **diagnostic only**).
  A windowed mode is refused: one short window cannot be assembled into a
  trajectory.
* `compute_grid_coords(data_test, grid)` — physical (x, y, η, τ_out) arrays.
* `load_torch_model / load_torch_state_dict` — tolerant checkpoint loading.

The metric suite itself stays in [`model_eval.py`](../python/glacierfno/model_eval.py)
(`ModelEval`), and the autoregressive paths in
[`glacierfno/rollout.py`](../python/glacierfno/rollout.py):

* `rollout_from_ic(model, u0, n_steps, normalizer, device, …)` — **the deployment
  entry point.** Takes a single `(N, C, X, Y, Z, 1)` initial condition and
  predicts `n_steps` forward, feeding the model its own output. The only
  function here a simulation can call.
* `growing_prefix_rollout(model, events, …)` — the same computation, seeded from
  `events[..., :1]` so it lines up with ground truth an eval already holds.
  Everything after slice 0 is ignored (pass `NaN` there and the result is
  unchanged).
* `teacher_forced(model, events, …)` — the one-pass reference on the true
  prefix. **Needs the whole true trajectory; not a prediction path.**
* `rollout_gap(pred_rollout, pred_teacher, truth)` — the per-τ drift curve of one
  against the other. Masks freeze-out padding, where the truth is structurally
  zero and a relative error would divide by it.

`rollout_from_ic` can start from **any** state at **any** τ and be perturbed
mid-flight: `tau_index0` gives the seed's index in the normalizer's τ grid (the
normalizers index their per-τ factors positionally, so omitting it silently
mis-scales a mid-trajectory seed by 12–18%), and `perturb(u_phys, step, tau)` is
called on each predicted slice in physical units before it is fed back — the seam
for injecting a source. See the top-level [README.md](../README.md), "Starting
anywhere, and modifying the state mid-rollout".
