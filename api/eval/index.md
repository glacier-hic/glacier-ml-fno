# Evaluation

Scoring a trained model: inference through the training data path, the metric battery of `ModelEval`, the growing-prefix rollout and its teacher-forced comparison, and the helpers the training scripts share (run log, checkpoints, the τ/η embedding grid, memory). The guides are [Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/index.md), [Trajectory or autoregressive](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/index.md) and [Training: workflow_torch](https://glacier-hic.github.io/glacier-ml-fno/train/training/index.md).

| module                      | what it holds                                                                                                                                                                                                                                                          |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `glacierfno.eval`           | `run_inference` (the collate and normalizer of training, batched), `iter_inference` (the same, yielded batch by batch), `compute_grid_coords`, `load_torch_model`                                                                                                      |
| `glacierfno.inference`      | `FnoPredictor`: a trained run as a predictor, the physical initial frame in and the physical evolution out (normalization and vz target undone inside); `load_normalizer`, `load_run_model`, `physical_prediction`, shared with `evaluate.py`                          |
| `glacierfno.hadronic`       | per-event observables of the hadronic validation's hadron and smooth Cooper–Frye files (`file_observables`, `load_source`, `paired`)                                                                                                                                   |
| `glacierfno.model_builder`  | `build_model`, the model selector of training, evaluation and `FnoPredictor` (re-exported by `workflow_torch/_model.py`)                                                                                                                                               |
| `glacierfno.model_eval`     | `ModelEval`: pointwise, spectral and temporal metrics on numpy arrays, with no dependency on PyTorch or MLX (`backend="torch"` moves the FFTs to a GPU); `StreamingModelEval`: the same metrics accumulated batch by batch, memory independent of the number of events |
| `glacierfno.rollout`        | `rollout_from_ic`, `growing_prefix_rollout`, `teacher_forced`, `rollout_gap`; PyTorch only for now                                                                                                                                                                     |
| `glacierfno.eval_store`     | `save_predictions` and `PredictionsWriter` (batch by batch), `compute_error_summary` and `ErrorSummaryAccumulator`, `EvalPredictions` (a stored or in-memory evaluation, read by slices), `worst_cells`, `abs_error_map`, `event_table`                                |
| `glacierfno.eval_plots`     | figures of one or several evaluations: `plot_planes`, `plot_contours`, `plot_eta_profile`, `plot_error_map`, `plot_diag`, `plot_vz_bias`, `summary_rows` ([Looking at predictions](https://glacier-hic.github.io/glacier-ml-fno/train/viewer/index.md))                |
| `glacierfno.training_utils` | `RunLog`, checkpoint saving and loading, `LastPositionLoss`, the embedding-grid file and its check                                                                                                                                                                     |
| `glacierfno.memory_utils`   | peak memory of the process and the GPU, model size                                                                                                                                                                                                                     |

## Examples

### Score a checkpoint

`workflow_torch/evaluate.py` does this for a config ([Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/index.md)). The core of it:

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

A model trained on autoregressive, window or pair windowing is scored with `windowing={"mode": "autoregressive"}` (teacher forcing over the whole trajectory), as `evaluate.py` does.

Set `active_threshold`

Events are zero-padded after their own freeze-out. Without a mask the relative metrics divide by those zeros: `evaluate.py` measured nRMSE ~700 and cRMSE_e0 ~1e11 without it, 0.448 and 0.039 at 0.3 GeV/fm³. `evaluate.py` defaults to 0.3; `ModelEval` itself defaults to `None`.

### Rollout

A one-step model in a simulation has the initial condition and then only its own output. `rollout_from_ic` grows the prefix one step at a time:

```python
from glacierfno.rollout import rollout_from_ic

pred = rollout_from_ic(model, ic, n_steps=37, normalizer=nz, device=device,
                       tau_min=0.58, dtau=0.1)            # ic: (N, 4, X, Y, Z, 1)
# -> (N, 4, X, Y, Z, 37) in physical units
```

To start from a state at τ index k, pass its physical `tau_min` and `tau_index0=k`; `perturb` changes each new slice in physical units before it is fed back. `rollout_gap` compares the rollout with `teacher_forced` on the same events; the difference is the exposure bias.

### Predict from an initial frame

`FnoPredictor` loads a run as `evaluate.py` does and needs no truth: give it the τ0 frame in physical units (e in GeV/fm³, the Cartesian lab velocities) and it returns the whole evolution in physical units, frame 0 the input. The normalization, the `minus_tanh_eta` vz target, the domain padding and the trajectory input stay inside; the inverse adds tanh ηs back to vz and clips vz to [−1, 1]. It works for every `model_type` and normalization, with the training's xy/η/τ slices (`predict_source` crops the events and checks the cropped grid), and reads the run's config from `checkpoints/config.yaml` or `train.yaml` next to `checkpoints/`. Only trajectory-trained models predict this way (a one-step model needs a rollout, `glacierfno.rollout`), and runs trained on `downsample:` data are refused for now.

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

The grid's τ and η axes are checked against the training's. `v_max=` (`limit_speed`) and `vacuum_e_min=` (`fill_vacuum`) are off unless given. A prediction equals `evaluate.py`'s for the same events batched the same way; another batch size moves single cells by up to about 1e-2 relative (GPU arithmetic), far below the model error.

A source that reads the initial frame itself (glacier-contrib's PyFnoHydro3d, which runs the FNO live inside a GLACIER job) gets the training's crops, the cropped grid and the number of frames from `training_view`, then calls `predict`; with the same batching that gives `predict_source`'s numbers:

```python
slices, grid_c, n_tau = p.training_view(grid, src.shape)   # slices: xyslice, etaslice, tauslice
t0 = range(*slices["tauslice"].indices(src.shape[-1]))[0]
ic = ev[:, slices["xyslice"], slices["xyslice"], slices["etaslice"], t0]
evo = p.predict(ic, grid=grid_c, n_tau=n_tau)
```

### On a finer grid: `refine=` (zero-shot super-resolution)

A plain FNO (`model_type: fno`) is defined on any grid of the same box, so `FnoPredictor` can predict on an integer refinement of the training grid, opt-in:

```python
p = FnoPredictor.from_run("runs/larger_check/U800_s2", checkpoint="best", refine=(2, 2, 2))
evo = p.predict(ic_fine, grid=grid_fine, n_tau=112)   # ic_fine: the tau_0 frame on the fine grid
```

Only that grid is accepted: the same box edges, cells centred at spacing d / k, τ from the same τ0 in steps dτ / kτ; the positional embedding is shifted so each fine cell gets the coordinate its centre has on the training grid. The initial frame has to be on the fine grid already (for example the coarse frame refined spectrally). The Fourier layers keep their modes, so what lies above them on the fine grid comes from the pointwise layers alone.

**It adds no physics.** The prediction is the coarse one interpolated, at many times the cost (2,2,2: 19× the GPU time and 7× the memory). Neither it nor more Fourier modes bring back the v2 that refining MUSIC's own fields gives: [Super-resolution](https://glacier-hic.github.io/glacier-ml-fno/models/choosing/#super-resolution-a-finer-grid-adds-no-structure).

## glacierfno.inference

### `glacierfno.inference`

glacierfno.inference -- a trained run as a physical-in, physical-out predictor.

```text
from glacierfno.inference import FnoPredictor

p = FnoPredictor.from_run("runs/larger_check/MV_s2", checkpoint="best")
evo = p.predict(ic, grid=grid)      # ic (4, nx, ny, neta) at tau_0, physical units
                                    # evo (1, 4, nx, ny, neta, n_tau), physical units
```

The input is the initial frame alone (no truth): energy density in GeV/fm^3 and the Cartesian lab velocities vx, vy, vz, as the production files store them. Everything the training did to the data stays inside -- the normalization (`etau75_3d` and the others), the `minus_tanh_eta` vz target, the domain padding of the network, the trajectory input (the initial frame repeated along tau) -- and the output is physical again: frame 0 is the input itself, frames 1.. are the prediction after `Normalizer.inverse` (which adds tanh(eta_s) back to vz and clips vz to [-1, 1]).

The run is loaded as `workflow_torch/evaluate.py` loads it (`load_normalizer`, `load_run_model`, `glacierfno.model_builder.build_model`), and the forward pass and the physical reconstruction are those of `glacierfno.eval.iter_inference` (`physical_prediction`), so a prediction equals the evaluation's for the same events and batch size. `limit_speed` and `fill_vacuum` are off unless asked for; what was applied is in `FnoPredictor.info`.

Two backends (`backend=`): `'torch'` (the trained `.pt` weights, CUDA or the CPU) and `'mlx'` (Apple silicon: the network in neuralop_mlx on Metal, the weights as `best_model.safetensors` -- written next to the `.pt` by `glacierfno-export-mlx` or by workflow_mlx's training -- and no PyTorch import at all). `'auto'` (default) takes MLX on a Mac with mlx installed when no `device` is named, else PyTorch. The normalization and the physical reconstruction are numpy and shared, so the two agree to round-off (~4e-7 rel. L2 on MV_s2). PyTorch runs in full fp32 (`glacierfno.eval.fp32_math`: no TF32), as MLX does.

Only trajectory-trained models predict from the initial frame alone: a window- or pair-trained model is a one-step operator and needs a rollout.

Zero-shot super-resolution (`refine=`, opt-in): a plain FNO (`model_type: fno`) is defined on any grid of the same box, so it can predict on an integer refinement of its training grid. `FnoPredictor(..., refine=(kx, ky, keta[, ktau]))` accepts that grid and no other: the same box edges, cell-centred in x, y and eta_s (spacing d / k, first centre edge + d / (2 k)), tau from the same tau_min in steps dtau / ktau. The normalizer then works on the fine eta_s and tau grid, and the network's positional embedding is shifted so each fine cell gets the coordinate its centre has on the training grid (neuraloperator's embedding starts at 0 on the first cell; unshifted, the fine grid would sit a quarter coarse cell off for k = 2). The Fourier layers keep their modes (the same physical wavenumbers); what lies above them on the fine grid comes from the pointwise layers alone. The initial frame has to be on the fine grid already (e.g. the coarse frame refined spectrally).

#### `FnoPredictor(train_cfg, model_dir, *, checkpoint='best', checkpoint_epoch=None, device=None, backend='auto', n_tau=None, v_max=None, vacuum_e_min=None, log=None, refine=None)`

A trained run: the physical initial frame in, the physical evolution out.

Build it with `from_run`. The model itself is built at the first prediction, when the grid and the shape of the input are known (the tau/eta-embedding types need them), exactly as `evaluate.py` builds it.

Parameters:

- **`train_cfg`** –
- **`model_dir`** –
- **`checkpoint`** (``` str ``'best'`` (default), ``'last'`` or ``'checkpoint_N'``. ```, default: `'best'` ) –
- **`checkpoint_epoch`** (``` int for ``'checkpoint_N'``. ```, default: `None` ) –
- **`device`** – MLX: `None`/`'gpu'` (Metal) or `'cpu'`.
- **`backend`** – (`resolve_backend`).
- **`n_tau`** – training's `T`); default the config's `ntau`, else given with each prediction (`predict_source` takes the source's).
- **`v_max`** –
- **`vacuum_e_min`** (`float | None where the predicted e < e_min: vx = vy = 0, vz = tanh(eta_s)`, default: `None` ) – (`fill_vacuum`).
- **`log`** –
- **`refine`** – grid refined by integers `(kx, ky, keta[, ktau])` (`refined_grid`); torch backend, `model_type: fno`. The input grid must then be that grid; `n_tau` counts the fine frames. Default None: the training grid only.

##### `grid: dict`

What the run records of its training grid: the normalizer's tau and eta axes.

##### `input_grid: dict`

The tau and eta axes the predictor takes: the training grid, refined by `refine` when given (`refined_grid`).

##### `info: dict`

Where the prediction comes from and what was done to it.

##### `from_run(run_dir, *, train_config=None, **kwargs)`

A predictor for a training run: `run_dir` is the run directory (with `checkpoints/`) or its checkpoint directory. The architecture is read from the config saved with the checkpoints (`config.yaml`) unless `train_config` names another; only its model keys are used, so its data paths need not exist.

##### `check_grid(grid: dict, rtol=1e-06)`

Refuse an input grid whose tau or eta axis differs from the training's (from its refinement, with `refine`).

##### `predict(ic, *, grid=None, n_tau=None, batch_size=8)`

The physical evolution from the physical initial frame(s).

`ic` is `(C, nx, ny, neta)` or `(B, C, nx, ny, neta)` (energy density, vx, vy, vz at tau_0); returns float32 `(B, C, nx, ny, neta, n_tau)` with frame 0 the input. `grid` (tau_min, dtau, eta_min, deta, ...) is checked against the training grid when given.

##### `training_view(grid, shape)`

How the training saw a source: `grid` its (uncropped) grid parameters and `shape` its event shape `(..., nx, ny, neta, ntau)`. Returns `(slices, grid, n_tau)`: the training's crops (`training_slices`), the grid after them (origins moved to the first cell kept) and the frames to predict, initial frame included (the cropped tau length). The initial frame is the source's frame `slices['tauslice']`'s first index, cropped in x, y and eta_s.

What `predict_source` and `write_prediction` use, and what a live source (glacier-contrib's PyFnoHydro3d) uses to predict from a frame it reads itself.

##### `predict_source(source, *, grid, indices=None, batch_size=8)`

Predict events of an `ArraySource` (e.g. `glacierfno.data.build_source`) from their own initial frames, with the training's xy/eta/tau slices.

Yields `(rows, evolution)` per batch: the source rows and the physical `(b, C, nx, ny, neta, T)` evolution on the cropped grid, `T` the source's tau length after the training's `tauslice`. `grid` is the source's (uncropped).

#### `training_slices(train_cfg) -> dict`

The training config's crops as `slice` objects: `{'xyslice', 'etaslice', 'tauslice'}` (`[start, stop]` or `[start, stop, step]` in the config; absent or `None`: the whole axis), as `FluidDataset` applies them.

#### `load_normalizer(model_dir)`

The run's `Normalizer`; refuses a missing file.

Scoring or predicting with raw data on a model trained on normalised data is silently wrong, and train.py writes `normalizer.npz` for every run (`name: none` included), so a missing file means a wrong `model_dir`: there is no fallback.

#### `load_run_model(train_cfg: dict, model_dir, *, sample_x_shape, grid_params, device, checkpoint='best', checkpoint_epoch=None, log=print)`

Build the run's model as training did, check its tau/eta grid, load the weights.

`sample_x_shape` is the model input `(1, C, nx, ny, neta, T - 1)` and `grid_params` the effective (post-downsample, post-slice) grid; both matter only to the tau/eta-embedding model types. Returns `(model, checkpoint_path)`, the model in eval mode on `device`.

#### `checkpoint_path(model_dir, checkpoint='best', checkpoint_epoch=None) -> Path`

The checkpoint file for `checkpoint` in `'best'`, `'last'`, `'checkpoint_N'`.

#### `resolve_model_dir(run_dir) -> Path`

The checkpoint directory of a run: `run_dir/checkpoints` when it holds the normalizer, else `run_dir` itself (a checkpoint directory given directly).

#### `physical_prediction(normalizer, x0, out)`

Physical frames 1.. from the network output.

`x0` is the normalised initial frame `(b, C, ..., 1)` and `out` the network output `(b, C, ..., T - 1)`, both numpy. The initial frame is put back in front so the normalizer's per-tau factors line up (it indexes tau positionally), then stripped. `Normalizer.inverse` keeps the float32 dtype.

## glacierfno.hadronic

### `glacierfno.hadronic`

glacierfno.hadronic -- the hadronic comparison of hydro evolutions: per-event observables from the hadron files and smooth Cooper-Frye files that glacier-contrib's PyFnoHydro3d writes (`hadronize_evolution.py`: an evolution file -> X-SCAPE's SurfaceFinder -> iSS), for MUSIC and for FNO predictions of the same events.

```text
from glacierfno.hadronic import load_source, paired
music = load_source("hadrons_a5/MUSIC")            # every *_hadrons.h5 in the folder
fno = load_source("hadrons_a5/MV_s2")
a, b = paired(music, fno)                          # the same events, in the same order
a["dnch_deta"].mean(0), b["dnch_deta"].mean(0)
```

Per event (one hadron-file unit, its iSS samples averaged), from the sampled hadrons at the standard decay level (pyglacier.hadrons_h5.read_units). The samples of an event are independent draws from the same surface: `*_err` is the error of the event's mean over its samples (its sampling noise). The events are the independent units of an ensemble average: its error is the spread over the events, never over all samples.

dnch_deta (E, len(ETA_EDGES) - 1) charged dN/deta (and dnch_deta_err; likewise dndy_err, meanpt_err, spectra_err) dndy (E, 3) pi, K, p (both charges), |y| < 0.5 meanpt (E, 3) their [GeV] spectra (E, 3, len(PT_EDGES) - 1) their dN/(dy dpT) [GeV^-1], |y| < 0.5 v2, v3 (E,) v_n{2} across samples: charged, |eta| < 1, 0.2 < pT < 3 GeV, the first half of the event's iSS samples correlated with the second half (independent samples of the same surface: no non-flow); v\*\_err, psi2, psi3 (both halves) dndphi2 (E, NPHI) charged |eta| < 1 per unit of phi - Psi_2, each half of the samples against the other half's plane, normalized to its mean surface the per-event surface checks of the hadron file's units/ (energy_ratio, ...)

and from the `*_smoothcf.npz` next to each hadron file (noise free: direct pi+, K+, p, Boltzmann, ideal; use ratios between evolutions):

sm_spectra (E, 3, npt) dN/(dy pT dpT), |y| < 0.5; sm_pt the pT grid sm_v2, sm_v3, sm_v4 (E,), sm_psi2.. : pT-integrated (0.2-3 GeV) over the three species sm_vn_pt[n] (E, npt) v_n(pT) of the three species together

Events are identified by (MUSIC test file, row): `key` (E,) strings, so a prediction's events pair with MUSIC's (`paired`).

#### `file_observables(path, decay_to='standard')`

Per-event observables of one hadron file (see the module docstring) -> dict of arrays.

#### `load_source(folder, cache=True, decay_to='standard')`

Every `*_hadrons.h5` in `folder` (with its smooth Cooper-Frye file) -> one dict of per-event arrays. `cache`: keep the result in `folder/observables_cache.npz` and reuse it while no hadron file is newer.

#### `paired(*sources)`

The events all `sources` share, in one order -> the sources restricted to them.

#### `smooth_observables(path, pt_min=0.2, pt_max=3.0)`

The smooth Cooper-Frye file of a hadron file -> sm\_\* arrays (module docstring).

## glacierfno.eval

### `glacierfno.eval`

Reusable evaluation/inference helpers shared by the eval notebooks and the `workflow_torch` CLI scripts.

This centralises the two pieces that were previously copy-pasted across `eval_model/eval.py`, `eval_model/eval_gcs_setup.py` and `eval_model_web/app.py`:

- `run_inference` — batched inference through the shared data pipeline (`iter_inference` yields it batch by batch) (`FluidDataset` + collate), bit-identical to the training first-tau-repeat windowing + normalizer.
- `compute_grid_coords` — physical (x, y, η, τ_out) coordinate arrays from the test array shape + grid params.

plus a small torch checkpoint loader (`load_torch_state_dict` / `load_torch_model`) that understands the several state-dict layouts the training scripts emit.

The heavy metric machinery still lives in `model_eval` (`ModelEval`); this module only covers the data → pred/true → coordinates path that feeds it.

#### `SpeedCheck(e_active: float = 0.3, e_vacuum: float = 0.05)`

Counts of predicted |v| > 1, fed batch by batch: overall, in matter (true e above `e_active`) and in vacuum (true e below `e_vacuum`), and the largest |v| in matter. `result()` is the `causality` block of `metrics_eval.json`.

#### `run_inference(model, backend: str, device, data_test, normalizer, batch_size: int = 8, windowing=None)`

Batched inference via the SHARED data pipeline (FluidDataset + collate).

The collate builds the model input exactly as training does (first-tau repeat) and applies the SAME normalizer, so eval preprocessing is bit-identical to the train path — no hand-rolled repeat/normalize. Batching the forward pass replaces the old one-event-at-a-time loop (the main GPU-utilisation win). `shuffle=False` keeps pred/true aligned with event order; `num_workers=0` because `data_test` is typically already an in-memory ndarray (workers would only add fork/IPC overhead).

Parameters:

- **`model`** – Tau-preserving model mapping (B, C, nx, ny, neta, T-1) -> same shape.
- **`backend`** (`str`) –
- **`device`** – Target device for the torch path; ignored for MLX.
- **`data_test`** – Test events (N, C, nx, ny, neta, full_T). Any object the FluidDataset accepts (ndarray, EvolutionArray, DownsampledArrayView, …).
- **`normalizer`** (`Normalizer | None`) – Applied per batch by the collate; None (or a name == 'none' normalizer) is a no-op and inference runs on raw data.
- **`batch_size`** (`int`, default: `8` ) – Forward-pass batch size.
- **`windowing`** – Windowing mode for the input, matching what the model was trained with. None (default) is trajectory — x is the initial condition repeated, which is the only correct input for a trajectory-trained model and the wrong one for an autoregressive model, which never saw a constant input. {'mode': 'autoregressive'} feeds the true prefix instead: one-pass teacher forcing. Either way y is tau steps 1..T-1 and the output is full_T - 1 long, so the two are interchangeable from the caller's side. Only trajectory and autoregressive make sense here: a windowed mode emits one short window per batch, which cannot be assembled into a trajectory. A model trained on windows is still a one-step operator, so score it with autoregressive (and with a rollout, see glacierfno/rollout.py).

Returns:

- `(model_out_phys, y_true_phys) : tuple[np.ndarray, np.ndarray]` – Physical-unit prediction and ground truth, each (N, C, nx, ny, neta, full_T - 1) (initial condition stripped).

#### `iter_inference(model, backend: str, device, data, normalizer, batch_size: int = 8, windowing=None, *, indices=None, xyslice=None, etaslice=None, tauslice=None)`

Batched inference, one batch at a time: yields `(pos, pred_b, true_b)`.

The same computation as `run_inference` (shared `FluidDataset` + collate, the training windowing and normalizer), without collecting the results: `pos` is the position of the batch's first event among the scored events, `pred_b` and `true_b` are `(b, C, nx, ny, neta, full_T - 1)` in physical units. Memory is one batch, whatever the number of events, so callers that reduce each batch (`evaluate.py`: metrics, error summary, diagnostics, `predictions.h5`) can score any number of events.

`data` is any `ArraySource` (ndarray, `EvolutionArray`, ...); `indices` picks events (rows) and `xyslice`/`etaslice`/`tauslice` trim each event as training did, read lazily per batch (see `FluidDataset`). The other arguments as for `run_inference`.

#### `compute_grid_coords(data_test, grid: dict) -> dict`

Physical coordinate arrays for an eval array + grid params.

`data_test` is shaped `(N, C, nx, ny, neta, full_T)` and the returned `tau_out_coords` corresponds to the `full_T - 1` predicted steps (the initial condition at tau-index 0 is excluded).

Returns a dict with `eta_coords, tau_out_coords, x_coords, y_coords, xy_extent, dtau, tau_min, neta_eff, ntau_out`.

#### `load_torch_model(model, ckpt_path, device, *, eval_mode: bool = True)`

Load a torch checkpoint file into `model` in place and return it.

`ckpt_path` may point at any of the layouts `load_torch_state_dict` understands (`best_model_state_dict.pt`, `last_model.pt`, …).

#### `load_torch_state_dict(raw)`

Extract a plain `{name: tensor}` state dict from a loaded checkpoint.

Handles the layouts the training scripts emit: * a full checkpoint dict with a `'model_state_dict'` key, * a bare state dict (all values are tensors), * a `module.`-prefixed (DataParallel) dict — the prefix is stripped.

#### `limit_speed(fields, v_max: float = 0.999)`

Scale the velocity of every cell with |v| > `v_max` down to `v_max`, keeping its direction, in place. `fields` is `(..., 4, nx, ny, neta, T)` with channels (e, vx, vy, vz), physical units; e is untouched. Returns `fields`.

The network output is not bounded: near the eta edges the true vz is close to tanh(eta_max) ~ 0.9999, and in vacuum the velocities are unconstrained, so predicted |v| > 1 is common there. Anything that builds u^mu = gamma (1, v) (Cooper-Frye, the hadronization in X-SCAPE) needs |v| < 1.

#### `fill_vacuum(fields, eta, e_min: float = 0.05)`

Bjorken flow where the PREDICTED energy density is below `e_min`: vx = vy = 0, vz = tanh(eta_s), in place. `fields` is `(..., 4, nx, ny, neta, T)` with channels (e, vx, vy, vz); `eta` the eta_s of its eta axis. Returns `fields`.

A model trained with `vacuum_velocity_mask` has unconstrained velocities there (the loss never saw them): they are as large as the true values, and often superluminal. The prediction's own e decides, as it would at inference; e is untouched.

## glacierfno.model_eval

The data's four channels are (e, vx, vy, vz), Cartesian lab-frame three-velocities, and `ModelEval`'s default `channel_names` are `ε, vx, vy, vz`. The module's own description of its metrics is in [`model_eval.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/model_eval.py) and [`docs/README_eval_metric.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_eval_metric.md).

### `glacierfno.model_eval.ModelEval(pred: np.ndarray, true: np.ndarray, tau_coords: Optional[np.ndarray] = None, eta_coords: Optional[np.ndarray] = None, channel_names: Optional[List[str]] = None, eps: float = 1e-10, active_threshold: Optional[float] = None, active_mask: Optional[np.ndarray] = None, backend: str = 'numpy', device: Optional[str] = None)`

Full evaluation of a neural surrogate model for 3+1D hydrodynamics.

Parameters:

- **`pred`** (`ndarray (N, C, nx, ny, neta, T) — model output (physical units)`) –
- **`true`** (`ndarray (N, C, nx, ny, neta, T) — ground truth (physical units)`) –
- **`tau_coords`** (`1-D array, length T — τ values for the T output steps (fm/c)`, default: `None` ) –
- **`eta_coords`** (`1-D array, length neta — η values`, default: `None` ) –
- **`channel_names`** (`list[str], length C`, default: `None` ) –
- **`eps`** (`small constant to avoid division by zero`, default: `1e-10` ) –
- **`active_threshold`** (`float or None`, default: `None` ) – If given, only cells where true[:, 0] > active_threshold (channel 0, energy density in GeV/fm³) are included in normalized metrics (nRMSE, vRMSE) and in the FFTs used by spectral metrics. Absolute metrics (RMSE, MaxError, bRMSE) are unaffected. Typical value: 0.1–0.5 GeV/fm³ (just above the QCD freeze-out energy density ~0.3 GeV/fm³ at T_c ≈ 155 MeV).
- **`active_mask`** (`ndarray or None`, default: `None` ) – Explicit boolean mask, shape (N, nx, ny, neta, T) or (N, C, nx, ny, neta, T). Takes precedence over active_threshold.
- **`backend`** (`('numpy', 'torch')`, default: `'numpy'` ) – Compute backend. 'numpy' (default) uses the original float64 NumPy path. 'torch' dispatches all heavy ops to the best available device (CUDA → MPS → CPU) using float32. All public methods still return float64 numpy arrays regardless of backend.
- **`device`** (`str or None`, default: `None` ) – Override the auto-selected torch device ('cpu', 'cuda', 'mps'). Ignored when backend='numpy'.

#### `nrmse() -> np.ndarray`

nRMSE per (channel, η, τ): per-sample sqrt(MSE_xy) / RMS_xy(true), averaged over events. Shape (C, neta, T).

When active_mask is set, the mean is taken only over active cells, preventing freeze-out / vacuum zeros from collapsing the denominator.

#### `rmse() -> np.ndarray`

Absolute RMSE over events and (x, y). Shape (C, neta, T).

#### `max_error() -> np.ndarray`

Max |pred − true| over events and (x, y). Shape (C, neta, T).

#### `brmse() -> np.ndarray`

Boundary RMSE: RMSE restricted to the (x, y) domain boundary. Proxy for freeze-out surface accuracy. Shape (C, neta, T).

#### `crmse() -> np.ndarray`

Normalized RMSE of volume-integrated fields (proxy for conservation-law violations). Shape (C, T) — neta is collapsed by the volume integral.

Denominator: max(|signed_sum|, 0.01 * L1_sum) For energy density (channel 0, always positive) this equals |int_t|, identical to the naive formula. For velocity channels (antisymmetric → signed_sum ≈ 0), the L1 floor replaces the near-zero denominator with 1% of the total velocity magnitude, giving a physically meaningful bound instead of diverging to 10¹³. Velocity cRMSE values remain approximate; channel 0 is the primary conservation diagnostic.

When active_mask is set the integral is restricted to active cells only, preventing vacuum / freeze-out cells from contributing zero-denominator or large-prediction-error terms that inflate the ratio.

#### `vrmse() -> np.ndarray`

Variance-normalized RMSE: per-sample sqrt(MSE_xy / var_xy(true)). Shape (C, neta, T).

When active_mask is set, mean and variance are computed only over active cells, preventing near-zero variance from freeze-out regions.

#### `frmse() -> Dict[str, np.ndarray]`

Frequency-band normalized RMSE in the low / mid / high thirds of the radial wavenumber range. Each entry has shape (C, neta, T).

fRMSE_band = sqrt( Σ\_{k∈band} |F_pred−F_true|² / Σ\_{k∈band} |F_true|² ) averaged over events.

#### `melr() -> np.ndarray`

Mean Energy Log Ratio: wavenumber-weighted mean of log(E_pred/E_true) over radial shells. Shape (C, neta, T), averaged over events.

MELR > 0 → over-prediction of spectral energy (too sharp) MELR < 0 → under-prediction (over-smoothed, typical for FNO)

#### `wlr() -> np.ndarray`

Wasserstein Log Ratio: W₁ distance between the normalized spectral energy distributions of pred and true. Shape (C, neta, T), averaged over events.

#### `spectral_error_map(channel: int = 0, ieta: int = 0, itau: int = -1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`

2-D log₁₀(|F_pred − F_true|²) map in Fourier space, averaged over events.

Returns:

- **`kx`** ( `1-D array (nx,), fftshifted [cycles per pixel]` ) –
- **`ky`** ( `1-D array (ny//2+1,)` ) –
- **`log_err`** ( `2-D array (nx, ny//2+1)` ) –

#### `energy_spectrum(channel: int = 0, ieta: int = 0, itau: int = -1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`

Radially-averaged 1-D power spectrum E(K) vs wavenumber K.

Returns (K_shells, E_pred_mean, E_true_mean).

#### `ar_rollout(model_fn: Callable[[np.ndarray], np.ndarray], data: np.ndarray) -> np.ndarray`

Autoregressive multi-step rollout for a 1-step trained model.

model_fn receives a numpy array of shape (1, C, nx, ny, neta, 1) (initial condition, τ-dim = 1) and must return (1, C, nx, ny, neta, 1).

Parameters:

- **`model_fn`** (`callable(x) → x_next`) –
- **`data`** (`ndarray`) – Full data including the initial condition at τ-index 0.

Returns:

- **`ar_pred`** ( `ndarray(N, C, nx, ny, neta, T)` ) –

#### `active_frac() -> float`

Fraction of (x, y, η, τ) cells that are active. 1.0 when no mask set.

#### `summary() -> Dict[str, float]`

Scalar summary: mean over all channels, η, τ.

cRMSE_e0 is reported separately for channel 0 (energy density only), which is the only channel where the signed volume integral is physically meaningful as a conservation proxy. cRMSE_all is the mean over all channels using the L1-floored denominator. When active_threshold is set, cRMSE is computed over active cells only (consistent with nRMSE and vRMSE masking). active_frac shows what fraction of cells were included in normalized metrics (1.0 when no active_mask / active_threshold was set).

#### `plot_dashboard(channel: int = 0, ieta: int = 0, tau_indices: Optional[List[int]] = None, itau: int = -1, figsize: Tuple[int, int] = (19, 11)) -> plt.Figure`

2×3 composite figure: row 0: nRMSE vs τ | fRMSE vs τ | MELR & WLR vs τ row 1: spectral error map (itau) | energy spectrum | summary table

Parameters:

- **`itau`** (`int`, default: `-1` ) – τ step index for the spectral error map (bottom-left panel). Negative indices wrap from the end. Default -1 (last step).

### `glacierfno.model_eval.StreamingModelEval(event_shape, tau_coords=None, eta_coords=None, channel_names=None, eps: float = 1e-10, active_threshold: Optional[float] = None, backend: str = 'numpy', device: Optional[str] = None)`

Bases: `ModelEval`

`ModelEval`'s metrics without holding the events: fed batch by batch.

`add(pred_b, true_b)` takes the next events `(b, C, nx, ny, neta, T)`; the metric methods (`nrmse`, `rmse`, `max_error`, `brmse`, `crmse`, `vrmse`, `frmse`, `melr`, `wlr`, `spectral_error_map`, `energy_spectrum`, `summary`) and the plots then give the same numbers as `ModelEval` with the `numpy` backend on all events at once. Each batch is reduced in float64 to sums over its events (per-event metrics), sums of squares (pooled RMS), a running max, the spectral power per band and shell, and the mean |F_pred - F_true|^2 map; the ratios and square roots are taken at the end. Memory is one batch plus `C * nx * (ny//2+1) * neta * T` float64 for the spectral error map, independent of the number of events.

`backend='torch'` reduces each batch on the accelerator (CUDA, else MPS, else CPU) in float32 (FFTs, and the radial shells as one matrix product), then adds the batch sums to the same float64 accumulators: about 1e-5 from the `numpy` numbers, and faster. The batch is moved to the device and freed again, so device memory is also one batch.

Parameters as for `ModelEval`, with `event_shape = (C, nx, ny, neta, T)` in place of the arrays; `active_mask` is not supported (use `active_threshold`).

#### `add(pred, true)`

Reduce the next events `(b, C, nx, ny, neta, T)` into the running sums.

## Rollout

### `glacierfno.rollout`

Growing-prefix autoregressive rollout, and the teacher-forced comparison.

PLAN_iterative_rollout.md §8 D. The headline number of the whole rollout programme is the **teacher-forced vs. rollout gap**: how far a model drifts when it is fed its own predictions instead of the truth. That divergence *is* the exposure bias, and it is what any mitigation (§8 E) has to shrink. Nothing measured it before this module.

Which of these can you actually run in a simulation?

Only the rollout. In a real run you have the initial condition and nothing else, so the distinction is not stylistic:

```text
function                     needs            use
```

```text
rollout_from_ic              u_0 only         **deployment**
growing_prefix_rollout       u_0 only         deployment (same thing,
                                              seeded from a full array)
teacher_forced               the TRUE traj.   **diagnostic only**
```

`teacher_forced` feeds the model the real `u_0 .. u_{T-2}` at every position. You do not have those at inference time — that is the whole problem — so it can never be a prediction path. It exists for two reasons: it is the *training* regime (during training you do have the truth), and at evaluation it is the **ceiling**, answering "how well does this one-step map do when handed perfect history?". A rollout alone cannot separate one-step error from accumulated drift; running both on the same events and subtracting does, which is `rollout_gap`.

The two training regimes lead to two different deployment paths, and they do not cross:

```text
trained with `trajectory`      -> deploy eval.run_inference(trajectory)
                                  learns f(u_0, tau_k), a direct IC -> tau_k
                                  jump; cannot be iterated, because it only
                                  ever saw a CONSTANT input field.
trained with `autoregressive`  -> deploy rollout_from_ic
/ `window` / `pair`               learns u_k -> u_{k+1}, which you iterate;
                                  cannot do the one-shot jump, because it
                                  never saw a constant input either.
```

Why growing prefix and not a sliding window

With `n_layers=7` the causal trunk's temporal receptive field is `1 + sum(2^k) = 128`, far larger than `T = 38`. A sliding window of length `W < RF` would put the causal conv's left zero-padding where it never sat during training — out of distribution by construction. Growing prefix keeps every step in distribution, and the **prefix-truncation identity** (`model(x)[..., :k+1] == model(x[..., :k+1])`, a direct consequence of causality) makes rollout step `k` the exact computation training performed at position `k`. It costs `O(T^2/2)` per-slice passes, which is affordable at this T.

Normalisation

The rollout iterates in **normalised** space and inverts once on the assembled trajectory. Per-step invert/re-normalise would be equivalent only for the analytic normalizers and is actively wrong for the single-slice case: several variants mis-handle a length-1 tau axis (they derive tau positionally, so slice `k` is treated as tau_0). Assembling first avoids the whole class of bug.

A precision caveat worth knowing

Growing prefix changes the batch shape at every step, and some GPU kernels are batch-shape dependent: a 1x1 `nn.Conv3d` on this machine gives results ~1e-4 apart between a one-slice and a nine-slice call with identical weights, where a channel-wise `nn.Linear` agrees to ~1e-8. That sets the floor on any rollout-vs-teacher-forcing comparison, and it is why the pointwise stages of `LogLoTauEta` are Linear. If a model shows a nonzero gap at step 0 — where both methods see the same real `u_0` and must agree exactly — suspect this before suspecting exposure bias.

Not to be confused with

`ModelEval.ar_rollout` (`model_eval.py`) is an unused placeholder — single event, numpy, hardcoded one-slice history, cannot serve a sequence model. `train/apply.py:iter_model_result` chains blocks by re-repeating the last slice and bypasses the normalizer: precedent, not foundation.

#### `rollout_from_ic(model, u0, n_steps, normalizer, device, *, batch_size=1, tau_min=None, dtau=None, progress=None, tau_index0=0, perturb=None)`

Predict `n_steps` forward from the initial condition alone.

**This is the deployment entry point.** It is the only function here that a real simulation can call, because it is the only one whose input is what a real simulation has: `u_0`, and afterwards the model's own predictions.

Seed with `u_0`, call the model, take output `[..., -1:]`, append, repeat — so step `k` runs on a length-`k+1` prefix of one real slice followed by `k` predicted ones.

Parameters:

- **`model`** (`Module`) – Maps (B, C, X, Y, Z, W) -> (B, C, X, Y, Z, W), trained with an autoregressive windowing mode. Must be tau-safe (causal or Markovian); rolling a tau-mixing model corresponds to no training-time computation. A trajectory-trained model must not be rolled: it only ever saw a constant input field, so a predicted u_k is out of distribution.
- **`u0`** (`ndarray`) – (N, C, X, Y, Z, 1) or (N, C, X, Y, Z) — raw (unnormalised) initial condition, at the physical time tau_min.
- **`n_steps`** (`int`) – How many steps to predict. The result covers tau_min + dtau, ..., tau_min + n_steps\*dtau.
- **`normalizer`** (`Normalizer | None`) – Applied to the seed, and inverted once on the assembled trajectory.
- **`tau_min`** (`float`, default: `None` ) – Physical grid, with tau_min the time of the seed. When given, each call passes the prefix's own tau labels as tau=, so a model with tau embeddings sees the right coordinates at every prefix length rather than a grid pinned to one window width.
- **`dtau`** (`float`, default: `None` ) – Physical grid, with tau_min the time of the seed. When given, each call passes the prefix's own tau labels as tau=, so a model with tau embeddings sees the right coordinates at every prefix length rather than a grid pinned to one window width.
- **`tau_index0`** (`int`, default: `0` ) – Index of the seed in the normalizer's own tau grid. 0 (default) means the seed is the initial condition. Set it when restarting mid-trajectory — from a saved state, or from a previous rollout you have modified — because every normalizer here indexes its per-tau factors positionally and would otherwise treat the seed as tau_0. Measured cost of getting this wrong: 12-18% at tau indices 5-15, growing with the index, silently. tau_min should be the seed's physical time either way; the two are independent (one labels the embedding, the other the normalizer).
- **`perturb`** (`callable | None`, default: `None` ) – perturb(u_phys, step, tau) -> u_phys, called on each newly predicted slice in physical units before it is fed back, with u_phys of shape (n, C, X, Y, Z, 1), step the 0-based step index and tau its physical time. Note n is the batch chunk, not N: the hook fires once per (chunk, step), so with batch_size=1 it is called once per event per step. Pass batch_size=N if a source has to see all events at once. This is the seam for injecting a source mid-rollout (PLAN_jet_source.md Step 4's inject_source): modify and return the array, or return it unchanged. It costs one correctly-shifted single-slice inverse and transform per step, which is why it is opt-in: without it the rollout iterates entirely in normalised space and inverts once at the end.

Returns:

- `(N, C, X, Y, Z, n_steps) ndarray in **physical** units, excluding the seed.` –

Examples:

```pycon
>>> pred = rollout_from_ic(model, ic, n_steps=37, normalizer=nz,
...                        device=dev, tau_min=0.58, dtau=0.1)
>>> pred.shape[-1]
37
```

Restarting from a modified state at tau index 12, injecting at step 3:

```pycon
>>> def inject(u, step, tau):
...     if step == 3:
...         u[..., 0, :, :, :, :] += deposit       # energy density
...     return u
>>> pred = rollout_from_ic(model, state_k, 25, nz, dev, tau_min=1.78,
...                        dtau=0.1, tau_index0=12, perturb=inject)
```

#### `growing_prefix_rollout(model, events, normalizer, device, *, n_steps=None, batch_size=1, tau_min=None, dtau=None, progress=None, tau_index0=0, perturb=None)`

Roll forward from `events[..., :1]` — the evaluation-shaped wrapper.

Identical computation to `rollout_from_ic`, which it delegates to; it only takes a whole `(N, C, X, Y, Z, T)` array so it lines up with the ground truth an evaluation already holds, and defaults `n_steps` to `T - 1`. **Everything after slice 0 is ignored** — pass `NaN` there and the result is unchanged — so this is still a rollout in the honest sense, not a disguised teacher forcing.

Use `rollout_from_ic` in a simulation, where allocating a full-length array just to say "predict T-1 steps" would be the wrong signature.

Returns:

- `(N, C, X, Y, Z, n_steps) ndarray in **physical** units, aligned with` –
- ``` ``events[..., 1:1+n_steps]``. ``` –

#### `teacher_forced(model, events, normalizer, device, *, n_steps=None, batch_size=1, tau_min=None, dtau=None)`

One pass on the true prefix — **a diagnostic, not a prediction path.**

`x = u_0..u_{T-2}` in one call, so every position is conditioned on real history. That history is exactly what a simulation does not have, so this can never be deployed; feed it an initial condition alone and the output is all NaN. It is here as the *ceiling*: how well the one-step map does when handed perfect history. Subtracting it from a rollout on the same events is what separates one-step error from accumulated drift — see `rollout_gap`.

It is also the `windowing: autoregressive` training task evaluated without feedback, which is why the gap to the rollout is precisely the train/deploy mismatch.

#### `rollout_gap(pred_rollout, pred_teacher, truth, *, channel=0, eps=1e-12, min_live_frac=0.5)`

Per-tau relative error of the volume-averaged field, both ways.

The gate of PLAN_iterative_rollout.md §9: "per-tau relative error of the volume-averaged `e` from one-pass teacher forcing vs growing-prefix rollout on the same events". A teacher-forced curve that stays flat while the rollout curve climbs with tau is exposure bias, and its size is the budget §8 E has to work with.

**Freeze-out padding is excluded.** Events do not share a lifetime — the HDF5 carries a per-event `ntau_freezeout` and every event is zero-padded out to a common tau axis — so past an event's own freeze-out the truth is structurally zero and a *relative* error divides by it. Left in, those bins produce numbers like 1e11 that swamp the curve and make the headline gap meaningless. An event's tau step counts only while it is still live, and a tau step is reported only while at least `min_live_frac` of events are.

Parameters:

- **`pred_rollout`** (`(N, C, X, Y, Z, n_steps) arrays`) – Physical units, aligned on the same tau steps.
- **`pred_teacher`** (`(N, C, X, Y, Z, n_steps) arrays`) – Physical units, aligned on the same tau steps.
- **`truth`** (`(N, C, X, Y, Z, n_steps) arrays`) – Physical units, aligned on the same tau steps.
- **`channel`** (`int`, default: `0` ) – Which field to score (0 = energy density).
- **`min_live_frac`** (`float`, default: `0.5` ) – Report a tau step only when at least this fraction of events has not yet frozen out. 0 reports every step.

Returns:

- ``` dict with per-tau arrays ``rollout``, ``teacher``, ``gap`` (``nan`` at ``` –
- ``` excluded steps) and ``live_frac``, the scalars ``final_gap`` / ``mean_gap`` ``` –
- ``` / ``final_rollout`` / ``final_teacher`` evaluated over reported steps only, ``` –
- ``` and ``n_steps_reported``. ``` –

## Viewing predictions

`evaluate.py` with `save_predictions: true` writes `predictions.h5`; these read it, or arrays in memory, and draw it. The guide, with the viewer notebook, is [Looking at predictions](https://glacier-hic.github.io/glacier-ml-fno/train/viewer/index.md).

```python
from glacierfno.eval_store import EvalPredictions
from glacierfno import eval_plots

with EvalPredictions.open("runs/A/eval") as a:
    fig = eval_plots.plot_contours(a, event=0, channel="ε", plane=("x", "y"),
                                   at={"eta": 0.0}, sweep=("tau", [0.6, 3.0, 6.0]))
    fig.savefig("contours.pdf")
```

### `glacierfno.eval_store`

Store an evaluation's predictions on disk and read them back for viewing.

`evaluate.py` writes two things for the plots and the viewers (`notebooks/`):

- `<odir>/predictions.h5` with `save_predictions`: the predicted and the true fields of the first scored events (10 by default), in physical units, with their grid;
- `<odir>/error_summary.{npz,json}`, always: small reductions of |pred - true| over *all* scored events, so a large test set can be searched for its worst events and cells without storing their fields.

Plots and viewers then need no model, no GPU and no data files: they read these files, the `metrics_eval.json` and the `diag/` beside them.

`predictions.h5` (`FORMAT_VERSION` 1)::

```text
pred, true     (N, C, nx, ny, neta, T) float32, LZF-compressed, one chunk per event,
               channel and 4 tau steps, so a plane reads only the chunks it crosses
x, y, eta, tau the cell centres (fm, fm, -, fm/c); tau are the predicted steps
event_index    (N,) the row of each event in the evaluated source (lo..hi of the split)
attrs          format_version, channel_names (JSON), meta (JSON: model_dir, checkpoint,
               train_config, ...), train_config_yaml
```

`error_summary.npz`: `x, y, eta, tau`, `event_index` (all scored events), and per channel `max_eta_tau`, `mean_eta_tau` `(C, neta, T)` and `max_xy`, `mean_xy` `(C, nx, ny)` (|pred - true| reduced over the other axes and the events), `event_max`, `event_rms` and `true_max` `(N, C)`. `error_summary.json`: the channel names, the number of events, and the `k` worst cells per channel.

`EvalPredictions` reads these lazily (`h5py` datasets, sliced on demand), or wraps arrays already in memory (`from_arrays`), so the plots in `glacierfno.eval_plots` work on both. An evaluation without `predictions.h5` opens from its summary alone: error maps, worst cells, event table and diagnostics then work, slices and contours do not.

#### `PredictionsWriter(path, event_shape, n_events, coords, *, event_index=None, channel_names=None, meta=None, train_config_yaml=None)`

`predictions.h5` written batch by batch (see `save_predictions`).

`event_shape` is `(C, nx, ny, neta, T)`; `n_events` how many events the file holds, filled in order by `write(pred_b, true_b)` (extra events are ignored, so a caller can feed every batch). `close()` (or the `with` block) checks that all were written. Same layout and attributes as `save_predictions`.

##### `write(pred, true)`

Append the next events (b, C, nx, ny, neta, T); beyond `n_events` ignored.

#### `ErrorSummaryAccumulator(coords, *, channel_names=None, event_index=None, k=20, v_cut=None)`

The error summary of `compute_error_summary`, fed batch by batch.

`add(pred_b, true_b)` takes the next events `(b, C, nx, ny, neta, T)`; `result()` returns `(arrays, info)`. `event_index` gives the source row of every event that will be added (default 0, 1, ...). Memory: the maps and the k worst cells per event and channel, not the fields.

##### `result()`

`(arrays, info)` over all events added, what `save_error_summary` writes.

#### `EvalPredictions(pred, true, x, y, eta, tau, *, channel_names=None, event_index=None, meta=None, label=None, diag=None, metrics=None, errors=None, train_config_yaml=None, v_cut=None, _file=None)`

Predicted and true fields of one evaluation, from a file or from arrays.

`pred` and `true` are `(N, C, nx, ny, neta, T)`: `h5py` datasets when opened from a file (read on slicing), numpy arrays otherwise, or `None` for an evaluation opened from its error summary alone (`has_fields` False). Use `plane` and `field` to read parts; `errors`, `diag` and `metrics` hold the evaluation's other outputs if found.

##### `has_fields`

True if prediction and truth fields are stored (`save_predictions`).

##### `n_events`

Events with stored fields (0 without `predictions.h5`).

##### `n_scored`

Events the evaluation scored: from the error summary, else the stored ones.

##### `from_arrays(pred, true, coords, **kw)`

Wrap in-memory arrays; `coords` as `compute_grid_coords` returns them.

##### `open(path, label=None, v_cut='auto')`

See `_open`. `v_cut`: the velocity cut (GeV/fm^3), `None` for none, or `'auto'` (default): the `vacuum_velocity_mask` e_min of the training config if the run was trained with one (its velocities below it are unconstrained), else none.

##### `training_v_cut()`

The `vacuum_velocity_mask` e_min of the run's training config, or None.

##### `channel(ch)`

Channel index from an index or a name (`'e'` is accepted for `'ε'`).

##### `nearest(axis, value)`

Index of the cell centre on `axis` nearest to `value`.

##### `plane(which, event, channel, plane=('x', 'y'), at=None, v_cut=None)`

A 2D slice `(n_a, n_b)` of `'pred'`, `'true'` or `'diff'` (pred - true).

`plane` names the two free axes, in display order (horizontal, vertical); `at` gives the other two in physical units (nearest cell); missing ones default to 0 for x, y and eta and to the first predicted step for tau. For a velocity, cells with true e below the cut (`v_cut`, default the set's own; 0 = none) are NaN.

##### `fixed_values(plane, at=None)`

The physical values the two fixed axes of `plane` are actually taken at.

##### `default_cut(axis)`

Where `axis` is cut when `at` leaves it out: the cell nearest 0 for x, y and eta, the first predicted step for tau.

##### `field(which, event, channel, v_cut=None)`

The whole `(nx, ny, neta, T)` field of one event and channel; for a velocity, NaN where the true e is below the cut (`v_cut`, default the set's own; 0 = none).

##### `below_cut(event, channel, v_cut=None)`

Boolean `(nx, ny, neta, T)`: the cells whose velocity is cut (None if no cut).

#### `save_predictions(path, pred, true, coords, *, event_index=None, channel_names=None, meta=None, train_config_yaml=None, n_events=None)`

Write predicted and true fields to `path` (an `.h5` file).

Parameters:

- **`pred`** (`array(N, C, nx, ny, neta, T)`) – Physical units, as run_inference returns them (initial condition dropped).
- **`true`** (`array(N, C, nx, ny, neta, T)`) – Physical units, as run_inference returns them (initial condition dropped).
- **`coords`** (`dict`) – x_coords, y_coords, eta_coords, tau_out_coords, as glacierfno.eval.compute_grid_coords returns them.
- **`event_index`** (`array(N)`, default: `None` ) – Row of each event in the evaluated source; default 0..N-1.
- **`n_events`** (`int`, default: `None` ) – Keep only the first n_events events.
- **`meta`** (`dict`, default: `None` ) – Anything JSON-serialisable describing the run (model_dir, checkpoint, ...).

#### `save_predictions_count(value, n_scored)`

How many events `save_predictions: value` stores out of `n_scored`.

`false`/`null` -> 0; `true` -> the first `DEFAULT_SAVE_EVENTS` (10); `'all'` -> all; a number N -> the first N. Anything else raises `ValueError`.

#### `compute_error_summary(pred, true, coords, *, channel_names=None, event_index=None, k=20, v_cut=None)`

Reductions of |pred - true| over all events: maps, per-event numbers, worst cells.

`pred` and `true` are `(N, C, nx, ny, neta, T)`, numpy arrays or anything that returns one event by `pred[e]` (an `h5py` dataset); one event is read at a time. `coords` as `compute_grid_coords` returns them. Returns `(arrays, info)`, what `save_error_summary` writes. `ErrorSummaryAccumulator` does the same batch by batch.

#### `save_error_summary(odir, arrays, info)`

Write `error_summary.npz` and `error_summary.json` into `odir`.

#### `load_error_summary(odir)`

The summary in `odir` as one dict (arrays and info), or None.

#### `worst_cells(ep, channel=0, k=10, events=None, source='auto', v_cut=None)`

The `k` cells with the largest |pred - true|, over the events given (default all).

Returns a list of dicts, largest first: event (position among the scored events), event_index (its source row), the cell indices (ix, iy, ieta, itau), their coordinates, pred, true and the error, and the distance in cells to the nearest edge of each axis (`edge_x` ... `edge_tau`; 0 = on the edge). From the error summary (all scored events) when present and `k` is within what it kept, else from the stored fields.

#### `abs_error_map(ep, channel, keep=('eta', 'tau'), stat='max', events=None, source='auto', return_n=False, v_cut=None)`

|pred - true| reduced over the events and the axes not in `keep`.

`stat` is `'max'` or `'mean'`. Returns an array over `keep` (array axis order). `source='auto'` takes the error summary (all scored events) for keep = (eta, tau) or (x, y) when present and `events` is None, else the stored fields (one event read at a time). With `return_n`, also the number of events it covers. With a velocity cut (`v_cut`, default the set's own), velocity errors of cells with true e below it count as 0; the summary is used only if it was made with that cut.

#### `event_table(ep, channel=0, v_cut=None)`

One row per scored event, largest error first: max and rms |pred - true| of the channel, the largest |true| value, and whether its fields are stored (viewable). With a velocity cut that the error summary was not made with, only the stored events (from their fields).

#### `same_events(sets)`

True if all sets hold the same events on the same grid (so one truth serves all).

### `glacierfno.eval_plots`

Plots of an evaluation: slices, contours, error maps and the field diagnostics.

Every function takes one `EvalPredictions` or a list of them (`glacierfno.eval_store`) and returns a matplotlib `Figure`; nothing is shown or saved. With several sets (runs evaluated on the same events) the truth is drawn once and each run gets its prediction and its difference to the truth, on shared colour scales, so the runs compare directly.

Coordinates are physical: x and y in fm, η_s, τ in fm/c; a slice is taken at the cell nearest the value asked for, and the titles give the value actually used.

```text
from glacierfno.eval_store import EvalPredictions
from glacierfno import eval_plots as ep
a = EvalPredictions.open("runs/smoke_2x2/P1/eval_view")
b = EvalPredictions.open("runs/smoke_2x2/P1h/eval_view")
ep.plot_planes([a, b], event=0, channel="ε", plane=("x", "eta"), at={"y": 0})
ep.plot_contours([a, b], event=0, sweep=("tau", [1.0, 3.0, 6.0]))
ep.plot_error_map([a, b], channel="ε", keep=("eta", "tau"))
```

This replaces the plotting of FNO4d's `contour_v_plot` (kept, unused) for the current grids: the axes come from the stored grid, and the channels are named.

#### `plot_planes(sets, event=0, channel=0, plane=('x', 'y'), at=None, sweep=None, show_diff=True, cmap='viridis', figsize_per=(3.4, 3.0))`

Truth, then each run's prediction (and difference) on a plane, for a few slices.

Rows: the truth, then per run its prediction and, with `show_diff`, prediction minus truth. Columns: the values of `sweep = (axis, [values])` (default: three τ, or three η if τ is on the plane). `at` fixes the remaining axis in physical units. Truth and predictions share a colour scale per column; the differences share a symmetric one per column.

#### `plot_contours(sets, event=0, channel=0, plane=('x', 'y'), at=None, sweep=None, fracs=(0.1, 0.3, 0.6, 0.9), levels=None, cmap='viridis', figsize_per=(4.2, 3.8))`

The truth as an image with its contours (solid) and each run's (dashed).

Contour levels: for the energy density the CDF levels of `fracs` (the hottest cells that hold that fraction of the total, `cdf_level`) of the truth in each panel; for a velocity, or with `levels` given, those values. The same levels are drawn for truth and predictions, so a shifted or swollen dashed line is the model's error.

#### `plot_eta_profile(sets, channel=0, taus=None, events=None, ratio=True, figsize_per=(4.2, 3.6))`

Transverse averages against η_s at a few τ: the truth (black) and each run.

`channel`: one channel (index or name), `'vr'` or `'vT'`, a list of them, or `'all'` (ε, vx, vy, vz, v_r; one pair of rows each). ε is the plain mean over x and y; velocities are energy-weighted (`eta_profiles`). One column per τ (default: the first step, ~2 and ~5 fm/c later), averaged over the stored events (`events`: one event or a list). Under each profile, with `ratio`, prediction / truth for ε and prediction − truth for a velocity.

#### `eta_profiles(ep, quantities=PROFILE_QUANTITIES, tau=None, events=None, v_cut=None)`

Transverse averages against eta_s at one tau: `{q: (truth, prediction)}` and eta.

Quantities: `'ε'` (or `'e'`) the plain mean over x and y; `'vx'`, `'vy'`, `'vz'` the energy-weighted means sum(e v) / sum(e); `'vr'` the energy-weighted radial velocity about the slice's energy centroid; `'vT'` the energy-weighted |v_T|. The weights are the TRUE e for both truth and prediction, so a difference is a velocity error, not a shift of the weights. Averaged over the stored events (`events`: one event or a list); a slice without energy gives NaN. With a velocity cut (`v_cut`, default the set's own; 0 = none) the velocity averages use only cells with true e at or above it.

#### `eta_profile(ep, channel=0, tau=None, events=None)`

One quantity of `eta_profiles`: `(eta, truth, prediction)`. `channel` is a channel (index or name) or `'vr'` / `'vT'`.

#### `plot_error_map(sets, channel=0, keep=('eta', 'tau'), stat='max', events=None, log=False, source='auto', figsize_per=(4.4, 3.4))`

|prediction − truth| over two axes, reduced over the rest and the events.

`stat='max'` finds where the worst cells sit (an edge of the η or τ window shows as a band along that edge); `'mean'` the typical error. One panel per run, one scale. For keep = (η, τ) or (x, y) the error summary covers all scored events; other planes, or `events` given, read the stored fields (`source`: `'auto'`, `'summary'`, `'fields'`; see `eval_store.abs_error_map`).

#### `plot_diag(sets, panels=DIAG_PANELS, vz=True, figsize_per=(3.8, 3.0))`

The field-diagnostics curves against τ, one line per run (prediction / truth).

Needs `diag/field_diagnostics.npz` next to each evaluation (`field_diagnostics: enabled`). With `vz`, two more panels: the rms over η of the odd and the even part of the vz bias, per τ.

#### `plot_vz_bias(sets, part='odd', figsize_per=(4.4, 3.4))`

The vz bias (`part` = 'odd', 'even' or 'all') over (η, τ), one panel per run.

#### `summary_rows(sets, keys=SUMMARY_KEYS)`

One row per metric, one column per run: per-field nRMSE and MaxError from `metrics_eval.json` and the diagnostics summary. For a table widget or pandas.

#### `cdf_level(field, frac)`

The value above which the cells hold `frac` of the field's total.

For a non-negative field such as the energy density: the contour at `cdf_level(e, 0.3)` encloses the hottest cells that together carry 30 % of the energy (the CDF levels of FNO4d's contour plots).

#### `sweep_values(ep, axis)`

Three cell centres of `axis` for the columns of a figure: for tau the first predicted step and ~2 and ~5 fm/c later; for eta 0 and half and 90 % of the edge; for x or y 0 and a quarter and half of the edge.

#### `default_sweep(ep, plane)`

`(axis, values)` for the columns: the first of tau, eta, y, x not on the plane.

## Training helpers

### `glacierfno.training_utils`

#### `RunLog(path=None)`

Print to stdout and, if path is given, mirror every line to a log file.

With path=None this is a plain print wrapper — no file I/O, no stdout patching, normal terminal behaviour.

Usage::

```text
log = RunLog(f'{odir}/training.log')   # log to file + terminal
log = RunLog()                          # terminal only

log('some message')
log(f'value = {x}')
log.close()   # optional — also called automatically at exit
```

#### `LastPositionLoss(loss)`

Score only the final tau position(s) of the model output.

Under `windowing.loss_positions: last` the collate emits `y` of length 1 while the model still returns all `W` positions, so something has to slice. Wrapping the *loss* rather than the model keeps the full output available for rollout and diagnostics, and works for any loss with the neuralop `(y_pred, y, **kwargs)` signature.

Loss-on-last is the option that makes autoregressive windowing safe for any architecture: the supervised target is not in the input, so nothing can leak (PLAN_iterative_rollout.md §7c). It is also what a sliding-window rollout needs, since only the last position has the full W slices of real history that every rollout step will have (§8 B').

The slice is a no-op when the shapes already agree, so wrapping a loss twice or applying it under `loss_positions: all` cannot corrupt anything.

#### `save_last_checkpoint(trainer, optimizer, scheduler, n_epochs, save_dir, config_path=None)`

Save a complete training state so training can be resumed later.

PyTorch : writes `last_model.pt` containing model, optimizer, and scheduler state dicts plus the last epoch number. MLX : writes `last_model.safetensors` (model weights), `last_optimizer.safetensors` (optimizer state), and `last_state.json` (epoch metadata).

If *config_path* is given the YAML config file is copied into *save_dir* as `config.yaml` so the checkpoint is self-contained.

To resume, call `load_last_checkpoint` at the start of the next run and adjust `n_epochs` to the remaining number of epochs.

#### `load_last_checkpoint(trainer, optimizer, scheduler, save_dir)`

Load a training state saved by `save_last_checkpoint`.

Returns the next epoch to train (last saved epoch + 1) so the caller can adjust `n_epochs` accordingly::

```text
resume_epoch = load_last_checkpoint(trainer, optimizer, scheduler, model_dir)
# set n_epochs = total_epochs - resume_epoch before calling trainer.train()
```

#### `patch_trainer_logging(trainer, log_fn, history=None)`

Route trainer verbose output (train + eval metrics) through log_fn and optionally collect structured metrics into a TrainingHistory.

Works with both the MLX Trainer (also sets trainer.log_fn) and the PyTorch neuralop Trainer (patches log_training and log_eval methods).

Parameters:

- **`trainer`** –
- **`log_fn`** –
- **`history`** –

#### `patch_trainer_checkpoint(trainer, trainer_cls, checkpoint_freq, odir, optimizer=None)`

Monkey-patch trainer.on_epoch_start to save checkpoints every checkpoint_freq epochs.

For MLX trainers pass `optimizer` to include optimizer state in each checkpoint, making them fully resumable (matching PyTorch behaviour).

#### `save_embedding_grid(save_dir, model_arch, tau_min, dtau, n_tau, tau_max, eta_min, deta, n_eta, eta_max, windowing_mode=None, tau_origin=None)`

Write the τ/η embedding grid to `save_dir/embedding_grid.json`.

Records the physical grid (origin/spacing/extent) and the sinusoid scales so τ/η-embedding models can be reconstructed unambiguously when resuming training or running inference, independent of whether a normalizer was used. `n_tau`/`n_eta` are stored for reference/validation only — coordinate vectors are rebuilt from origin+spacing for the actual input length.

`tau_min` is always the *data* grid origin. `tau_origin` is the origin actually fed to the embedding, which differs by one `dtau` between the windowing modes (`workflow_torch/_model.py:tau_grid_origin`); it is stored alongside `windowing_mode` so resume/eval rebuild the identical grid (PLAN_iterative_rollout.md §8 C). Both default to `tau_min` / `'trajectory'` for grids written before the mode existed.

#### `load_embedding_grid(save_dir)`

Load an `embedding_grid.json` written by `save_embedding_grid`.

Returns the grid dict, or `None` if the file is absent.

#### `verify_embedding_grid(save_dir, *, windowing_mode, tau_origin, dtau, eta_min, deta, log=print, rtol=1e-06)`

Cross-check a freshly rebuilt tau/eta grid against the checkpoint's.

`save_embedding_grid` existed so a tau/eta-embedding model could be reconstructed unambiguously on resume and at eval — but nothing ever read the file back, so the guarantee was never enforced. It has teeth now that the tau grid depends on the windowing mode (`_model.tau_grid_origin`): resuming or evaluating under a different `windowing:` rebuilds a grid shifted by one `dtau`, and the embedding then reads a physical tau the weights were never trained on — with no error anywhere.

Returns the stored grid dict, or `None` when the checkpoint predates the file (warned, not fatal — old checkpoints are all `trajectory`).

### `glacierfno.memory_utils`

#### `MemoryPrinter(log=None, logfile=None)`

Print current process RSS to stdout and optionally to a log file.

#### `reset_peak_memory(*, cuda=False, mlx=False)`

Reset peak-memory counters before a training run.

#### `log_peak_memory(log_fn, *, cuda=False, mlx=False)`

Log peak CPU RSS and, if requested, peak GPU memory after training.

#### `calculate_model_memory(model, count_fn=None)`

Return model memory footprint in MB assuming float32 parameters.

count_fn : callable(model) -> int, optional. Defaults to neuralop.utils.count_model_params (PyTorch). Pass neuralop_mlx.utils.count_model_params for MLX models.
