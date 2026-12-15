# Evaluation

Scoring a trained model: inference through the training data path, the metric battery of `ModelEval`, the growing-prefix rollout and its teacher-forced comparison, and the helpers the training scripts share (run log, checkpoints, the τ/η embedding grid, memory). The guides are [Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/index.md), [Trajectory or autoregressive](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/index.md) and [Training: workflow_torch](https://glacier-hic.github.io/glacier-ml-fno/train/training/index.md).

| module                      | what it holds                                                                                                                                           |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `glacierfno.eval`           | `run_inference` (the collate and normalizer of training, batched), `compute_grid_coords`, `load_torch_model`                                            |
| `glacierfno.model_eval`     | `ModelEval`: pointwise, spectral and temporal metrics on numpy arrays, with no dependency on PyTorch or MLX (`backend="torch"` moves the FFTs to a GPU) |
| `glacierfno.rollout`        | `rollout_from_ic`, `growing_prefix_rollout`, `teacher_forced`, `rollout_gap`; PyTorch only for now                                                      |
| `glacierfno.training_utils` | `RunLog`, checkpoint saving and loading, `LastPositionLoss`, the embedding-grid file and its check                                                      |
| `glacierfno.memory_utils`   | peak memory of the process and the GPU, model size                                                                                                      |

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

## glacierfno.eval

### `glacierfno.eval`

Reusable evaluation/inference helpers shared by the eval notebooks and the `workflow_torch` CLI scripts.

This centralises the two pieces that were previously copy-pasted across `eval_model/eval.py`, `eval_model/eval_gcs_setup.py` and `eval_model_web/app.py`:

- `run_inference` — batched inference through the shared data pipeline (`FluidDataset` + collate), bit-identical to the training first-tau-repeat windowing + normalizer.
- `compute_grid_coords` — physical (x, y, η, τ_out) coordinate arrays from the test array shape + grid params.

plus a small torch checkpoint loader (`load_torch_state_dict` / `load_torch_model`) that understands the several state-dict layouts the training scripts emit.

The heavy metric machinery still lives in `model_eval` (`ModelEval`); this module only covers the data → pred/true → coordinates path that feeds it.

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
