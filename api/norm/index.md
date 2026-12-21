# Normalization and losses

The normalizer of a training run, the array functions behind it, and the combined L² + gradient loss. The guides are [Normalization](https://glacier-hic.github.io/glacier-ml-fno/norm/index.md), [The etau75 family](https://glacier-hic.github.io/glacier-ml-fno/norm/etau75/index.md), [Data-driven references](https://glacier-hic.github.io/glacier-ml-fno/norm/data-driven/index.md) and [Losses](https://glacier-hic.github.io/glacier-ml-fno/norm/losses/index.md).

| module                  | what it holds                                                                                                                                                                                      |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `glacierfno.norm_utils` | `Normalizer`, the object a run fits, saves as `normalizer.npz` and inverts with; `build_normalizer` from the `normalization:` block; `shifted_normalizer` for a rollout that starts mid-trajectory |
| `glacierfno.NormFn3d`   | `NormFn3d`, stateless static functions for each family and its inverse, on numpy arrays `(events, 4, nx, ny, neta, ntau)`                                                                          |
| `glacierfno.LossFn`     | `CombinedTemporalLoss`, a τ-weighted L² + spatial-gradient loss for `(B, C, X, Y, Z, T)` tensors                                                                                                   |

The training losses of `workflow_torch` are neuraloperator's `LpLoss` and `H1Loss` (`neuralop`, the vendored fork); `LastPositionLoss`, which scores only the last τ position, is in [`glacierfno.training_utils`](https://glacier-hic.github.io/glacier-ml-fno/api/eval/#training-helpers).

## Examples

### Fit, save, load, invert

`build_dataloaders` does the fit for a training run ([glacierfno.data](https://glacier-hic.github.io/glacier-ml-fno/api/data/index.md)). By hand, on arrays in memory:

```python
from glacierfno.data import build_source
from glacierfno.norm_utils import build_normalizer, Normalizer

source, grid = build_source(paths)
train = source[0:8]                                   # (8, 4, nx, ny, neta, ntau), numpy

nz = build_normalizer({"name": "etau75_eta_3d"}, grid)
train_n = nz.fit_transform(train)                     # fits the (eta, tau) reference
nz.save("checkpoints/normalizer.npz")

nz = Normalizer.load("checkpoints/normalizer.npz")    # at evaluation
val_n = nz.transform(source[8:10])
phys = nz.inverse(val_n)                              # back to physical units
```

The names are `none`, `etau75_3d`, `etau75_eta_3d`, `etau75_eta_shape_3d` and `cosh_etau75_3d`; `alpha` (default 1.0) is read by `cosh_etau75_3d` only.

### Start a rollout at τ index k

Every normalizer indexes its per-τ factors by position, so a state at τ index k needs a normalizer whose index 0 is k:

```python
from glacierfno.norm_utils import shifted_normalizer

nz_k = shifted_normalizer(nz, tau_index=12)
```

`glacierfno.rollout.rollout_from_ic(..., tau_index0=12)` does this itself ([Evaluation](https://glacier-hic.github.io/glacier-ml-fno/api/eval/#rollout)).

## glacierfno.norm_utils

### `glacierfno.norm_utils`

norm_utils.py

Thin wrapper around NormFn3d that manages the full normalisation lifecycle for a training run:

```text
fit_transform(train_data)   — forward pass; computes ref from training data
transform(data)             — forward pass with the training ref (val/test)
inverse(data)               — undo normalisation (physical units)
save(path)                  — persist params + ref to .npz alongside the model
Normalizer.load(path)       — restore a saved normalizer at inference time
```

Usage in a training script

```text
grid_params = {k: arr_data[0][k] for k in ('tau_min', 'dtau', 'eta_min', 'deta')}
normalizer  = build_normalizer(cfg.get('normalization'), grid_params)

data_train  = normalizer.fit_transform(data_train)
data_verify = normalizer.transform(data_verify)
normalizer.save(f'{model_dir}/normalizer.npz')

# after inference:
pred_physical = normalizer.inverse(model_output)
```

Supported names (set via YAML key normalization: {name: ...})

```text
none                — identity; no-op in all directions
etau75_3d           — ed^0.75 * tau  (tau scaling only)
etau75_eta_3d       — (ed^0.75 * tau) / ref[ieta, itau]  (data-driven)
etau75_eta_shape_3d — (ed^0.75 * tau) / shape_ref        (shape-only eta)
cosh_etau75_3d      — (ed * cosh(eta)^alpha)^0.75 * tau  (analytic eta)
```

Velocity target (YAML key normalization: {vz_target: ...})

```text
raw             — vz (feature 3) as stored: the Cartesian lab velocity (default)
minus_tanh_eta  — vz - tanh(eta_s): the deviation from Bjorken flow.  Cartesian
                  vz runs from -1 to +1 across the eta grid, so the periodic
                  eta axis of the spectral layers sees a jump of 2 where the
                  edges meet; the difference has none (truncation error about
                  100x smaller on the AuAu test grid).  Applied after the
                  energy normalisation, independent of ``name``; the inverse
                  adds tanh(eta_s) back and clips |vz| <= 1.  Needs the eta
                  grid (eta_min, deta) in grid_params.
four_velocity   — all three velocity channels become the four-velocity in Milne
                  coordinates: (u^x, u^y, tau u^eta) = gamma (vx, vy,
                  vz cosh(eta_s) - sinh(eta_s)).  Bjorken flow is (0, 0, 0), as
                  with minus_tanh_eta, and the inverse
                  u^tau = sqrt(1 + u^2), v = (u^x, u^y, u^z) / u^t with
                  u^t = u^tau cosh(eta_s) + tau u^eta sinh(eta_s),
                  u^z = u^tau sinh(eta_s) + tau u^eta cosh(eta_s)
                  gives |v| < 1 for any network output.  Vacuum cells (e <= 0;
                  GLACIER's files store them at rest in the lab, where
                  tau u^eta = -sinh(eta_s) would reach about 60 at the eta edges)
                  get the target (0, 0, 0), Bjorken flow; each component is
                  clipped to |u| <= FOUR_VELOCITY_MAX.  The dilute edge still
                  carries large u (u^x up to about 15 at e < 1e-3): train with
                  the vacuum velocity mask.
```

Per-event energy scale (YAML key normalization: {event_scale: ...})

```text
None (default)  — none: the energy channel as the normalization above leaves it.
input_mean      — after the steps above, each event's scale s is the mean of its energy
                  channel over the input frame (tau index 0, all x, y, eta cells); the
                  energy channel is divided by s / s_ref and log(s / s_ref) is appended
                  as a fifth channel, constant over the event.  s_ref is the geometric
                  mean of s over the training events (fitted once, from their tau_0
                  frames, and saved): an event at the training set's typical scale keeps
                  the values it has without the option, and its fifth channel is 0.  A single-
                  centrality model ties its output energy to the training set's
                  (0-10 % applied to 30-40 %: +18 % in dN_ch; FNO note, 2026-12-19);
                  the scaled energy channel does not depend on that scale.  The
                  model input has 5 channels (``extra_input_channels``), the target 4;
                  the inverse takes s / s_ref back from the fifth channel.  Trajectory
                  training only.
event_scale_channel: everywhere (default) puts log(s / s_ref) into every cell; matter
                  only into the cells with e > event_scale_e_min (GeV/fm^3, default 0.05)
                  in the input frame, 0 elsewhere, so vacuum enters the network as in a
                  run without the option.  The inverse and the vacuum mask take one scale
                  per event from the channel's nonzero cells.
```

YAML example

```text
normalization:
  name: none          # default; change to one of the names above
  alpha: 1.0          # only used by cosh_etau75_3d
  vz_target: raw      # raw | minus_tanh_eta | four_velocity
  event_scale: null   # null | input_mean
  event_scale_channel: everywhere   # everywhere | matter (with event_scale)
  event_scale_e_min: 0.05           # GeV/fm^3, the matter threshold at tau_0
```

#### `Normalizer(name: str, grid_params: dict, norm_cfg: dict)`

Stateful normalizer; holds grid params and (optionally) a data-driven ref.

##### `extra_input_channels: int`

Channels the normalized data carries beyond the 4 fields (model input only).

##### `fit_event_scale(arr, n_train: int, xyslice=None, etaslice=None, tauslice=None, chunk_size: int = 64) -> float`

Set `event_scale_log_ref` = the mean of log s over the first *n_train* events of a lazy array, reading their first tau frame only (after the slices). Returns it.

##### `fit_lazy(arr, n_train: int, xyslice, etaslice, tauslice, chunk_size: int = 64, eps: float = 1e-06) -> None`

Compute self.ref from a lazy array in chunks without materialising all events.

Reads `chunk_size` events at a time via arr[start:stop], applies the spatial slices, and accumulates the per-(eta, tau) running mean of the spatial maximum of ed^0.75\*tau. Peak RAM is bounded to one chunk rather than the full training split.

Only sets self.ref — does not return a normalised array. No-op for analytic normalizers that carry no ref.

##### `fit_transform(data: np.ndarray) -> np.ndarray`

Normalise *training* data. Computes and stores ref for data-driven norms.

##### `transform(data: np.ndarray, inplace: bool = False, apply_event_scale: bool = True) -> np.ndarray`

Normalise *validation/test* data using the ref from fit_transform.

Computed in the data's own float dtype (float32 data stays float32: no float64 temporaries over the batch). `inplace=True` overwrites `data` (the caller owns it, e.g. a freshly stacked batch) instead of copying it. With `event_scale` the result has a fifth channel (a new array); `apply_event_scale=False` stops before that step (4 channels: e.g. a threshold in the units before the per-event scale).

##### `inverse(data: np.ndarray, inplace: bool = False) -> np.ndarray`

Undo normalisation — recover physical energy density units (in the data's dtype; `inplace=True` overwrites `data`). With `event_scale` the data carry the log-scale channel (5 channels; the result has 4).

##### `save(path: str) -> None`

Save normalizer state to *path* (a .npz file).

##### `load(path: str) -> Normalizer`

Restore a saved normalizer from *path*.

#### `build_normalizer(norm_cfg, grid_params: dict) -> Normalizer`

Create a Normalizer from a YAML config dict and data grid params.

Parameters:

- **`norm_cfg`** –
- **`grid_params`** (`dict with keys tau_min, dtau (and eta_min, deta for cosh variant)`) – — typically taken directly from read_3d_data() output

#### `shifted_normalizer(normalizer, tau_index: int, n_tau: int = None)`

A Normalizer whose tau index 0 is *tau_index* of the original.

Every normalizer here indexes its per-tau factors **positionally** — the tau grid is rebuilt as `arange(nT)*dtau + tau_min` on whatever array it is handed. So transforming a segment that starts partway through a trajectory treats its first slice as tau_0 and is silently wrong: measured 12-18% off at tau indices 5-15 for `etau75_3d` and `cosh_etau75_3d`, growing with the index. This is the hazard PLAN_iterative_rollout.md §9 names as "single-slice inverse must never be silently wrong".

Shifting `tau_min` by `tau_index * dtau` makes the rebuilt grid land on the right physical times, and slicing `ref` realigns the data-driven table. Verified exact (transform and inverse) against the full-trajectory result for `etau75_3d`, `cosh_etau75_3d` and `etau75_eta_3d`.

Parameters:

- **`normalizer`** (`Normalizer | None`) – None or name == 'none' is returned unchanged.
- **`tau_index`** (`int`) – Index, in the original grid, of the segment's first slice.
- **`n_tau`** (`int | None`, default: `None` ) – Length of the segment. Required to bound-check a data-driven ref; without it the ref is sliced to the end of the table.

Returns:

- ``` Normalizer starting at ``tau_index``. ``tau_index == 0`` returns an ``` –
- `equivalent copy, so callers need no special case.` –

#### `accumulate_chunked(arr, n_events, xyslice, etaslice, tauslice, accumulate, chunk_size: int = 64)`

Chunked mean of a per-event contribution over `arr`'s first *n_events*.

Reads *chunk_size* events at a time via `arr[start:stop]` and applies the spatial slices, so peak RAM is one chunk rather than the whole split — the same loop `Normalizer.fit_lazy` needs and the one the offline eta-profile pre-check reuses with a different *accumulate*.

Parameters:

- **`arr`** (`lazy array-like`) – Indexable as arr[start:stop] returning (n, n_features, nx, ny, neta, ntau).
- **`n_events`** (`int`) – Number of leading events to read (e.g. the train split size).
- **`accumulate`** (`callable`) – chunk -> ndarray. Must return a sum over the chunk's events, not a mean — this function divides by the total event count once at the end. Normalizer.\_ref_accumulate is the reference implementation.

## glacierfno.NormFn3d

### `glacierfno.NormFn3d`

NormFn3d.py

Normalisation helpers for 3-D hydro arrays with shape (n_events, n_features, nx, ny, n_eta, n_tau) where feature 0 = energy density (ed) and features 1+ = vx, vy, vz (passed through unchanged by every function here).

Four normalisation families:

etau75_3d — ed → ed^0.75 * τ (tau only; no η correction) Helper: —

etau75_eta_3d — ed → (ed^0.75 * τ) / ref[ieta, itau] (tau + data-driven per-(η,τ)-bin absolute rescaling) Helper: compute_ref_etau75_eta — build ref from training data

cosh_etau75_3d — ed → (ed · cosh(η)^α)^0.75 · τ (tau + analytic cosh(η) correction, no training data needed) Helper: —

etau75_eta_shape_3d — ed → (ed^0.75 * τ) / shape_ref[ieta, itau] (tau + shape-only η correction; shape_ref ∈ (0,1\] so the Bjorken tau evolution is preserved at the peak η bin while the relative η dynamic range is equalised across bins) Helper: compute_ref_etau75_eta_shape — build shape_ref from training data

All families supply a matching inverse (inv\_\*).

Choosing a family

• etau75_3d — simplest baseline; η variation fully visible to the network. • etau75_eta_3d — full absolute rescaling; every (η,τ) cell arrives O(1), but the Bjorken tau evolution is absorbed into the normalisation. • cosh_etau75_3d — analytic η correction; needs no training data, assumes a cosh(η) longitudinal profile. • etau75_eta_shape_3d — shape-only η correction; the network still sees the Bjorken tau evolution while the η dynamic range is equalised.

Broadcasting convention

tau is reshaped to (1, 1, 1, 1, nT) so it broadcasts against data[:, 0] eta is reshaped to (1, 1, 1, n_eta, 1) so it broadcasts against data[:, 0] ref / shape_ref are indexed as [..., np.newaxis, np.newaxis, np.newaxis, :, :] = (1,1,1,neta,ntau)

#### `NormFn3d`

##### `etau75_3d(data: np.ndarray, tau_min: float, dtau: float, inplace: bool = False) -> np.ndarray`

ed → ed^0.75 * τ (tau-only normalisation).

Motivated by ideal Bjorken flow where e(τ) ~ τ^{-4/3}, so (e · τ^{4/3})^{3/4} = e^{3/4} · τ is approximately constant in time. No correction is applied along the η axis.

Parameters:

- **`data`** (`ndarray`) –
- **`tau_min`** (`proper-time value at tau bin 0 [fm/c]`) –
- **`dtau`** (`float`) –

Returns:

- **`out`** ( `same shape as *data*; feature 0 = ed^0.75 · τ, others unchanged.` ) –

##### `inv_etau75_3d(data: np.ndarray, tau_min: float, dtau: float, eps: float = 1e-06, inplace: bool = False) -> np.ndarray`

Inverse of etau75_3d. ed = (ed_norm / τ)^{4/3}.

Parameters:

- **`data`** (`ndarray`) –
- **`tau_min`** (`proper-time value at tau bin 0 [fm/c]`) –
- **`dtau`** (`float`) –
- **`eps`** (`float`, default: `1e-06` ) –

Returns:

- **`out`** ( `same shape as *data* with physical energy density restored.` ) –

##### `compute_ref_etau75_eta(train_data: np.ndarray, tau_min: float, dtau: float, eps: float = 1e-06) -> np.ndarray`

Build the (n_eta, n_tau) reference map from the *training split only*.

For every (η bin, τ bin) the reference is the mean, over training events, of the spatial maximum of ed^0.75 · τ:

```text
ref[ieta, itau] = mean_events( max_{x,y}( ed^0.75 · τ ) )
```

Workflow

1. Call this function once on your training events and save the result: ref = NormFn3d.compute_ref_etau75_eta(train_arr, tau_min, dtau) np.save('ref_etau75_eta.npy', ref)
1. Normalise every split with the *same* ref: train_norm, _ = NormFn3d.etau75_eta_3d(train_arr, tau_min, dtau, ref=ref) val_norm, _ = NormFn3d.etau75_eta_3d(val_arr, tau_min, dtau, ref=ref)
1. At inference time, load ref and call inv_etau75_eta_3d to recover physical units.

Parameters:

- **`train_data`** (`(n_train, n_features, nx, ny, n_eta, n_tau)`) –
- **`tau_min`** (`float`) –
- **`dtau`** (`float`) –
- **`eps`** (`float`, default: `1e-06` ) – (can arise at large |η| or early τ with few active cells)

Returns:

- **`ref`** ( `(n_eta, n_tau) normalisation map` ) –

##### `etau75_eta_3d(data: np.ndarray, tau_min: float, dtau: float, ref: np.ndarray = None, eps: float = 1e-06, inplace: bool = False) -> tuple`

ed → (ed^0.75 · τ) / ref[ieta, itau] (tau + data-driven eta).

Makes every (η, τ) slice arrive at the network with an O(1) typical scale while preserving the transverse x-y pattern the FNO must learn.

If *ref* is None it is computed from *data* on the fly — convenient for quick inspection, but not suitable for training/inference workflows where the same ref must be shared across all data splits. In that case, call compute_ref_etau75_eta on the training split and pass the result here for every split.

Parameters:

- **`data`** (`ndarray`) –
- **`tau_min`** (`proper-time value at tau bin 0 [fm/c]`) –
- **`dtau`** (`float`) –
- **`ref`** (`ndarray`, default: `None` ) –
- **`eps`** (`float`, default: `1e-06` ) –

Returns:

- **`out`** ( `normalised array, same shape as *data*` ) –
- **`ref`** ( `(n_eta, n_tau) — save alongside the model for inversion` ) –

##### `inv_etau75_eta_3d(data: np.ndarray, ref: np.ndarray, tau_min: float, dtau: float, eps: float = 1e-06, inplace: bool = False) -> np.ndarray`

Inverse of etau75_eta_3d.

ed = ( ed_norm · ref[ieta, itau] / τ )^{4/3}

Parameters:

- **`data`** (`ndarray`) –
- **`ref`** (`ndarray`) –
- **`tau_min`** (`proper-time value at tau bin 0 [fm/c]`) –
- **`dtau`** (`float`) –
- **`eps`** (`float`, default: `1e-06` ) –

Returns:

- **`out`** ( `same shape as *data* with physical energy density restored.` ) –

##### `cosh_etau75_3d(data: np.ndarray, tau_min: float, dtau: float, eta_min: float, deta: float, alpha: float = 1.0, inplace: bool = False) -> np.ndarray`

ed → (ed · cosh(η)^α)^0.75 · τ (tau + analytic eta correction).

Physical motivation

In Milne coordinates (τ, x, y, η_s) the longitudinal energy-density profile decreases away from mid-rapidity roughly as ~ 1/cosh(η_s) due to the finite beam rapidity and the frame-transformation Jacobian. Multiplying ed by cosh(η)^α before the Bjorken rescaling compensates this suppression analytically, requiring no training data.

Recommended choices for α

α = 1.0 (default) Removes the leading-order cosh fall-off. Use when you want the normalised field to be approximately flat across η bins.

α = 4/3 Absorbs a longitudinal boost factor into the coordinate transformation, making the pre-factor (e · cosh(η))^{3/4} · τ directly analogous to the Bjorken constant of motion.

Parameters:

- **`data`** (`ndarray`) –
- **`tau_min`** (`proper-time value at tau bin 0 [fm/c]`) –
- **`dtau`** (`float`) –
- **`eta_min`** (`spatial rapidity value at eta bin 0`) –
- **`deta`** (`float`) –
- **`alpha`** (`float`, default: `1.0` ) –

Returns:

- **`out`** ( `same shape as *data*;` ) – feature 0 = (ed · cosh(η)^α)^0.75 · τ, others unchanged.

##### `inv_cosh_etau75_3d(data: np.ndarray, tau_min: float, dtau: float, eta_min: float, deta: float, alpha: float = 1.0, eps: float = 1e-06, inplace: bool = False) -> np.ndarray`

Inverse of cosh_etau75_3d.

ed = ( ed_norm / τ )^{4/3} / cosh(η)^α

*alpha* must match the value used in the forward pass.

Parameters:

- **`data`** (`ndarray`) –
- **`tau_min`** (`proper-time value at tau bin 0 [fm/c]`) –
- **`dtau`** (`float`) –
- **`eta_min`** (`spatial rapidity value at eta bin 0`) –
- **`deta`** (`float`) –
- **`alpha`** (`float`, default: `1.0` ) –
- **`eps`** (`float`, default: `1e-06` ) –

Returns:

- **`out`** ( `same shape as *data* with physical energy density restored.` ) –

##### `compute_ref_etau75_eta_shape(train_data: np.ndarray, tau_min: float, dtau: float, eps: float = 1e-06) -> np.ndarray`

Build the (n_eta, n_tau) shape-only reference from the *training split only*.

The shape reference is the η-profile of ed^0.75·τ, normalised at each τ step so its peak across η bins equals 1:

```text
raw_ref[ieta, itau]   = mean_events( max_{x,y}( ed^0.75 · τ ) )
shape_ref[ieta, itau] = raw_ref[ieta, itau] / max_over_η( raw_ref[:, itau] )
```

shape_ref ∈ (0, 1\] by construction: • 1 at whichever η bin has the highest mean-max energy at that τ step (typically near midrapidity, η ≈ 0) • smaller values at other η bins, encoding the relative η shape

Unlike compute_ref_etau75_eta, this reference carries no absolute scale information — it only describes how the η profile varies relative to the peak at each τ. The Bjorken tau evolution ed^0.75·τ is therefore fully preserved at the peak η bin.

Workflow

1. Compute once from training data and save: shape_ref = NormFn3d.compute_ref_etau75_eta_shape(train_arr, tau_min, dtau) np.save('shape_ref_etau75_eta.npy', shape_ref)
1. Apply the same shape_ref to all splits: train_norm, _ = NormFn3d.etau75_eta_shape_3d(train_arr, tau_min, dtau, shape_ref) val_norm, _ = NormFn3d.etau75_eta_shape_3d(val_arr, tau_min, dtau, shape_ref)
1. Invert with the same shape_ref at inference time.

Parameters:

- **`train_data`** (`(n_train, n_features, nx, ny, n_eta, n_tau)`) –
- **`tau_min`** (`float`) –
- **`dtau`** (`float`) –
- **`eps`** (`float`, default: `1e-06` ) –

Returns:

- **`shape_ref`** ( `(n_eta, n_tau), values in (0, 1]` ) –

##### `etau75_eta_shape_3d(data: np.ndarray, tau_min: float, dtau: float, shape_ref: np.ndarray = None, eps: float = 1e-06, inplace: bool = False) -> tuple`

ed → (ed^0.75 · τ) / shape_ref[ieta, itau] (tau + shape-only η correction).

Comparison with etau75_eta_3d

etau75_eta_3d divides by ref[ieta, itau], which carries the full absolute scale at each (η, τ) cell. The output is O(1) everywhere but the Bjorken tau evolution is absorbed into the normalisation.

etau75_eta_shape_3d divides by shape_ref[ieta, itau] ∈ (0, 1\], which encodes only the *relative* η profile shape at each τ. Because shape_ref = 1 at the peak η bin, the absolute ed^0.75·τ scale is preserved there; all other η bins are amplified to match that same scale. The Bjorken tau evolution therefore remains visible in the normalised output, while the η dynamic range across bins is equalised.

Use this when

• the FNO should still "see" the Bjorken tau evolution of the energy (learn time dynamics, not just the spatial pattern at fixed time) • you only want to remove the variation of the η shape with τ (e.g. narrowing / widening of the rapidity plateau over time)

Parameters:

- **`data`** (`ndarray`) –
- **`tau_min`** (`float`) –
- **`dtau`** (`float`) –
- **`shape_ref`** (`(n_eta, n_tau) from compute_ref_etau75_eta_shape, or None.`, default: `None` ) – If None, shape_ref is computed from \*data\* — fine for inspection, not suitable for training workflows.
- **`eps`** (`float`, default: `1e-06` ) –

Returns:

- **`out`** ( `normalised array, same shape as *data*` ) –
- **`shape_ref`** ( `(n_eta, n_tau) ∈ (0, 1] — save alongside the model for inversion` ) –

##### `inv_etau75_eta_shape_3d(data: np.ndarray, shape_ref: np.ndarray, tau_min: float, dtau: float, eps: float = 1e-06, inplace: bool = False) -> np.ndarray`

Inverse of etau75_eta_shape_3d.

ed = ( ed_norm · shape_ref[ieta, itau] / τ )^{4/3}

Parameters:

- **`data`** (`ndarray`) –
- **`shape_ref`** (`(n_eta, n_tau) ∈ (0, 1] saved during the forward pass`) –
- **`tau_min`** (`float`) –
- **`dtau`** (`float`) –
- **`eps`** (`float`, default: `1e-06` ) –

Returns:

- **`out`** ( `same shape as *data* with physical energy density restored.` ) –

## glacierfno.LossFn

### `glacierfno.LossFn`

#### LossFn.py

Combined temporally-weighted L² + spatial-gradient loss for 3+1D FNO.

Tensor layout: (B, C, X, Y, Z, T)

Loss

```text
L = α · L_value  +  β · L_grad
```

where each component is computed per τ-slice and weighted-summed over T:

```text
Relative:   L_value(t) = Σ_{x,y,η} |û_t - u_t|²  /  Σ |u_t|²
Absolute:   L_value(t) = mean_{x,y,η} |û_t - u_t|²          (MSE per cell)

Relative:   L_grad(t)  = Σ |∇(û_t-u_t)|²  /  Σ |∇u_t|²
Absolute:   L_grad(t)  = mean_{x,y,η} |∇(û_t-u_t)|²
```

Grid spacings cancel in the relative gradient norm, so they are not needed. For absolute mode the mean-over-cells normalisation also makes h irrelevant. → No grid metadata required in either mode.

Modes

```text
mode='relative'   scale-invariant; recommended after field normalisation
mode='absolute'   scale-sensitive; useful for raw error magnitude
mode='mixed'      set l2_mode / grad_mode independently for each component
```

Presets (α, β)

```text
'l2'          (1.0, 0.0)   pure L²
'h1'          (1.0, 1.0)   balanced  ← default
'grad_focus'  (0.5, 2.0)   emphasise spatial structure → better v₂/v₃
'smooth'      (1.0, 0.1)   mild gradient regularisation
'boundary'    (0.0, 1.0)   pure gradient (MG-TFNO patch stitching)
'custom'                    set α, β directly
```

Temporal weights

Uniform by default (appropriate after Bjorken normalisation). Pass a pre-built, L1-normalised tau_weights tensor of shape (T,) for non-uniform schemes (e.g. freeze-out emphasis).

Usage

```text
from LossFn import CombinedTemporalLoss

# Relative H¹  (default, after normalisation)
loss_fn = CombinedTemporalLoss(preset='h1', mode='relative')

# Absolute H¹  (raw error magnitude diagnostics)
loss_fn = CombinedTemporalLoss(preset='h1', mode='absolute')

# Per-component: relative L², absolute gradient
loss_fn = CombinedTemporalLoss(
    preset    = 'custom',
    alpha     = 1.0,   beta = 0.5,
    l2_mode   = 'relative',
    grad_mode = 'absolute',
)

# Non-uniform tau weights (e.g. freeze-out emphasis)
w = torch.softmax(torch.linspace(0, 3, ntau), dim=0)   # shape (T,)
loss_fn = CombinedTemporalLoss(preset='h1', mode='relative', tau_weights=w)

# Drop-in replacement in test_train.py
train_loss  = loss_fn
eval_losses = loss_fn.as_eval_dict()   # logs 'l2', 'grad', 'h1' per epoch
```

#### `CombinedTemporalLoss(alpha: float = 1.0, beta: float = 1.0, preset: str = 'h1', mode: Mode = 'relative', l2_mode: Optional[Mode] = None, grad_mode: Optional[Mode] = None, tau_weights: Optional[torch.Tensor] = None, eps: float = 1e-08, reduction: str = 'mean')`

Combined temporally-weighted L² + spatial-gradient loss.

Parameters:

- **`alpha`** (`float`, default: `1.0` ) – Weight on the per-slice L² (field-value) component.
- **`beta`** (`float`, default: `1.0` ) – Weight on the per-slice spatial-gradient component.
- **`preset`** (`str`, default: `'h1'` ) – Named (α, β) pair. Overrides alpha/beta unless preset='custom'.
- **`mode`** (`('relative', 'absolute')`, default: `'relative'` ) – Loss mode applied to both components. Overridden per-component by l2_mode / grad_mode when set.
- **`l2_mode`** (`('relative', 'absolute')`, default: `'relative'` ) – Per-component mode for the L² term. Falls back to mode if None.
- **`grad_mode`** (`('relative', 'absolute')`, default: `'relative'` ) – Per-component mode for the gradient term. Falls back to mode if None.
- **`tau_weights`** (`torch.Tensor of shape (T,)`, default: `None` ) – L1-normalised temporal quadrature weights. If None, uniform weights 1/T are used.
- **`eps`** (`float`, default: `1e-08` ) – Denominator stabiliser (relative mode only).
- **`reduction`** (`('mean', 'sum')`, default: `'mean'` ) – How to aggregate over the batch dimension.

##### `forward_dict(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]`

Full forward pass returning all loss components.

Parameters:

- **`pred`** (`(Tensor, shape(B, C, X, Y, Z, T))`) –
- **`target`** (`(Tensor, shape(B, C, X, Y, Z, T))`) –

Returns:

- `dict` – 'total' α·L_value + β·L_grad ← use for .backward() 'l2' temporally-weighted L² component 'grad' temporally-weighted gradient component 'h1' l2 + grad (unscaled reference, mode-consistent)

##### `as_eval_dict() -> Dict[str, object]`

Per-component callables for Trainer's eval_losses argument.

Example

```text
eval_losses = loss_fn.as_eval_dict()
# Trainer logs 'l2', 'grad', 'h1' at each eval interval.
```
