# Evaluation and metrics

`workflow_torch/evaluate.py` scores a trained checkpoint on events it was not trained on, in physical units. It takes the architecture and the data preparation from the run's own training config, runs batched inference through the same collate as training, inverts the normalization, and computes the metric suite of `ModelEval` ([`model_eval.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/model_eval.py)). The pointwise and spectral metrics describe the predicted fields; the physics test of a surrogate remains the hadron observables computed on its medium.

The metrics are a starting point

The repository's metric documentation says the `ModelEval` metrics are not fully tested and were implemented with an AI assistant; treat them as diagnostics to explore, and validate a model with final hadron spectra and `$v_n$` ([README_eval_metric.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_eval_metric.md)).

## Running it

```bash
cd workflow_torch
python evaluate.py --config config_eval.yaml
#   -> out_eval/metrics_eval.json, dashboard.png, nrmse_heatmap.png, contours.png, error_map.png
```

1. **Reads both configs.** `train_config` gives the model (`model_type`, `hidden_channels`, `n_modes`, ...), the windowing, `train_ratio`, the slices, `downsample:` and, by default, the input files and data source.
1. **Picks the events.** By default the held-out validation rows of the training files, `[n_train, n_total)`, with the same `train_split` as training; or all events of `eval_input_files`.
1. **Checks them against the run's training events** (`eval_overlap`, from `data_manifest.json`; [Train, test and overlap](https://glacier-hic.github.io/glacier-ml-fno/train/overlap/index.md)) and by default drops any the model was trained on.
1. **Loads `normalizer.npz`** from `model_dir`, and stops if it is missing.
1. **Builds the model and loads the checkpoint**; for models with a τ/η embedding, checks the rebuilt grid against `embedding_grid.json`.
1. **Runs inference** with `glacierfno.eval.run_inference`, through `FluidDataset` and the training collate, so the input is built exactly as in training. A `trajectory` model is scored with `trajectory` input; a model trained on windows is scored with `autoregressive` input (teacher forcing over the whole trajectory), since short windows cannot be assembled into a trajectory.
1. **Inverts** prediction and truth to physical units (the initial condition is put back at τ index 0 first, so the per-τ factors line up), and drops the initial frame: both are `(N, 4, nx, ny, neta, T-1)`.
1. **Scores** them with `ModelEval`, prints the summary and a per-field table, and writes the outputs.

## Config keys

[`config_eval.yaml`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/workflow_torch/config_eval.yaml):

| key                                       | default                           | meaning                                                                                                                                                                                                                                    |
| ----------------------------------------- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `train_config`                            |                                   | the run's training config: architecture, windowing, slicing, normalization name, inputs                                                                                                                                                    |
| `model_dir`                               | the training config's `model_dir` | checkpoint directory, with `normalizer.npz` and `data_manifest.json`                                                                                                                                                                       |
| `checkpoint_type`                         | `best`                            | `best` (`best_model_state_dict.pt`), `last` (`last_model.pt`), `checkpoint_N` (`checkpoint_<N>/best_model_state_dict.pt`)                                                                                                                  |
| `checkpoint_epoch`                        | `10`                              | N, for `checkpoint_N`                                                                                                                                                                                                                      |
| `use_train_split`                         | `true`                            | score the validation rows of the training files                                                                                                                                                                                            |
| `eval_input_files`, `eval_input_dir`      |                                   | score all events of these files instead (local, or `osdf://` / `gs://`)                                                                                                                                                                    |
| `data_source`, `remote_mode`, `cache_dir` | the training run's                | where the files come from                                                                                                                                                                                                                  |
| `nevents`                                 | `-1`                              | cap on the rows read                                                                                                                                                                                                                       |
| `eval_overlap`                            | `exclude`                         | events that are a training event of the run: `exclude`, `report`, `error`, `off`                                                                                                                                                           |
| `active_threshold`                        | `0.3`                             | GeV/fm³ mask for the relative metrics; `0` turns it off                                                                                                                                                                                    |
| `eval_batch_size`                         | `8`                               | inference batch size                                                                                                                                                                                                                       |
| `metric_backend`                          | `numpy`                           | `numpy` (float64) or `torch` (float32 on the GPU, faster FFTs)                                                                                                                                                                             |
| `odir`                                    | `./out_eval`                      | output directory                                                                                                                                                                                                                           |
| `save_figures`                            | `true`                            | write `dashboard.png`, `nrmse_heatmap.png`, `contours.png` and `error_map.png`                                                                                                                                                             |
| `save_predictions`                        | `false`                           | `true` (the first 10 scored events), N (the first N) or `all`: write prediction and truth to `predictions.h5` for the plots and the viewers ([Looking at predictions](https://glacier-hic.github.io/glacier-ml-fno/train/viewer/index.md)) |
| `error_summary`                           | `true`                            | write `error_summary.{npz,json}`: error maps, per-event errors and the worst cells over all scored events                                                                                                                                  |
| `rollout`                                 | off                               | rollout against teacher forcing, below                                                                                                                                                                                                     |

`evaluate.py` does not apply the training config's `start_event`; with `start_event > 0`, its "validation split" is not the one training used, and the overlap check then excludes any training events in it.

## The outputs

The console shows which events were scored and whether any were trained on, then the summary and the per-field table. From the default run:

```text
Scoring held-out val split: events [8, 10)  (2 events)
eval overlap: 2 events fingerprinted in 0.0 s against checkpoints/data_manifest.json (8 train, 2 val rows)
  note: 2 of 2 events were in the run's val split (used for model selection, not for training)
  none of these events was trained on
...
ModelEval: active_mask set — 11.5% of cells are active
=== Metric summary (mean over C, η, τ) — active_threshold=0.3, active_frac=0.1147 ===
...
=== Per-field (mean over η, τ; MaxError is a max) ===
  metric                 ε            vx            vy            vz
...
```

The fourth channel is `$v_z$`

`evaluate.py` and `ModelEval` name the four channels `ε, vx, vy, vz`, in the console, in `per_field` of `metrics_eval.json` and in the figures: the Cartesian lab-frame velocity (`feature_names` = `energy_density, vx, vy, vz` and the `velocity_convention` attribute of the files), not `$v_\eta$`. Runs evaluated before 2026-12-15 label it `vη`.

| file                                    | content                                                                                                                                                                                                                                                                                                                               |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `metrics_eval.json`                     | the summary (`nRMSE`, `RMSE`, `MaxError`, `bRMSE`, `cRMSE_e0`, `cRMSE_all`, `vRMSE`, `fRMSE_low`, `fRMSE_mid`, `fRMSE_high`, `MELR`, `WLR`, `active_frac`); `per_field` (`RMSE`, `MaxError`, `nRMSE` for ε, vx, vy, vz); `data_overlap` (mode, events, how many were in train and val, excluded rows, manifest); `rollout` if enabled |
| `dashboard.png`                         | `ModelEval.plot_dashboard` for the energy density at the `$\eta_s$` bin nearest 0 and the τ nearest 3 fm/c                                                                                                                                                                                                                            |
| `nrmse_heatmap.png`                     | nRMSE over `$(\eta_s, \tau)$`, one panel per channel                                                                                                                                                                                                                                                                                  |
| `contours.png`                          | the energy density of the first event at the `$\eta_s$` bin nearest 0, three τ: the truth, its CDF contour lines and the prediction's ([Looking at predictions](https://glacier-hic.github.io/glacier-ml-fno/train/viewer/index.md))                                                                                                  |
| `error_map.png`                         | the largest `$\lvert\Delta e\rvert$` over x, y and the events, on the `$(\eta_s, \tau)$` plane: shows whether the worst cells sit at an edge                                                                                                                                                                                          |
| `predictions.h5`                        | with `save_predictions`: prediction and truth in physical units, with the grid, for [Looking at predictions](https://glacier-hic.github.io/glacier-ml-fno/train/viewer/index.md)                                                                                                                                                      |
| `error_summary.{npz,json}`              |                                                                                                                                                                                                                                                                                                                                       |
| `diag/field_diagnostics.{json,npz,png}` | with `field_diagnostics.enabled`: see [Field diagnostics](#field-diagnostics)                                                                                                                                                                                                                                                         |

The summary averages over channels, `$\eta_s$` and τ. Use `per_field` to see the velocities on their own: an improvement of the energy density can come with a worse fourth channel ([Normalization](https://glacier-hic.github.io/glacier-ml-fno/norm/#what-an-unnormalized-fno-does-with-that)).

## The metrics

All metrics compare `pred` and `true` of shape `(N, C, nx, ny, neta, T)` in physical units. Most are computed per channel, `$\eta_s$` bin and τ step, shape `(C, neta, T)`, and averaged over the `$N$` events. Sums `$\sum_{xy}$` and means `$\langle\cdot\rangle_{xy}$` run over the transverse plane; with a mask, over its active cells only. `$\epsilon = 10^{-10}$`.

| metric             | definition (per event, then averaged)                                                                                                                                        | masked | what it measures                                                         |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ | ------------------------------------------------------------------------ |
| nRMSE              | `$\sqrt{\langle(\hat u - u)^2\rangle_{xy} / \langle u^2\rangle_{xy}}$`                                                                                                       | yes    | relative error in each transverse slice                                  |
| RMSE               | `$\sqrt{\langle(\hat u - u)^2\rangle_{N,xy}}$`                                                                                                                               | no     | absolute error                                                           |
| MaxError           | `$\max_{N,xy}\lvert\hat u - u\rvert$`                                                                                                                                        | no     | worst cell                                                               |
| bRMSE              | RMSE on the outermost ring of `$(x, y)$` cells                                                                                                                               | no     | the edge of the grid                                                     |
| vRMSE              | `$\sqrt{\langle(\hat u - u)^2\rangle_{xy} / \mathrm{var}_{xy}(u)}$`                                                                                                          | yes    | error against the transverse variation                                   |
| cRMSE              | `$\lvert\sum \hat u - \sum u\rvert \,/\, \max\!\left(\lvert\sum u\rvert,\ 0.01\sum\lvert u\rvert\right)$`, sums over `$x, y, \eta_s$`; shape `(C, T)`                        | yes    | the volume integral, a conservation proxy; meaningful for ε (`cRMSE_e0`) |
| fRMSE low/mid/high | `$\sqrt{\sum_{k\in\text{band}}\lvert\hat F - F\rvert^2 / \sum_{k\in\text{band}}\lvert F\rvert^2}$`, `$F$` the 2D FFT over `$(x, y)$`, bands the thirds of `$\lvert k\rvert$` | yes    | error by transverse scale                                                |
| MELR               | `$\sum_K K \ln(E_{\text{pred}}(K)/E_{\text{true}}(K)) / \sum_K K$` over radial shells `$K$`                                                                                  | yes    | spectral energy: `$< 0$` over-smoothed, `$> 0$` too sharp                |
| WLR                | `$\sum_K \lvert \mathrm{CDF}_{\text{pred}}(K) - \mathrm{CDF}_{\text{true}}(K)\rvert$` of the normalized shell energies                                                       | yes    | shape of the power spectrum                                              |

For cRMSE the floor `$0.01\sum|u|$` keeps the velocity channels, whose signed integral is close to zero, from dividing by nothing; their cRMSE is approximate, and `cRMSE_e0` is the one to read. The spectral metrics FFT a copy of the fields with the inactive cells set to zero.

### Why the mask is on by default

Every event is zero-padded past its own freeze-out, and much of the transverse plane is empty at any τ: on the test production only 11.5% of the cells of the scored frames lie above 0.3 GeV/fm³. Without a mask, every relative metric divides by those structural zeros. On the d+Au baselines of the repository this gave nRMSE ≈ 700 and cRMSE_e0 ≈ `$10^{11}$` unmasked, against 0.448 and 0.039 with `active_threshold: 0.3`.

The mask is built from the true energy density, `true[:, 0] > active_threshold`, and applied to all channels. `model_eval.py` names 0.1–0.5 GeV/fm³ as the sensible band; 0.3 is close to the energy density at the QCD crossover. The absolute metrics (RMSE, MaxError, bRMSE) are never masked. The relative metrics depend on the threshold, so a comparison has to state it: on the same baselines, the ranking of two runs in `cRMSE_e0` and `fRMSE_high` changed between 0.1 and 0.3 GeV/fm³.

## Rollout against teacher forcing

For a one-step model ([Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md)), the `rollout:` block adds the number that matters for an iterative use: how far the model drifts when fed its own predictions.

```yaml
rollout:
  enabled: true
  n_events: 4        # events to roll; the cost is linear in this
  n_steps: null      # null = the whole trajectory
  batch_size: 1
```

It runs `growing_prefix_rollout` (from the initial condition, feeding back each prediction) and `teacher_forced` (the true prefix at every step) on the same events, and `rollout_gap` compares their per-τ relative error of the volume-averaged energy density; the gap between the two curves is the exposure bias. Frames past freeze-out are not reported. The curves go into `metrics_eval.json` under `rollout`. It costs about `$T^2/2$` single-slice forward passes and is refused for `model_type: fno`, which mixes τ non-causally.

## Field diagnostics

`field_diagnostics: {enabled: true}` adds checks on the physical fields that the averaged metrics hide ([`field_diagnostics.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/field_diagnostics.py)), written to `odir/diag/`:

| quantity                      | how                                                                                                                                                                                                              | what it shows                                                                                                                                                         |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| vz bias                       | `$\langle v_z^{\rm pred} - v_z^{\rm true}\rangle$` per `$(\eta_s, \tau)$`, weighted by the true `$e$` above `weight_threshold`, split into the part odd in `$\eta_s$` and the even part                          | odd: the signature of the periodic `$\eta_s$` wrap ([The vz target](https://glacier-hic.github.io/glacier-ml-fno/norm/#the-vz-target)); even: a parity-violating bias |
| `S0_ratio`                    | `$\sum e^{3/4}\tau$` of prediction over truth, per τ, the whole grid                                                                                                                                             | entropy without flow; a rise at fixed energy means the prediction is too smooth                                                                                       |
| `S_ratio`, `E_ratio`          | `$\sum s\,u^\tau\tau$` and `$\sum T^{\tau\tau}\tau$` (`$s = e^{3/4}$`, `$P = e/3$`), prediction over truth, per τ, inside `$\lvert\eta_s\rvert$` < `eta_window`                                                  | entropy and energy through each τ slice, near mid-rapidity                                                                                                            |
| `S_ratio_forward`             | the same beyond `eta_window`                                                                                                                                                                                     | the forward region apart                                                                                                                                              |
| power ratio                   | transverse power spectrum of `$e$`, prediction over truth, per `$\lvert k\rvert$` bin, at a few τ                                                                                                                | below 1 at high `$k$` = too smooth                                                                                                                                    |
| `fo_ratio`                    | cells above `e_fo`, prediction over truth, per τ                                                                                                                                                                 | size of the freeze-out region                                                                                                                                         |
| `vr_rel_mid`                  | radial velocity about each slice's energy centroid, weighted by the true `$e$`, inside `$\lvert\eta_s\rvert$` < `midrap_eta`: prediction over truth − 1, averaged over the τ steps where the true `$v_r$` > 0.05 | transverse expansion, hence the mean `$p_T$`; negative = too little flow                                                                                              |
| `drift`                       | energy-weighted `$\langle v_x\rangle$`, `$\langle v_y\rangle$` per `$\eta_s$`, prediction − truth, rms over `$\eta_s$`, per τ                                                                                    | a spurious net transverse flow (the truth averages to about 0)                                                                                                        |
| `vel_err_ew_vx`, `_vy`, `_vz` | `$\sqrt{\sum e\,\Delta v^2 / \sum e}$` per component, per τ                                                                                                                                                      | the velocity error where the matter is; steadier than the per-slice nRMSE, whose denominator vanishes in the first τ steps                                            |
| `peak_ratio`                  | largest `$e$` per event and τ, prediction over truth                                                                                                                                                             | hot spots smoothed away (below 1)                                                                                                                                     |
| `e_edge_ratio`                | `$\sum e$` over `$\lvert\eta_s\rvert$` ≥ `edge_eta`, prediction over truth, per τ                                                                                                                                | the periodic `$\eta_s$` of the Fourier layers at the window's edges                                                                                                   |

All flow quantities weight prediction and truth by the *true* `$e$`, so a difference is a velocity error and not a shift of the weights. The flow-weighted sums need `$u^\tau = \gamma(\cosh\eta_s - v_z\sinh\eta_s)$`. Near the `$\eta_s$` edges `$v_z \approx \tanh\eta_s \approx \pm 1$` and this is a near-cancellation, so a small `$v_z$` error there changes `$u^\tau$` a lot. That is why those two ratios are taken inside the window and the forward region is reported on its own; a predicted `$|v| \ge 1$` is scaled back to 0.999. The JSON holds the summary numbers (first three τ steps, means), the NPZ the full arrays, the PNG the profiles.

## In your own code

The pieces of `evaluate.py` are importable. `ModelEval` takes any pair of arrays in physical units; here it scores the simplest baseline, the initial condition held fixed, on the two validation events:

```python
import numpy as np
from glacierfno.data import build_source
from glacierfno.eval import compute_grid_coords
from glacierfno.model_eval import ModelEval

source, grid = build_source(paths)
events = np.asarray(source[8:10])                            # (2, 4, 64, 64, 32, 112)
true = events[..., 1:]                                       # the T-1 output frames
pred = np.repeat(events[..., :1], true.shape[-1], axis=-1)   # u_0 at every tau

coords = compute_grid_coords(events, grid)
ev = ModelEval(pred=pred, true=true,
               tau_coords=coords["tau_out_coords"], eta_coords=coords["eta_coords"],
               active_threshold=0.3, backend="torch")
print(ev.summary())                  # the scalars of metrics_eval.json
nrmse = ev.nrmse()                   # (C, neta, T)
fig = ev.plot_dashboard(channel=0, ieta=16, itau=24)
```

For a trained model, `glacierfno.eval.run_inference(model, "torch", device, data, normalizer, batch_size=8, windowing={"mode": "trajectory"})` returns the predicted and true fields in physical units, as `evaluate.py` uses it. The API is on [Evaluation](https://glacier-hic.github.io/glacier-ml-fno/api/eval/index.md).
