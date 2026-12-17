# Looking at predictions

The metrics of [Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/index.md) average over cells, and the field diagnostics over the transverse plane. To see *where* a model goes wrong (at an ηs edge, in the first τ steps, at the fireball's rim), look at the fields: slices of truth and prediction, their difference, contour lines of both, and maps of the largest errors.

This takes two steps. `evaluate.py` runs the model once and stores what the viewers need; everything after that reads the stored files and needs no model, GPU or data files:

| step                                        | where                  | what                                                                                                     |
| ------------------------------------------- | ---------------------- | -------------------------------------------------------------------------------------------------------- |
| `evaluate.py` with `save_predictions: true` | a GPU machine          | `odir/predictions.h5`: prediction and truth of the first 10 scored events, physical units, with the grid |
| `evaluate.py`, always                       | a GPU machine          | `odir/error_summary.{npz,json}`: where the errors are, over **all** scored events, in a few hundred kB   |
| `glacierfno.eval_plots`                     | anywhere, in Python    | figure functions on one run or several: slices, contours, error maps, diagnostics curves                 |
| `notebooks/eval_viewer.ipynb`               | anywhere, with Jupyter | a notebook over the same functions: fixed figures from a few settings, and widgets                       |
| `notebooks/eval_viewer.py`                  | anywhere, with marimo  | the same as an interactive page, for one run or several side by side                                     |

## Storing the predictions

Add to the eval config:

```yaml
save_predictions: true     # the first 10 scored events; N for the first N, all for every one
field_diagnostics:
  enabled: true            # optional: the viewers show these curves too
```

| `save_predictions` | events stored                            |
| ------------------ | ---------------------------------------- |
| `false` (default)  | none; the error summary is still written |
| `true`             | the first 10 of the scored events        |
| N                  | the first N                              |
| `all`              | all of them                              |

`evaluate.py` prints how many it stores and the expected size before writing.

`odir/predictions.h5` then holds `pred` and `true`, both `(N, 4, nx, ny, neta, T-1)` float32, the cell centres `x`, `y`, `eta`, `tau`, the source row of each event (`event_index`), and the run's training config and checkpoint path as attributes. The format is documented in [`eval_store.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/eval_store.py). It is LZF-compressed in chunks of one event, one channel and four τ steps, so a slice reads only the chunks it crosses.

Size

Uncompressed, one 64 × 64 × 32 × 111 event (four channels, float32) is 233 MB for the prediction and as much for the truth. LZF saves about a quarter: 8 events of the Au+Au 0–10 % test production take 2.7–2.8 GiB. This is why `true` stores 10 events, not all: for a large test set the error summary finds the events worth looking at.

`save_figures` also writes two figures, whatever `save_predictions` says: `contours.png` (ε of the first event at ηs ≈ 0, three τ) and `error_map.png` (the largest |Δε| over x, y and all scored events, on the (ηs, τ) plane).

## The error summary: all events

Stored fields cover a few events; the error summary covers every scored event at a fixed size (about 270 kB, however many events). `evaluate.py` writes it unless `error_summary: false`:

| in `error_summary.npz` / `.json`     | what                                                                                      |
| ------------------------------------ | ----------------------------------------------------------------------------------------- |
| `max_eta_tau`, `mean_eta_tau`        | the largest and the mean                                                                  |
| `max_xy`, `mean_xy`                  | the same over (x, y), taken over ηs, τ and the events                                     |
| `event_max`, `event_rms`, `true_max` | per event and channel: the largest and the rms error, and the largest                     |
| `worst` (JSON)                       | the 20 worst cells per channel: event, position, prediction, truth, distance to each edge |

The viewers use it for the error maps, the worst cells and a table of the events ranked by their largest error, which also says whether an event's fields are stored. To look at an event that is not, evaluate again with `save_predictions: all`, or with `eval_input_files` and `nevents` narrowed to it. An evaluation directory without `predictions.h5` opens from its summary alone: then the error maps, tables and diagnostics show, and slices and contours do not.

## Velocities of a model trained with a vacuum mask

A model trained with `vacuum_velocity_mask: {e_min: 0.05}` never saw the velocities of cells with a true e below e_min. Its velocities there, in the vacuum around the fireball and in the grid corners, are unconstrained, and often superluminal. In the larger check, MV_s2's vx error was 0.005 above e = 0.05, but 0.11 below it. Such a run therefore opens with a **velocity cut** at its e_min, taken from the training config stored in `predictions.h5`:

- **Slices and contours** show velocities only where the true e is at or above the cut. Below it the cells are blank, for the truth too, so like is compared with like.
- **The η profiles** average velocities only over those cells.
- **The error maps, worst cells and event table** count velocity errors below the cut as 0. The error summary of `evaluate.py` does the same (`error_summary_v_cut`, by default the training's e_min). An older summary made without the cut is not used for velocities; the stored fields are, and the title gives the number of events.
- **Every figure with a cut velocity says so:** "velocities only where true e ≥ 0.05 GeV/fm³".
- **ε is never cut.**

The cut is far outside the matter. With the production's equation of state (MUSIC EOS 91, hotQCD and the SMASH hadron list), e = 0.05 GeV/fm³ is T ≈ 120 MeV. Freeze-out at T = 150 MeV is e = 0.243 GeV/fm³, about 5× higher, and the metrics' `active_threshold` of 0.3 GeV/fm³ is about 154 MeV.

When runs are compared, the largest cut among them applies to all, so a baseline is shown on the same cells as the masked model. `EvalPredictions.open(path, v_cut=None)` opens without a cut. `v_cut=0.1` sets one, and so does `ep.v_cut = 0.1` after opening.

For output that is defined everywhere, for example before building u^μ, `evaluate.py`'s `vacuum_fill: 0.05` sets the velocities to Bjorken flow (vx = vy = 0, vz = tanh η_s) where the *predicted* e is below 0.05. `glacierfno.eval.fill_vacuum` does the same for any prediction.

## The Jupyter notebook

```bash
cd glacier-ml-fno                  # the repository, or notebooks/
jupyter lab                        # open notebooks/eval_viewer.ipynb
```

The kernel needs matplotlib, h5py and ipywidgets (pandas for the score table, optional); the conda environment of [Install](https://glacier-hic.github.io/glacier-ml-fno/start/install/index.md) has them. The notebook puts the repository's `python/` first on the import path, so it uses the `glacierfno` of the checkout it sits in. Start Jupyter in the repository or in `notebooks/`.

1. **Which runs:** the first code cell,

   ```python
   RUNS = {
       "P1":  "workflow_torch/runs/smoke_2x2/P1/eval_view",
       "P1h": "workflow_torch/runs/smoke_2x2/P1h/eval_view",
   }
   ```

   a label and an evaluation directory (the `odir` of `evaluate.py`) or `predictions.h5`; relative paths start at the repository root. Edit it and *Run All*.

1. **Fixed figures:** set the cut in physical units and re-run the cell:

   ```python
   EVENT   = 0
   CHANNEL = "ε"                       # "vx", "vy", "vz"
   PLANE   = ("x", "y")                # the axes drawn: ("x", "eta"), ("eta", "tau"), ...
   AT      = {"eta": 0.0}              # where the other axes are cut
   SWEEP   = ("tau", [0.6, 3.0, 6.0])  # the axis and values of the columns
   ```

   For example `AT = {"eta": 3.0}` for a forward slice, or `PLANE = ("x", "eta")`, `AT = {"y": 0}` for the longitudinal plane. The titles give the cell actually used.

Below, **ηs profiles**: transverse averages against ηs at the τ in `TAUS`, truth and runs, with prediction / truth (ε) or prediction − truth (velocities) underneath; averaged over the stored events or for one (`PROFILE_EVENTS`). `PROFILE_CHANNEL = "all"` shows ε, vx, vy, vz and the radial flow vr. ε is the plain mean over x and y; the velocities are energy-weighted, Σ e·v / Σ e with the true e for both, because a plain mean of vx or vy over the plane cancels by symmetry and is dominated by near-vacuum cells. vr is taken about each slice's energy centroid.

1. **Interactive:** the same with widgets: event, channel and plane; sliders for ηs, τ, x and y (those on the plane or the column axis are greyed out); the column axis and its values; slices, contours or the ηs profile.
1. **Errors and diagnostics:** from the error summary, over all scored events: the error map, the worst cells and the events ranked by their largest error; then the field-diagnostics curves.

## The marimo viewer

```bash
bash tools/install_marimo.sh      # once; or pip install -e "python[viewer]"
marimo run notebooks/eval_viewer.py -- --runs "runs/A/eval runs/B/eval"
```

`marimo run` opens it as an app in the browser; `marimo edit` opens it as an editable notebook. On a remote machine such as the GB10, add `--host 0.0.0.0 --port 2718` and open `http://<machine>:2718`. The runs can also be typed into the page (one evaluation directory or `predictions.h5` per line; `label=path` names one), or set in `GLACIER_EVAL_RUNS`.

The page has four parts:

1. **Scores:** per-field nRMSE and MaxError from `metrics_eval.json` and the summary of the field diagnostics, one column per run.
1. **Slices and contours:** pick the event, the channel and the plane (x–y, x–η, y–η, η–τ, x–τ); sliders fix the other axes. The columns sweep the remaining axis (by default three τ). *Slices* shows the truth, then per run the prediction and prediction − truth, on shared scales. *Contours* draws the truth with its contour lines (white) and each run's lines (dashed) at the same levels: for ε, the CDF levels (the hottest cells holding 10, 30, 60, 90 % of the energy in the slice); for a velocity, evenly spaced levels. *η profiles* shows the transverse averages of ε and the energy-weighted vx, vy, vz and vr against ηs at three τ, averaged over the stored events.
1. **Where the errors are:** the largest (or mean) |prediction − truth| on a plane, over the other axes and all scored events, a table of the 10 worst cells per run, with their position and their distance to the nearest edge of each axis, and the events ranked by their largest error. From the error summary; a plane other than η–τ or x–y reads the stored events.
1. **Field diagnostics:** the ratios of [Field diagnostics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/#field-diagnostics) against τ and the odd and even parts of the vz bias over (ηs, τ).

Runs shown together must be evaluated on the same events (the same `event_index` and grid); the viewer says so if they are not. The truth is drawn once, from the first run.

The viewer is not in the training image, which stays lean: copy the evaluation directories to a laptop, or run it in the conda environment.

## In Python

```python
from glacierfno.eval_store import EvalPredictions, event_table, worst_cells
from glacierfno import eval_plots

a = EvalPredictions.open("runs/smoke_2x2/P1/eval_view", label="P1")
b = EvalPredictions.open("runs/smoke_2x2/P1h/eval_view", label="P1h")

eval_plots.plot_planes([a, b], event=0, channel="ε", plane=("x", "eta"), at={"y": 0})
eval_plots.plot_contours([a, b], event=0, sweep=("tau", [0.6, 3.0, 6.0]))
eval_plots.plot_error_map([a, b], channel="ε", keep=("eta", "tau"), stat="max")
eval_plots.plot_eta_profile([a, b], channel="all", taus=[0.6, 2.6, 5.6])  # ε, vx, vy, vz, v_r vs eta
eval_plots.plot_diag([a, b])
worst_cells(b, channel="ε", k=5)        # list of dicts: event, x, y, eta, tau, error, edge_*
event_table(b, channel="ε")[:5]         # events by their largest error; 'stored': fields kept

e = b.field("diff", 0, "ε")             # (nx, ny, neta, T) of one event, read on demand
s = b.plane("true", 0, "vz", ("eta", "tau"), at={"x": 0, "y": 0})
```

The figure functions return a matplotlib `Figure`. `EvalPredictions.from_arrays(pred, true, coords)` wraps arrays already in memory, such as those of `run_inference`, so the same plots work without a file. The API is on [Evaluation](https://glacier-hic.github.io/glacier-ml-fno/api/eval/#viewing-predictions).

## From FNO4d

FNO4d had three viewers that each loaded the model and ran inference themselves: a Jupyter notebook with widgets and a marimo notebook (`eval_model/`), and a Panel app (`eval_model_web/`). Their modes `basic` (truth and prediction grids) and `cont` (CDF contour overlays at three τ) are the *Slices* and *Contours* tabs here; `metric` is `evaluate.py`. Their plotting module `contour_v_plot` is still in the package, unused; it assumes FNO4d's 65 × 65 grid.
