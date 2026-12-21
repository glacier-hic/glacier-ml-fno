# Normalization

The network never sees the energy density as MUSIC wrote it. Before a batch reaches the model, the collate replaces `$e$` by a transformed field whose trivial dependence on `$\tau$` and, optionally, on `$\eta_s$` has been divided out; after the model, the inverse transform brings the prediction back to GeV/fm³. This section explains why that is needed, which transforms exist, and how a run fits, saves and reuses one. The velocities are never transformed.

| page                                                                                             | what it covers                                                                                                                 |
| ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------ |
| [The etau75 family](https://glacier-hic.github.io/glacier-ml-fno/norm/etau75/index.md)           | the analytic transforms `etau75_3d` and `cosh_etau75_3d`, their inverses, the τ grid, float32 in place                         |
| [Data-driven references](https://glacier-hic.github.io/glacier-ml-fno/norm/data-driven/index.md) | `etau75_eta_3d` and `etau75_eta_shape_3d`: an `$(\eta_s, \tau)$` table fitted on the training split, saved in `normalizer.npz` |
| [Losses](https://glacier-hic.github.io/glacier-ml-fno/norm/losses/index.md)                      | what the training and validation losses compute, in normalized space, and the per-τ alternative `CombinedTemporalLoss`         |

## Why normalize

### The energy density spans orders of magnitude

In ideal, boost-invariant (Bjorken) longitudinal expansion with a conformal equation of state, `$p = e/3$`, the energy density falls as a power of the proper time:

`$\frac{de}{d\tau} = -\frac{e + p}{\tau} = -\frac{4}{3}\,\frac{e}{\tau} \quad\Longrightarrow\quad e(\tau) \propto \tau^{-4/3}.$`

GLACIER's evolutions follow this closely at early times and fall faster once transverse expansion takes over. On the Au+Au 0–10% test production (8 events, the cell nearest `$\eta_s = 0$`, the maximum over the transverse plane averaged over events):

| τ (fm/c) | `$\max_{x,y} e$` (GeV/fm³) | `$\max_{x,y} e^{3/4}\tau$` |
| -------- | -------------------------- | -------------------------- |
| 0.5      | 54.4                       | 10.0                       |
| 1.0      | 22.7                       | 10.4                       |
| 1.5      | 12.7                       | 10.1                       |
| 2.5      | 6.44                       | 10.1                       |
| 4.5      | 2.59                       | 9.18                       |
| 6.5      | 1.08                       | 6.85                       |
| 8.5      | 0.473                      | 4.83                       |
| 11.5     | 0.0292                     | 0.483                      |

The local exponent `$d\ln e/d\ln\tau$` is `$-1.26$` between 0.5 and 1 fm/c and `$-1.44$` between 1 and 4.5 fm/c, close to `$-4/3$`; between 4.5 and 8.5 fm/c it is `$-2.67$`. Over the 111 live τ frames the peak energy density changes by a factor of about 1900. Along the beam axis it changes too: at τ = 1.5 fm/c the event-averaged peak varies by a factor of about 30 across the 32 `$\eta_s$` bins (`$-4.8 \le \eta_s \le 4.8$`). Only 11.5% of all cells of these events lie above 0.3 GeV/fm³.

The flow velocities need nothing of the kind. Channels 1–3 are the Cartesian lab-frame three-velocities `$v_x$`, `$v_y$`, `$v_z$` (the files' `feature_names` and `velocity_convention`), bounded by `$|v| < 1$` (the largest magnitude in these events is 0.99999), so every normalization passes channels 1–3 through unchanged.

### What an unnormalized FNO does with that

- **The loss is set by the hot, early core.** The training loss is a relative `$H^1$` norm over the whole `$(x, y, \eta_s, \tau)$` volume of an event ([Losses](https://glacier-hic.github.io/glacier-ml-fno/norm/losses/index.md)). With the raw field, its denominator is dominated by the first few fm/c at midrapidity; the late frames, where the medium approaches freeze-out and the observables are fixed, carry almost no weight.
- **A secular power law along τ is not what Fourier layers are built for.** The plain FNO takes a joint FFT over all four axes, τ included, and keeps a truncated set of modes. A field that falls by three orders of magnitude, non-periodically, across the τ axis spreads its power over all τ modes ([PLAN_learned_norm.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_learned_norm.md) §1 gives this as the mechanism). Dividing out the trend leaves a field that is closer to stationary in τ.

One controlled comparison is in the repository: two plain-FNO runs on 50 d+Au events (40/10 split, full grid 64×64×32×38, 100 epochs, scored on the held-out 10 events with the eval-selected checkpoint), which differ only in `normalization.name` ([PLAN_learned_norm_deviations.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_learned_norm_deviations.md), "Results — step 0d"):

|             | RMSE        | bRMSE       | nRMSE, mask 0.3 GeV/fm³ | nRMSE, mask 0.05 GeV/fm³ |
| ----------- | ----------- | ----------- | ----------------------- | ------------------------ |
| `none`      | **0.04748** | **0.03149** | 0.871                   | 0.586                    |
| `etau75_3d` | 0.05001     | 0.03404     | **0.448**               | **0.512**                |

The relative error (nRMSE) favours `etau75_3d` at every mask threshold, by 1.1 to 2.4 times; the absolute RMSE, dominated by the high-amplitude early cells that the normalization de-emphasises, is 5% worse. Per field, the relative error improves for all four channels and `$v_x$` most (2.44 to 0.84), while the absolute RMSE of `$v_z$` (labelled vη in these runs; see [Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/#the-outputs)) is 10% worse. Normalization is a trade, and a claim about it must say which metric and which threshold it uses ([Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/index.md)).

## The names

The YAML key `normalization: name:` selects one of five transforms ([`norm_utils.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/norm_utils.py)). All act on channel 0 only, with `$\tau_k = \tau_{\min} + k\,\Delta\tau$` the proper time of τ bin `$k$`:

| `name`                | channel 0 becomes                                            | fitted on data | page                                                                                  |
| --------------------- | ------------------------------------------------------------ | -------------- | ------------------------------------------------------------------------------------- |
| `none` (default)      | `$e$`                                                        | no             |                                                                                       |
| `etau75_3d`           | `$e^{3/4}\,\tau$`                                            | no             | [etau75](https://glacier-hic.github.io/glacier-ml-fno/norm/etau75/index.md)           |
| `cosh_etau75_3d`      | `$(e\cosh^{\alpha}\eta_s)^{3/4}\,\tau$`                      | no             | [etau75](https://glacier-hic.github.io/glacier-ml-fno/norm/etau75/index.md)           |
| `etau75_eta_3d`       | `$e^{3/4}\,\tau \,/\, r(\eta_s, \tau)$`                      | yes, `$r$`     | [data-driven](https://glacier-hic.github.io/glacier-ml-fno/norm/data-driven/index.md) |
| `etau75_eta_shape_3d` | `$e^{3/4}\,\tau \,/\, s(\eta_s, \tau)$`, `$\max_\eta s = 1$` | yes, `$s$`     | [data-driven](https://glacier-hic.github.io/glacier-ml-fno/norm/data-driven/index.md) |

```yaml
normalization:
  name: etau75_3d       # none | etau75_3d | etau75_eta_3d | etau75_eta_shape_3d | cosh_etau75_3d
  # alpha: 1.0          # cosh_etau75_3d only
norm_chunk_size: 64     # data-driven names: events per chunk of the fit
```

What remains of the τ and `$\eta_s$` dependence after each, on the same 8 test events (the ratio of the largest to the smallest event-averaged peak of channel 0, over the 111 live τ frames at `$\eta_s \approx 0$`, and over `$\eta_s$` at τ = 1.5 fm/c):

| `name`                            | range over τ | range over `$\eta_s$` |
| --------------------------------- | ------------ | --------------------- |
| `none`                            | 1870         | 29.3                  |
| `etau75_3d`                       | 21.6         | 12.6                  |
| `cosh_etau75_3d` (`$\alpha = 1$`) | 21.6         | 3.27                  |
| `etau75_eta_shape_3d`             | 21.6         | 1                     |
| `etau75_eta_3d`                   | 1            | 1                     |

The two data-driven names reach exactly 1 because the table was fitted on these same events; on other events they are close to 1, not equal. The τ range left by `etau75_3d` comes from the last few fm/c: `$e^{3/4}\tau$` falls from 4.8 at 8.5 fm/c to 0.48 at 11.5 fm/c (table above).

## The vz target

`normalization: vz_target:` sets what the model learns for the velocity channel 3, after whichever energy normalization `name` selects:

| `vz_target`      | channel 3 becomes                                                                       |
| ---------------- | --------------------------------------------------------------------------------------- |
| `raw` (default)  | `$v_z$`, the Cartesian lab-frame velocity                                               |
| `minus_tanh_eta` | `$v_z - \tanh\eta_s$`, the deviation from Bjorken flow                                  |
| `four_velocity`  | channels 1–3 become the four-velocity in Milne coordinates, `$(u^x, u^y, \tau u^\eta)$` |

The files carry the Cartesian `$v_z$` (MUSIC boosts its Milne `$u^\eta$` to the lab frame). With Bjorken-like flow `$v_z \approx \tanh\eta_s$`, which runs from about −1 to +1 across the `$\eta_s$` grid. The spectral layers treat `$\eta_s$` as periodic, so they see a jump of about 2 where the two edges meet; the modes they keep cannot represent it, and the error rings across the whole `$\eta_s$` range, odd in `$\eta_s$`. The difference `$v_z - \tanh\eta_s$` is small and has no jump: keeping half of the `$\eta_s$` modes of the 64 × 64 × 32 test grid leaves an rms error of 0.068 for `$v_z$` and 0.0006 for the difference (cells with `$e > 0.1$` GeV/fm³). Since `$\tanh$` is odd, the difference changes sign under `$\eta_s \to -\eta_s$` like `$v_z$` does, so `$\eta$`-mirror augmentation stays valid.

The inverse adds `$\tanh\eta_s$` back and caps `$|v_z|$` at 1. The setting is saved in `normalizer.npz`, so evaluation, rollout and resume apply it; a file written before the key existed loads as `raw`. It needs the `$\eta_s$` grid (`eta_min`, `deta`), which every run has.

```yaml
normalization:
  name: etau75_3d
  vz_target: minus_tanh_eta   # raw | minus_tanh_eta | four_velocity
```

### The four-velocity target

`four_velocity` replaces all three velocity channels:

`$u^x = \gamma v_x,\qquad u^y = \gamma v_y,\qquad \tau u^\eta = \gamma\,(v_z\cosh\eta_s - \sinh\eta_s), \qquad \gamma = (1 - v^2)^{-1/2}.$`

- **Bjorken flow is 0,** as with `minus_tanh_eta`, so there is no jump at the periodic `$\eta_s$` wrap either.
- **The inverse keeps every speed below c.** It computes `$u^\tau = \sqrt{1 + u^2}$`, then `$u^t = u^\tau\cosh\eta_s + \tau u^\eta\sinh\eta_s$` and `$u^z = u^\tau\sinh\eta_s + \tau u^\eta\cosh\eta_s$`, and `$v = (u^x, u^y, u^z)/u^t$`. That gives `$|v| < 1$` for any network output. With `$v$` as the target, the larger-check models put a few percent of the dilute edge's cells at or past c.
- **Vacuum cells get Bjorken flow.** GLACIER's files store cells with `$e = 0$` at rest in the lab, where `$\tau u^\eta = -\sinh\eta_s$` would reach about 60 at the `$\eta_s$` edges. Their target is 0, which is also what `fill_vacuum` writes and what a closed output gate gives.
- **Each component is clipped** to `$|u| \le 10$`. In matter (`$e > 0.05$` GeV/fm³) `$|u^x|$` stays below about 3. The dilute edge (`$e < 10^{-3}$`) reaches 15, so train with the vacuum velocity mask.

## The per-event energy scale

`normalization: event_scale: input_mean` divides each event's energy channel, after the normalization above, by `$s/s_{\text{ref}}$` and gives the network `$\log(s/s_{\text{ref}})$` as a fifth input channel, constant over the event. `$s$` is the event's mean energy (normalized) over the input frame `$\tau_0$`; `$s_{\text{ref}}$` is the geometric mean of `$s$` over the training events, fitted once from their `$\tau_0$` frames and saved in `normalizer.npz`. An event at the training set's typical scale keeps the values it has without the option, and its fifth channel is 0: the option changes the numbers the network sees only by what differs between events. The target keeps the four fields.

- **Why:** a model trained on one centrality ties its output energy to the training set's. Applied to 30–40 % events, the 0–10 % model U800 gives 18 % too many charged hadrons; the 30–40 % model on 0–10 % events gives about 22 % too few. Divided by `$s$`, the energy channel of two events that differ only by an overall factor is the same; what the absolute scale still changes (when an event reaches the freeze-out temperature, the equation of state near `$T_c$`, the viscosity) the network reads from `$\log s$`.
- **Nothing in the files changes:** `$s$` is computed from each event's own `$\tau_0$` frame when it is loaded, and again by `FnoPredictor` (and so in the live route) from the input frame.
- **The inverse** multiplies by `$s/s_{\text{ref}}$` again: `physical_prediction` passes the input's fifth channel to `Normalizer.inverse`. `normalizer.npz` records the setting and `$\log s_{\text{ref}}$`.
- **The vacuum mask** compares the energy times `$s/s_{\text{ref}}$` with its threshold, per event.
- **Where the channel is set:** `event_scale_channel: everywhere` (the default) in every cell; `matter` only in the cells with `$e >$` `event_scale_e_min` (GeV/fm³, default 0.05) in the input frame, 0 elsewhere, so the vacuum enters the network as without the option. The inverse and the vacuum mask take one scale per event from the channel's nonzero cells, in both modes.
- **Limits:** trajectory training only (no windowing); `model_type: fno` only; PyTorch training only (`workflow_mlx/train.py` stops with a message). Inference and the MLX export build the model with five input channels.

```yaml
normalization:
  name: etau75_3d
  vz_target: four_velocity
  event_scale: input_mean   # null (default) | input_mean
  event_scale_channel: matter   # everywhere (default) | matter
  event_scale_e_min: 0.05       # GeV/fm^3, the matter threshold at tau_0
```

## How a run uses it

```mermaid
flowchart LR
  CFG["config.yaml<br/>normalization: name"] --> BN["build_normalizer"]
  BN -->|"data-driven names"| FIT["fit_lazy on the<br/>train split, chunked"]
  BN --> SAVE[("model_dir/<br/>normalizer.npz")]
  FIT --> SAVE
  BN --> COL["collate: transform<br/>each batch in place"]
  COL --> M["model + loss<br/>(normalized space)"]
  SAVE --> RES["resume.py:<br/>loaded, never refit"]
  SAVE --> EV["evaluate.py, rollout:<br/>inverse to GeV/fm³"]
```

1. `train.py` builds the normalizer from the YAML block and the grid read from the files (`tau_min`, `dtau`, `eta_min`, `deta`; they are not repeated in the YAML).
1. For `etau75_eta_3d` and `etau75_eta_shape_3d`, `build_dataloaders` fits the table on the training rows only, reading one event's energy channel at a time.
1. `train.py` writes `model_dir/normalizer.npz` for every run, also for `name: none`.
1. The batched collate transforms each stacked batch in place, in float32, before the windowing cuts `x` and `y` from it. The model and the loss work in normalized space.
1. `resume.py` loads `normalizer.npz` and passes it on unchanged; `evaluate.py` refuses to run without it and inverts both prediction and truth before any metric.

The code: [`NormFn3d.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/NormFn3d.py) (stateless array functions and inverses), [`norm_utils.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/norm_utils.py) (the `Normalizer` a run fits, saves and loads), and the API page [Normalization and losses](https://glacier-hic.github.io/glacier-ml-fno/api/norm/index.md).

Reproducing the numbers on this page

```python
import glob
import numpy as np
from glacierfno.data import build_source
from glacierfno.norm_utils import build_normalizer

files = sorted(glob.glob("AuAu_0_10_hydro/*.h5"))[:2]     # the test production, 10 events
source, grid = build_source(files)
ev = np.asarray(source[0:8], dtype=np.float32)             # the 8 training events
tau = grid["tau_min"] + grid["dtau"] * np.arange(ev.shape[-1])
eta = grid["eta_min"] + grid["deta"] * np.arange(ev.shape[4])
i0 = int(np.argmin(abs(eta)))                              # eta_s = -0.156

for name in ["none", "etau75_3d", "etau75_eta_3d", "etau75_eta_shape_3d", "cosh_etau75_3d"]:
    nz = build_normalizer({"name": name}, grid)
    if name in ("etau75_eta_3d", "etau75_eta_shape_3d"):
        nz.fit_lazy(source, 8, slice(None), slice(None), slice(None))
    peak = nz.transform(ev.copy())[:, 0].max(axis=(1, 2)).mean(0)   # (eta, tau)
    t, h = peak[i0, :111], peak[:, 10]
    print(f"{name:20s} {t.max() / t.min():8.3g} {h.max() / h.min():8.3g}")
```
