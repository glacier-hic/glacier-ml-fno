# Data-driven references

`etau75_eta_3d` and `etau75_eta_shape_3d` start from the same `$e^{3/4}\tau$` as [`etau75_3d`](https://glacier-hic.github.io/glacier-ml-fno/norm/etau75/index.md) and then divide by a table over `$(\eta_s, \tau)$` measured on the training events. The table removes the `$\eta_s$` profile that `etau75_3d` leaves in, and, for `etau75_eta_3d`, also the residual τ dependence. Because it is fitted, it belongs to the trained model as much as the weights do: it is fitted once on the training split, saved in `normalizer.npz`, and reused unchanged for validation, evaluation, resuming and inference.

## The reference table

For every `$\eta_s$` bin `$j$` and τ bin `$k$`, the raw reference is the event average of the transverse maximum of `$e^{3/4}\tau$` over the `$N$` training events (`Normalizer._ref_per_event` and `_ref_finalize` in [`norm_utils.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/norm_utils.py)):

`$r_{jk} = \max\!\left(\frac{1}{N}\sum_{n=1}^{N} \max_{x,y}\, e_n(x, y, \eta_{s,j}, \tau_k)^{3/4}\,\tau_k,\;\; \epsilon\right), \qquad \epsilon = 10^{-6}.$`

The floor `$\epsilon$` keeps the frames after freeze-out, where every event is zero-padded, from dividing by zero. The shape-only reference divides each τ column by its peak over `$\eta_s$`:

`$s_{jk} = \max\!\left(\frac{r_{jk}}{\max\!\left(\max_{j'} r_{j'k},\, \epsilon\right)},\;\; \epsilon\right) \in (0, 1].$`

The table has the shape `(neta, ntau)` of the grid the model sees, after `xyslice`, `etaslice`, `tauslice` and any `downsample:` (`build_dataloaders` wraps the source in the downsampled view before it fits, and moves the grid's origins to the first cell the crops keep).

## The two transforms

| `name`                | forward                                 | inverse                                                                              |
| --------------------- | --------------------------------------- | ------------------------------------------------------------------------------------ |
| `etau75_eta_3d`       | `$\tilde e = e^{3/4}\tau \,/\, r_{jk}$` | `$e = \left[\max\!\left(\tilde e\, r_{jk}/(\tau + \epsilon), 0\right)\right]^{4/3}$` |
| `etau75_eta_shape_3d` | `$\tilde e = e^{3/4}\tau \,/\, s_{jk}$` | `$e = \left[\max\!\left(\tilde e\, s_{jk}/(\tau + \epsilon), 0\right)\right]^{4/3}$` |

They differ in what the network still sees:

|                       | the table carries                                      | τ dependence after it                    | `$\eta_s$` dependence after it |
| --------------------- | ------------------------------------------------------ | ---------------------------------------- | ------------------------------ |
| `etau75_eta_3d`       | the absolute scale of every `$(\eta_s, \tau)$` cell    | divided out: every cell arrives `$O(1)$` | divided out                    |
| `etau75_eta_shape_3d` | the relative `$\eta_s$` shape at each τ, 1 at its peak | kept, as in `etau75_3d`                  | divided out                    |

With `etau75_eta_3d` the network learns the transverse pattern at each `$(\eta_s, \tau)$`, while the whole amplitude history lives in the table. With `etau75_eta_shape_3d` the peak `$\eta_s$` bin at each τ is left exactly as `etau75_3d` has it, so the departure from Bjorken scaling (on the test production, `$e^{3/4}\tau$` falling from 10 to 0.48 over the evolution) remains for the network to learn, and the other `$\eta_s$` bins are raised to the same scale. On the training events themselves the event-averaged peak becomes exactly flat in the directions the table divides out ([the table on Normalization](https://glacier-hic.github.io/glacier-ml-fno/norm/#the-names)).

Which to choose

The repository's guidance ([README_NormFn3d.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_NormFn3d.md)): a model that covers only a narrow `$\eta_s$` range near midrapidity needs no `$\eta_s$` correction (`etau75_3d`); over the full `$\eta_s$` range, `etau75_eta_shape_3d` if the network should see the τ evolution of the energy, `etau75_eta_3d` if it should see only the spatial pattern; `cosh_etau75_3d` when there is no training data to fit on. No trained comparison of the two data-driven names is recorded in the repository yet.

## Fitting on the training split

`build_dataloaders` fits the table when the name is data-driven, before it builds the datasets:

```python
normalizer = build_normalizer(norm_cfg, grid_params)
normalizer.fit_lazy(source, n_train, xyslice, etaslice, tauslice,
                    chunk_size=norm_chunk_size)
```

1. **Training rows only.** `n_train` is the cut of [`train_split`](https://glacier-hic.github.io/glacier-ml-fno/train/overlap/index.md), rows `[0, n_train)`. The validation rows never enter the table.
1. **One event at a time.** For the lazy `EvolutionArray`, `accumulate_chunked` reads one event's energy channel only (`channels=0`), with the slices applied in the same read, and only the event's live frames. For any other array it reads `norm_chunk_size` events (YAML, default 64) per step. The peak memory is one event, or one chunk, not the split.
1. **Sum, then divide once.** Each step adds the sum over its events of `$\max_{x,y} e^{3/4}\tau$`; the total is divided by the number of events at the end. The lazy fit is therefore identical to fitting the whole split in memory with `fit_transform`: on the test production the two tables are bit for bit the same.

## Saving and reusing it

`train.py` saves the normalizer of every run, data-driven or not, as `model_dir/normalizer.npz`:

| key               | content                                               |
| ----------------- | ----------------------------------------------------- |
| `name`            | the normalization name                                |
| `tau_min`, `dtau` | the τ grid, from the files                            |
| `eta_min`, `deta` | the `$\eta_s$` grid, when the files have one          |
| `alpha`           | the `cosh_etau75_3d` exponent (stored for every name) |
| `ref`             | the `(neta, ntau)` table, data-driven names only      |

Where it is read:

- **`resume.py`** loads it from the checkpoint directory (or `model_dir`) and hands it to `build_dataloaders(normalizer=...)`, which uses it as it is: no rebuild, no refit. Only if no file is found is a new one built from the YAML, with a warning.
- **`evaluate.py`** loads it from `model_dir` and stops with `FileNotFoundError` if it is missing; scoring raw data against a model trained on normalized data has no fallback.
- **Rollouts and segments** use `shifted_normalizer`, which slices the table along τ. A table is not a formula, so a step past its last τ column raises `ValueError` instead of being extrapolated.

Fitting a fresh table on validation or test data would be wrong twice: it leaks those events into the transform, and its inverse no longer matches the one the model was trained with. Keep `normalizer.npz` with the weights it was trained with; `output_prefix` uploads it together with the checkpoints.

```python
import numpy as np
from glacierfno.data import build_source
from glacierfno.norm_utils import build_normalizer, Normalizer

source, grid = build_source(paths)                          # lazy: nothing read yet
nz = build_normalizer({"name": "etau75_eta_shape_3d"}, grid)
nz.fit_lazy(source, 8, slice(None), slice(None), slice(None))   # rows 0..7 only
nz.save("normalizer.npz")                                   # ref: (32, 112), values in (0, 1]

nz = Normalizer.load("normalizer.npz")                      # at evaluation or inference
val = np.asarray(source[8:10], dtype=np.float32)
x = nz.transform(val)                                       # the training table on new events
phys = nz.inverse(x)                                        # back to GeV/fm^3
```

The table is tied to the grid: a different `xyslice`, `etaslice`, `tauslice`, `downsample:` or `ntau` needs a new fit, and a new model. `evaluate.py` reads these keys from the training config, so it always reproduces the grid the table was fitted on.

## Beyond tables: the planned learned envelope

A table is fixed per `$(\eta_s, \tau)$` bin and averaged over events. The repository's plan for the next step, [PLAN_learned_norm.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_learned_norm.md) (design finalized, implementation not started), replaces it by a smooth, per-event envelope inside the model, `$u = M(\tau, \eta_s)\,\tilde u$`, with

`$\log M = -\sum_j a_j\, \phi_j\!\left(\ln \tau/\tau_0\right) + \sum_k b_k\, \psi_k(\eta_s),$`

`$\phi_j(s) = s^j$` and `$\psi_k$` even (optionally also odd) polynomials or `$\ln\cosh$` in `$\eta_s$`; in the code's sign convention `$a_1 = 1$`, all others 0, is the Bjorken `$M \propto \tau^{-1}$`. The coefficients would be predicted per event from the initial slice. What exists today is the offline part: [`envelope_basis.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/envelope_basis.py) builds the bases and least-squares projects `$\log r_{jk}$` onto them, and `workflow_torch/eta_profile_precheck.py` runs that projection on the training split of a config, through the same chunked accumulator as `fit_lazy`:

```bash
cd workflow_torch
python eta_profile_precheck.py --config config.yaml --odir ./out_precheck
#   -> out_precheck/eta_profile_precheck.json, eta_profile_ref.npz (+ an .svg figure)
```

It reports how well 0–5 `$\eta_s$` terms describe the table, the event-to-event spread of each event's own coefficients, and reference coefficients to start a learned envelope from. Nothing of it is used in training.
