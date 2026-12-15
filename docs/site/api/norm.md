# Normalization and losses

The normalizer of a training run, the array functions behind it, and the combined
L² + gradient loss. The guides are [Normalization](../norm/index.md),
[The etau75 family](../norm/etau75.md), [Data-driven references](../norm/data-driven.md) and
[Losses](../norm/losses.md).

| module | what it holds |
|---|---|
| `glacierfno.norm_utils` | `Normalizer`, the object a run fits, saves as `normalizer.npz` and inverts with; `build_normalizer` from the `normalization:` block; `shifted_normalizer` for a rollout that starts mid-trajectory |
| `glacierfno.NormFn3d` | `NormFn3d`, stateless static functions for each family and its inverse, on numpy arrays `(events, 4, nx, ny, neta, ntau)` |
| `glacierfno.LossFn` | `CombinedTemporalLoss`, a τ-weighted L² + spatial-gradient loss for `(B, C, X, Y, Z, T)` tensors |

The training losses of `workflow_torch` are neuraloperator's `LpLoss` and `H1Loss`
(`neuralop`, the vendored fork); `LastPositionLoss`, which scores only the last τ position,
is in [`glacierfno.training_utils`](eval.md#training-helpers).

## Examples

### Fit, save, load, invert

`build_dataloaders` does the fit for a training run ([glacierfno.data](data.md)). By hand,
on arrays in memory:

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

The names are `none`, `etau75_3d`, `etau75_eta_3d`, `etau75_eta_shape_3d` and
`cosh_etau75_3d`; `alpha` (default 1.0) is read by `cosh_etau75_3d` only.

### Start a rollout at τ index k

Every normalizer indexes its per-τ factors by position, so a state at τ index k needs a
normalizer whose index 0 is k:

```python
from glacierfno.norm_utils import shifted_normalizer

nz_k = shifted_normalizer(nz, tau_index=12)
```

`glacierfno.rollout.rollout_from_ic(..., tau_index0=12)` does this itself
([Evaluation](eval.md#rollout)).

## glacierfno.norm_utils

::: glacierfno.norm_utils
    options:
      members: [Normalizer, build_normalizer, shifted_normalizer, accumulate_chunked]

## glacierfno.NormFn3d

::: glacierfno.NormFn3d

## glacierfno.LossFn

::: glacierfno.LossFn
    options:
      members: [CombinedTemporalLoss]
