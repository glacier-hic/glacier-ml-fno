# The etau75 family

`etau75_3d` and `cosh_etau75_3d` are analytic: they need nothing but the grid, and the same formula is applied to every event and every split. `etau75_3d` removes the Bjorken power law in τ; `cosh_etau75_3d` also removes a `$\cosh\eta_s$` fall-off along the beam axis. Both are implemented in [`NormFn3d.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/NormFn3d.py) as static functions with exact inverses, and wrapped by the `Normalizer` of [`norm_utils.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/norm_utils.py) that a training run uses. The data-driven variants built on the same `$e^{3/4}\tau$` are on [Data-driven references](https://glacier-hic.github.io/glacier-ml-fno/norm/data-driven/index.md).

## The τ grid is positional

Every transform multiplies by the proper time of a τ bin, and builds it from the array it is given:

`$\tau_k = \tau_{\min} + k\,\Delta\tau, \qquad k = 0, 1, \dots, n_\tau - 1,$`

with `$\tau_{\min}$` and `$\Delta\tau$` read from the HDF5 file (`grid_params` of `build_source`; 0.5 and 0.1 fm/c for the test production). Index 0 of the last axis is always taken to be `$\tau_{\min}$`. An array that starts at τ index `$k$` of the trajectory would be scaled with the wrong times, by the factor `$(\tau_{\min} + j\Delta\tau)/(\tau_{\min} + (k+j)\Delta\tau)$` at its slice `$j$`, and nothing would raise. Two places handle this:

- `glacierfno.eval.run_inference` puts the normalized initial condition back in front of the model output before it inverts, so the inverse sees the full trajectory from index 0.
- `shifted_normalizer(nz, tau_index=k)` returns a normalizer whose index 0 is `$k$` of the original (it shifts `$\tau_{\min}$` by `$k\Delta\tau$`, and slices a data-driven table). The rollout functions call it through their `tau_index0` argument.

## etau75_3d

`$\tilde e = e^{3/4}\,\tau, \qquad e = \left[\max\!\left(\frac{\tilde e}{\tau + \epsilon},\, 0\right)\right]^{4/3}, \quad \epsilon = 10^{-6}.$`

The motivation is ideal Bjorken flow: `$e\,\tau^{4/3}$` is constant, so its 3/4 power, `$e^{3/4}\tau$`, is constant too ([Normalization](https://glacier-hic.github.io/glacier-ml-fno/norm/#why-normalize)). The exponent 3/4 also compresses the transverse contrast between the hot core and the edge. No correction is applied along `$\eta_s$`: at a given τ the cells at large `$|\eta_s|$` still arrive several times smaller than those at midrapidity (12.6 times at τ = 1.5 fm/c on the test production, against 29 for the raw field).

The inverse (`NormFn3d.inv_etau75_3d`, the shared helper `_undo_tau`) divides by `$\tau + \epsilon$`, replaces NaN by 0 and **clips negative values to 0** before the 4/3 power. A prediction that dips below zero in normalized space therefore comes back as `$e = 0$`, not as an error.

On the test production, `$e^{3/4}\tau$` at midrapidity stays between 10.0 and 10.4 from 0.5 to 2.5 fm/c, and falls to 6.9 at 6.5 fm/c and 0.48 at 11.5 fm/c, where transverse expansion and the approach to freeze-out break the Bjorken scaling. That residual τ dependence is what the network has to learn.

## cosh_etau75_3d

`$\tilde e = \left(e\,\cosh^{\alpha}\eta_s\right)^{3/4}\tau, \qquad e = \frac{\left[\max\!\left(\tilde e/(\tau + \epsilon),\, 0\right)\right]^{4/3}}{\cosh^{\alpha}\eta_s},$`

with `$\eta_{s,j} = \eta_{\min} + j\,\Delta\eta$` from the file. The exponent comes from the YAML, default 1:

```yaml
normalization:
  name: cosh_etau75_3d
  alpha: 1.0              # 4/3 is the other choice the code documents
```

The code's reasoning: in Milne coordinates the longitudinal profile falls roughly as `$1/\cosh\eta_s$`, so multiplying by `$\cosh^{\alpha}\eta_s$` before the Bjorken rescaling flattens it without any training data. `$\alpha = 1$` removes the leading fall-off; `$\alpha = 4/3$` makes the prefactor `$(e\cosh\eta_s)^{3/4}\tau$` the direct analogue of the Bjorken constant.

The correction is only as good as the assumption. The repository's notes ([README_NormFn3d.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_NormFn3d.md)) warn that for a Gaussian-like rapidity plateau `$\cosh\eta_s$` grows faster than the profile falls, so the correction can widen the `$\eta_s$` range instead of narrowing it. On the Au+Au 0–10% test production with `$\alpha = 1$` it narrows it: the range of the event-averaged peak over `$\eta_s$` at τ = 1.5 fm/c is 3.27, against 12.6 for `etau75_3d`. Check it on your own data with the snippet on [Normalization](https://glacier-hic.github.io/glacier-ml-fno/norm/#how-a-run-uses-it).

A file without an η grid

If the file's `$\Delta\eta$` is 0 (an HDF5 converted from a native-mode ROOT file without the MUSIC grid), `$\cosh\eta_s$` is a constant and `cosh_etau75_3d` silently becomes `etau75_3d`. The `Normalizer` refuses this: it raises `RuntimeError` for `$\Delta\eta = 0$` with more than one `$\eta_s$` bin.

## Velocities and other channels

Every function touches channel 0 only (`out[:, 0]`); `$v_x$`, `$v_y$`, `$v_z$` are passed through bit for bit, in the forward and in the inverse direction.

## Float32, in place

The collate normalizes every training batch, so these functions are written to cost no extra memory:

- **The data's own dtype.** The τ and `$\eta_s$` grids are built in float64 and rounded once to the data's dtype; float32 batches are computed in float32, without a float64 temporary over the batch. Non-float input is promoted to float64.
- **In place.** With `inplace=True` the function overwrites its argument and returns it. The collate calls `normalizer.transform(batch, inplace=True)` on the batch it has just stacked, and `run_inference` inverts in place.
- **Accuracy.** [`tests/test_norm_float32.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/tests/test_norm_float32.py) requires every name's float32 transform and inverse to stay within 4 float32 ulps of the float64 computation, an in-place call to give exactly the copying call's result, and the round trip to return the input within a relative `$2\times10^{-5}$`. The measured difference from float64 is within 1 ulp.

## Using the functions directly

`NormFn3d` works on any numpy array of shape `(events, 4, nx, ny, neta, ntau)`:

```python
import numpy as np
from glacierfno.data import build_source
from glacierfno.NormFn3d import NormFn3d
from glacierfno.norm_utils import build_normalizer, shifted_normalizer

source, grid = build_source(["AuAu_0_10_glacierfno_test_0001.h5"])
ev = np.asarray(source[0:2], dtype=np.float32)          # (2, 4, 64, 64, 32, 112)
t0, dt = grid["tau_min"], grid["dtau"]

n = NormFn3d.etau75_3d(ev, t0, dt)                      # a new array; ev is unchanged
back = NormFn3d.inv_etau75_3d(n, t0, dt)                # relative round-trip error ~3e-6

c = NormFn3d.cosh_etau75_3d(ev.copy(), t0, dt, grid["eta_min"], grid["deta"],
                            alpha=1.0, inplace=True)    # overwrites its argument

# the same through the Normalizer a run uses, and a segment starting at tau index 20
nz = build_normalizer({"name": "etau75_3d"}, grid)
full = nz.transform(ev)
part = shifted_normalizer(nz, tau_index=20).transform(ev[..., 20:])
assert np.array_equal(part, full[..., 20:])             # nz.transform(ev[..., 20:]) would not be
```

The full list of functions and their arguments is on the API page [Normalization and losses](https://glacier-hic.github.io/glacier-ml-fno/api/norm/index.md).
