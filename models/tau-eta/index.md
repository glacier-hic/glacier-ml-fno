# τ/η positional embedding: FNOTauEta

`FNOTauEta` gives the network the physical proper time `$\tau$` and space-time rapidity `$\eta_s$` of every cell, as two sinusoidal channels each, at the input and again after every Fourier layer. The [normalizations](https://glacier-hic.github.io/glacier-ml-fno/norm/index.md) take out exactly the amplitude trends that would otherwise tell the network where it is along these axes; the embedding puts the position back. The same two-part embedding is built into [`CausalFNO4DTauEta`](https://glacier-hic.github.io/glacier-ml-fno/models/causal/index.md) and [`LogLoTauEta`](https://glacier-hic.github.io/glacier-ml-fno/models/loglo/index.md), which is how the PyTorch workflow uses it.

## Why the model needs to know `$\tau$` and `$\eta_s$`

The `etau75` normalizations map the energy density to `$e^{3/4}\,\tau$`, which is constant for Bjorken cooling `$e \propto \tau^{-4/3}$`, and the `$\eta$` variants also divide out the fall-off towards forward rapidity (analytically, `$\cosh(\eta)^\alpha$`, or from a reference fitted on the training data) ([The etau75 family](https://glacier-hic.github.io/glacier-ml-fno/norm/etau75/index.md)). After that, an early and a late slice, or a slice at mid-rapidity and one at `$\eta_s = 4$`, can look alike in amplitude, while the physics that acts on them differs: the cooling rate, the longitudinal gradients, the build-up of flow. A spectral convolution applies the same kernel everywhere along an axis, so without a coordinate signal the network has to infer its position from the field alone.

The plain `FNO` does append coordinate channels (`positional_embedding="grid"`), but they are grid indices scaled to `$[0, 1]$`, not physical values. Two runs on different `$\tau$` ranges, or a window that starts at a later `$\tau$`, get the same channels. `FNOTauEta` uses the physical grid.

## The construction

From `sinusoidal_tau_embedding` and `sinusoidal_eta_embedding` in [`neuralop/layers/embeddings.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/neuralop/layers/embeddings.py):

`$\phi_\tau(\tau) = \Big(\sin\frac{\pi\tau}{\tau_{\max}},\ \cos\frac{\pi\tau}{\tau_{\max}}\Big), \qquad \phi_\eta(\eta_s) = \Big(\sin\frac{\pi\eta_s}{\eta_{\max}},\ \cos\frac{\pi\eta_s}{\eta_{\max}}\Big).$`

The sine is odd and the cosine even in `$\eta_s$`, so together they tell forward from backward rapidity. The embedding enters twice ([`neuralop/models/fno_tau_eta.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/neuralop/models/fno_tau_eta.py)):

1. **Input concatenation.** The four channels `$\phi_\tau(\tau)$`, `$\phi_\eta(\eta_s)$` are broadcast over the grid and appended to the input before the lifting, so the inner `FNO` is built with `in_channels + 4`.

1. **Per-block bias.** After every Fourier layer `$\ell$`,

   `$v_\ell \leftarrow v_\ell + A_\ell\,\phi_\tau(\tau) + B_\ell\,\phi_\eta(\eta_s),$`

   with `$A_\ell, B_\ell$` learned `$C \times 2$` matrices without bias (`TauBias`, `EtaBias`, initialized with standard deviation 0.02). The `$\tau$` term is constant over `$(x, y, \eta_s)$`, the `$\eta$` term over `$(x, y, \tau)$`. This keeps the positional signal from fading with depth.

The extra weights are `$4\,C\,n_{\text{layers}}$` for the biases plus the four extra input channels of the lifting: 384 parameters at `$C = 16$` and four layers.

`eta_max` and `tau_max` must cover the grid

The pair `$(\sin, \cos)$` of `$\pi\eta_s/\eta_{\max}$` is periodic in `$\eta_s$` with period `$2\eta_{\max}$`, so two rapidities `$2\eta_{\max}$` apart get the same embedding. It tells the grid's cells apart only if the grid spans less than `$2\eta_{\max}$`. The constructors' default `eta_max=4.0` does not cover GLACIER's Au+Au test production, which reaches `$\lvert\eta_s\rvert = 4.84$`: `$\eta_s = -4.84$` would be embedded as `$+3.16$`.

`workflow_torch` therefore takes `eta_max` from the grid when the config leaves it out: the outer edge of the η grid the model sees, after any crop and downsampling, rounded up to 0.01 (5.0 for the test production). Resume and evaluation take the value recorded in `embedding_grid.json`, so they keep what the model was trained with. `tau_max` comes from the config, else the recorded value, else 12.4 fm/c; it is not taken from the grid, since in windowed modes the model sees a window, not the trajectory. Both scripts warn when a span reaches `$2x_{\max}$`. A model built in your own code gets no such help: pass `eta_max` yourself, as in the example below.

## The grid the model is asked about

`forward(x, tau=None, eta=None)` takes the coordinates as vectors of length `T` and `Z`. If they are not passed, the model builds them from the `tau_min`, `dtau`, `eta_min`, `deta` given at construction (`make_tau_tensor`, `make_eta_tensor`: `$\tau_i = \tau_{\min} + i\,\Delta\tau$`); without either it raises a `ValueError` rather than guessing. Because these are constructor arguments, `BaseModel` records them and they come back with the checkpoint.

Which `$\tau$` labels the slices depends on the training mode. In `trajectory` mode every input slice is the initial condition and slice `$i$` is asked for `$\tau_{i+1}$`, so the grid is output-labelled: `tau_min` is the file's `$\tau_0 + \Delta\tau$`. In the autoregressive modes slice `$i$` holds the state at `$\tau_i$`, so the grid starts at `$\tau_0$`. `workflow_torch/_model.py` (`tau_grid_origin`) chooses this for the models it builds, and writes the grid to `embedding_grid.json` next to the checkpoint; resume and evaluation check a rebuilt grid against it ([Trajectory or autoregressive](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/index.md)).

## Using it

`FNOTauEta` is not one of `workflow_torch`'s model types: its `forward` takes only `x`, `tau` and `eta`, while the neuralop `Trainer` calls the model with the whole batch (`model(**sample)`, including `y`). In the PyTorch workflow the embedding comes with `model_type: causal_fno4d_tau_eta` or `loglo_tau_eta`. As a Python class it can be built and trained in your own loop:

```python
import torch
from glacierfno.data import build_source
from neuralop.models import FNOTauEta
from neuralop.models.fno_tau_eta import make_tau_tensor, make_eta_tensor

src, grid = build_source(["data/cache/osdf/fno4hic/test/glacierfno/AuAu_0_10_hydro/"
                          "AuAu_0_10_glacierfno_test_0001.h5"])
ev = torch.from_numpy(src[0:1, ..., :12]).float()     # (1, 4, 64, 64, 32, 12): 12 tau steps
T = ev.shape[-1]
x = ev[..., :1].repeat(1, 1, 1, 1, 1, T - 1)          # trajectory input: u(tau_0) repeated
y = ev[..., 1:]                                       # target: tau_1 .. tau_{T-1}

model = FNOTauEta(
    in_channels=4, out_channels=4, hidden_channels=16,
    n_modes=(16, 16, 8, 8), n_layers=4,
    tau_max=12.4, eta_max=5.0,
    tau_min=grid["tau_min"] + grid["dtau"], dtau=grid["dtau"],   # output-labelled
    eta_min=grid["eta_min"], deta=grid["deta"],
)
pred = model(x)                                       # grid rebuilt from the stored values
print(pred.shape)                                     # (1, 4, 64, 64, 32, 11)

# the same with explicit coordinate vectors
tau = make_tau_tensor(grid["tau_min"] + grid["dtau"], grid["dtau"], T - 1)
eta = make_eta_tensor(grid["eta_min"], grid["deta"], x.shape[-2])
assert torch.allclose(pred, model(x, tau=tau, eta=eta))
```

Other keyword arguments are passed to the inner `FNO` (`factorization`, `rank`, `domain_padding`, `positional_embedding`, …). The inner FNO keeps its default grid embedding, so the lifting sees four index channels as well as the four sinusoidal ones; pass `positional_embedding=None` to drop them. `n_layers` defaults to 6 here, against 4 for `FNO`.

Saving and loading follow `BaseModel`: `model.save_checkpoint(dir, "name")` writes the state dict and the constructor arguments, and `FNOTauEta.from_checkpoint(dir, "name")` rebuilds the model with the same grid.

## Other backends

| Backend     | Class                                                            | Status                                                                                                                                                                                                       |
| ----------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| PyTorch     | `neuralop.models.FNOTauEta`                                      | used in your own loop; not a `workflow_torch` model type                                                                                                                                                     |
| MLX         | `neuralop_mlx.models.FNOTauEta`                                  | ported; `workflow_mlx/_model.py` knows `model_type: fno_tau_eta`, but `workflow_mlx/train.py` trains only `fno` for now ([MLX training](https://glacier-hic.github.io/glacier-ml-fno/mlx/training/index.md)) |
| C++ / Metal | `neuralop::FNOTauEta` (`cpp/neuralop_mlx_cpp/src/fno_tau_eta.h`) | experimental inference; the coordinate vectors must always be passed ([C++ inference](https://glacier-hic.github.io/glacier-ml-fno/mlx/cpp/index.md))                                                        |
