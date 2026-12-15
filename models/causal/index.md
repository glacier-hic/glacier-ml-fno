# Causal FNO: CausalFNO4D

`CausalFNO4D` takes proper time out of the Fourier transform. Each block applies a 3D spectral convolution over `$(x, y, \eta_s)$` at every `$\tau$` separately, and then a dilated convolution along `$\tau$` that looks only backwards. The output at `$\tau$` can then depend only on inputs at `$\tau' \le \tau$`, by construction and not by training. `CausalFNO4DTauEta` adds the [τ/η embedding](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/index.md). Both live in [`neuralop/models/causal_fno_4d.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/neuralop/models/causal_fno_4d.py).

## Physical motivation

A 4D FNO treats `$\tau$` like a spatial axis: one joint FFT, one set of spectral weights, the same mode truncation. For an initial-value problem such as viscous hydrodynamics this is wrong in three ways:

- **Periodicity.** The FFT assumes the signal wraps around, so `$\tau_0$`, the initial condition, becomes the neighbour of the last frame near freeze-out. Space can be made periodic with an empty border; time cannot.
- **A two-sided receptive field.** The spectral convolution mixes all `$\tau$` at once, so the prediction at `$\tau$` can draw on `$\tau' > \tau$`. That breaks causality in the representation, and it lets a model read the answer when it is trained on the true history ([the leakage gate](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/#the-guards)).
- **Non-stationarity.** Early gradients are orders of magnitude larger than late ones. One set of spectral weights along `$\tau$` has to compromise between the two regimes, and truncating modes along a monotonically decaying signal mostly keeps its overall slope.

The draft that preceded the class adds an argument from the physics: within the simulated time, information travels at most at the speed of sound, so a finite, causal receptive field in `$\tau$` matches the problem better than a global one ([`docs/addition_drafts/CausalFNO4d/README_causal_4d.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/addition_drafts/CausalFNO4d/README_causal_4d.md)).

## The construction

The lifting is a pointwise linear map to `$C$` = `hidden_channels`, the projection a pointwise Linear–GELU–Linear. Each of the `n_layers` blocks (`CausalTimeFNOBlock`) has two stages:

1. **Spatial stage, per `$\tau$`.** `$\tau$` is folded into the batch axis, and

   `$s(\tau) = \mathrm{GELU}\big(\mathcal{K}^{3D} v(\tau) + W v(\tau)\big),$`

   with a 3D `SpectralConv` over `$(x, y, \eta_s)$` (modes `n_modes_spatial`, Tucker factorization of rank `rank`) and a pointwise skip `$W$`. Every `$\tau$` slice uses the same spatial weights and keeps a global spatial receptive field. 2. **Temporal stage, per cell.** A `Conv1d` of kernel size `$K$` and dilation `$d_\ell$`, with `$(K-1)\,d_\ell$` zeros padded on the left only:

   `$u(\tau_t) = b + \sum_{j=0}^{K-1} M_j\, s\big(\tau_{t-(K-1-j)\,d_\ell}\big),$`

   where slices before `$\tau_0$` are the padding zeros.

The block output is added to its input, `$v_{\ell+1} = v_\ell + u$`. With the `"double"` dilation schedule, `$d_\ell = 2^\ell$`, the receptive field in `$\tau$` is

`$\mathrm{RF}_\tau = 1 + (K-1)\sum_{\ell=0}^{L-1} d_\ell = 1 + (K-1)\,(2^L - 1),$`

which is `$2^L$` steps for `$K = 2$`; `model.temporal_receptive_field` reports it.

| `n_layers` (`$K = 2$`, double)    | 4   | 5   | 6   | 7   | 8   |
| --------------------------------- | --- | --- | --- | --- | --- |
| receptive field in `$\tau$` steps | 16  | 32  | 64  | 128 | 256 |

`CausalFNO4DTauEta` wraps a `CausalFNO4D` with four more input channels for `$\phi_\tau, \phi_\eta$` and adds a `TauBias` and an `EtaBias` after every block, exactly as [`FNOTauEta`](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/index.md) does. It also accepts a per-sample `$\tau$` grid of shape `(B, T)`, which the windowed training modes produce when every sample starts at its own `$\tau$`.

Two properties follow from the left-only padding: the output is unchanged when an input slice at a later `$\tau$` is perturbed (`verify_causality` checks this), and a prefix gives the same result as the full sequence on that prefix, `model(x)[..., :k+1] == model(x[..., :k+1])` (the MLX tests check both; the snippet below checks them for the PyTorch class). The second is what lets an autoregressive rollout reproduce, at step `$k$`, the computation training did at position `$k$`.

## Parameters

| Argument                             | Default              | Choice                                                                                                                                                                                                                     |
| ------------------------------------ | -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `n_modes_spatial`                    | (from `n_modes[:3]`) | `$(m_x, m_y, m_\eta)$`, as for the 4D FNO without the `$\tau$` entry: `[32, 32, 16, 16]` gives `(32, 32, 16)` and the same `$\lvert k_\eta\rvert \le 8$` band                                                              |
| `n_layers`                           | 7                    | depth, and with it the receptive field. 7 gives 128 steps, which covers the 111 output steps of the test production                                                                                                        |
| `t_kernel_size`                      | 2                    | `$K$`; larger kernels add taps per layer and parameters                                                                                                                                                                    |
| `dilation_schedule`                  | `"double"`           | `"double"` for a receptive field growing as `$2^L$`; `"constant"` for `$L(K-1)+1$` steps, a strictly local model                                                                                                           |
| `factorization`, `rank`              | `"tucker"`, 0.05     | passed to `SpectralConv`                                                                                                                                                                                                   |
| `tau_max`, `eta_max`                 | 12.4, 4.0            | `CausalFNO4DTauEta` only: embedding scales, which must cover the grid; `workflow_torch` sets a missing `eta_max` from the grid ([τ/η page](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/#the-construction)) |
| `tau_min`, `dtau`, `eta_min`, `deta` | none                 | `CausalFNO4DTauEta` only: the physical grid; set by `workflow_torch` from the data                                                                                                                                         |

At `hidden_channels: 16`, `n_modes_spatial=(32, 32, 16)` and 7 layers, `CausalFNO4D` has 935,067 parameters and `CausalFNO4DTauEta` 935,579, against 150,998,708 for the dense 4D FNO with the same modes: the `$\tau$` axis leaves the spectral weights and the weights are factorized. The 3D FFTs per `$\tau$` slice cost time instead; in the comparison recorded in [`PLAN_LogLo_CNO_deviations.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_LogLo_CNO_deviations.md) an epoch took about twice as long as with the FNO ([Choosing a model](https://glacier-hic.github.io/glacier-ml-fno/models/choosing/index.md)).

The receptive field and the training window

With left-only padding, a length-1 input sees only padding in every history tap, and the temporal convolution reduces exactly to a pointwise channel map. `validate_windowing` therefore refuses `causal_fno4d*` with `windowing: pair` (a window of 1) at config load. Training and deployment must agree on how much real history the convolution sees: train on `autoregressive` and roll out with a growing prefix, or train on `window(W)` with random starts and deploy with a sliding window of the same `W`. At `n_layers: 7` the receptive field (128) exceeds the trajectory length, so only the first pairing is in distribution ([Trajectory or autoregressive](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/index.md)).

## Training

```yaml
# workflow_torch/config.yaml
model_type: causal_fno4d_tau_eta   # or causal_fno4d (no embedding)
hidden_channels: 16
n_modes: [32, 32, 16, 16]          # the first three are used; the 4th is inert here
causal_fno4d:                      # extra constructor arguments
  n_layers: 7
  t_kernel_size: 2
  dilation_schedule: double
  factorization: tucker
  rank: 0.05
  tau_max: 12.4                    # causal_fno4d_tau_eta only
  # eta_max: left out, the eta grid's outer edge (5.0 here)
```

```bash
cd workflow_torch && python train.py --config config.yaml
```

`train.py` reads `tau_min`, `dtau`, `eta_min`, `deta` from the data files (after any downsampling), chooses the `$\tau$` labelling for the windowing mode, passes them to the model and writes `embedding_grid.json`. With no `windowing:` block the model is trained on the one-shot `trajectory` task, like the plain FNO; with `windowing: {mode: autoregressive}` it becomes a one-step operator ([Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md)).

## Construction and inference in Python

**From a training run:**

```python
import torch
from neuralop.models import CausalFNO4DTauEta
from glacierfno.data import build_source
from glacierfno.eval import run_inference
from glacierfno.norm_utils import Normalizer

model_dir = "workflow_torch/checkpoints"
device = torch.device("cuda")
model = CausalFNO4DTauEta.from_checkpoint(model_dir, "best_model",
                                          map_location=device).to(device).eval()
normalizer = Normalizer.load(f"{model_dir}/normalizer.npz")
print(model.tau_min, model.dtau)       # the grid it was trained on, from the checkpoint

src, grid = build_source(["path/to/test_file.h5"])      # same grid as in training
pred, true = run_inference(model, "torch", device, src[0:2], normalizer, batch_size=1)
```

**From scratch:**

```python
import torch
from neuralop.models import CausalFNO4D
from neuralop.models.causal_fno_4d import verify_causality

model = CausalFNO4D(in_channels=4, out_channels=4, hidden_channels=16,
                    n_modes_spatial=(8, 8, 4), n_layers=5)
print(model.temporal_receptive_field)                 # 32
assert verify_causality(model, shape=(1, 4, 8, 8, 8, 32), verbose=False)

x = torch.randn(1, 4, 8, 8, 8, 20)
with torch.no_grad():                                 # prefix truncation
    assert torch.allclose(model(x)[..., :7], model(x[..., :7]), atol=1e-5)
```

`from_checkpoint` restores the grid the model was trained with, so `model(x)` needs no coordinates; pass `tau=` and `eta=` explicitly only to label a different window. A model trained in `trajectory` mode is run with `run_inference`, one call; a model trained on the autoregressive modes is run with `glacierfno.rollout.rollout_from_ic` ([Trajectory or autoregressive](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/index.md)).

## Other backends

`neuralop_mlx.models` has `CausalFNO4D`, `CausalFNO4DTauEta` and `verify_causality`; the MLX tests compare them with PyTorch, with Tucker weights densified on transfer ([MLX and C++](https://glacier-hic.github.io/glacier-ml-fno/mlx/index.md)). `workflow_mlx/train.py` does not train them yet, and the C++ library has no causal model.
