# The 4D FNO and what the fork changes

The baseline model, `model_type: fno`, is neuraloperator's `FNO` run on four axes, `$(x, y, \eta_s, \tau)$`: one Fourier transform over the whole space-time box of an event, a learned filter on its lowest modes, and the same construction repeated a few times. The FNO code itself needed no change for four dimensions. What this repository's fork of neuraloperator changes is around it: 4D derivatives and Sobolev losses, a fix to the trainer's best-checkpoint logic, and the new model classes described on the next pages. This page explains the 4D FNO as the code builds it, what the mode counts mean on GLACIER's grid and in memory, and what the fork changes and why.

## The architecture

The model maps a tensor of shape `(B, 4, X, Y, Z, T)` (channels `$e, v_x, v_y, v_z$`, the Cartesian lab-frame velocity; `Z` is `$\eta_s$`, `T` is `$\tau$`) to a tensor of the same shape. `FNO.forward` ([`neuralop/models/fno.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/neuralop/models/fno.py)) does four things:

1. **Grid embedding.** With the default `positional_embedding="grid"`, `GridEmbeddingND` appends four channels with the cell's coordinates, each scaled to `$[0, 1]$` along its axis. These are index positions, not physical `$\tau$` or `$\eta_s$`.
1. **Lifting.** A pointwise two-layer channel MLP `$P$` maps the `$4 + 4$` input channels to `hidden_channels` `$= C$`.
1. **Fourier layers.** `n_layers` blocks (4 by default), given below.
1. **Projection.** A pointwise channel MLP `$Q$` back to 4 channels.

Each Fourier layer `$\ell$` computes

`$v' = \sigma\big(\mathcal{K}_\ell v + W_\ell v\big), \qquad v_{\ell+1} = \sigma\big(\mathrm{MLP}_\ell(v') + S_\ell\, v\big),$`

with a linear skip `$W_\ell$`, a soft-gating skip `$S_\ell$` around the channel MLP, and GELU `$\sigma$` (left out after the last block). The spectral convolution is

`$(\mathcal{K}_\ell v)(\mathbf z) = \mathcal{F}^{-1}\Big[\, R_\ell(\mathbf k)\, (\mathcal{F} v)(\mathbf k) \Big] (\mathbf z), \qquad \mathbf z = (x, y, \eta_s, \tau),$`

where `$\mathcal F$` is a real FFT over all four axes, and `$R_\ell(\mathbf k)$` is a complex `$C \times C$` matrix for every retained mode `$\mathbf k$` and zero above the cutoff.

The spectral convolution sees the whole box at once: every output cell depends on every input cell, along `$\tau$` as well as in space. That is what makes the FNO an operator on functions, and it is also what the [causal FNO](https://glacier-hic.github.io/glacier-ml-fno/models/causal/index.md) takes away along `$\tau$`.

## `n_modes`: what is kept, per axis

`n_modes` is the number of Fourier modes kept on each axis, `[x, y, eta, tau]`. The rule is the same on every axis: asking for `$n$` modes keeps the band `$\lvert k \rvert \le n/2$` (integer division). On the last axis, where `rfftn` stores only the non-negative half of a real field's spectrum, `SpectralConv`'s `n_modes` setter stores `$n/2 + 1$` coefficients to keep that same band (`spectral_convolution.py`, the `n_modes` setter; `eta_band_limit()` in `loglo_tau_eta.py` computes the band).

On GLACIER's Au+Au test production (64 × 64 × 32 × 112, `$\Delta x = 0.3875$` fm, `$\Delta\eta_s = 0.3125$`, `$\Delta\tau = 0.1$` fm/c), the default `n_modes: [32, 32, 16, 16]` keeps the following shortest wavelengths, `$\lambda_{\min} = N\Delta / (n/2)$`:

| axis         | cells `$N$`                  | `n_modes` | band                       | shortest wavelength      |
| ------------ | ---------------------------- | --------- | -------------------------- | ------------------------ |
| `$x$`, `$y$` | 64                           | 32        | `$\lvert k \rvert \le 16$` | 1.55 fm                  |
| `$\eta_s$`   | 32                           | 16        | `$\lvert k \rvert \le 8$`  | 1.25 units of `$\eta_s$` |
| `$\tau$`     | 111 (the model sees `$T-1$`) | 16        | `$\lvert k \rvert \le 8$`  | 1.39 fm/c                |

Structure finer than this, such as a narrow jet wake, is cut off at every layer and survives only through the pointwise skips. That is the motivation for the [LOGLO trunk](https://glacier-hic.github.io/glacier-ml-fno/models/loglo/index.md).

Keep four entries

`FNO` infers its dimension from `len(n_modes)`. Given three entries it silently becomes a 3D operator over the last three axes. The other model types use only the first three entries, so the shared config key keeps all four ([`config.yaml`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/workflow_torch/config.yaml)).

## Domain padding against the periodic wrap

The Fourier layers treat every axis as periodic: the last ηs cell is the neighbour of the first, and the last τ step of the neighbour of the first. GLACIER's fields do not wrap: e at the two ηs edges differs, vz goes from −1 to +1, and after freeze-out the fields are zero while the first step is the hottest. The model then spends capacity on a jump that is not there, and the error lands at the edges.

`domain_padding` (neuraloperator's `DomainPadding`) pads each axis on both sides by a fraction of its length *inside* the network: zeros in the hidden channels after the lifting layer, cropped again before the projection. The Fourier layers run on the larger box, the network fills the padded cells with whatever continuation suits it, and the wrap happens in cells that are never scored:

```yaml
domain_padding: {eta: 0.125, tau: 0.0625}   # 32 -> 40 eta cells, 111 -> 125 tau steps
```

It is a number (every axis), a list `[x, y, eta, tau]` or a dict; x and y need none, since the transverse edges are vacuum. The padding has no weights, so the checkpoint is the same; `evaluate.py` and `resume.py` take the key from the training config. Memory and time grow with the padded grid (the example above: about +40 % of the activations). Only `model_type: fno`; the causal and LOGLO models refuse it.

## The output gate

A Fourier layer represents the steep edge of the fireball with a few smooth global modes, so it rings, and the ringing spills into the vacuum. That's the halo and the corner structure of the predicted velocities.

With `output_gate: all` the FNO predicts one channel more. That channel, through a sigmoid, multiplies the fields cell by cell, so the network can switch a cell off. Zero in the normalized space is the vacuum: e = 0, since the energy normalizations only rescale, and Bjorken flow for the `minus_tanh_eta` and `four_velocity` targets. A closed gate therefore writes what `fill_vacuum` writes by hand afterwards.

`output_gate: velocity` gates the three velocity channels only. The gate has no loss of its own and is learned with the fields; the idea follows the gated spatial mask of TC-QGP (S. Lee et al., AI4Physics workshop at ICML 2026).

```yaml
output_gate: all          # all | velocity | null
factorization: tucker     # optional: Tucker-factorized spectral weights
rank: 0.15
```

The model is `glacierfno.gated_fno.GatedFNO`, a subclass of `FNO`, so checkpoints save and load as for `fno`; its projection has one output channel more.

`factorization: tucker` with `rank: 0.15` cuts the parameters from 151 M to 51 M and the checkpoint from 6.8 to 1.2 GB. It does not cut the GPU memory: 31.2 GB on the GB10 for one epoch of the test production, the same as dense, because the activations dominate. MLX runs such a model (densified on loading) but cannot train it.

## What it costs in memory

The spectral weights dominate. `glacierfno.model_builder` (re-exported by `workflow_torch/_model.py`) builds the plain FNO with dense weights (no factorization), so every layer holds a complex tensor of shape `$(C, C, n_x, n_y, n_\eta, n_\tau/2+1)$`. With the default `hidden_channels: 16`:

`$16 \cdot 16 \cdot 32 \cdot 32 \cdot 16 \cdot 9 = 37\,748\,736 \ \text{complex weights per layer}, \qquad 4 \text{ layers} \to 1152\ \text{MiB in complex64}.$`

Counted with `sum(p.numel() for p in model.parameters())` the PyTorch model has 150,998,708 parameters: 150,994,944 complex spectral weights, each counted once, and 3,764 real ones. In real numbers that is 301,993,652, the count the MLX port reports: MLX has no complex parameters and stores each spectral weight as two float32 arrays (`weight_r`, `weight_i`), and older notes and logs quote this number (302 M). The optimizer's moment estimates and the gradients add copies of the same size. The weight count grows with the product of the four mode counts, so halving `n_modes` on every axis divides it by about 16, and it grows with `$C^2$`. The causal and LOGLO models drop `$\tau$` from the spectral domain and use a Tucker factorization of rank 0.05: about 0.94 M parameters at the same `hidden_channels` and spatial modes ([Choosing a model](https://glacier-hic.github.io/glacier-ml-fno/models/choosing/#size-and-speed)).

## Using it

**Training config:**

```yaml
# workflow_torch/config.yaml
model_type: fno
hidden_channels: 16
n_modes: [32, 32, 16, 16]     # [x, y, eta, tau]
# no windowing: block -> trajectory, the only mode allowed for fno
```

**Python: load and predict:**

```python
import torch
from neuralop.models import FNO
from glacierfno.data import build_source
from glacierfno.eval import run_inference
from glacierfno.norm_utils import Normalizer

model_dir = "workflow_torch/checkpoints"          # what train.py wrote
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FNO.from_checkpoint(model_dir, "best_model", map_location=device).to(device).eval()
normalizer = Normalizer.load(f"{model_dir}/normalizer.npz")

src, grid = build_source(["data/cache/osdf/fno4hic/test/glacierfno/AuAu_0_10_hydro/"
                          "AuAu_0_10_glacierfno_test_0002.h5"])
pred, true = run_inference(model, "torch", device, src[0:2], normalizer, batch_size=1)
print(pred.shape)        # (2, 4, 64, 64, 32, 111): tau_1 .. tau_111, physical units
```

`from_checkpoint` rebuilds the model from `best_model_metadata.pkl` (the constructor arguments that `BaseModel` records) and loads `best_model_state_dict.pt`. `run_inference` builds the input as training did (the initial condition repeated, normalized) and returns prediction and truth in physical units. Because the joint FFT mixes `$\tau$` in both directions, a plain FNO can only be trained in the `trajectory` mode; `validate_windowing` refuses an autoregressive window for it before any data is read ([Trajectory or autoregressive](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/index.md)).

## What the fork changes, and why

The PyTorch models live in a minimal fork of [neuraloperator](https://github.com/neuraloperator/neuraloperator) 2.0.0, vendored as [`external/neuraloperator-4d-2.0.0/`](https://github.com/glacier-hic/glacier-ml-fno/tree/main/external/neuraloperator-4d-2.0.0) under its own MIT license and imported as `neuralop`. The record of the initial 4D work is [`doc4dImp/Fno4dPlan.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/doc4dImp/Fno4dPlan.md) and [`doc4dImp/Fno4dImplementation.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/doc4dImp/Fno4dImplementation.md); the README's "Fork modifications" section logs the later changes.

| Change                                                                                                                                                             | Files                                               | Why                                                                                                                                                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **4D derivatives.** `FiniteDiff` and `FourierDiff` accept `dim=4`, with a new `dt()`, `periodic_in_t`, and 4D `laplacian`, `gradient`, `divergence`                | `neuralop/losses/differentiation.py`                | Upstream stopped at three dimensions. An `$H^1$` loss needs `$\partial_\tau u$` as well as the spatial derivatives                                                                                                         |
| **4D Sobolev losses.** `H1Loss(d=4)` and `HdivLoss(d=4)`                                                                                                           | `neuralop/losses/data_losses.py`                    | Without them, time would have to be folded into the channels and errors in `$\partial_\tau u$` would not be penalized                                                                                                      |
| **`min_save_epoch` in `Trainer.train()`**                                                                                                                          | `neuralop/training/trainer.py`                      | The earlier monkey-patch blocked the checkpoint write before `min_save_epoch` but not the update of the best metric, so an early unstable minimum could prevent every later best-save. Both are now gated by one condition |
| **New models** `FNOTauEta`, `CausalFNO4D`, `CausalFNO4DTauEta`, `LogLoTauEta`, and the τ/η embedding helpers (`sinusoidal_tau_embedding`, `TauBias`, `EtaBias`, …) | `neuralop/models/`, `neuralop/layers/embeddings.py` | The structure of a heavy-ion evolution: the pages that follow                                                                                                                                                              |

`neuralop/models/fno.py` and `neuralop/layers/spectral_convolution.py` were already generic in the number of dimensions and are unchanged. Three choices of the 4D extension are worth knowing: the 4D Laplacian is the Euclidean sum `$\partial_x^2 + \partial_y^2 + \partial_z^2 + \partial_t^2$` (the one an `$H^1$` norm needs, not the d'Alembertian); `curl` raises `NotImplementedError` in 4D; and Fourier continuation (`use_fc`) is not supported in 4D. The new model forwards accept and ignore extra keyword arguments, because the neuralop `Trainer` calls `model(**sample)` with the target `y` in the batch.

## Credits

The FNO, its layers, the trainer and the losses are the work of the neuraloperator authors, Kossaifi, Kovachki, Li et al. If you use the PyTorch models, cite the library paper ([arXiv:2412.10354](https://arxiv.org/abs/2412.10354)), the practical guide ([arXiv:2512.01421](https://arxiv.org/abs/2512.01421)) and the neural-operator paper ([JMLR 24, 89 (2023)](https://arxiv.org/abs/2108.08481)); the BibTeX entries are on [Credits and citing](https://glacier-hic.github.io/glacier-ml-fno/about/credits/index.md). Upstream documentation: [neuraloperator.github.io](https://neuraloperator.github.io/dev/index.html).
