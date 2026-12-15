# LOGLO trunk: LogLoTauEta

`LogLoTauEta` is a spatial operator for one `$\tau$` slice at a time, built to keep small transverse structure that a truncated spectral convolution throws away. Each layer has three branches: the global spectral convolution of [`CausalFNO4D`](https://glacier-hic.github.io/glacier-ml-fno/models/causal/index.md), a spectral convolution on spatial patches that keeps every mode inside the patch, and a high-frequency stream carried from the input. `$\tau$` is a batch axis: by default no layer mixes `$\tau$`, so the model is Markovian and one rollout step is exactly the training computation. The design follows LOGLO-FNO ([arXiv:2504.04260](https://arxiv.org/abs/2504.04260)); the code is [`neuralop/models/loglo_tau_eta.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/neuralop/models/loglo_tau_eta.py) and the full reference for every setting is [`docs/README_Iter_LogLo.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_Iter_LogLo.md).

## Physical motivation

A jet deposits energy and momentum in a narrow region, and its wake is a localized, high-wavenumber, transverse perturbation of the medium. A global spectral convolution keeps only the lowest modes; at `n_modes: [32, 32, 16, 16]` on the 64 × 64 transverse grid nothing shorter than about 1.55 fm passes a layer ([n_modes](https://glacier-hic.github.io/glacier-ml-fno/models/fno4d/#n_modes-what-is-kept-per-axis)). Raising the global mode count is expensive. LOGLO adds two cheaper paths for the short wavelengths:

- **local**: patch FFTs keep every mode of a small patch, so a 16 × 16 × 8 patch resolves wavelengths the global branch never sees, at a fraction of the cost of more global modes;
- **high-frequency propagation**: the residual `$x - \mathrm{smooth}(x)$`, taken once before the lifting and re-injected at every depth, so that successive low-mode convolutions do not smooth the texture away.

The jet-source plan ([`PLAN_jet_source.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_jet_source.md)) assumes such a trunk and an iterative one-step operator; this is why the trunk was built first ([`PLAN_LogLo_CNO.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_LogLo_CNO.md) §0). The jet source itself is not implemented.

## The construction

Write `$z$` for the hidden state of one `$\tau$` slice, shape `$(C, X, Y, Z)$` (the code folds `$\tau$` into the batch). Before the lifting, the high-frequency part of the physical input is extracted with an average pool of size `$p$` = `hfp_pool` and a trilinear upsampling back to the grid:

`$x_{\mathrm{hf}} = x - \mathrm{up}\big(\mathrm{AvgPool}_p(x)\big).$`

The same pointwise lifting `$P$` maps both streams, each with the four τ/η channels appended: `$z_0 = P[x, \phi]$` and `$z'_0 = P[x_{\mathrm{hf}}, \phi]$`. Layer `$\ell$` (`LogLoBlock`) computes

`$\begin{aligned} g &= \mathrm{MLP}_g\big(\sigma(\mathcal{K}^{\mathrm{glob}} z + W_g z)\big) + S_g z, \\ l &= \mathrm{MLP}_l\big(\sigma(\mathcal{K}^{\mathrm{patch}} z + W_l z)\big) + S_l z, \\ z' &\leftarrow \mathrm{MLP}_h(z'), \\ z &\leftarrow z + \sigma\Big(\tfrac{1}{3}\,(g + l + z')\Big), \end{aligned}$`

where `$\mathcal{K}^{\mathrm{glob}}$` is a 3D `SpectralConv` over `$(x, y, \eta_s)$` with `n_modes_spatial` (the same as `CausalFNO4D`'s), `$\mathcal{K}^{\mathrm{patch}}$` the same on non-overlapping patches of size `patch_size` with all their modes, `$W$` pointwise linear maps, `$S$` per-channel gates without bias, each `$\mathrm{MLP}$` a pointwise two-layer MLP with a residual, and `$\sigma$` the GELU (left out in the last layer). After each layer the `TauBias`/`EtaBias` refresh of [`FNOTauEta`](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/index.md) is added, and a pointwise Linear–GELU–Linear projects to the four output channels.

Three choices in the code differ from the paper or from the drafts, each for a measured reason ([`PLAN_LogLo_CNO_deviations.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_LogLo_CNO_deviations.md)):

| Choice                                                                                 | Reason                                                                                                                                                                                                                                                                   |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| The branches are **averaged** (`branch_sum: mean`), not summed as in the paper's Eq. 2 | The sum enters a residual stream, so the increment grows with the number of branches and compounds over depth: at 7 layers the output standard deviation at initialization was 28.7 with the global branch alone and 657 with all three (D5)                             |
| Pointwise maps are `nn.Linear`, not `nn.Conv3d(k=1)`                                   | cuDNN picks a 1×1 Conv3d algorithm per batch shape; the same weights on 1 and 9 slices differed by 3.8e-4 relative, against 8.7e-8 for `Linear`. With `$\tau$` in the batch this would break the independence of the slices that a growing-prefix rollout relies on (D2) |
| `n_modes_local` defaults to `patch_size`                                               | `n_modes` counts all modes centred on zero and halves the last axis itself; the draft's pre-halved `(Px//2, Py//2, Pz//2+1)` kept 6.7 times fewer modes than the patch has                                                                                               |

### Markovian by default

With `causal: false`, the default, there is no temporal stage: output slice `$k$` depends only on input slice `$k$`. One weight set therefore runs at any `T`, `T = 1` for a single rollout step or the whole trajectory at once, and the model cannot leak a target under any windowing mode. Computed alone, every slice matches the full-tensor result to about `$10^{-7}$` ([README_Iter_LogLo.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_Iter_LogLo.md) §5).

`causal: true` adds, after each layer, the dilated left-padded `Conv1d` along `$\tau$` of `CausalFNO4D`: `$n_{\text{layers}}\,(C^2 K + C)$` = 3,696 parameters at `$C = 16$`, `$K = 2$`, 7 layers, and a receptive field of 128 steps. It exists to measure whether mixing in `$\tau$` helps. A non-causal temporal convolution is not offered, because it is the configuration that leaks under teacher-forced training. `causal: true` with a window of 1 (`windowing: pair`) is refused at config load: the convolution would see only padding.

## Parameters

| Key in `loglo_tau_eta:`              | Default        | Meaning and choice                                                                                                                                                                                                                     |
| ------------------------------------ | -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `n_modes_spatial`                    | `n_modes[:3]`  | global-branch modes over `$(x, y, \eta_s)$`. The first three entries of the 4D setting keep the same `$\lvert k_\eta\rvert$` band: the rfft halving removes the redundant half of a real spectrum, not resolution (`eta_band_limit()`) |
| `patch_size`                         | `[16, 16, 8]`  | local patches; must divide the grid exactly, after any `downsample.spatial_factor` (checked at every forward)                                                                                                                          |
| `n_modes_local`                      | `patch_size`   | modes per patch; an explicit value is for ablations                                                                                                                                                                                    |
| `n_layers`                           | 7              | spatial depth only (with `causal: false`)                                                                                                                                                                                              |
| `causal`                             | `false`        | `true` adds the causal temporal convolution                                                                                                                                                                                            |
| `use_local_branch`, `use_hfp_branch` | `true`, `true` | switch the two LOGLO branches; both off leaves a 3D spatial operator with τ/η conditioning                                                                                                                                             |
| `branch_sum`                         | `mean`         | `sum` is the paper's form, kept for comparison                                                                                                                                                                                         |
| `hfp_pool`                           | 4              | pool size of the high-frequency extractor                                                                                                                                                                                              |
| `hfp_noise_alpha`                    | 0.025          | input noise scaled by the high-frequency statistics, in training only; 0 disables it                                                                                                                                                   |
| `use_checkpoint`                     | `false`        | gradient checkpointing per layer: recompute instead of storing activations                                                                                                                                                             |
| `factorization`, `rank`              | `tucker`, 0.05 | passed to `SpectralConv`                                                                                                                                                                                                               |
| `tau_max`, `eta_max`                 | 12.4, 4.0      | embedding scales; must cover the grid; `workflow_torch` sets a missing `eta_max` from the grid ([τ/η page](https://glacier-hic.github.io/glacier-ml-fno/models/tau-eta/#the-construction))                                             |
| `use_delta_tau`                      | `false`        | two more channels with the local `$\Delta\tau$`; inert on a uniform grid                                                                                                                                                               |
| `local_branch`                       | `spectral`     | `cno` is reserved for an alias-free local branch and raises `NotImplementedError`                                                                                                                                                      |

At `hidden_channels: 16`, `n_modes_spatial=(32, 32, 16)`, `patch_size=(16, 16, 8)` and 7 layers the model has 1,087,465 parameters, 935,803 with both branches off. The branches cost far more in time and memory than in parameters: in the 2×2 runs recorded in [`PLAN_LogLo_CNO_deviations.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_LogLo_CNO_deviations.md) the epoch time grew 2.8 times (123 s to 341 s) and the run needed gradient checkpointing to fit ([Memory on unified-memory GPUs](https://glacier-hic.github.io/glacier-ml-fno/train/memory/index.md)).

Patch seams

The patches do not overlap, and their faces are hard periodicity boundaries for the local branch. A wake that crosses a patch face is an open risk (R4 in [`README_Iter_LogLo.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_Iter_LogLo.md)); look for a pattern with the patch period in a slice of prediction minus truth.

## Training

```yaml
# workflow_torch/config.yaml
model_type: loglo_tau_eta
hidden_channels: 16
n_modes: [32, 32, 16, 16]          # the first three are used
loglo_tau_eta:
  patch_size: [16, 16, 8]
  n_layers: 7
  causal: false
  tau_max: 12.4
  # eta_max: left out, the eta grid's outer edge (5.0 here)
  use_checkpoint: false
# one-step training on every (event, tau) pair:
windowing:
  mode: pair
  per_sample_start: true
```

Without the `windowing:` block the model is trained on the one-shot `trajectory` task. The four training setups and what each one learns are on [Trajectory or autoregressive](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/index.md) and [Windowing](https://glacier-hic.github.io/glacier-ml-fno/train/windowing/index.md).

## Construction and inference in Python

```python
import torch
from neuralop.models import LogLoTauEta
from glacierfno.rollout import rollout_from_ic
from glacierfno.norm_utils import Normalizer
from glacierfno.data import build_source

model_dir = "workflow_torch/checkpoints"          # a loglo_tau_eta run
device = torch.device("cuda")
model = LogLoTauEta.from_checkpoint(model_dir, "best_model",
                                    map_location=device).to(device).eval()
normalizer = Normalizer.load(f"{model_dir}/normalizer.npz")

src, grid = build_source(["path/to/test_file.h5"])  # the grid the model was trained on
ic = src[0:2][..., :1]                             # (2, 4, X, Y, Z, 1): the initial condition
pred = rollout_from_ic(model, ic, n_steps=10, normalizer=normalizer, device=device,
                       tau_min=grid["tau_min"], dtau=grid["dtau"])
print(pred.shape)                                  # (2, 4, X, Y, Z, 10), physical units
```

A model built directly takes the same arguments as the config block, plus the grid:

```python
model = LogLoTauEta(
    in_channels=4, out_channels=4, hidden_channels=16,
    n_modes_spatial=(32, 32, 16), patch_size=(16, 16, 8), n_layers=7,
    tau_max=12.4, eta_max=5.0,
    tau_min=grid["tau_min"], dtau=grid["dtau"], eta_min=grid["eta_min"], deta=grid["deta"],
)
y = model(x)            # x: (B, 4, X, Y, Z, T) with any T
```

A `trajectory`-trained `LogLoTauEta` is run with `run_inference` instead, in one call, as on the [FNO page](https://glacier-hic.github.io/glacier-ml-fno/models/fno4d/#using-it).

## Status and other backends

The trunk, its settings and all training setups are implemented and smoke-trained. The recorded comparisons are on the one-shot `trajectory` task only, where a Markovian model is at its weakest, and on 40 training events; the one-step version of the 2×2 has not been run ([Choosing a model](https://glacier-hic.github.io/glacier-ml-fno/models/choosing/index.md)). The CNO local branch is unimplemented by design.

`neuralop_mlx.models.LogLoTauEta` and `eta_band_limit` are ported and compared with PyTorch in the MLX tests; `neuralop_mlx.load_loglo_from_torch` transfers a trained checkpoint, densifying the Tucker factors ([MLX and C++](https://glacier-hic.github.io/glacier-ml-fno/mlx/index.md)). `workflow_mlx/train.py` does not train it yet, and the C++ library has no LOGLO model.
