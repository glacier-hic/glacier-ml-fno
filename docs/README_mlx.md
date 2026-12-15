# neuralop_mlx — FNO on Apple Silicon (MLX)

MLX port of the 4D Fourier Neural Operator from `external/neuraloperator-4d-2.0.0`.  
Runs on Apple Silicon Metal GPU via [MLX](https://github.com/ml-explore/mlx).  
The package lives in `python/neuralop_mlx/`; the PyTorch training is
[`workflow_torch/train.py`](../workflow_torch/train.py).

---

## Why this port exists

PyTorch's MPS backend does not support the complex-domain FFT operations that
FNO requires (`rfftn`, `irfftn`, `fftshift`/`ifftshift`). MLX 0.16+ provides
these natively and dispatches them to Metal, giving full GPU acceleration on
M-series chips.

---

## Installation

### 1. Create or reuse a conda environment with MLX

```bash
conda create -n fno_env_mlx python=3.13
conda activate fno_env_mlx
pip install mlx>=0.16          # Metal GPU backend
```

### 2. Install the package in editable mode

```bash
cd ~/glacier-ml-fno
pip install -e "python[osdf,mlx]"
```

(`bash tools/install/install.sh --conda` does the same on a Mac: it adds the `mlx`
extra there.)

**Important:** install the `python/` directory, whose `pyproject.toml` lists both
packages (`glacierfno*`, `neuralop_mlx*`), not `python/neuralop_mlx/` on its own.

This makes `import neuralop_mlx` available anywhere in the environment.

### 3. Verify

```bash
python -m pytest tests/test_weight_transfer.py tests/test_layers_mlx.py \
    tests/test_fno_model_mlx.py tests/test_training_mlx.py \
    tests/test_compare_torch_mlx.py tests/test_causal_fno_4d_mlx.py \
    tests/test_loglo_tau_eta_mlx.py tests/test_compare_causal_loglo_torch_mlx.py \
    tests/test_workflow_model_mlx.py -v
# Expected: 219 passed
```

(`pytest tests/` collects the whole directory, which includes data-pipeline
scripts that parse their own argv and abort collection. List the MLX files.)

---

## Training

The MLX training scripts (`train/test_train_mlx.py` and the other `train/*_mlx.py`)
were removed in the glacier-ml-fno cleanup; they are in the tag `fno4d-final`. An MLX
counterpart of `workflow_torch/` is planned in
[`workflow_mlx/PLAN_train_mlx.md`](../workflow_mlx/PLAN_train_mlx.md); its model
selector `workflow_mlx/_model.py` exists. Until then, train with the `Trainer` below
or in PyTorch, and move the weights with `load_from_torch`.

---

## API reference

### Model

```python
from neuralop_mlx.models import FNO
# or
from neuralop_mlx import FNO

model = FNO(
    n_modes         = [32, 32, 16, 16],  # one entry per spatial dim
    in_channels     = 4,
    out_channels    = 4,
    hidden_channels = 16,
    n_layers        = 4,                 # number of FNO blocks
    lifting_channel_ratio   = 2,         # lifting MLP width = ratio * hidden
    projection_channel_ratio= 2,         # projection MLP width = ratio * out
    positional_embedding    = "grid",    # "grid" or None
)

import mlx.core as mx
x   = mx.array(...)     # shape (batch, in_channels, d0, d1, d2, d3)
out = model(x)          # shape (batch, out_channels, d0, d1, d2, d3)
mx.eval(out)            # MLX is lazy; materialise before reading values
```

`n_modes` length determines dimensionality: 2-element → 2D, 4-element → 4D, etc.

### Weight transfer from a trained PyTorch model

`load_from_torch` copies all weights from a trained PyTorch FNO into an MLX
FNO that was constructed with the same architecture. Both models must share
the same `n_modes`, `in_channels`, `out_channels`, `hidden_channels`,
`n_layers`, and `projection_channel_ratio`.

```python
from neuralop_mlx import load_from_torch

# From a live PyTorch model object
mlx_model = load_from_torch(pt_model, mlx_model)

# From a checkpoint saved with torch.save(model.state_dict(), path)
mlx_model = load_from_torch("best_model.pth", mlx_model)

# From a wrapped checkpoint dict {"model_state_dict": state_dict, ...}
mlx_model = load_from_torch("checkpoint.pt", mlx_model)
```

The function handles all layout differences automatically:

| PyTorch parameter | MLX parameter | Transform applied |
|---|---|---|
| `convs[i].weight.tensor` (complex64) | `convs[i].weight_r` + `weight_i` (float32) | split real/imag |
| `convs[i].weight.core` + `weight.factors.factor_N` (Tucker/TFNO) | `convs[i].weight_r` + `weight_i` (float32) | `tl.tucker_to_tensor` then split real/imag |
| `convs[i].bias` shape `(C,1,…,1)` | `convs[i].bias` shape `(1,C,1,…,1)` | reshape |
| `fno_skips[i].conv.weight` shape `(out,in,1)` | `fno_skips[i].linear.weight` shape `(out,in)` | squeeze last dim |
| `channel_mlp[i].fcs[j].weight` shape `(out,in,1)` | `channel_mlps[i].fcs[j].weight` shape `(out,in)` | squeeze last dim |
| `channel_mlp_skips[i].weight` shape `(1,C,1,…,1)` | `mlp_skips[i].alpha` shape `(C,)` | flatten |
| `lifting.fcs[j].weight` shape `(out,in,1)` | `lifting.fcs[j].weight` shape `(out,in)` | squeeze last dim |

`load_from_torch` returns the same `mlx_model` object with weights updated
in place and calls `mx.eval()` so arrays are immediately materialised.

### Losses

```python
from neuralop_mlx import LpLoss, H1Loss

l2   = LpLoss(d=4, p=2)              # relative L2, last 4 spatial dims
h1   = H1Loss(d=4, periodic_in_x=True, periodic_in_y=True,
              periodic_in_z=True, periodic_in_t=True)

loss = h1(pred, target)   # both shape (batch, channels, d0, d1, d2, d3)
```

`d` must match the number of spatial dimensions (max 4).

### Optimizer

```python
from neuralop_mlx import AdamW

optimizer = AdamW(lr=8e-3, weight_decay=1e-4)
# betas and eps can also be set: AdamW(lr=..., betas=(0.9, 0.999), eps=1e-8)
```

This is a thin wrapper around `mlx.optimizers.AdamW`. The `params` argument
(present in the PyTorch version) is accepted but ignored — MLX optimizers
receive parameters at update time, not at construction.

### Trainer

```python
from neuralop_mlx import Trainer
from neuralop_mlx.training import cosine_annealing

scheduler = cosine_annealing(lr, T_max=30)   # per epoch, as torch's CosineAnnealingLR

trainer = Trainer(
    model         = model,
    n_epochs      = 50,
    device        = 'gpu',       # 'gpu' targets Metal; 'cpu' for CPU fallback
    eval_interval = 2,
    verbose       = True,
)

trainer.train(
    train_loader  = train_loader,   # PyTorch DataLoader returning dicts {x, y}
    test_loaders  = {100: test_loader},
    optimizer     = optimizer,
    scheduler     = scheduler,
    training_loss = h1,
    eval_losses   = {'h1': h1, 'l2': l2},
    save_dir      = './ckpt',
    save_best     = '100_l2',       # key from eval_losses to track for best model
)
```

#### Checkpoint save / load (MLX native format)

```python
trainer.checkpoint(save_dir='./ckpt', name='my_model')
# writes ./ckpt/my_model.safetensors

trainer.load_checkpoint(save_dir='./ckpt', name='my_model')
```

Checkpoints are stored in safetensors format via `mx.save_safetensors` /
`mx.load`. To instead load a checkpoint from the PyTorch training run, use
`load_from_torch` (see above).

### DataLoader compatibility

The Trainer accepts PyTorch `DataLoader` objects. Batches can be:
- `dict` with keys `"x"` and `"y"` (used in `test_train_mlx.py`)
- `(x, y)` tuples

Values can be numpy arrays or `mx.array`; the Trainer converts numpy to
`mx.array` automatically.

---

## Migrating from the PyTorch version

| PyTorch (`neuralop`)           | MLX (`neuralop_mlx`)                   | Notes |
|-------------------------------|----------------------------------------|-------|
| `from neuralop.models import FNO` | `from neuralop_mlx.models import FNO` | Same constructor signature |
| `from neuralop.training.trainer import Trainer` | `from neuralop_mlx import Trainer` | Same `train()` signature |
| `from neuralop.losses import LpLoss, H1Loss` | `from neuralop_mlx import LpLoss, H1Loss` | Same call signature |
| `torch.optim.AdamW(model.parameters(), lr=…)` | `AdamW(lr=…)` | Params not passed at construction |
| `out = model(x)` | `out = model(x); mx.eval(out)` | MLX is lazy: must call `mx.eval()` |
| `loss.backward(); opt.step()` | handled by `Trainer` internally | Uses `mlx.nn.value_and_grad` |
| `torch.mps.empty_cache()` | not needed | MLX manages Metal memory automatically |
| `torch.FloatTensor(arr)` | `mx.array(arr.astype(np.float32))` | |
| `model.state_dict()` / `torch.save` | `trainer.checkpoint(...)` | MLX saves safetensors |
| loading a `.pt` / `.pth` checkpoint | `load_from_torch(path, mlx_model)` | automatic layout conversion |

### `projection_channel_ratio` changed meaning (bug fix)

The MLX `FNO` used to size its projection MLP as
`out_channels * projection_channel_ratio`; PyTorch uses
`projection_channel_ratio * hidden_channels`. At `hidden=32, out=4, ratio=2` that
built a `32 -> 8 -> 4` head where PyTorch builds `32 -> 64 -> 4`.

It is now `hidden_channels * projection_channel_ratio`, matching PyTorch. Transfers
and checkpoint loads were never affected — they overwrote the projection weights
with PyTorch's, and MLX `nn.Linear` adopts the shape of whatever array it is given
— so this only changes models **trained from scratch in MLX**, which now have the
wider (correct) head.

To rebuild a model the way a pre-fix version of this file did — for example to
load an MLX-native checkpoint trained back then — pass the width explicitly:

```python
FNO(..., hidden_channels=32, out_channels=4, projection_channel_ratio=2,
    projection_channels=round(4 * 2))   # the old 32 -> 8 -> 4 head
```

`lifting_channel_ratio` was already correct; it now uses `int()` rather than
`round()` so fractional ratios match PyTorch exactly too.

### Constructor arguments present in PyTorch FNO but not in MLX FNO

These PyTorch-only features are **not implemented** (all default to their
original default values, i.e. dense weights):

| Argument | PyTorch default | Status in MLX |
|----------|----------------|---------------|
| `factorization` | `None` | Not a constructor arg in MLX; TFNO checkpoints load via `load_from_torch` (see Known gaps §1) |
| `rank` | `1.0` | Not applicable |
| `fixed_rank_modes` | `False` | Not applicable |
| `max_n_modes` | `None` | Not implemented |
| `conv_module` | `SpectralConv` | Not swappable |
| `fno_block_precision` | `"full"` | Not implemented |
| `stabilizer` | `None` | Not implemented |
| `output_scaling_factor` | `None` | Not implemented |

If your PyTorch script passes any of these, remove them when switching to the
MLX version — the MLX constructor will raise `TypeError`.

---

## Tested configurations

| Scenario | Test file | Status |
|----------|-----------|--------|
| 4D forward pass, arbitrary batch/spatial sizes | `test_fno_model_mlx.py` | Passing |
| 4D gradient flow (no NaN) | `test_fno_model_mlx.py` | Passing |
| 2D / 3D / 4D forward pass shape | `test_fno_model_mlx.py` | Passing |
| 4D training loop (loss decreases, checkpoint round-trip) | `test_training_mlx.py` | Passing |
| End-to-end training on real data (dAu 25 GeV, 4D hydro) | `train/test_train_mlx.py` (removed; tag `fno4d-final`) | Ran to completion; loss decreased; physics not validated |
| Per-layer shape and NaN checks (2D and 4D) | `test_layers_mlx.py` | Passing |
| SpectralConv 2D numerical parity vs PyTorch (max_diff < 1e-3) | `test_compare_torch_mlx.py` | Passing |
| Full FNO 2D output shape parity vs PyTorch | `test_compare_torch_mlx.py` | Passing |
| Gradient norm parity 2D vs PyTorch (within 20%) | `test_compare_torch_mlx.py` | Passing |
| Weight transfer from live PyTorch model (2D, 3D, 4D) | `test_weight_transfer.py` | Passing |
| Weight transfer from `.pth` checkpoint (bare and wrapped) | `test_weight_transfer.py` | Passing |
| Weight values match per-layer after transfer | `test_weight_transfer.py` | Passing |
| File/key error handling in `load_from_torch` | `test_weight_transfer.py` | Passing |
| TFNO Tucker weights → MLX inference, 2D/3D/4D parity (max diff < 1e-3) | `test_weight_transfer.py` | Passing |
| TFNO Tucker weights at very low rank (0.1) → MLX inference parity | `test_weight_transfer.py` | Passing |
| TFNO Tucker weights → MLX gradient flow (no NaN) | `test_weight_transfer.py` | Passing |
| TFNO Tucker checkpoint file round-trip | `test_weight_transfer.py` | Passing |
| `CausalFNO4D` / `CausalFNO4DTauEta` forward, causality, prefix truncation, T-independence | `test_causal_fno_4d_mlx.py` | Passing (34) |
| `LogLoTauEta` Markovian contract, η band, patch modes, HFP, gradient checkpointing | `test_loglo_tau_eta_mlx.py` | Passing (39) |
| All three 4D models vs PyTorch, dense **and** Tucker source (rel < 1e-5) | `test_compare_causal_loglo_torch_mlx.py` | Passing (29); measured ~5e-7 |
| LOGLO §5a 2x2 (4 cells) x `branch_sum` {mean, sum} vs PyTorch | `test_compare_causal_loglo_torch_mlx.py` | Passing (8) |
| `branch_sum` default and per-cell parameter counts agree with PyTorch | `test_compare_causal_loglo_torch_mlx.py` | Passing |
| MLX model factory: every `model_type` builds, forwards, absorbs `model(**sample)` | `test_workflow_model_mlx.py` | Passing (32) |
| `tau_grid_origin` agrees with the torch factory across all windowing modes | `test_workflow_model_mlx.py` | Passing |
| 4D models: one training step updates every parameter; checkpoint holds every parameter | `test_training_mlx.py` | Passing |
| MLX FNO lifting/projection widths equal PyTorch's, asserted on the constructed model | `test_weight_transfer.py` | Passing (10) |
| A transfer copies weights without reshaping the target model | `test_weight_transfer.py` | Passing |
| A mismatched architecture raises instead of transferring partially | `test_weight_transfer.py` | Passing |

### The 4D model family

| Model | MLX file | Notes |
|-------|----------|-------|
| `CausalFNO4D` | `models/causal_fno_4d.py` | 3D spectral conv per τ + dilated **left-padded** Conv1d along τ. Causality is structural; `verify_causality()` is the guard. |
| `CausalFNO4DTauEta` | `models/causal_fno_4d.py` | The above + 4 sinusoidal τ/η input channels and a per-block `TauBias`/`EtaBias` refresh. Accepts a per-sample `(B, T)` τ grid. |
| `LogLoTauEta` | `models/loglo_tau_eta.py` | LOGLO trunk: global + per-patch local spectral branches + an HFP recurrent state. T is a pure batch axis unless `causal=True`. Carries `use_local_branch` / `use_hfp_branch` (the §5a 2x2) and `branch_sum='mean'` (deviation D5 — the branches are averaged, not summed, so the residual increment does not scale with the branch count). |

All three are dense-weight: `factorization='tucker'` **raises** rather than being
silently ignored. A *trained* Tucker checkpoint still transfers exactly — the
loaders densify the factors — so this affects training from scratch only. At the
production config (`hidden_channels=16`, `n_modes_spatial=(32,32,16)`,
`patch_size=(16,16,8)`, `n_layers=7`) a dense `LogLoTauEta` carries ~17.5x the
parameters of a `rank=0.05` torch one (~150 MB of weights, plus ~300 MB of AdamW
state). Scale `hidden_channels` / `n_modes_spatial` down for MLX training runs.

```python
from neuralop_mlx import LogLoTauEta, load_loglo_from_torch

model = LogLoTauEta(
    in_channels=4, out_channels=4, hidden_channels=16,
    n_modes_spatial=(32, 32, 16), patch_size=(16, 16, 8),
    tau_min=0.58, dtau=0.1, eta_min=-5.0, deta=0.3125,
)
load_loglo_from_torch("best_model.pt", model)   # Tucker densified on the way in
y = model(x)                                    # (B, 4, X, Y, Z, T) -> same
```

---

## Known gaps and open issues

### 1. TFNO inference is supported; TFNO training is not

MLX can load a pre-trained Tucker-factorized TFNO checkpoint and run inference
with outputs numerically identical to the original model (max diff < 1e-3 over
float32 FFT chains). What it cannot do is **train** with Tucker/CP/TT
factorized weights, because no MLX equivalent of `tltorch.FactorizedTensor`
exists.

**Why PyTorch MPS cannot help here either:** PyTorch's MPS backend has no
working `complex64` support — `torch.einsum` with complex tensors crashes at
the Metal gather layer (PyTorch issues [#90019][mps-c64],
[#119088][mps-c64-2], [#143140][mps-einsum]). Tucker contractions in
`tltorch` go through `tl.einsum` on complex weights, so TFNO is also broken on
MPS. MLX avoids this entirely by splitting weights into real/imaginary `float32`
pairs at the storage level.

**Loading a TFNO checkpoint for inference:**

```python
from neuralop_mlx import FNO, load_from_torch

# Construct a standard dense MLX FNO with the same architecture as the TFNO
mlx_model = FNO(
    n_modes=[32, 32, 16, 16], in_channels=4, out_channels=4,
    hidden_channels=64, n_layers=4, projection_channel_ratio=2,
)

# load_from_torch detects Tucker keys automatically and reconstructs
# the dense weight via tl.tucker_to_tensor before assigning weight_r/weight_i
load_from_torch("tfno_checkpoint.pth", mlx_model)

# Inference output is numerically identical to the TFNO forward pass
out = mlx_model(x)
```

`tensorly` must be installed (`pip install tensorly`) for the Tucker
reconstruction. It is already present in any environment that has `tltorch`.

**What is and isn't preserved after loading:**

| Property | Preserved? |
|----------|-----------|
| Output values (forward-pass parity, max diff < 1e-3) | ✅ Yes |
| Parameter count / memory footprint | ❌ No — MLX stores full dense weights |
| Tucker structure for continued training | ❌ No — training updates dense weights |

The compression benefit of Tucker factorization is realised during PyTorch
training. Once loaded into MLX, the model runs at full (dense) memory
footprint. For pure inference on Apple Silicon this is fine; for continued
training with Tucker regularisation, the original PyTorch TFNO must be used.

[mps-c64]: https://github.com/pytorch/pytorch/issues/90019
[mps-c64-2]: https://github.com/pytorch/pytorch/issues/119088
[mps-einsum]: https://github.com/pytorch/pytorch/issues/143140

### 2. The learning-rate schedule is stepped per epoch

`trainer.train(scheduler=...)` takes a callable `epoch -> lr`, evaluated at the start of
every epoch and written into `optimizer.learning_rate`, or an object with `.step()`, called
after every epoch: the PyTorch Trainer's per-epoch `scheduler.step()`.
`neuralop_mlx.training.cosine_annealing(lr, T_max)` equals PyTorch's
`CosineAnnealingLR(optimizer, T_max)`, past `T_max` too. Until 2026-12 the scheduler was
accepted and never used, so every MLX run trained at a constant learning rate.

`mlx.optimizers.cosine_decay` and its relatives count optimizer *updates* (batches), not
epochs: as `scheduler=` they would be read per epoch, and as the optimizer's
`learning_rate=` they reach zero after that many batches (with 10 batches per epoch,
`cosine_decay(lr, 30)` is 0 from the fourth epoch on). The Trainer refuses both at once.

### 3. No mixed-precision (float16) path

`Trainer(mixed_precision=True)` is accepted but does nothing. MLX's
`mx.float16` does not support complex numbers, so the spectral contraction
runs in float32 throughout. No float16 speed-up is available.

### 4. No wandb or distributed training

`Trainer(wandb_log=True)` and `Trainer(use_distributed=True)` print a warning
and are otherwise ignored.

### 5. H1Loss periodic assumption

`H1Loss` uses `mx.roll` (periodic finite differences) by default for all
spatial axes. Non-periodic boundaries use a replicated-boundary approximation
that differs slightly from the PyTorch H1Loss non-periodic implementation.

### 6. MLX 0.31.2 `at[].add` multi-dim stride bug (workaround in place)

In MLX 0.31.2, `array.at[s1, s2, slice1, slice2].add(val)` computes wrong
source strides when two or more non-trivial slice dimensions are present.
`SpectralConvND` works around this by using `mx.pad` instead of a scatter
operation. If a future MLX release fixes the bug, the `mx.pad` approach
remains correct but could be replaced with a direct scatter for clarity.

### 7. No end-to-end MLX training test

The end-to-end training script `train/test_train_mlx.py` (removed; tag
`fno4d-final`) read data files from `/path/to/FNO_Hydro_Data/flat/` and was never
part of the automated test suite.

Training has been run to completion on real data (dAu 25 GeV minimum-bias,
4D hydrodynamic fields). The training loop runs without errors and the loss
decreases over epochs. **No physics validity check has been performed yet** —
the model output has not been compared to reference hydrodynamic solutions or
checked for conservation law compliance.

---

## Implementation notes

### FNOBlocks activation order

The MLX FNOBlocks forward exactly matches the PyTorch
`forward_with_postactivation` logic:

- Both skip connections (`fno_skip` and `mlp_skip`) are computed from the
  block's **original input** `x` before any operations in that layer.
- GELU is applied after the spectral conv + FNO skip, and again after the
  channel MLP + MLP skip, **but only for non-final layers**. The last layer
  returns without any trailing activation.

### Complex weight storage

PyTorch stores SpectralConv weights as a single `complex64` tensor
(`DenseTensor`). MLX's AdamW uses `g * g` (complex multiply) rather than
`|g|²` for the variance estimate, which produces NaN gradients with complex
weights. The MLX implementation stores `weight_r` and `weight_i` as separate
`float32` arrays so that standard real-valued optimizers work correctly.

---

## File layout

```
glacier-ml-fno/
├── python/
│   ├── pyproject.toml          # install from here: pip install -e "python[mlx]"
│   └── neuralop_mlx/           # installable MLX package
│       ├── __init__.py             # exports FNO, Trainer, LpLoss, H1Loss, AdamW, load_from_torch
│       ├── models/fno.py           # FNO model (also fno_tau_eta, causal_fno_4d, loglo_tau_eta)
│       ├── layers/
│       │   ├── spectral_convolution.py   # SpectralConvND (core FFT layer)
│       │   ├── fno_block.py              # FNOBlocks
│       │   ├── channel_mlp.py            # ChannelMLP
│       │   ├── embeddings.py             # GridEmbeddingND
│       │   └── skip_connections.py       # linear / soft-gating / identity skips
│       ├── training/
│       │   ├── trainer.py          # Trainer
│       │   ├── losses.py           # LpLoss, H1Loss
│       │   └── adamw.py            # AdamW wrapper
│       ├── weight_transfer.py      # load_from_torch
│       └── utils.py                # count_model_params
├── workflow_mlx/
│   └── _model.py               # MLX model selector (build_model)
└── tests/
    ├── test_layers_mlx.py      # per-layer unit tests
    ├── test_fno_model_mlx.py   # full FNO shape/gradient tests
    ├── test_training_mlx.py    # Trainer + loss unit tests
    ├── test_compare_torch_mlx.py  # numerical PyTorch vs MLX comparison
    └── test_weight_transfer.py    # load_from_torch tests (2D/3D/4D, file/live)
```

---

## τ/η Positional Embedding — `FNOTauEta` (MLX)

See the root `README.md` for the physics motivation and design rationale.

### Training (MLX)

```python
import mlx.core as mx
import mlx.nn as nn
from neuralop_mlx.models import FNOTauEta
from neuralop_mlx.models.fno_tau_eta import make_tau_tensor, make_eta_tensor
from neuralop_mlx.training import Trainer
from neuralop_mlx.training.losses import LpLoss

model = FNOTauEta(
    in_channels=4,
    out_channels=4,
    hidden_channels=32,
    n_modes=(8, 8, 4, 6),  # (mx, my, m_eta, m_tau)
    n_layers=6,
    tau_max=12.4,
    eta_max=4.0,
)

# Reconstruct coordinate tensors from NormFn3d metadata
tau = make_tau_tensor(tau_min=0.4, dtau=0.076, n_tau=128)  # (T,)
eta = make_eta_tensor(eta_min=-4.0, deta=0.25,  n_eta=32)  # (Z,)

# FNOTauEta expects tau / eta passed on each forward call.
# Wrap the call so the Trainer's training loop can use a standard interface:
class FNOTauEtaWrapped(nn.Module):
    def __init__(self, base, tau, eta):
        super().__init__()
        self.base = base
        self.tau  = tau
        self.eta  = eta
    def __call__(self, x):
        return self.base(x, tau=self.tau, eta=self.eta)

wrapped = FNOTauEtaWrapped(model, tau, eta)

trainer = Trainer(model=wrapped, verbose=True)
trainer.train(
    train_loader=train_loader,
    test_loaders={"test": test_loader},
    training_loss=LpLoss(d=4, p=2),
    eval_losses={"l2": LpLoss(d=4, p=2)},
    optimizer_params={"lr": 1e-3},
    n_epochs=200,
    save_dir="./ckpt",
)
# Checkpoint written to ./ckpt/model.safetensors
# tau_max and eta_max are stored as "_tau_max" / "_eta_max" scalar entries.
```

### Inference / resume (MLX)

```python
import mlx.core as mx
import mlx.utils
from neuralop_mlx.models import FNOTauEta

# Reconstruct architecture (use the same hyperparams as training)
model = FNOTauEta(
    in_channels=4, out_channels=4, hidden_channels=32,
    n_modes=(8, 8, 4, 6), n_layers=6,
    tau_max=12.4, eta_max=4.0,
)

# Load checkpoint — tau_max / eta_max scalars are restored automatically
params = dict(mx.load("ckpt/model.safetensors"))
tau_max = float(params.pop("_tau_max", mx.array(model.tau_max)))
eta_max = float(params.pop("_eta_max", mx.array(model.eta_max)))
model.tau_max = tau_max
model.eta_max = eta_max
nested = mlx.utils.tree_unflatten(list(params.items()))
model.update(nested)
mx.eval(model.parameters())
```

`tau` and `eta` coordinate tensors are **not** stored in the checkpoint — only `_tau_max` / `_eta_max` are.  The physical grid parameters (`tau_min`, `dtau`, `eta_min`, `deta`) are not persisted automatically; `NormFn3d` is stateless and takes them as arguments on every call.  You must track them yourself (e.g. in your training YAML or read them from the grid parameters `glacierfno.data.build_source` returns).  Two options:

**Option A — the grid stored in the model**

A model constructed with `tau_min`, `dtau`, `eta_min` and `deta` builds the physical grid
itself when `tau` and `eta` are left out. Without those four, leaving them out raises
`ValueError`: there is no linspace fallback.

```python
pred = model(x)          # tau=None, eta=None → the model's own tau_min/dtau, eta_min/deta
mx.eval(pred)
```

**Option B — exact physical grid from your data / config**

```python
from neuralop_mlx.models.fno_tau_eta import make_tau_tensor, make_eta_tensor

# grid params come from build_source() or your training config
from glacierfno.data import build_source
_, grid = build_source("path/to/file.h5")
tau = make_tau_tensor(tau_min=grid["tau_min"], dtau=grid["dtau"], n_tau=x.shape[-1])
eta = make_eta_tensor(eta_min=grid["eta_min"], deta=grid["deta"], n_eta=x.shape[-2])

pred = model(x, tau=tau, eta=eta)
mx.eval(pred)
```

### Checkpointing details

The `Trainer.checkpoint()` method automatically writes `_tau_max` and `_eta_max`
as rank-0 float32 entries into the safetensors file whenever the model has
`tau_max` / `eta_max` attributes.  This makes the checkpoint self-contained:
the inference code can read the scales back without a separate config file.
