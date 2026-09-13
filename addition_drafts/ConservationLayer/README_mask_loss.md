# Fireball masking for 3+1D heavy-ion FNO surrogates

Loss-stage vacuum masking for `CausalLogLo` (and any compatible 3+1D neural
operator) on fields of shape `(B, C, X, Y, Z, T)` in Milne coordinates
(`X, Y` transverse; `Z = η_s`; `T = τ`; channel 0 = energy density).

Three modules:

|File                           |Role                                                                                                          |
|-------------------------------|--------------------------------------------------------------------------------------------------------------|
|`fireball_mask.py`             |`FireballMask` — smooth per-event, per-τ medium-support mask from the energy-density channel                  |
|`combined_causal_loglo_loss.py`|`CausalLogLoLoss` — three-term loss (rel L² + spatial H¹ + radially-binned spectral) with **optional** masking|
|`trainer_adapter.py`           |`TrainerMaskedLoss` + `EpochSyncTrainer` — glue for `neuralop.training.Trainer`                               |

All three ship with `__main__` self-tests (`python <file>.py`). Validated
against PyTorch and `neuraloperator` 2.0.

-----

## The problem

The fixed Cartesian grid is mostly vacuum: the QGP fireball is compact, centred
near the origin, and expands with proper time τ. Vacuum cells are not neutral —
they corrupt training in two distinct places:

1. **Loss stage.** Vacuum cells dilute the gradient (the optimizer is rewarded
   for fitting trivial zeros), and in the spectral term the sharp
   fireball/vacuum shoulder dominates the `k=0` bin while aliasing edge energy
   into the high-`k` bins.
1. **Forward pass.** The spectral convolutions FFT the full vacuum-laden grid,
   so boundary energy contaminates the retained low modes before the loss is
   ever evaluated.

**These modules address only problem 1.** Problem 2 is the job of the static
conservative spatial crop (union bounding box over all τ, sized to the
worst-case late-τ central event). The two fixes live at different pipeline
stages and are complementary, never redundant. Masking the loss cannot retro-
actively clean modes that the forward FFT already polluted.

-----

## `FireballMask`

Builds a smooth weight field `w ∈ [0, 1]` marking the fireball support.

```python
from fireball_mask import FireballMask

masker = FireballMask(
    epsilon=1e-3,        # energy-density threshold, in the units the loss sees
    smooth_sigma=1.0,    # Gaussian blur width in grid cells over (X, Y, η_s)
    channel=0,           # energy-density channel index
    relative=False,      # True → ε rescaled per (event, τ) by spatial max |ed|
    union_with_pred=True # True → union of target & detached-pred supports
)
mask = masker(pred.detach(), target)   # (B, 1, X, Y, Z, T), no grad
```

Pipeline: threshold the energy-density channel → optionally union with the
detached prediction support → separable Gaussian blur over `(X, Y, η_s)`.

Design points:

- **Smoothing is mandatory when the mask feeds the spectral loss.** A hard 0/1
  mask has its own sharp edge; multiplied into the error field it re-creates the
  Gibbs contamination the mask exists to remove. The default `smooth_sigma=1.0`
  rolls the edge off. Per-axis σ is supported (`smooth_sigma=(σx, σy, ση)`) —
  useful because the η_s grid is usually coarser than the transverse grid.
- **`union_with_pred=True`** keeps a cell active where *either* field has
  support, so hallucinated mass in true vacuum is still penalized. The
  prediction is detached — no gradient flows through mask construction. An
  untrained noisy model makes the union mask ≈ 1 (no masking); it self-anneals
  as the model learns the vacuum zeros. Use `False` for hard masking from
  epoch 0.
- **`relative=True`** rescales ε per (event, τ-slice) by the spatial max of the
  *target* energy density — use for unnormalized or strongly varying data. With
  the project’s `NormFn3d` (etau75 family) the medium is O(1), so the default
  absolute ε is fine.
- **Threshold units.** ε is applied in whatever units the loss sees — normalized
  units if `NormFn3d` runs before the loss (the project default).

Monitor `mask.mean()` (exposed as `active_fraction` in the loss breakdown): it
should grow with τ as the fireball expands.

-----

## `CausalLogLoLoss`

A drop-in superset of the project’s existing combined loss. **Called without a
mask it is numerically identical to the original** (the L² and H¹ terms delegate
to neuralop’s `LpLoss.rel` / `H1Loss.rel`, verified to 6 digits). Pass a mask
and all three terms become vacuum-aware via the weighted-Lp form of
arXiv:2512.01421 §5.1.

```python
from combined_causal_loglo_loss import CausalLogLoLoss

loss_fn = CausalLogLoLoss(
    alpha_spectral=0.001,   # spectral term weight
    alpha_h1=0.03,          # spatial H¹ weight
    n_bins=8,               # radial wavenumber shells
    weight_hf=2.0,          # high-k up-weight
    warmup_epochs=20,       # phase-in schedule (0 disables)
    periodic_xyz=True,      # periodic FD; False for a hard η_s cutoff
)

total, breakdown = loss_fn(pred, target, mask=mask)   # mask=None → unmasked
total.backward()
```

Three terms, each targeting a distinct failure mode:

- **Relative L²** — pointwise amplitude error, scale-invariant across
  centralities.
- **Spatial H¹ (per τ)** — penalizes amplitude *and* spatial-gradient error over
  `(X, Y, Z)` only; τ is folded into the batch axis so temporal gradients are
  never penalized. Suppresses LOGLO patch-seam discontinuities (the MG-TFNO H¹
  motivation, arXiv:2310.00120).
- **Radially-binned spectral** — power-spectrum error in `(kx, ky, kz)` shells,
  weighted toward high-k to counteract spectral bias (arXiv:2504.04260).

Two implementation points worth knowing:

- **Masked H¹ masks the field *before* differencing** (`∂(w·field)`, not
  `w·∂field`). Differencing first lets the FD stencil straddle the
  fireball/vacuum seam and inject a spurious gradient on the active side. The
  smooth mask roll-off makes `∂(w·field)` well-behaved. At `w≡1` this equals
  `H1Loss.rel`.
- **Both masked reductions sum over batch·channel**, matching neuralop’s
  `reduction="sum"` default, so your `alpha` weights and warm-up schedule are
  unchanged when you switch the mask on. (Residual ~0.1% H¹ difference vs
  neuralop is benign FD-boundary ordering, documented inline.)

Warm-up schedule (call `set_epoch(epoch)` once per epoch):

```
epochs  0 … W/2 : L² only
epochs W/2 … W  : + α_h1 · H¹
epochs  W … end : + α_spectral · spectral
```

The breakdown dict carries `lp`, `h1`, `spectral`, their weighted values,
`total`, and (when masked) `active_fraction`.

-----

## Using it with `neuralop.training.Trainer`

The Trainer drives the loop itself and imposes a strict loss contract:

```python
out  = self.model(**sample)
loss += training_loss(out, **sample)   # output positional, batch dict as kwargs
loss.backward()
```

So a loss used with the Trainer **must** take `(out, **sample)`, read the target
from `sample["y"]`, and return a **bare scalar**. `CausalLogLoLoss` returns a
`(total, breakdown)` tuple and needs a runtime mask — neither fits. `TrainerMaskedLoss`
bridges the gap: it owns the `FireballMask`, builds the mask internally from
`out.detach()` and the target, returns the scalar, and stashes the breakdown on
`.last_breakdown`.

```python
from fireball_mask import FireballMask
from combined_causal_loglo_loss import CausalLogLoLoss
from trainer_adapter import TrainerMaskedLoss, EpochSyncTrainer

base       = CausalLogLoLoss(alpha_spectral=0.001, alpha_h1=0.03, warmup_epochs=20)
masker     = FireballMask(epsilon=1e-3, smooth_sigma=1.0)
train_loss = TrainerMaskedLoss(base, masker, target_key="y")

# neuralop 2.0 has NO callback system; the warm-up schedule is advanced by a
# Trainer subclass overriding on_epoch_start (the real extension point).
trainer = EpochSyncTrainer(
    managed_losses=[train_loss],
    model=model, n_epochs=100, device=device,
)
trainer.train(
    train_loader=train_loader,
    test_loaders={"test": test_loader},
    optimizer=optimizer,
    scheduler=scheduler,
    training_loss=train_loss,
    eval_losses={"l2": train_loss.as_eval("lp"),
                 "h1": train_loss.as_eval("h1")},
)
```

Notes:

- **`warmup_epochs=0` → no subclass needed.** A stock `Trainer` works with
  `TrainerMaskedLoss` directly; the schedule is constant so nothing to sync.
- **`target_key`** must match your dataset’s ground-truth key (neuralop
  convention is `"y"`).
- **`reduction="sum"`** is advertised on the wrapper to satisfy the Trainer’s
  accumulation check (the underlying terms already sum over batch·channel).
- **Per-term logging.** The Trainer can’t thread the breakdown through its
  return path; read `train_loss.last_breakdown` from your own logging hook
  (e.g. an overridden method on `EpochSyncTrainer`).
- **`as_eval("lp"|"h1"|"spectral")`** gives single-term masked metrics for the
  `eval_losses` dict (unweighted, no warm-up).

-----

## Manual training loop (no Trainer)

If you run your own loop, skip the adapter entirely:

```python
masker  = FireballMask(epsilon=1e-3, smooth_sigma=1.0).to(device)
loss_fn = CausalLogLoLoss(alpha_spectral=0.001, alpha_h1=0.03, warmup_epochs=20)

for epoch in range(n_epochs):
    loss_fn.set_epoch(epoch)
    for x, target in loader:
        pred = model(x, tau)
        mask = masker(pred.detach(), target)
        total, bd = loss_fn(pred, target, mask=mask)
        total.backward()
        optimizer.step(); optimizer.zero_grad()
        # bd['active_fraction'] grows with τ — a useful training-health monitor
```

-----

## Scope reminder

This is the **loss-stage** half of the vacuum fix. The forward-pass FFT aliasing
still needs the **static conservative crop** (union bounding box over all τ).
Keep both.

## References

- Weighted-Lp / loss API, PINO discussion — NeuralOperator 2.0, arXiv:2512.01421
- LOGLO local branch + radially-binned spectral loss — arXiv:2504.04260
- H¹ training motivation — MG-TFNO, arXiv:2310.00120
- Local integral/differential kernels — arXiv:2402.16845
- Original FNO — arXiv:2010.08895