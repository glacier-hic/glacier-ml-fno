# Global Conservation Projection Layer (`conservation_projection.py`)

A model-agnostic, differentiable output layer that enforces **global
conservation budgets exactly** on any predicted field tensor — your 4D
`CausalLogLo`, the FNO slope head, a plain CNN, anything. Closed-form, a few
lines of compute, active at training *and* inference.

This is “option 3” from the conservation-approaches discussion: the cheapest
retrofit that makes conserved totals exact. Read §2 honestly before relying
on it — it is global, not local.

-----

## 1. What it does

For each batch element, conserved channel, and (optionally) time slice, it
projects the prediction `q̂` onto the constraint

```
Σ_cells V_cell · q  =  budget          (one scalar per b, c [, t])
```

via the weighted L2 projection

```
q = q̂ + λ·m,    λ = (budget − Σ V q̂) / Σ V m
```

where `m ≥ 0` is a correction-distribution weight. Cells with `m = 0` are
**provably untouched** — pass your `FireballMask` so vacuum is never edited.
A `multiplicative` mode (`q = q̂ · budget/Σ V q̂`) is available for strictly
positive channels (energy density): it preserves sign and zeros naturally, but
must never be used for momentum-like channels whose totals can vanish.

## 2. What it does NOT do

It pins **4 numbers per time slice** (for q = τT^τν). It removes secular drift
of the conserved totals — genuinely valuable for autoregressive rollout
stability — but it does **not** constrain local flux budgets, i.e. *where*
energy flows. Expect modest, not transformative, effect on v₂/v₃. For exact
local conservation use the flux-form output head or the FV stepper
(`structure_preserving_hydro_fv.py`); this layer composes with both and with
PINO-style residual regularizers.

-----

## 3. API

```python
from conservation_projection import (
    GlobalConservationProjection, WithGlobalConservation,
    conserved_total, drift)

proj = GlobalConservationProjection(
    spatial_dims=(2, 3, 4),        # dims integrated by the budget
    mode="additive",               # or "multiplicative", or per-channel:
                                   # ("multiplicative","additive","additive","additive")
)

q_out = proj(q_pred, budget, weights=fireball_mask, cell_volume=dx*dy*deta)
```

**Shapes.** `q` is `(B, C, *rest)`; `spatial_dims` are summed; every other dim
broadcasts. For your `(B, C, X, Y, Z, T)` tensors with
`spatial_dims=(2, 3, 4)`, a budget of shape `(B, C, T)` gives independent
per-time-slice constraints out of the box. Keepdim-shaped budgets
(`(B, C, 1, 1, 1, T)`) are also accepted.

**Wrapper.** To bolt it onto an existing model with zero changes to the model:

```python
def budget_fn(x, y_pred):           # (input, raw prediction) -> targets
    return ...                      # shape (B, C[, T])

model = WithGlobalConservation(causal_loglo, proj, budget_fn,
                               weights_fn=lambda x, y: fireball_mask,
                               cell_volume=dx*dy*deta)
```

`model.last_drift` stores the pre-projection violation each forward — log it.
A shrinking drift during training means the base model is learning
conservation; the projection then removes the residual exactly.

-----

## 4. The budget is the physics — three ways to construct it

The layer is only as correct as the target totals you feed it. In Milne
coordinates the totals are *not* constant: integrating the validated source
terms over the (vacuum-padded, so boundary-flux-free) domain gives

```
dQ^ττ/dτ = −∫ τ² T^ηη dV          dQ^τx/dτ = dQ^τy/dτ = 0
dQ^τη/dτ = −2 ∫ T^τη dV
```

So transverse momentum totals are exactly conserved (constant budgets), while
the energy and longitudinal budgets obey a cheap 4-number ODE. Options, in
increasing self-containment:

1. **Ground-truth budgets (training).** `budget_fn` returns the totals of the
   MUSIC target field. Trivially correct; teaches the projection nothing it
   must reproduce at inference.
1. **Self-consistent source integral (inference).** Evaluate the source
   integrals on the *prediction* (for one-shot maps) or step the budget ODE
   alongside the rollout (for autoregressive serving). The error is second
   order: it is the source of a small correction, evaluated on a field that is
   already approximately right.
1. **Learned budget head.** A tiny MLP on globally pooled features predicts
   the budgets; supervise it on ground-truth totals. Useful if you want the
   budget to absorb boundary flux through a non-padded domain edge.

For training on normalized fields, note the budget must live in the *same*
units as `q` at the point of projection — apply the layer to the de-normalized
output (consistent with the rule that physical units are mandatory for PDE
residual terms and evaluation).

-----

## 5. Integration notes for the existing stack

- **`CausalLogLo` / `causal_loglo_4d_v2.py`:** wrap with
  `WithGlobalConservation`, `spatial_dims=(2,3,4)`, per-slice budgets
  `(B, C, T)`. No retraining-philosophy change; you can even apply it to an
  already-trained checkpoint and measure the effect before fine-tuning.
- **`FireballMask`:** pass as `weights` (its second use, distinct from the
  loss-stage role). Corrections then distribute only over fireball cells,
  preserving the exact vacuum.
- **Mode choice for q = τ(T^ττ, T^τx, T^τy, T^τη):**
  `("multiplicative", "additive", "additive", "additive")` — energy is
  positive-definite, momenta change sign (and their totals are ≈ 0 by
  symmetry, which would make multiplicative division catastrophic).
- **FV stepper:** composable but largely redundant there — the telescoping
  update already conserves locally; the projection would only audit the
  source/boundary bookkeeping.
- **FSDP:** the layer is parameter-free (the wrapper adds none unless you use
  a learned budget head); nothing changes in `_mg_tfno_4d_fsdp.py`.

-----

## 6. Verified properties (self-test, float64)

|#|Property                                                    |Result     |
|-|------------------------------------------------------------|-----------|
|1|Additive exactness, per-slice budgets on (B,C,X,Y,Z,T)      |6e-15      |
|2|Zero-weight (vacuum) cells exactly untouched; exactness kept|0.0 / 5e-15|
|3|Multiplicative exactness; positivity preserved              |1e-14 / yes|
|4|Per-channel mixed modes                                     |1e-14      |
|5|Gradients flow through the projection                       |yes        |
|6|`WithGlobalConservation` end-to-end; drift logged           |2e-14      |
|7|Keepdim-shaped budgets accepted                             |6e-15      |

Suggested additions to your CI alongside the Bjorken/Gubser harness: assert
post-projection totals equal budgets on a real batch, and assert the masked
region is bit-identical to the raw prediction.

-----

## 7. Caveats

- **Global ≠ local** (§2). Measure the v₂/v₃ effect; do not assume it.
- **Budget quality bounds correctness.** With a wrong budget the layer
  enforces the wrong totals exactly. Validate budget construction against
  MUSIC totals first (the drift log makes this a one-liner).
- **Additive mode can create small negative energy densities** in low-density
  cells if the correction is locally larger than `q̂`. Using the fireball mask
  (or `m ∝` local energy density) as weights makes corrections proportional
  to where the field actually lives and suppresses this; multiplicative mode
  avoids it entirely for the energy channel.
- **Interaction with the H¹ loss:** the projection shifts fields by a
  spatially smooth `λ·m`; if `m` is the sharp fireball mask, its edge enters
  the gradient term of the loss. In practice the shift is tiny (it is the
  drift, spread over the fireball), but if it shows up, soften the mask edge.

## 8. Reference

Hard-constraint output layers for conservation in neural emulators:
Beucler et al., *Enforcing analytic constraints in neural networks emulating
physical systems*, PRL 126, 098302 (2021), arXiv:1909.00912.