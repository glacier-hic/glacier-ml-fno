# README_Iter_LogLo.md — the LOGLO trunk, the training setups, and iterative rollout

One document for the three things that only make sense together: **what
`LogLoTauEta` is and how every knob on it behaves**, **the four training setups
and what operator each one produces**, and **which inference paths those
operators can actually be run with**.

If you are here to ask *"can I train on pairs and then roll out with source
terms?"* — §11 answers it directly, with the boundary between what works today
and what is not written yet.

Companion documents: [`README.md`](../README.md) (all model families),
[`README_train.md`](README_train.md) (the full training-config table),
[`workflow_torch/README.md`](../workflow_torch/README.md) (the CLI).
Design rationale lives in `PLAN_LogLo_CNO.md`, `PLAN_iterative_rollout.md` and
`PLAN_next_steps.md`; corrections found while implementing them are in
`PLAN_LogLo_CNO_deviations.md`.

---

## 1. The one-paragraph version

`LogLoTauEta` is a **spatial** operator with τ/η conditioning. Its I/O is
`(B, C, X, Y, Z, T)` like every other model here, but **τ is a pure batch axis**:
folded in at lifting, never mixed, unfolded at projection. That makes it
Markovian by default, which is what an iterative rollout wants — each τ slice is
computed independently, so one-step inference is *exactly* the training
computation. What you train it to be is decided entirely by `windowing:`, a data
key that changes no shapes and no weights. What you can then *run* follows from
that choice and nothing else.

---

## 2. The four training setups

`windowing.mode` decides how `x` and `y` are cut from each event. With
`τ_min = 0.58`, `dτ = 0.1`, writing each supervised pair as `(x → y)`:

| mode | `x` shape | pairs it supervises |
|---|---|---|
| `trajectory` (default) | `(B,C,X,Y,Z,T−1)` | `(0.58→0.68), (0.58→0.78), (0.58→0.88), …` |
| `autoregressive` | `(B,C,X,Y,Z,T−1)` | `(0.58→0.68), (0.68→0.78), (0.78→0.88), …` |
| `window(W)` | `(B,C,X,Y,Z,W)` | `W` adjacent pairs from a common start `s` |
| `pair` | `(B,C,X,Y,Z,1)` | one adjacent pair `(τ_k → τ_k+dτ)` |

`trajectory` and `autoregressive` have **identical shapes** and an identical `y`
(`batch[..., 1:T]`). Only the *contents* of `x` differ: the initial condition
repeated, versus the true prefix.

### What each one actually learns

* **`trajectory`** — the one-shot map `f(u₀, τ_k)`. Every input slice is τ₀, so
  the τ embedding is what tells the model which output time is being asked for.
  This is what every run before this work used.
* **`autoregressive` / `window` / `pair`** — the one-step operator
  `u_k → u_{k+1}`. `autoregressive` is `T−1` such problems supervised in a single
  pass; `pair` is one of them per sample.

**They do not cross.** A `trajectory`-trained model cannot be rolled out — it has
only ever seen a *constant* input field, so a predicted `u_k` is out of
distribution. An `autoregressive`-trained model cannot do the one-shot jump, for
the mirror-image reason. Pick the setup that matches the deployment you want.

### `loss_positions`

A separate, real choice, only for the windowed modes:

* **`all`** (default) — supervise all `W` positions: `W` training signals per
  forward pass for the same compute, and the match for growing-prefix rollout,
  where training position `n` sees exactly what rollout step `n` sees.
* **`last`** — supervise only `u_{s+W}`: fewer signals, but each is produced under
  the condition inference will meet, which is what a sliding-window rollout
  needs. `LastPositionLoss` slices the prediction so the model keeps returning
  all `W` positions for diagnostics.

`last` also makes any architecture safe under an autoregressive window, because
the target is not in the input at all (§4 below).

---

## 3. Tier 1 vs Tier 2 — how much of the data an epoch actually sees

Relevant only to `window` and `pair`; `autoregressive` has one legal start
(`n_starts = T − W = 1`), so the tiers coincide.

| | Tier 1 (`per_sample_start: false`, default) | Tier 2 (`per_sample_start: true`) |
|---|---|---|
| index space | `n_events` | `n_events × n_starts` |
| how starts are chosen | **drawn** — one per batch, from `start: random` | **enumerated** — every legal start, once per epoch |
| τ within a batch | all identical | mixed |
| epoch coverage | `n_events` windows | every live `(event, start)` pair |
| `tau` key shape | `(W,)` | `(B, W)` |
| freeze-out padding | hit by luck | excluded (`skip_freezeout`, default on) |
| validation | one random start per batch (noisy) | trimmed, deterministic order |

Measured on 8 events, `pair`, `T = 20` (`n_starts = 19`), batch size 4:

```
Tier 1   dataset length 8     2 batches/epoch    1.00 distinct tau per batch    4/19 starts in 3 epochs
Tier 2   dataset length 152  40 batches/epoch    3.80 distinct tau per batch   19/19 starts in 1 epoch
```

So Tier 1 samples the `(event, τ)` space ~`n_starts` times more slowly than the
data allows, and every sample in a batch shares a τ — the `a₂` correlation
hazard of `PLAN_iterative_rollout.md` §5a/§5b. Tier 1 is still correct, just
under-sampled; it is the right choice for a first look, and the wrong one for a
real pair-training run.

### Enumerated, not sampled — so there is no `start` key

Tier 1 *samples*: `start: random` draws one start per batch. Tier 2 *enumerates*:
`(event, start)` is the index space, so every legal start is visited exactly once
per epoch and nothing is drawn — the collate's RNG is never even built. `start`
is therefore **rejected** under `per_sample_start` rather than silently ignored,
because accepting it would imply sampling where there is none.

What is still random is the **order**: `BlockBatchSampler` permutes the event
blocks each epoch, while τ runs ascending within an event. So a batch is `B`
consecutive τ values of one event — τ varies (the point of Tier 2), the event
does not (the trade recorded below).

### How Tier 2 works, and why the cache is not optional

`WindowIndexDataset` wraps `FluidDataset` and makes `(event, start)` the index
space, **event-major** (`i = event · n_starts + s`). `__getitem__` returns the
tuple `(event, s)`; the collate unzips it, stacks and normalises the **whole**
trajectories exactly as before, and only then gathers each sample's own window
with `np.take_along_axis`. The normalise-then-slice order is what makes a window
equal slice `k` of the full-sequence normalisation — normalising after slicing
would treat every sample as τ₀.

Naively, an epoch would now decompress every event up to `n_starts` times. Two
things prevent that: the event-major layout, and a size-1 cache of the last event
read. `build_dataloaders` defaults `locality_block` to `n_starts` so a batch is
drawn from within one event's block and the cache hits. Measured on 8 events,
`n_starts = 19`:

```
cache on, event-major block (default)    reads=  8   hit rate 94.7%   epoch  1.11 s
cache off, event-major block             reads=152   hit rate  0.0%   epoch 14.44 s
cache on, block=1 (locality destroyed)   reads=135   hit rate 11.2%   epoch 12.94 s
```

The trade this buys, recorded rather than hidden: an event-blocked batch **varies
τ** (the point of Tier 2) but **fixes the event**, so samples within a batch are
correlated through their shared initial condition. A full shuffle would fix that
but needs a cache holding ~`B` normalised events (~82 MB each at the production
grid, × `B`, × `num_workers`). Start event-blocked; revisit only if the event
correlation shows up as a problem.

### Freeze-out trimming — `skip_freezeout`, on by default

Full coverage exposes something Tier 1 mostly hid. Events do **not** share a
lifetime: the HDF5 carries a per-event `ntau_freezeout` ranging 15–39 for a
nominal 39, and every event is zero-padded out to a common τ axis. A uniform
`(event, start)` index space therefore offers windows whose **target is
structural zero** — and a relative loss divides by it.

Measured on the smoke grid: **22%** of pairs. Tier 1 drew ~1 start per batch and
missed them by luck; Tier 2 hits every one, every epoch. The symptom is
unmistakable — a first Tier-2 run reported `avg_loss = 1.0e9` against Tier 1's
14.1 on the same data.

`skip_freezeout: true` (the default) makes the index space **ragged**: one pass
computes each event's live τ length (`live_tau_lengths`, derived from the data
rather than from `ntau_freezeout`, so it does not depend on that attribute and survives
`tau_stride`), and each event offers only `live_len − W` starts. The layout stays
event-major, so the cache still hits — one read per event, verified. After
trimming, the same run reports `avg_loss = 5.6`.

Set it `false` only to reproduce the untrimmed behaviour deliberately.

### Validation under Tier 2

Tier 2 gives the **val** loader the same trimmed index space, iterated in order
(`shuffle=False`), which makes the validation loss **deterministic and
padding-free**. Under Tier 1 it is drawn from one random start per batch, so it
moves epoch to epoch for reasons unrelated to the model, and a start landing past
freeze-out scores against a structural zero: in the run above, Tier-1-style
validation reported `h1 = 3.7e9` where the trimmed deterministic one reports
`3.97`. Worth knowing when reading a "best model" pick from a windowed run.

Per-sample starts mean per-sample τ, so `tau` is emitted as `(B, W)` and
`TauBias`, `CausalFNO4DTauEta` and `LogLoTauEta` all accept both a shared `(T,)`
grid and a batched `(B, T)` one. Verified that perturbing one row's τ changes
only that row's output — without it Tier 2 would silently mislabel every sample
but one.

---

## 4. The leakage gate

Every mode but `trajectory` puts `y_k` at τ index `k+1` **of the input**. A model
that mixes τ non-causally can read it: plain `FNO` takes a joint `rfftn` over all
four axes *including* τ, and a one-step τ shift is just a per-mode phase factor
the spectral weights can represent.

Measured on 8 real events (spatial/4, `tau_stride` 2, `T = 20`, `LpLoss d=4`,
300 steps): `fno` reaches **1.15** under `autoregressive` against **2.30** under
`trajectory`, and gets there ~2× faster. It does **not** collapse to ≈0 as
`PLAN_iterative_rollout.md` §9 predicts — mode truncation and the pointwise
nonlinearity stop the network forming an exact shift, and it still beats pure
copy-forward (11.0) by a wide margin. So the hazard is a **large silent
shortcut**, not total collapse. Still disqualifying, and still a hard error,
because it makes the loss curve look *better* rather than broken.

`validate_windowing` rejects the combination at config load, before any data is
read. τ-safe model types are `causal_fno4d`, `causal_fno4d_tau_eta` and
`loglo_tau_eta` — the first two mix τ causally (left-padding only), the third
does not mix τ at all. `loss_positions: last` is exempt for any architecture:
the supervised target is outside the input, so there is nothing to copy.

---

## 5. Every LOGLO setting

```yaml
model_type: loglo_tau_eta
hidden_channels: 16
n_modes: [32, 32, 16, 16]
loglo_tau_eta:
  patch_size: [16, 16, 8]
  n_layers: 7
  causal: false
  tau_max: 12.4
  eta_max: 4.0
  hfp_noise_alpha: 0.025
  use_checkpoint: false
  # n_modes_spatial: [32, 32, 16]
  # n_modes_local: null
  # local_branch: spectral
  # use_delta_tau: false
  # hfp_pool: 4
  # factorization: tucker
  # rank: 0.05
```

### `n_modes` and `n_modes_spatial`

`n_modes` is **one key shared by every `model_type`**. `fno` uses all four
entries (`[x, y, η, τ]`); `causal_fno4d*` and `loglo_tau_eta` use only the first
three, because τ leaves the spectral domain entirely — the 4th is inert for them.
It is kept so `model_type` can be switched without editing the key, which is what
keeps an `fno`-vs-LOGLO A/B controlled. A 3-entry list builds an identical LOGLO
model, but `FNO` *accepts* three entries and silently becomes a 3D operator, so
do not drop it if you may switch back.

`n_modes_spatial` overrides the derivation outright.

**On the η mode count.** `rfftn` stores `N//2+1` coefficients on its last axis
rather than `N` — τ in a joint-4D FNO, η here. That is redundancy removal
(`F(−k) = conj(F(k))`), not truncation, and `SpectralConv`'s setter applies it
precisely so `n_modes = n` means `|k| ≤ n//2` on **every** axis. Measured by
feeding pure η-waves:

| config | stored η coefficients | retained band |
|---|---|---|
| 4D `(32,32,16,16)` | 16 | `|k_η| ≤ 8` |
| 3D `(32,32,16)` | 9 | `|k_η| ≤ 8` |
| 3D `(32,32,31)` | 16 | `|k_η| ≤ 15` |

So the first three entries already match. `PLAN_LogLo_CNO.md` §3.5 says otherwise
and prescribes `(32,32,31)`; that nearly **doubles** the band. Use
`eta_band_limit()` to check an equivalence rather than comparing stored counts.
See `PLAN_LogLo_CNO_deviations.md` D1.

### `patch_size` and `n_modes_local`

The local branch is what LOGLO exists for: a spectral convolution on
non-overlapping spatial patches keeping **every** mode inside each patch, so it
resolves transverse high-`k` structure the global truncation discards.

`patch_size` must divide the grid exactly, **after** any
`downsample.spatial_factor` — checked at every forward with an error naming the
axis.

`n_modes_local` defaults to `patch_size`, which *is* "all modes in the patch":
`n_modes` is the total count centred on DC and the setter halves the last axis
itself, so pre-halving to `(Px//2, Py//2, Pz//2+1)` — as the draft did — halves
twice and keeps 6.7× fewer modes. Measured: draft `(8,8,5)` stores `(8,8,3)` =
192 mode slots / 2,966 params; `patch_size = (16,16,8)` stores `(16,16,5)` =
1,280 slots / 20,290 params. An explicit `n_modes_local` is an ablation escape
hatch, not a fallback.

Patch seams are a known open risk (R4): 64 non-overlapping patches × 6 faces are
hard periodicity discontinuities, and a jet wake crosses them. Look for a
patch-period grid pattern in a `Δ(pred, target)` slice.

### `causal`

**Default `false`, and that is the design decision.** With `causal: false` there
is *no temporal stage at all* — position `k` of the output depends only on
position `k` of the input. That is what makes the trunk leak-proof under any
windowing mode, and what makes one-step rollout the same computation as training.
Verified exact: every τ slice computed alone matches slice `k` of the whole
tensor to ~1e-7, on CPU and GPU.

`causal: true` restores the dilated left-padded Conv1d of `CausalFNO4D`. It costs
exactly `n_layers · (C·C·K + C)` parameters — 3,696 at `C=16`, `n_layers=7`,
`K=2` — so keeping the question *"does τ mixing help, and does it interact with
the LOGLO branches?"* measurable costs essentially nothing. That question is the
2×2 of `PLAN_LogLo_CNO.md` §5a. A *non-causal* temporal conv is never offered: it
is the one configuration that leaks under teacher-forced autoregression.

Note `n_layers` is **spatial depth only** when `causal: false`; there is no
temporal receptive field, so the RF-vs-rollout-window constraint that binds
`CausalFNO4D` (RF = 2⁷ = 128 > T = 38) does not apply.

#### `causal: true` constrains which windows you may train on

The temporal conv uses left-only padding, so with a **length-1 input every
history tap multiplies a padding zero** and the dilated Conv1d reduces *exactly*
to a pointwise channel map, `W_last @ x + b` (verified to 1e-6). `causal: true`
with `mode: pair` therefore buys you a Markovian model with
`n_layers·(C·C·K + C)` extra parameters doing channel mixing — if that is what
you want, `causal: false` says it honestly and cheaply.

It then breaks at deployment. A model trained at W = 1 has never seen a real
prefix, and growing-prefix rollout supplies one at every step. Measured on an
untrained net, last-position output with no history versus a full prefix:

```
tau index 1: 0.356    tau index 3: 0.480    tau index 5: 0.712    tau index 7: 0.756
```

What matters is that **training and deployment agree on how much real history the
conv sees**. Two consistent pairings:

| train | deploy | why it holds |
|---|---|---|
| `autoregressive` (W = T−1) | growing-prefix rollout | training position `k` sees `k` real slices and rollout step `k` sees `k` real slices — the prefix-truncation identity |
| `window(W)`, `start: random` | sliding window of the **same** W | the left padding consistently means "unknown prior history" in both |

At `n_layers: 7` the receptive field is 128 > T = 38, so the taps can never be
filled and the first row is the only in-distribution choice. A genuine windowed
variant wants `n_layers ≤ 5` (RF = 32 < 38). **Do not** train at some W and
deploy with a growing prefix unless W = T−1.

**`causal` + a window of 1 is refused at config load**, not warned about. The
reason is where it bites: the 2×2 of `PLAN_LogLo_CNO.md` §5a crosses
{`causal` on/off} × {LOGLO branches on/off}, and `PLAN_next_steps.md` §4 prefers
"the one-step regime" for it. Run at W = 1 the causal cells become *the other
cell plus a pointwise map* — the τ-mixing axis collapses and the interaction term
`(D−C)−(B−A)` measures nothing. A vacuous result that looks like a real one is
exactly what a hard error is for.

This covers `causal_fno4d` and `causal_fno4d_tau_eta` too: their temporal conv is
**always** present — there is no flag to turn it off — so `pair` with those has no
escape at all. Use `loglo_tau_eta` with `causal: false`, which has no temporal
stage rather than an inert one.

`allow_inert_causal: true` in the model's config block opts back in, for the one
legitimate use: ablating whether the extra pointwise parameters help at all.
`build_model` still notes the softer `W < receptive_field` case.

Summary: **for pair or short-window training use `causal: false`**; `causal: true`
exists to answer the τ-mixing question of the 2×2, and that experiment belongs at
`autoregressive`.

### `hfp_pool`, `hfp_noise_alpha`

The high-frequency branch extracts `x − trilinear(AvgPool3d(x))` **once, before
lifting**, then carries it as a recurrent state updated by a pointwise MLP at
each depth — it re-injects the current state's texture so successive low-mode
convolutions do not smooth it away. It replaces the draft's `_spectral_lowpass`,
which at the production grid retained no transverse content at all (its mask
covered every x and y index) — degenerate in exactly the direction a jet wake
needs.

`hfp_noise_alpha` (default 0.025) is HF-adaptive input noise during training
only; 0 disables it. Its statistics reduce over `(C, X, Y, Z)`, **not** over T —
with τ a batch axis, including it would mix the statistics of independent
samples.

### `use_delta_tau`

A **constructor** kwarg, not a forward one: it adds 2 channels and therefore
changes the lift width and the state dict. Inert on a uniform τ grid, where Δτ is
a constant the lift absorbs (R9) — it earns its place only on a non-uniform or
log-spaced grid.

### `local_branch`, `cno_cfg`

`'cno'` is accepted as a name and **raises** — the alias-free local convolution
is a spike behind gates G5/G6/G7 (`PLAN_LogLo_CNO.md` Phase 3), not a deliverable.
Its activation is an 8× volume expansion in 3D and may be memory-infeasible at
production resolution (R2), which is what G7 is meant to decide *before* the code
is written. It refuses rather than silently falling back to `spectral`.

### `use_checkpoint`, `factorization`, `rank`

Gradient checkpointing per block (recompute for activation memory), and the
`SpectralConv` weight factorisation, forwarded unchanged.

---

## 6. Inference — what each path needs

In a real run you have `u₀` and, after that, only the model's own output. That
makes the distinction load-bearing rather than stylistic:

| path | calls | `x` per call | needs | role |
|---|---|---|---|---|
| `run_inference(windowing={'mode':'trajectory'})` | 1 | `(N,C,X,Y,Z,T−1)`, `u₀` repeated | **`u₀` only** | deployment, trajectory-trained model |
| `rollout.rollout_from_ic` | `n_steps` | `(N,C,X,Y,Z,k+1)` — **grows** | **`u₀` only** | deployment, one-step operator |
| `rollout.growing_prefix_rollout` | `T−1` | same, seeded from `events[..., :1]` | **`u₀` only** | the same rollout, eval-shaped |
| `rollout.teacher_forced` = `run_inference(…'autoregressive')` | 1 | `(N,C,X,Y,Z,T−1)`, the **true** prefix | the whole true trajectory | **diagnostic only** |

Blank everything after τ₀ with `NaN` and the first three are unchanged while the
last returns all `NaN` — it is structurally incapable of being a prediction path.

**Teacher forcing is not a deployment mode.** It exists because it is the
*training* regime (during training you do have the truth) and because at
evaluation it is the **ceiling**: how well the one-step map does given perfect
history. A rollout alone cannot separate one-step error from accumulated drift;
subtracting the two on the same events does. That difference **is** the exposure
bias, and `rollout_gap` reports it per τ.

```python
from glacierfno.rollout import rollout_from_ic

pred = rollout_from_ic(model, ic, n_steps=37, normalizer=nz, device=dev,
                       tau_min=0.58, dtau=0.1)      # ic: (N, 4, X, Y, Z, 1)
```

Growing prefix rather than a sliding window because the causal trunk's receptive
field at `n_layers=7` is 128 > T = 38, so a shorter window would put the causal
conv's left padding where it never sat in training. For the Markovian LOGLO trunk
the question is moot — each slice is independent, so a length-1 call per step is
equivalent and cheaper. Cost is ~`T²/2` slice-passes, which is why `rollout:` is
opt-in in `config_eval.yaml`.

### Starting anywhere, and injecting mid-rollout

```python
def inject(u_phys, step, tau):
    if step == 3:
        u_phys[:, 0] += deposit          # energy density at this tau
    return u_phys

pred = rollout_from_ic(model, state_k, n_steps=25, normalizer=nz, device=dev,
                       tau_min=1.78,      # physical tau of the seed
                       tau_index0=12,     # its index in the normalizer's grid
                       perturb=inject)
```

`tau_min` and `tau_index0` are **independent and both matter**: the first labels
the model's τ embedding, the second the normalizer's per-τ factors. Every
normalizer here indexes those positionally, so a mid-trajectory seed without
`tau_index0` is treated as τ₀ — measured 12–18% off at τ indices 5–15, growing
with the index, silently. Internally it routes every transform and the final
inverse through `norm_utils.shifted_normalizer`; a data-driven `ref` is sliced,
and running past its last column raises rather than clamping.

`perturb` fires once per **batch chunk** per step, so at `batch_size=1` it is
called once per event per step.

This is the rollout **mechanics** for `PLAN_jet_source.md` Step 4's
`inject_source` seam. The **physics** of that step — Milne source components,
injection in conservative variables, momentum projection, Landau matching, the
wake head — is a separate body of work and none of it exists yet. §11 states
exactly where the boundary falls and what it would take to cross it.

---

## 7. Recipes

**A. One-shot trajectory baseline (the historical setup).**

```yaml
model_type: fno            # or loglo_tau_eta
# no windowing: block -> trajectory
```
Deploy with `run_inference(windowing={'mode':'trajectory'})`. Cannot be rolled.

**B. Teacher-forced autoregressive — the cheapest route to a one-step operator.**

```yaml
model_type: loglo_tau_eta
windowing:
  mode: autoregressive
  loss_positions: all
```
`T−1` supervised steps per forward pass. Deploy with `rollout_from_ic`; measure
the drift with `rollout: {enabled: true}` in the eval config.

**C. One-step (pair) training with full τ coverage.** Requires `causal: false` —
any causal model type is refused at W = 1.

```yaml
model_type: loglo_tau_eta
loglo_tau_eta:
  causal: false            # mandatory here — see "causal: true constrains…"
windowing:
  mode: pair
  per_sample_start: true   # enumerates every (event, tau) pair; no `start` key
  # skip_freezeout: true   # the default; drops windows whose target is padding
```
Every live `(event, τ)` pair once per epoch, batches that mix τ. Deploy with
`rollout_from_ic`. This is the natural regime for the Markovian trunk. With
`causal: true` the temporal conv degenerates to a pointwise map at `W = 1` and
the model is then out of distribution under growing-prefix rollout — `build_model`
warns.

**D. Short windows, supervised on the last position.**

```yaml
windowing:
  mode: window
  window: 4
  per_sample_start: true   # every start enumerated; drop it and use
                           # `start: random` for the Tier-1 sampler instead
  loss_positions: last
```
The sliding-window rollout match, and the only windowed setup safe for a τ-mixing
`model_type`.

---

## 8. Guards, because the model cannot tell you

There is **no branch on the windowing mode anywhere in the model code** — no
layer added or removed, no parameter changed, identical shapes and state-dict
keys. The mode reaches the model only through the values in `x` and the τ numbers
handed to the embedding. (For `fno` and `causal_fno4d` nothing differs at all;
for the τ/η models one scalar of grid metadata, `tau_min`, is chosen by the mode
and rides into the checkpoint.)

So feeding a trajectory-trained model an autoregressive batch **raises nothing**:
the shapes fit, the forward runs, and plausible numbers come out for a task the
model never learned. Every guard is therefore external:

| guard | catches | fires at |
|---|---|---|
| `data.validate_windowing(windowing, model_type, model_cfg)` | a τ-mixing model under an AR window, **and** a causal model at W = 1 | config load, before any data is read |
| `training_utils.verify_embedding_grid(...)` | a rebuilt τ grid disagreeing with the checkpoint | model build, on resume and eval |
| `evaluate.py`'s training-mode → eval-mode mapping | one-pass metrics scored on the wrong task | eval |
| `shifted_normalizer`'s table bound | a rollout stepping past a data-driven `ref` | rollout |

A new entry point that builds a model or runs inference needs the same ones.

---

## 9. Not implemented

* **`PLAN_iterative_rollout.md` §8 E — exposure-bias mitigation.** No input noise,
  pushforward, unrolled training, BPTT or scheduled sampling. Training is
  teacher-forced in *every* mode; the gap to rollout is currently **measured, not
  reduced**.
* **`PLAN_LogLo_CNO.md` Phase 3 — the CNO local branch.** Gated on G5/G6/G7.
* **`PLAN_jet_source.md` — everything.** It also depends on a trained one-step
  operator, which needs the baselines below.
* **Cells A, C and D of the §5a 2×2.** Cell B — the trunk reference — is now
  measured (below); the LOGLO cells are not, so *"did LOGLO help?"* is still
  unanswered, though it is now answerable.

---

## 10. The step-0d baselines (run 2026-09-15)

Three runs, 50 events (`dAu_25ev_mb.h5` + `dAu_25ev_mb_2.h5`), 40/10 split, full
grid `4 × 64 × 64 × 32 × 38`, 100 epochs, `windowing: trajectory`, scored on the
held-out 10 events from the eval-selected checkpoint.

| run | model | norm | params | RMSE | MaxError | nRMSE @0.3 |
|---|---|---|---|---|---|---|
| 1 | `fno` | `etau75_3d` | 302 M | 0.05001 | 0.3933 | 0.448 |
| 2 | `causal_fno4d_tau_eta` | `none` | ~7 MB | **0.04184** | **0.2961** | **0.269** |
| 3 | `fno` | `none` | 302 M | 0.04748 | 0.3928 | 0.871 |

**The trunk result is unambiguous.** Against the *same-normalization* `fno`
control, the causal τ/η trunk wins every metric and every field — nRMSE 2.2–3.6×
better at every mask threshold, `fRMSE_high` 1.4–2.5× better, MaxError on ε
**1.26 vs 5.65** — with ~160× fewer parameters, at 2× the wall time per epoch.
That gain is the 3D factorization plus the coordinate embedding, both of which
`LogLoTauEta` shares, so the prior for the trunk swap is good. It is *not* a
LOGLO result: the local-patch and HF branches are untested.

**The normalization result is qualified.** `etau75_3d` beats the control on nRMSE
at every threshold (1.1–2.4×) but costs 5.3% absolute RMSE, and `cRMSE_e0` and
`fRMSE_high` change sign between thresholds 0.1 and 0.3. D3 ("velocities must not
degrade") is mixed: all four fields improve in nRMSE, while `vη` degrades 10.2%
in absolute RMSE.

Full detail in `PLAN_learned_norm_deviations.md` (rung 1, D3) and
`PLAN_LogLo_CNO_deviations.md` (the trunk reference, 2×2 cell B).

### Two things the scoring itself exposed

**`ModelEval`'s relative metrics are unusable unmasked.** With `active_threshold`
off — the old `config_eval.yaml` default — they read `nRMSE ≈ 700` and
`cRMSE_e0 ≈ 10¹¹`, because the freeze-out padding divides by structural zero.
The same failure that forced masking into the η pre-check, `rollout_gap` and the
Tier-2 index. `model_eval.py` documents it at the top of its own file; the eval
config now sets `active_threshold: 0.3` by default.

**Masking can flip a verdict**, so quote the threshold. On raw absolute RMSE the
control looks *better* than `etau75_3d`; masked, `etau75_3d` wins nRMSE 2×. Both
statements are true and neither is the whole picture — which is why the write-ups
carry a threshold scan rather than a single number.

**Both `fno` runs overfit well before epoch 100**: eval l2 bottoms near epoch 30,
then oscillates while train loss keeps falling. At 40 training events, 100 epochs
is past the useful point.

---

## 11. Outlook — running with source terms

The recurring question this document exists to answer precisely: *is everything in
place to train on pairs or windows and then roll out iteratively with source
terms?* **The plumbing, yes. The physics, no.** The boundary is worth stating
exactly, because it is not where it first looks.

### Ready and verified

| layer | state |
|---|---|
| training on pairs / windows | all four modes, both sampling tiers, per-sample τ reaching the embedding, freeze-out trimming, deterministic validation, the leakage and inert-causal gates. Every configuration smoke-trains end to end. |
| iterative rollout | `rollout_from_ic` needs only `u₀` — proved by blanking everything after τ₀ with `NaN` — grows the prefix, passes each prefix's own τ vector, iterates in normalised space and inverts once. |
| restarting anywhere | `tau_index0` gives correct per-τ normalization from a mid-trajectory seed, the case that was silently 12–18% wrong before it existed. |
| a place to put a source | `perturb(u_phys, step, tau)` hands over each newly predicted slice **in physical units at its own τ**, and whatever is returned is fed back. |

### The ordering, which matters for a source spanning `[τ_k, τ_{k+1}]`

`perturb(step=k)` modifies `u_{k+1}`, and **step `k+1` runs the model on the
modified state**:

```
step 2: input clean [0.0, 0.1, 0.2]   perturbed [0.0, 0.1, 5.2]   <-- injected state enters the model here
```

So the plan's *"inject `S` over the interval, then step"* is `perturb(step=k−1)`,
and the seed case is simply modifying `u₀` before the call. An identity `perturb`
is a verified no-op, which is `PLAN_jet_source.md`'s `S_list[k] = 0` requirement.

### What is missing, precisely

**The conversion layer between a source and the state.** `perturb` speaks
**primitive** variables `(ed, vx, vy, vη)`. `PLAN_jet_source.md` §3 injects in
**conservative** variables `q = τ·T^{τν}`, then `project_momentum`, then
`landau_match` back to primitives. None of `to_conservative`, `project_momentum`,
`landau_match` or an EoS exists, nor the Milne decomposition of a Cartesian jet
current:

```
J^τ = J^t cosh η_s − J^z sinh η_s
J^η = (J^z cosh η_s − J^t sinh η_s) / τ
J^x, J^y unchanged
```

The plan also flags the velocity convention (`u^η` vs `τu^η` vs `v^z`) as
something that must be read off the MUSIC/FV writer and recorded in a deviations
note before injection and the Landau match can agree — still unresolved, and the
right first move for that work.

**The wake head `W`** (`PLAN_jet_source.md` Step 2) — does not exist.

**A trained one-step operator** — the baselines above have not been run.

**Exposure-bias mitigation** — a rollout carrying sources will drift, and §8 E is
unimplemented, so that drift is currently *measured* by `rollout_gap` rather than
reduced.

### Practically

* If your source is already an **additive change to the primitive state in
  physical units** at a given τ, it works **today**, through `perturb`, in a few
  lines.
* If "source term" means a jet current `J^ν`, the missing piece is the
  units/conversion layer (`inject_source` / `hydro_units.py` in the plan,
  ~200 lines). That is genuinely Step 4 work and wants the velocity convention
  pinned down first.

The thing actually blocking everything downstream is neither of those: **run the
two step-0d baselines.** Without them there is no trained one-step operator to
roll, and no reference against which to judge the trunk.
