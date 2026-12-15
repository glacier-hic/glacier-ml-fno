# PLAN_iterative_rollout.md — autoregressive rollout: design and options

Status: design recorded 2026-09-14, verified against `7302307`. Implementation
not started. No code in this document has been applied.
Depends on: `loc_libs/data/collate.py`, `workflow_torch/_model.py`,
`neuraloperator-4d-2.0.0/neuralop/models/causal_fno_4d.py`,
`neuraloperator-4d-2.0.0/neuralop/training/trainer.py`.
Related: `PLAN_learned_norm.md` (D1, D2, Step 5 all presume this operator),
`PLAN_learned_norm_deviations.md` (§"Contingency: if the trunk becomes
iterative" — superseded by this file), `PLAN_jet_source.md` §Step 1 (the same
"Stage 4" one-step reformulation).

---

## 0. Why this document exists

`PLAN_learned_norm.md` assumes an autoregressive trunk throughout: D1 ("never
re-encode from predicted states during rollout"), D2 ("rollout role: integrating
factor") and Step 5 ("rollout driver") all presume `F: u(τ_n) → u(τ_{n+1})`.
The reconnaissance in `PLAN_learned_norm_deviations.md` found no such operator
exists — the trunk is a **one-shot trajectory operator** — so those decisions
were marked deferred and iteration was sketched only as a short contingency.

That contingency was wrong in two places and overstated the cost. This document
replaces it.

**Design decision:** the one-shot trajectory mode is **kept**. Autoregressive is
added as an opt-in `windowing:` config switch with `trajectory` as the default,
so both regimes stay runnable for direct comparison and no existing result
becomes unreproducible.

---

## 1. The finding that makes this cheap

**`CausalFNO4D` is already a valid autoregressive operator.** Causality is
structural, not learned: `CausalTimeFNOBlock.forward` left-pads by `(K-1)·d` and
runs `Conv1d` with `padding=0` (`causal_fno_4d.py:210-212`), so output position
`k` depends only on input positions `≤ k`. The library ships the proof —
`verify_causality` (`causal_fno_4d.py:496`) perturbs one input timestep and
asserts zero change at every earlier output, to machine precision.

This is a *reuse*, not a repurposing: the causal trunk was built for reasons
independent of autoregression — periodicity, the arrow of time, and
non-stationary τ statistics (§7a) — all of which already apply in today's
one-shot mode. Autoregressive training simply unlocks two **additional** payoffs
the same property provides (§7b): leakage-free supervision when targets overlap
inputs, and the prefix-truncation identity.

The only blocker is **one line of the collate**:

```python
# loc_libs/data/collate.py:34-35  — today (one-shot trajectory)
x = np.repeat(batch[..., :1], T - 1, axis=-1)   # τ₀ replicated T-1 times
y = batch[..., 1:T]

# autoregressive (teacher-forced next-step)
x = batch[..., :T-1]     # true states at τ_0 … τ_{T-2}
y = batch[..., 1:T]      # states   at τ_1 … τ_{T-1}
```

Output position `k` then predicts `u_{k+1}` from `u_{≤k}` — next-step supervision
at **every** τ, over the whole trajectory, in one forward pass at today's cost
and today's tensor shapes.

**Two things must move with it, or the one-liner is silently wrong:**

- **The τ embedding grid** must follow the windowing mode (§6, phase C). Under
  `autoregressive` the existing `τ_min + [0..T-2]dτ` is already correct and must
  be left alone — in particular, `PLAN_learned_norm_deviations.md` Phase 0b must
  **not** be applied. Under `trajectory` it needs the `+dτ` shift.
- **The model type** must be causal, or the target leaks into the input and
  training collapses to an identity shift (§7).

---

## 2. Training is parallel; inference is sequential

Same weights, same model. Only the source of the inputs differs.

```
TRAINING (one forward pass, no loop — every input is ground truth)
  x = [ u₀ , u₁ , u₂ , … , u₃₇ ]      ← true states from disk
  ŷ = [ û₁ , û₂ , û₃ , … , û₃₈ ]      ← 38 next-step predictions at once
  y = [ u₁ , u₂ , u₃ , … , u₃₈ ]      ← true states from disk

INFERENCE (sequential — only the IC is ground truth)
  step 0:  model([u₀])          → [...,-1] → û₁
  step 1:  model([u₀, û₁])      → [...,-1] → û₂
  step 2:  model([u₀, û₁, û₂])  → [...,-1] → û₃   …
```

Causality guarantees position `k` never peeked at `k+1`, so all 38 next-step
predictions come out of a single pass — the language-model training pattern.

**Does training still use the whole time evolution? Yes, and it extracts more
from it.** Three things are separable: the dataset (full trajectories on disk,
unchanged), what one sample spans (the whole trajectory, unchanged), and what the
model predicts at each position (changed). Today each event yields one
trajectory-level signal; teacher-forced AR yields `T-1 = 38` next-step signals
from the same pass. With 8 training events that is ~304 supervised transitions
instead of 8 — a material mitigation of the tiny-dataset problem.

**The gap between the two modes is exactly exposure bias and nothing else.**
Causality implies `model(x)[..., :k+1] == model(x[..., :k+1])`, so growing-prefix
rollout step `n` performs the *identical computation* to training position `n`;
the only difference is whether positions `1..n` hold true or predicted states.
Running both on the same events therefore isolates exposure bias from model
capacity.

Teacher forcing alone is insufficient: a small error at step 1 makes step 2's
input a state the model was never trained on, which tends to produce a larger
error, and so on. Mitigations in increasing cost: input noise injection; the
pushforward trick (unroll `k`, backprop only the last step); full BPTT over `k`.
Only those unrolled phases trade away "the whole time evolution".

---

## 3. Why the same weights accept any T

The τ axis is **never parameterized** in `CausalFNO4D`. The spatial stage folds
T into the *batch* dimension (`x.permute(0,5,1,2,3,4).reshape(B*T, C, X, Y, Z)`,
`causal_fno_4d.py:196`), so the 3D `SpectralConv` sees `B*T` independent spatial
samples; the temporal stage folds space into batch (`:207`) and runs a `Conv1d`
of kernel 2 along T, which slides over any length. The module says so in its own
error text: *"The temporal axis is handled by a Conv1d, not by a spectral mode"*
(`:158-161`).

Verified during this review: `temporal_conv.weight` is `(C_out, C_in, 2)` — no T
— and one set of weights runs unchanged at T = 1, 2, 5, 38, 64.
`verify_causality` already relies on this, defaulting to T=32 while training uses
38.

The embedding path is likewise T-free: `sinusoidal_tau_embedding(tau, tau_max)`
→ `(T,2)` is built from the τ *values passed in*, and `TauBias` is
`nn.Linear(2, C)` with weight `(C,2)` (`embeddings.py:390,427`). So the one thing
that must track the prefix length is the τ vector — at rollout step `n` it is
`tau_vec[:n+1]`, a slice of the training grid. That is precisely why
`_TauEtaWrapper`'s pinned fixed-length `tau` buffer (`_model.py:95`) must become
a slice (phase C).

What *is* baked into weights is the **spatial** mode count
`n_modes_spatial=(32,32,16)`; X, Y, Z are unchanged during rollout, so it never
bites. Note this is *not* what rules out plain `FNO` for AR use — tested, it
accepts T=1 fine (the spectral conv clamps modes to the available length). The
disqualifier is leakage alone (§7).

---

## 4. Training-regime options

Two facts constrain the choice.

**At T=1 the temporal architecture is gone.** Verified: the causal temporal conv
reduces exactly to `weight[:,:,1] @ x + bias` for every dilation, so all 7 layers
collapse to per-slice channel mixing and `temporal_receptive_field` drops from
128 to 1. Pair-based training with `CausalFNO4D` trains dead parameters; the
honest equivalent is a 3D FNO (`n_modes=[32,32,16]`).

**The 4-channel state is not closed.** Tensors carry `ed, vx, vy, vz`
(`NormFn3d.py:6-7`); the underlying simulation is viscous (Israel-Stewart), where
`π^μν` is an independent dynamical variable relaxing on `τ_π` and is *not* in the
stored data. So `(e,v)_n → (e,v)_{n+1}` is not a closed map. A history window is
the standard substitute (delay embedding / Mori-Zwanzig memory), letting the
network infer the unobserved shear stress from the recent trajectory. This is the
strongest argument for keeping history, and it is specific to π being absent.

| | whole-τ (full sequence) | pairs (u_k → u_{k+1}) |
|---|---|---|
| optimizer steps/epoch (8 events) | 8 | 304 |
| gradient decorrelation | poor — 38 correlated positions, one event | good — shuffle across events *and* τ |
| loss τ-weighting | one global ratio over (X,Y,Z,T); early τ dominates (~0.7%) | each sample its own ratio — every τ equal by construction |
| pushforward cost | re-run growing prefix, O(T) full passes | chain the map, trivial |
| rollout cost | O(N²) ≈ 30 s/event | O(N) |
| τ control | implicit in position, uniform, unreweightable | explicit `tau_in`/`tau_out`, freely reweighted |
| temporal stack | used as designed | collapses to channel mixing |
| unobserved π | inferable from history | not inferable |

Pairs fix the loss-weighting imbalance (`PLAN_learned_norm_deviations.md` gap 7)
**automatically and independently of normalization**; whole-τ needs `etau75_3d`
to flatten it.

**τ bookkeeping cost of pairs:** `CausalFNO4DTauEta.forward` takes `tau` as a
shared `(T,)` vector and broadcasts it (`causal_fno_4d.py:446-452`), so mixing τ
within a batch requires generalizing to `(B,T)`. Sampling one `k` per batch
avoids that change but re-correlates gradients by τ — the hazard that
destabilizes the learned envelope's curvature coefficient `a₂`.

### 4a. Two things pairs do *not* imply

1. **Iterative rollout does not require pair training.** Rollout is a property of
   inference, not of the training window. The causal sequence model rolls out via
   growing prefix or sliding window. The case for pairs is optimization, not
   rollout capability.
2. **Pairs + 3D FNO is the configuration most exposed to the missing `π^μν`.**
   History was the compensation for the unclosed 4-channel state; dropping it
   removes the compensation exactly where it is needed.

### 4b. Preferred synthesis — 3D FNO with history as channels

Temporal *context* does not require a temporal *architecture*. Stack the last `k`
slices into the channel axis:

```
input  (B, 4k, X, Y, Z)   ← k past slices
output (B, 4,  X, Y, Z)   ← next slice
```

This gives simultaneously: a plain 3D FNO (no `CausalFNO4D`, no dilations, no
causality argument needed); history for inferring `π^μν` (k = 2–4 suffices for a
relaxation variable); pair-style shuffled `(event, k)` sampling; per-sample
relative loss, so the τ-weighting imbalance is fixed automatically; and O(N)
rollout with trivial pushforward. It is the standard neural-PDE-surrogate
construction, and the vendored library already implements the pattern —
`TheWellDataProcessor` takes `n_steps_input` and does
`rearrange(x, "b c t ... -> b (t c) ...")`
(`neuralop/data/transforms/the_well_data_processors.py:92`), with rolling-buffer
feedback at `:176-184`.

**Caveat in every Markovian variant:** τ conditioning does not disappear, it
changes shape. The operator is non-autonomous in τ, and the existing machinery
assumes a τ *axis* — `TauBias` maps `(T,2) → (1,C,1,1,1,T)`
(`embeddings.py:427`). A Markovian map needs per-sample *scalar* τ:
`(B,2) → (B,C,1,1,1)`. That is a small new injection path, not a reuse. Dropping
the causal extension group removes the temporal conv, not the embedding work.

### 4c. Alternative middle ground — random sub-windows (keeps the causal trunk)

Sample a window of length `W` at a **random start** `k` rather than always the
full trajectory: history preserved (keeps the temporal stack and the π
inference), τ varying and explicitly tracked, batches mixing start points
(~`T/W`× more steps per epoch), cheap pushforward, and sliding-window rollout at
O(N·W).

Consistency requirement: the conv's left zero-padding means "start of known
history". Training only from τ₀ makes it mean "start of time"; random starts make
it mean "unknown prior history" — which is exactly what sliding-window rollout
presents. So random-window training and sliding-window rollout are
self-consistent, provided `RF ≤ W` (doubling dilations → `n_layers ≤ 5` gives
RF = 32).

**Full-sequence remains the right first step**: one line, no architecture change,
and it answers "does AR work here at all" before any investment in windowing.

---

## 5. Normalization

**No change required.** The normalizer is applied to the whole batch *before*
windowing (`collate.py:31-33`), per-slice with each slice's own physical τ, so
`x` and `y` are just different slices of the same correctly normalized array.
What changes is its significance:

- `name: none` — the operator must generate `τ^{-4/3}` itself every step; a
  per-step bias `(1+δ)` compounds to `(1+δ)^38` (δ = 1% → ×1.46).
- `etau75_3d` — `ẽ = e^{3/4}·τ` is ~τ-independent, so the AR map is
  **near-identity plus a small perturbation**, ideal conditioning for an
  autoregressive operator, and the trend is reapplied *exactly* per step on
  inversion.

**So `PLAN_learned_norm.md` D2's benefit is delivered by the existing fixed
`etau75_3d` normalizer, not by the learned envelope.** The envelope's marginal
value over that baseline is the per-event exponent (D7) where 4/3 is wrong —
real, but second-order to turning etau75 on.

Rollout inversion is clean: the model consumes and emits normalized units, so you
iterate entirely in `ẽ` and invert once on the assembled trajectory — that is
`PLAN_learned_norm.md` Step 5, achieved without the envelope.

`etau75_3d` also flattens the loss imbalance, because `LpLoss(d=4).rel` remains a
single global ratio over `(X,Y,Z,T)` under teacher-forced *full-sequence*
training (`data_losses.py:183-193`).

### 5a. Normalization under pair-based windowing (§4, §4b)

The τ and η axes behave differently, and the pipeline **order** is what keeps it
correct.

**η needs no handling at all.** η is a spatial axis; pairing slices the τ axis
only, so every sample — input or target, at any `k` — carries the full η range.
All four normalizers index it exactly as today: `cosh_etau75_3d` derives η
analytically from `eta_min + arange(n_eta)*deta` broadcast as `(1,1,1,n_eta,1)`,
and the data-driven variants use
`ref[np.newaxis,np.newaxis,np.newaxis,:,:]` (`NormFn3d.py:204`), whose η half is
untouched by τ-slicing.

**τ is where it breaks.** τ is derived *positionally from the array's last axis*
(`NormFn3d.py:79`):

```python
tau = (np.arange(nT) * dtau + tau_min).reshape(1,1,1,1,nT)
```

Slice a pair *first* and `nT = 1`, so `tau = tau_min` — **every sample would be
normalized as though it sat at τ₀**, correct only for `k=0` and wrong by
`(τ_k/τ_0)` elsewhere. The data-driven variants fail twice over, since
`ref[:, itau]` would always read column 0.

**The fix is the existing pipeline order: normalize before slicing.**
`collate.py:31-35` already normalizes the stacked batch while the full τ axis is
present and windows afterwards. Keep that order and pairs need *zero* normalizer
changes:

```python
batch = self.normalizer.transform(batch)   # full tau axis — positional indexing correct
x = batch[..., k]                          # or [..., k-W+1:k+1] for a history window
y = batch[..., k+1]
```

**What each sample actually needs.** A plain pair needs slices `u_k`, `u_{k+1}`
and the scalars `τ_k`, `τ_{k+1}`; the learned envelope additionally needs `u_0`
(encoder input, D1 — see §5b); the history variant needs `u_{k-W+1..k}` with a τ
value per input slice. Grid params `tau_min, dtau, eta_min, deta` already travel
with `build_source`, and the data-driven normalizers additionally need the fitted
`ref[:, k]` column.

**But the whole event arrives regardless.** The training HDF5 is chunked
`(1, nFeatures, nx, ny, neta, ntau)` with lzf compression — **one whole event per
chunk** (verified on `data/dAu_25ev_mb.h5`). Reading a single τ slice therefore
costs exactly the same as reading the full trajectory, since h5py decompresses
the entire chunk either way. `FluidDataset.__getitem__` already returns the whole
raw event (`dataset.py:53`). So "normalize the full τ axis, then slice" is not
merely the safe order — it is free: the only extra work is the normalization
arithmetic on slices that get discarded, a power and a multiply over ~4M cells,
negligible beside the FNO forward.

**The cost that *is* real: repeated decompression.** Indexing `(event, k)` with
~38 `k` per event decompresses the same chunk ~38× per epoch. Two existing
remedies: cache the decompressed-and-normalized event, or use the
`BlockBatchSampler` already in the pipeline (`locality_block` in the YAML) so
consecutive samples hit the same chunk.

**Design tension — where `k` is chosen** decides whether that stays free:

1. **Dataset emits `(event, k)` and normalizes inside `__getitem__`** (before
   slicing). Correct by construction; costs one numpy call per event instead of
   per batch, which the legacy path already did — `ev =
   self._normalizer.transform(ev[np.newaxis])[0]`, `fluid_datasets.py:132-133` —
   so it is known-acceptable. Gives proper shuffling across events *and* τ.
   **Recommended default.**
2. **Dataset emits the whole event, collate picks `k`.** Keeps batched
   normalization, but reads a full trajectory to use two slices — wasteful I/O,
   and one `k` per batch re-correlates gradients by τ (§4).
3. **Normalize after slicing.** Requires an explicit-τ entry point that does not
   exist — `etau75_3d(data, tau_min, dtau)` has no `tau=` argument. Most
   efficient, most new code.

**At rollout, do not re-normalize per step.** The model consumes and emits
normalized units, so iterate entirely in `ẽ` and invert once on the assembled
trajectory.

**Undoing normalization when you hold only ONE time bin.** The inverse has the
same positional-τ flaw as the forward — `inv_etau75_3d` builds
`tau = (np.arange(nT) * dtau + tau_min)` (`NormFn3d.py:104`), so at `nT=1` it
un-normalizes every slice as though it sat at τ₀. Measured at `k=30`
(τ = 3.58 fm/c against τ₀ = 0.58), the two families fail differently:

| normalizer | naive single-slice inverse |
|---|---|
| `etau75_3d` | **silently wrong** — 11.32× too large |
| `cosh_etau75_3d` | **silently wrong** — 11.32× too large |
| `etau75_eta_3d` | `ValueError` — fails loudly |
| `etau75_eta_shape_3d` | `ValueError` — fails loudly |

11.32 is exactly `(τ_k/τ_0)^{4/3}`. The analytic pair is the dangerous case:
energy density off by an order of magnitude with nothing raised. The `ref`
variants crash only because the `(n_eta, n_tau)` table cannot broadcast against a
length-1 τ axis.

Three ways to handle it, in order of preference:

1. **Assemble, then invert once — the default.** Iterate the rollout entirely in
   `ẽ`, concatenate `ẽ_0` onto the front of the assembled prediction, and call
   `normalizer.inverse` once on the full array; the positional arithmetic is then
   correct because the whole τ axis is present. This is literally the existing
   pattern at `loc_libs/eval.py:109-110`
   (`normalizer.inverse(np.concatenate([x0, out], axis=-1))[..., 1:]`). Zero new
   code.
2. **Shift `tau_min` for a genuine one-bin inverse** (per-step diagnostics
   mid-rollout). At `nT=1`, `tau = arange(1)*dtau + tau_min = tau_min`, so a
   `Normalizer` built with `tau_min = τ_k` inverts that slice correctly:
   ```python
   nz_k = Normalizer(name, {**grid, 'tau_min': tau_k}, cfg)
   nz_k.ref = nz.ref[:, k:k+1]          # ref variants only
   phys_k   = nz_k.inverse(slice_k)
   ```
   Verified exact (0.0 error) for all four variants. It is a workaround
   exploiting a positional-indexing coincidence, so it needs a comment saying so.
3. **With the learned envelope the problem does not arise** (§5b). The envelope
   splits the inverse into a τ-dependent part applied *inside* `forward` as
   `M(c, tau_out, eta)` — τ is an argument, not an array position, so a sliced
   axis cannot fool it — and a τ-independent pointwise `(·)^{4/3}` outside (D4a),
   which carries no τ bookkeeping at all. Shape-agnostic by construction.

**Catch specific to the data-driven variants.** `ref` is an `(n_eta, n_tau)`
table on the *training* grid, so rolling out past the training horizon leaves no
`ref` column to index: `etau75_eta_3d` and `etau75_eta_shape_3d` **cannot
extrapolate in τ**. `etau75_3d` and `cosh_etau75_3d` are analytic and extend
indefinitely. This is a concrete argument for the analytic variants whenever
rollout should exceed the trained τ range — and the same discretization-
invariance point `PLAN_learned_norm.md` D6 makes for the learned envelope, which
is analytic in τ by construction and therefore extrapolates where the table
cannot.

**Interaction with τ conditioning.** Normalization flattens the map but never
makes it exactly τ-independent, so a Markovian model still needs `τ_k`. The
better the normalization, the weaker that dependence — it does not vanish, which
is why per-sample scalar τ conditioning (§4b caveat) stays required regardless of
which normalizer is chosen.

### 5b. The learned envelope under pair-based windowing

The envelope of `PLAN_learned_norm.md` fits pairs **better than it fits either of
the other regimes**, for a reason worth stating plainly.

**What a pair sample must carry.** The envelope encodes from the τ₀ slice (D1),
which a pair `(u_k, u_{k+1})` does not contain. So the sample becomes
`{x: u_k, y: u_{k+1}, u0: u_0, tau_in: τ_k, tau_out: τ_{k+1}}`. That is free:
the Trainer moves every tensor-valued key to device (`trainer.py:515`) and passes
it to `forward` as a kwarg (`:524`). The forward is then the plan's Step 2, in
full:

```
c            = encode(u0)                      # per-event, not per-step (D1)
ũ_k          = u_k / M(c, tau_in,  eta)        # demodulate — genuinely meaningful here
ũ_{k+1}^pred = trunk(ũ_k)
u_{k+1}^pred = ũ_{k+1}^pred * M(c, tau_out, eta)
```

**Why pairs are the best-conditioned regime for the envelope.** Each pair
constrains the log-ratio
`ln M(τ_{k+1}) − ln M(τ_k) = −Σ_j a_j [φ_j(L_{k+1}) − φ_j(L_k)]`, `L = ln(τ/τ₀)`
— linear in `a_j`, one equation per pair, and the `a_j` are *shared across every
pair of the event* because they come from the same `u0`. With 38 pairs and 2–3
unknowns the system is heavily over-determined.

The contrast with full-sequence matters. There the loss is a single global ratio
over `(X,Y,Z,T)` dominated by early τ (§5, gap 7), so the envelope's coefficients
receive gradient weighted almost entirely by the region with the *shortest lever
arm in* `ln τ` — the worst place to determine a slope, and hopeless for the
curvature term `a₂` (D8). Under pairs every τ contributes equally by
construction, so the constraints spread evenly across the `ln τ` range. **Pairs
fix the exact conditioning problem the envelope has**; the two are complementary
rather than competing.

**Two complications, both already identified.** Sampling one `k` per batch
(§5a option 2) makes every optimizer step constrain the slope at a single τ,
which destabilises `a₂` — use §5a option 1 so a batch mixes τ. And per pair, a
local multiplicative constant can be absorbed by either the envelope's local
slope or the trunk's gain; what prevents drift is `M` being shared across all
pairs of an event with only 2–3 DOF, plus D10 (no transverse structure). In this
regime the small coefficient budget is the identifiability mechanism, not a
modesty measure.

**D9 applies: envelope *or* `etau75_3d`, never both on `ed`.** With the envelope
active you set `normalization: {name: none}` and the collate delivers raw
physical fields — at which point §5a's normalize-before-slicing discipline
becomes moot for this path.

**And that is the envelope's structural advantage here.** `NormFn3d` derives τ
*positionally* from the array's last axis (`NormFn3d.py:79`), which is exactly
what makes pair-slicing fragile (§5a). The envelope takes τ as an **explicit
argument** — `M(c, tau_in, eta)` — so it cannot be fooled by a sliced axis, needs
no `ref` table, and is analytic in τ (D6), so it extrapolates past the training
horizon where `etau75_eta_3d` / `etau75_eta_shape_3d` cannot. The envelope is
therefore more pair-friendly than the fixed normalizer it replaces.

**History-as-channels variant (§4b).** With `k` past slices stacked in channels,
demodulate each by its own `M(c, τ_{k-j}, η)` before the concatenation, so
`tau_in` becomes `(B, k)` rather than `(B,)`. Same mechanism, slightly more
bookkeeping; remodulation is unchanged since the output is a single slice.

**D1 at inference is unproblematic.** Rollout starts from the IC, so the true
`u₀` is by definition available — encode once, iterate in `ũ`, remodulate only at
emitted slices. The one case that would break D1 is starting a rollout from an
arbitrary mid-trajectory state with no access to that event's τ₀; if that ever
becomes a use case it needs its own decision, since re-encoding from `u_k`
degenerates the envelope into a per-step FiLM gain with no global τ-profile.

---

## 6. Embeddings — and a correction to the reconnaissance

`PLAN_learned_norm_deviations.md` records the τ grid as off-by-one (gap 5 /
Phase 0b) and says iteration *escalates* it to blocking. That is wrong; the sign
flips:

- `make_tau_tensor(tau_min, dtau, T-1)[k] = τ_min + k·dτ` (`causal_fno_4d.py:474`).
- **One-shot (today):** input `k` is at τ₀, output `k` at `τ_min+(k+1)dτ`. The
  grid matches neither — genuinely wrong, and Phase 0b is the right fix *there*.
- **Autoregressive:** input `k` *is* at `τ_min + k·dτ`. The grid is **already
  correct**, and Phase 0b would break it.

The τ grid was evidently written for an input-labeled autoregressive reading
while the collate does something else. **Phase 0b is regime-dependent**, which is
an argument for making the grid follow the windowing mode rather than patching it
in place. The learned envelope's `τ_out` is then simply `τ_in + dτ`.

Other consequences:

- D5 strengthens — the operator is non-autonomous in τ, and etau75 removes the
  amplitude cue, leaving the embedding as the only τ signal.
- The η embedding is untouched; η is a spatial axis present in every slice.
- `_TauEtaWrapper` pins `tau` as a fixed `(T-1,)` buffer (`_model.py:95`) and must
  slice or accept τ per call once the window length varies during rollout.
- `tau_max` defaults to 12.4 (`causal_fno_4d.py:366`) against a data range of
  0.58–4.38, so `[sin(πτ/τ_max), cos(πτ/τ_max)]` stays monotone and injective
  with headroom to τ ≈ 12.4 — rollout may extrapolate ~3× past the training
  horizon before the embedding wraps.

**The learned envelope's input-side mechanism returns.** With the AR collate the
input carries the real secular decay, so `PLAN_learned_norm.md` §1's argument —
and the `demodulate` leg — become meaningful again, from the same one-line
change.

---

## 7. What the causal trunk provides — and the leakage trap

### 7a. The original rationale is windowing-independent

`CausalFNO4D` was **not** introduced for autoregressive training. Its stated
motivation (`causal_fno_4d.py:8-18`) is that a joint 4D FFT is the wrong operator
for an initial-value problem, for three reasons:

> - the time axis has a single inflow boundary (initial condition at τ₀),
> - causality forbids information flow from later τ to earlier τ,
> - statistics along T are highly non-stationary (early-time gradients are much
>   larger than late-time gradients), so a single set of spectral weights along T
>   has to compromise between regimes.

All three are claims about the **emitted trajectory**, not about how training
samples are arranged, so they hold in the current one-shot mode exactly as they
do under AR. In particular the arrow-of-time argument is *not* a leakage
argument: a joint 4D FFT builds every output τ-position from every other, making
the emitted trajectory an interpolated object rather than a time-ordered
evolution.

Reason 1 is also the **same argument** `PLAN_learned_norm.md` §1 makes for the
envelope. The causal factorization removes τ from the spectral domain entirely;
the envelope makes the τ dependence stationary so the spectral treatment is less
wrong. Two attacks on one problem — keep D9's "one owner for the mean dynamics"
in view when both are active.

### 7b. Two separable properties

The module bundles two things that are worth costing separately:

1. **Factorization** — a 3D spatial FFT applied per τ plus an explicit temporal
   conv, instead of a joint 4D FFT. Removes the periodicity assumption on τ and
   stops one set of spectral weights compromising across early- and late-τ
   regimes. Applies whenever the tensor has τ extent > 1, in every mode.
2. **Causal masking** — the left-only pad (`causal_fno_4d.py:210-212`). Three
   distinct payoffs: **(2a)** the arrow-of-time prior on emitted trajectories,
   **(2b)** leakage protection, **(2c)** parallel honest supervision and the
   prefix-truncation identity (§2).

| mode | factorization (1) | arrow-of-time (2a) | leakage guard (2b) | parallel supervision (2c) |
|---|---|---|---|---|
| `trajectory` (one-shot) | ✓ | ✓ | n/a | — |
| `autoregressive` | ✓ | ✓ | **required** | ✓ `T-1` per pass |
| `window(W)`, loss all | ✓ | ✓ | **required** | ✓ `W` per pass |
| `window(W)`, loss last | ✓ | unused outputs only | n/a | — |
| `pair` (W=1) | n/a — no τ extent | n/a | n/a | — |
| history-as-channels (§4b) | n/a — no τ axis | n/a | n/a | — |

Only (2b) and (2c) are AR-specific. The `pair` and history-as-channels rows are
vacuous not because causality stopped mattering but because there is no temporal
extent left to treat — the temporal conv empirically collapses to
`weight[:,:,1] @ x + bias` (§4), so choosing either of those regimes means giving
up reasons 1–3 above, which is a cost to weigh against their optimization
benefits.

### 7c. The leakage trap

Flipping the collate while `model_type: fno` is **catastrophic and silent**.
Plain `FNO` does a joint `rfftn` over all four axes including τ
(`spectral_convolution.py:440-443`, with `n_modes: [32,32,16,16]` in
`workflow_torch/config.yaml:62`), so output position `k` sees input position
`k+1`, which *is* `y_k`. The task collapses to an identity shift, training loss
goes to ≈0, and nothing is learned.

`windowing: autoregressive` must **hard-error unless the model type is causal.**

Note the trap is specific to targets overlapping inputs, i.e. property (2b). A
`window(W)` trained with loss on the **last** position only cannot leak whatever
the architecture, because the target `u_{s+W}` is simply not in the input — so
the loss-position choice in §8 B′ also decides whether the causal masking is
load-bearing. It does not affect properties 1 or 2a, which argue for the causal
trunk regardless.

---

## 8. Implementation phases

**A. Unblock the causal models (prerequisite).** `Trainer` calls `model(**sample)`
with `{'x','y'}` (`trainer.py:524`); `_TauEtaWrapper.forward(self, x)`
(`_model.py:97`) and `CausalFNO4D.forward(self, x)` (`causal_fno_4d.py:300`) do
not absorb `y`, so both raise `TypeError` on batch 0. AR is meaningless without
this — the only causal model types are exactly the ones that cannot train today.
Shared with `PLAN_learned_norm_deviations.md` Phase 0a.

**B. Windowing mode in the collate.** `_Collate` (`collate.py:18-40`) is a small
picklable class with one hard-coded window; `FluidDataset` returns whole raw
trajectories (`dataset.py:53`), so the slicing point is clean. Add
`mode: 'trajectory' | 'autoregressive'` threaded through `make_collate`
(`collate.py:43`) and `build_dataloaders` (`loader.py:114-157`) from a new
top-level `windowing:` YAML key, default `trajectory`, gated on a causal
`model_type` (§7).

**B′. Concrete data-pipeline additions.** The pipeline **already performs
read-whole-event → normalize → slice**: `FluidDataset.__getitem__` returns the
raw whole event (`dataset.py:53`) and `_Collate.__call__` stacks, normalizes on
the full τ axis, then windows (`collate.py:31-35`). Nothing about that order
needs inventing — only the windowing step and the indexing. Two tiers:

*Tier 1 — windowing in the collate (one file, no new Dataset).*
`_Collate.__init__(self, normalizer, time_steps, backend, mode='trajectory',
window=None, start='zero', loss_positions='all', rng=None)`; `__call__` keeps
lines 31–33 verbatim and branches after normalization.

**There are only two genuinely distinct modes, not four.** `trajectory` is the
odd one out — its input carries no time information. Everything autoregressive is
**one parameterized window**, `(W, start policy, loss positions)`:

| mode | `x` | `y` | equivalent to | history at the supervised position |
|---|---|---|---|---|
| `trajectory` (default) | `repeat(batch[...,:1], T-1)` | `batch[...,1:T]` | — | none — input is constant |
| `autoregressive` | `batch[..., :T-1]` | `batch[..., 1:T]` | `window(W=T-1, start=0)` | up to `k` |
| `window(W)` | `batch[..., s:s+W]` | `batch[..., s+1:s+W+1]` | — | up to `W-1` |
| `pair` | `batch[..., k:k+1]` | `batch[..., k+1:k+2]` | `window(W=1)` | none |

So `pair` is `window(1)`, `autoregressive` is `window(T-1)` with `start=0` fixed,
and §4c's random sub-windows are `window(W)` with `start` sampled. Implement the
single parameterized form; expose `autoregressive` and `pair` as named presets so
configs stay readable.

**Loss positions are a separate, real choice.** Supervising **all `W`** positions
(`y = batch[..., s+1:s+W+1]`) gives `W` training signals per forward pass instead
of one — strictly more signal for the same compute. Supervising only the **last**
(`y = batch[..., s+W:s+W+1]`) gives fewer signals but every one of them is
produced under the condition the model will meet at inference. Match it to the
rollout scheme (§8 D):

- **Growing-prefix rollout → supervise all positions.** Training position `n`
  sees `n+1` real slices, exactly what rollout step `n` sees; the
  prefix-truncation identity (§2) makes them the same computation.
- **Sliding-window rollout → last position only**, since only it has the full `W`
  real slices every rollout step will have — unless you train with random starts,
  so the conv's left padding consistently means "unknown prior history" (§4c).

This is a genuine trade, not a settled answer; record whichever is chosen and why.
It also decides whether the causal *masking* is load-bearing: loss-on-last cannot
leak whatever the architecture, since the target is not in the input (§7c). It
does **not** affect the factorization or arrow-of-time arguments, which favour the
causal trunk in every mode (§7a).

`make_collate` (`collate.py:43`) grows the same arguments. The extra keys (`u0`,
`tau_in`, `tau_out`) ride free: the Trainer moves every tensor-valued key to
device (`trainer.py:515`) and passes it to `forward` as a kwarg. Tier 1 yields
correct normalization, windows, `u0` and explicit τ with **one `start` per
batch** — enough for a first experiment, but it is the `a₂` hazard of §5a/§5b.

*Tier 2 — per-sample window start.* Add a `WindowIndexDataset` wrapping
`FluidDataset`: `__len__ = n_events × n_starts`, `__getitem__(i)` decomposes
`i → (event, s)`, reads the whole event and returns **`(ev, s)`**. The collate
unzips, stacks the events, normalizes the batch (still batched, still before
slicing — unchanged), then gathers the window at `s_i` per sample with
`np.take_along_axis`. Cost per batch is identical to today: B whole events read,
B whole trajectories normalized. Export the new class from `data/__init__.py`.
(`n_starts = T - W` for `window(W)`, so it is `T-1` for `pair` and 1 for
`autoregressive` — i.e. this tier is a no-op at the `autoregressive` end, which is
why Tier 1 alone suffices for the first experiment.)

*Caching / sampling trade.* With `__len__ = n_events × n_starts` each epoch
decompresses every event up to `n_starts` times (~38× at `W=1`).
`BlockBatchSampler` already exists
(`loader.py:49`): block over the `(event, s)` index space laid out event-major and
a **size-1 per-worker cache of the normalized event** hits ~97%. The tension to
record: event-major blocking gives batches where τ varies (good for `a₂`) but the
event is fixed (correlated). A full shuffle fixes that but needs a cache holding
~B normalized events — ≈82 MB each at the current grid, × B, × `num_workers`.
Start event-blocked with a size-1 cache; revisit only if event correlation shows
up as a problem.

*Four downstream touch points that break*, all because they probe the dataset's
return type or the window length:

- `loader.py:156` — `T = train_ds[0].shape[-1]`
- `loader.py:176` — `res = train_ds[0].shape[1]` (the `test_loaders` key)
- `train.py:293` — `_sample_x_shape`, commented `(B, C, nx, ny, neta, T-1)`;
  under pairs the last axis is `W`, not `T-1`
- `_model.py:69-70` — `n_tau = sample_x_shape[-1]` feeds `make_tau_tensor`, which
  is exactly where phase C lands

*Config.* `windowing: {mode, window, start, loss_positions}` in the YAML, read in
`train.py` / `resume.py` / `evaluate.py`, threaded through
`build_dataloaders(..., windowing=...)`, gated on a causal `model_type` (§7).
`mode: trajectory` (default) and the presets `autoregressive` / `pair` resolve to
the parameterized form above, so a config need only name `window` and `start` when
it wants something between the two extremes.

**C. τ grid follows the mode.** `_model.py:70` derives input-labeled
(`τ_min + [0..T-2]dτ`, unchanged) for `autoregressive`, output-labeled (`+dτ`)
for `trajectory`. Persist the mode alongside `embedding_grid.json`
(`training_utils.py:202`) so `evaluate.py` / `resume.py` reconstruct identically.

**D. Rollout evaluation — reuse the library.**
`Trainer.eval_one_batch_autoreg` (`trainer.py:593-673`) is fully implemented and
already wired through `evaluate(..., mode)` (`trainer.py:454`) via the
`eval_modes` / `max_autoregressive_steps` constructor args
(`trainer.py:107,113`). It is unused only because no call site passes a
`data_processor`. The protocol is an undeclared extension of `DataProcessor` —
`preprocess(sample, step=)` returning `None` to terminate, and
`postprocess(out, sample, step=)` writing the prediction back. One working
reference exists: `TheWellDataProcessor`
(`neuralop/data/transforms/the_well_data_processors.py:15-187`), whose
`postprocess` keeps a rolling buffer
`cat((input_fields, output.unsqueeze(2)), dim=2)[:, :, -n_steps_input:]`
(`:176-184`). Write a ~100-line `HydroARDataProcessor` on that pattern rather
than a driver from scratch.

Two caveats: `eval_one_batch_autoreg` averages each loss over steps (`:673`) and
keeps no per-step curve, so **drift metrics must come from `ModelEval` fed with
an assembled trajectory**; and the mode string is inconsistent — the docstring
says `'autoregressive'` (`:138`) while dispatch compares `"autoregression"`
(`:454`). Use the latter.

For `workflow_torch/evaluate.py`, add a growing-prefix driver: seed `u_0`, call
the model, take output `[..., -1:]`, append, repeat. With `n_layers=7` the
receptive field is `1 + Σ2^k = 128 > T=38`, so a sliding window would place the
conv's left zero-padding where it never sat in training — growing prefix is the
only in-distribution choice at that depth, and it is affordable (≈ T²/2 ×
per-slice cost ≈ 30 s/event at the measured ~1.5 s per full pass). A windowed
variant needs `n_layers ≤ 5` (RF = 32 < 38).

`ModelEval.ar_rollout` (`model_eval.py:739`) is a placeholder to replace — never
called anywhere, single-event numpy, hardcoded 1-slice history, cannot serve a
sequence model. `train/apply.py:167-207 iter_model_result` chains blocks by
re-repeating the last slice and bypasses the normalizer: precedent, not
foundation.

**E. Exposure-bias mitigation (after D quantifies the drift).** Nothing exists —
no pushforward, unrolled, BPTT, scheduled-sampling or curriculum code anywhere in
the repo, and `loc_libs/LossFn.py` has no multi-step hook. Order by cost: input
noise during teacher forcing, then a pushforward phase (`k = 2–8`, backprop last
step only). Nearest existing pattern is `loglo_fno_4d.py:449-526`'s
`hfp_noise_alpha` input noise — same mechanic, different motivation (spectral
regularization), so a code reference only.

**F. Normalization sequencing.** Run `etau75_3d` **before** any envelope work: it
delivers D2 exactly, flattens the loss imbalance, and makes the AR map
near-identity. It has never been run — all 18 committed configs are `name: none`.
Only then is the envelope's marginal contribution (D7) measurable.

---

## 9. Gates

- `verify_causality(model, shape=(1,4,8,8,8,32))` passes for both causal types
  after A — precondition for everything later.
- **Prefix-truncation identity:** `model(x)[..., :k+1] ≈ model(x[..., :k+1])` to
  float tolerance, for several `k`. A direct consequence of causality, sharper
  and cheaper than the perturbation test, and the property that makes
  growing-prefix rollout computationally identical to training. *Already
  confirmed on real weights:* max|diff| ≈ 1.5e-7 (float32 noise) at
  k = 0, 1, 3, 7 on a `CausalFNO4D(n_layers=3)`.
- **T-independence:** one set of weights runs at T = 1, 2, 5, 38, 64. *Already
  confirmed.* This is what lets rollout start from a length-1 prefix.
- **Leakage guard:** `windowing: autoregressive` + `model_type: fno` must raise.
  As a positive control, forcing it through should drive training loss to ≈0
  within one epoch — the signature of identity-shift collapse.
- **τ grid per mode:** `τ_min + [0..T-2]dτ` under `autoregressive`,
  `τ_min + [1..T-1]dτ` under `trajectory`; `embedding_grid.json` round-trips the
  mode through `save_embedding_grid` / `load_embedding_grid`.
- **Teacher-forced vs. rollout gap** — the headline number: per-τ relative error
  of the volume-averaged `e` from one-pass teacher forcing vs. growing-prefix
  rollout on the same events. The divergence *is* the exposure bias, and it is
  what E must shrink.
- **Normalization equivalence:** with `etau75_3d`, iterating in `ẽ` and inverting
  once on the assembled trajectory matches per-step invert/re-normalize to float
  tolerance.
- **Single-slice inverse must never be silently wrong (§5a):** for every `k`,
  `normalizer.inverse` applied to one time bin must either match the full-array
  inverse at index `k` or raise. Today `etau75_3d` / `cosh_etau75_3d` return a
  result that is `(τ_k/τ_0)^{4/3}` too large with no error (11.32× at k=30),
  while the `ref` variants raise `ValueError`. Make the analytic pair loud too,
  or route every inverse through the assemble-then-invert path.
- **Pair-normalization equivalence (§5a):** for every `k`, the pair extracted
  after normalizing the full trajectory must equal slice `k` of the
  full-sequence-normalized array — i.e. `transform(batch)[..., k]`. Asserting
  this across all `k` and all four normalizer names catches the
  normalize-after-slicing bug (which silently treats every sample as τ₀) in one
  cheap test, with no model involved.
- **τ-extrapolation guard (§5a):** with `etau75_eta_3d` or
  `etau75_eta_shape_3d`, a rollout requesting `τ` beyond the `ref` table's last
  column must raise rather than clamp or wrap to column `-1`.
- **Envelope coefficient sharing (§5b):** all pairs drawn from one event must
  produce identical `(a_j, b_k)`, since they encode the same `u0`. Asserting this
  catches an accidental re-encode from `u_k`, which would silently degenerate the
  envelope into a per-step FiLM gain (D1).
- **Envelope τ-argument independence (§5b):** `M(c, τ, η)` evaluated at a given
  physical τ must not depend on that τ's *index* in the input tensor — feed the
  same τ from a length-1 and a length-38 tensor and compare. This is the property
  `NormFn3d` lacks (`NormFn3d.py:79` derives τ positionally) and the reason the
  envelope is pair-safe.
- **Ladder:** `none` vs `etau75_3d` under `windowing: autoregressive`, scored
  with `ModelEval` (`frmse`, `crmse` on channel 0, per-field errors as the
  `PLAN_learned_norm.md` D3 guard — velocities must not degrade).

---

## 10. Open decisions

1. **Which regime to commit to** after the full-sequence experiment: keep the
   causal trunk with random sub-windows (§4c), or move to a 3D FNO with history
   as channels (§4b). The deciding evidence is whether history measurably helps —
   which an ablation over `k` (history length) answers directly.

   > **Settled — see `PLAN_LogLo_CNO.md` §2.** The causal part is **not** needed,
   > and the argument that decided it is not the one anticipated here. History was
   > proposed as compensation for the unobserved `π^μν`, but at zero baryon
   > chemical potential the EoS gives `p, T, s, c_s²` algebraically and
   > `σ^{μν} = ∇^{⟨μ}u^{ν⟩}` comes from spatial velocity gradients already in the
   > slice, so `π_NS = 2η(e)σ(∇v)` needs no history at all. Only the second-order
   > `τ_π` lag is lost. The trunk is therefore **Markovian in τ** — no temporal
   > convolution, no causal masking.

   **If LOGLO is the intended trunk, this decision also settles whether the
   causal part is needed at all — and under pair training it is not.** LOGLO's
   contribution is the *local spatial* branch: spectral convolutions on
   non-overlapping (X, Y, Z) patches, plus the global branch and the HF residual
   stream. All three operate on `x_bt` of shape `(B·T, C, X, Y, Z)` — per τ-slice,
   with T folded into the batch axis — so **nothing in LOGLO touches τ**. Its own
   docstring lists the causal factorization as a separate, orthogonal idea.

   The draft already separates them at a method boundary:
   `CausalLogLoBlock._spatial_forward(x_bt, apply_activation)`
   (`docs/addition_drafts/CausalLogLo4d/causal_loglo_4d_v2.py:415`) computes all three
   branches on a 5-D tensor; the block's `forward` folds T in before it and
   unfolds plus runs the causal `Conv1d` after. **A LOGLO-3D block is
   `_spatial_forward` applied directly to `(B, C, X, Y, Z)`** — dropping the
   fold/unfold and the temporal conv. A simplification, not new work.

   Checked against §7a's three reasons at `W=1`: periodicity is vacuous (no τ
   FFT exists), arrow-of-time is vacuous (one output, nothing to order), and
   non-stationary τ statistics remains real but was never addressed by the causal
   conv either — its weights are shared across τ too. What addresses it is **τ
   conditioning**, i.e. the per-sample scalar τ injection of §4b. So the coherent
   target is:

   ```
   LOGLO-3D spatial block + history stacked in channels (in_channels = 4k)
                          + per-sample scalar τ conditioning
                          + pair/window sampling  →  O(N) rollout
   ```

   No causal machinery anywhere, and materially simpler than the drafted
   `CausalLogLo`. It also sidesteps a port problem: `causal_loglo_4d_v2.py`
   carries a private duplicate of `sinusoidal_tau_embedding` / `_TauBias`
   (`:158`, `:194`) that would otherwise need deduping against
   `neuralop/layers/embeddings.py`; a 3D block needs the scalar-τ injection
   instead.

   **Costs to weigh.** Giving up the causal trunk gives up parallel supervision
   (§7b, 2c): 38 honest next-step signals per forward pass becomes 1 per sample,
   recovered in optimizer steps (304/epoch vs 8) plus decorrelation and per-sample
   loss normalization — roughly a wash on supervision count, a win on
   conditioning. Spatial FLOPs per transition are comparable; the temporal conv
   goes away and the lift widens to `4k` input channels. And the dilated receptive
   field goes away, so `k` becomes an explicit hyperparameter rather than falling
   out of `n_layers` — see open decision 2.
2. **History length `k`** if §4b is chosen. `π^μν` relaxes on `τ_π`; `k` should
   span at least one relaxation time in units of `dτ = 0.1 fm/c`.

   > **Quantified — see `PLAN_LogLo_CNO.md` open decision 1.** For conformal
   > kinetic theory `τ_π ~ 5η/(sT)`, which at `η/s ≈ 0.1–0.2` and
   > `T ≈ 0.2–0.4 GeV` is ≈ 0.3–1 fm/c, i.e. **`k ≈ 3–10`**. Treat it as an
   > ablation over `k ∈ {1,3,5}`, not a design assumption — and note it is only
   > needed if the dropped lag (R13 there) actually bites.
3. **Whether to store `π^μν` in the data instead.** Every argument for history in
   §4 exists only because the shear stress was dropped at write time. Adding those
   channels to the HDF5 schema would make the state closed and a Markovian
   operator well-posed — a data-pipeline change that would simplify the model
   side considerably. Worth costing before committing to §4b or §4c.

---

## 11. Recommended sequencing (reminder)

This ordering spans both this document and `PLAN_learned_norm.md`; it is recorded
here because most of the dependencies are rollout-side.

**Two facts anchor it.**

- **For τ, the envelope is not the first lever.** D2 — the compounding argument —
  is delivered by the existing fixed `etau75_3d` (§5), so the envelope's marginal
  τ claim is D7 alone. And `etau75_3d` **has never been run**: all 18 committed
  configs are `normalization: none`.
- **For η there is no analytic baseline at all.** The options are no correction
  (`etau75_3d`), a phenomenological `cosh(η)^α` with a single *global* α, or a
  dataset-averaged `(n_eta, n_tau)` table that breaks D6, cannot extrapolate in τ,
  and travels behind a silent-fallback path. The envelope's marginal value is
  therefore **much larger for η than for τ**.

**The coefficient families are constrained differently, and this drives the
order:**

| | constrained by | regime-dependent? |
|---|---|---|
| `a_j` (τ) | multiple τ probes with a long lever arm in `ln(τ/τ₀)` | **yes** — one-shot is badly conditioned (loss dominated by early τ, shortest lever arm) |
| `b_k` (η) | η structure *within every single slice* | **no** — every sample carries the full η axis |

So the η half can be developed in today's one-shot pipeline with no rollout work,
while the τ half wants AR/windows first. The basis is separable by construction,
so this splits cleanly: implement the full `LogEnvelope` but **freeze `a_j` at the
Bjorken init (`a₁ = 1`) and train only `b_k`** — §6's "freeze at the analytic
init" mitigation applied selectively rather than as a fallback.

**Order:**

0. **Per-event η-profile measurement (no model code).** Compute
   `compute_ref_etau75_eta`'s table *per event* rather than averaged
   (`norm_utils.py:140-141`, via the `_ref_accumulate` extension point sketched at
   `:93-100`) and report two numbers: the residual of projecting `log ref` onto
   `ψ_k(η)` (is a 2–3 term basis expressive enough — genuinely unknown for η,
   unlike τ where Bjorken answers it), and the **event-to-event scatter** of the η
   profile, which is exactly what a per-event learned `b_k` buys over the
   dataset-level table. Nearly free, and it can reorder everything below.
1. **`**kwargs` fix + τ-grid mode + run `etau75_3d`.** Two one-liners and a config
   edit. Unblocks the only models carrying embeddings, and establishes the
   baseline without which no normalization result is interpretable.
2. **η half of the envelope**, `a_j` frozen. Regime-independent, and it addresses
   the place the existing machinery is genuinely deficient.
3. **AR collate (Tier 1, §8 B′).** One line plus the causal gate. Enables the
   teacher-forced-vs-rollout gap measurement (§9).
4. **τ half of the envelope**, unfrozen — now in the regime where its coefficients
   are well conditioned (§5b).
5. **LOGLO / CNO trunk swaps.** Orthogonal by D14/D15, so nothing is lost by
   deferring; most expensive and least diagnostic, and they carry integration debt
   (`causal_loglo_4d_v2.py` is not in the neuralop package and holds a private
   duplicate of the τ embedding that should be deduped against
   `neuralop/layers/embeddings.py`; none of the drafts have tests).
   **If pair/window training is chosen at step 3, the LOGLO-3D route in open
   decision 1 removes most of that debt** — it needs only `_spatial_forward`
   applied to a 5-D tensor, with no temporal conv and no τ-embedding dedup.

   > **Superseded — see `PLAN_LogLo_CNO.md`.** This step-5 placement was argued on
   > *diagnostic* grounds (cheapest experiments first). It is reordered there: the
   > jet-deposition programme gates on the LOGLO trunk
   > (`PLAN_jet_source.md:359`), so the trunk goes **first**. Phase 0 below
   > (steps 1–2 here) is still shared and still small.

**Caveat on step 2.** η is the half with **no analytic gate** — Bjorken is
η-independent and boost-invariant solutions have `b_k ≡ 0` by construction, so
neither G-Bjorken nor G-Gubser can exercise it. The only validation is held-out
dAu, currently 2 events. Develop η early, but treat its gate story as open until
the analytic test data lands.
