# PLAN_learned_norm_deviations.md — reconnaissance record and revision plan

Status: reconnaissance complete (2026-09-14, verified against `7302307`).
Phase 0 fixes not yet applied; document revision not yet applied.
Subject: `PLAN_learned_norm.md` (committed 2026-08-06 in `6010ee8`).
Related: `PLAN_jet_source.md` §0 (the reconnaissance pattern this follows),
`PLAN_OmegaConf.md`, `DATA_PIPELINE_PLAN.md`.

> Companion to `PLAN_learned_norm.md`, in the same role
> `PLAN_jet_source_deviations.md` plays for `PLAN_jet_source.md:22`: it records
> what that plan assumed, what the code actually does, and what must change.
> Read this before implementing anything from the learned-norm plan.

---

## Context

`PLAN_learned_norm.md` (259 lines, header "Status: design finalized,
implementation not started") proposes replacing the `NormFn3d` etau75-family
trend removal with a learned, per-event, analytic multiplicative envelope that
lives **inside** the model: `u(τ,x,y,η) = M_φ(τ,η) ⊙ ũ`, with a tiny encoder
reading the τ₀ slice and emitting O(10) coefficients of a smooth separable
log-envelope.

**Verdict: the physics and the core mechanism survive intact; the wiring
section is wrong in every particular, four claims are now false, and four gaps
are unaddressed.** The plan was written against an imagined target
architecture — its sibling `PLAN_jet_source.md:12-20` admits this for itself and
adds a mandatory §0 reconnaissance section; `PLAN_learned_norm.md` has none.

**Target regime (decided):** the revised document treats **today's one-shot
trajectory operator as primary** — `x` = τ₀ slice repeated, `y` = full
trajectory. The iterative-rollout and single-fixed-interval regimes are recorded
as **contingency sections** with their own analyses, reachable from branch N2 of
the §0 reconnaissance table, so the document stays correct if the trunk changes
later without being rewritten around a regime that does not yet exist.

**Target stack (decided):** `workflow_torch` + the vendored neuralop
(`fno`, `causal_fno4d`, `causal_fno4d_tau_eta`), not the `CausalLogLo` draft.
D14/D15 keep the envelope trunk-agnostic so it carries over unchanged.

Scope note: analytic-solution test data (Gubser and similar) is deliberately
**out of scope** — explicit test files will be produced separately later. Gates
below are limited to what needs no external event generator.

---

## Assessment

### What still holds

- **The mechanism.** Nothing in the repo invalidates the factorization, the
  frozen-at-τ₀ encoding, or the low-dimensional separable log-envelope.
- **D3 (channel scope)** is already how the code behaves — `NormFn3d` touches
  only channel 0 (`loc_libs/NormFn3d.py:81`); `vx, vy, vz` pass through. The data
  has only 4 channels (`ed, vx, vy, vz`, `README.md:1069`), so there is no
  π^{μν} to scope out. Implement ed-only from day one, not "later".
- **D5 (embeddings)** — machinery exists natively
  (`neuralop/layers/embeddings.py:390,407,427,452`, injected two-point at
  `causal_fno_4d.py:446-460`). See the answers section for how it interacts.
- **D6 (continuity in τ, η)** — sound, and sharper than stated: `ref` is a table
  on the *post-downsample* `(n_η, n_τ)` grid (`loc_libs/norm_utils.py:129-150`),
  so it genuinely breaks under train-coarse/evaluate-fine.
- **D8, D9, D10** — unchanged. D9 is currently vacuous (no FV hybrid in the
  production path) but is the right forward constraint.
- **D11's motivation is confirmed by real code**: `workflow_torch/evaluate.py:197-203`
  silently sets `normalizer = None` and evaluates on raw data when
  `normalizer.npz` is missing.
- **The seam is better than assumed.** `workflow_torch/_model.py:90` already has
  a `_TauEtaWrapper(nn.Module)` doing this exact pattern, inside the one builder
  `train.py`, `resume.py` and `evaluate.py` all share. And
  `normalization: {name: none}` already delivers raw physical fields
  (`loc_libs/data/collate.py:25-26`) — zero edits under `loc_libs/data/`.

### What is now false

1. **The dependency list (`:4-6`).** `gubser_bjorken_harness.py` and
   `STAGED_PLAN.md` have never existed on any branch
   (`git log --all --diff-filter=A` finds nothing). `causal_loglo_4d_v2.py`,
   `trainer_adapter.py` and `combined_causal_loglo_loss.py` are drafts under
   `docs/addition_drafts/`, none of them wired into the production path. Filename
   status as of 2026-09-14 — four `ConservationLayer/` files were renamed to
   underscores mid-review (pure renames, content identical), so
   `combined_causal_loglo_loss.py`, `conservation_projection.py`,
   `fireball_mask.py` and `README_conservation_projection.md` are now
   importable. **`docs/addition_drafts/ConservationLayer/trainer adapter.py` still
   has a space**, as do `docs/addition_drafts/FastData/structure_preserving_hydro
   _fv.py` and `docs/addition_drafts/CausalLogLo4d/combined_causal_loglo_ loss.py`
   (the older pre-mask copy). The usage snippet at `trainer adapter.py:48-52`
   therefore now resolves except for its own module.
   Production runs `fno` | `causal_fno4d` | `causal_fno4d_tau_eta`
   (`_model.py:23`) with stock `LpLoss(d=4,p=2)` / `H1Loss(d=4)`
   (`train.py:315-318`). No FireballMask, no spectral loss, no conservative crop.

2. **No autoregressive rollout — D2 and Step 5 are moot.**
   `loc_libs/data/collate.py:34-35` builds `x = repeat(batch[...,:1], T-1)` and
   `y = batch[...,1:T]`: a one-shot trajectory operator. D2's integrating-factor
   argument, Step 5's rollout driver, and the headline ablation metric "rollout
   drift" (`:193`) have no object. `PLAN_jet_source.md:174-176` names this the
   Stage-4 one-step reformulation and also blocks on it. The only rollout code is
   `ModelEval.ar_rollout` (`loc_libs/model_eval.py:739`), a numpy helper for a
   hypothetical 1-step model that applies no normalization at all.

3. **The `demodulate` leg of Step 2 removes no trend.** Every input slot is a
   copy of the same τ₀ slice (`collate.py:34`), so the input is constant along τ
   and carries no secular decay. Demodulating at the physically correct time
   gives `log M(τ₀,η) = Σ b_k ψ_k(η)` — the plan's basis is polynomial in
   `L = ln(τ/τ₀)` (Step 1), so every `φ_j(0) = 0` — i.e. a **static per-event η
   rescale with no τ dependence**, collapsing to the exact identity when
   `b_k = 0` (the boost-invariant case, and the recommended first iteration).
   The real forward is `encode(x[...,0]) → trunk(x) → ⊙ M(coeffs, τ_out, η)`,
   and D1 becomes automatic rather than a decision.

   Same root cause as claim 2: the leg *is* meaningful for a one-step operator,
   where the input sits at a moving physical time. The consequence for §1 is
   that the mechanism must be restated as an **output-side** argument — the
   trunk emits a quasi-stationary `ũ` and the trend is reapplied analytically,
   so the spectral layers never synthesize secular decay through machinery that
   assumes periodicity. §1 as written argues input-side, for a non-stationarity
   the input cannot exhibit. (Note: if G-init adds a constant term with bias
   `ln τ₀` to match absolute-τ `etau75_3d`, then `M(τ₀) = τ₀ ≠ 1` — still
   τ-independent, so the conclusion is unchanged.)

4. **"ref/shape_ref `.npy` files" (`:102`, `:253`).** There are no `.npy` ref
   files — the ref is inside `model_dir/normalizer.npz`
   (`norm_utils.py:236-250`), already beside the checkpoint. What the envelope
   removes is the silent-fallback path and the implicit `(n_η, n_τ)` shape
   contract, not a loose file. It also introduces a *new* stale-state mode
   (`build_model` must know the envelope is on, or `load_state_dict` mismatches)
   — mitigated by `loc_libs/eval.py:204` using `strict=True`, so it fails loudly.

### Gaps the plan does not address

5. **τ off-by-one, already live in production.** `_model.py:70` builds
   `make_tau_tensor(tau_min, dtau, n_tau = T-1)` = `τ_min + [0..T-2]·dτ`
   (`causal_fno_4d.py:466-475`), but the targets sit at `τ_min + [1..T-1]·dτ`.
   Harmless for a monotone coordinate signal — fatal for an envelope, which
   would be wrong by `(τ_k/τ_{k+1})^{4/3}` ≈ 0.80 at the first step. Every eval
   site papers over the same offset with the `concatenate([x0, out])[..., 1:]`
   trick (`loc_libs/eval.py:109-110`).

6. **D4 assumes a pointwise transform that does not exist separably**, and the
   plan's "inverse pointwise transform inside `forward`" is actively harmful.
   `**0.75` is hardcoded at `NormFn3d.py:81`, `**(1/0.75)` at `:107` behind a
   non-differentiable `np.clip`. In torch, `x**(4/3)` NaNs on negative trunk
   output and its gradient `(3/4)x^{-1/4}` diverges at zero — which is most of
   the dAu volume. Needs a new decision (D4a below).

7. **The plan forfeits normalization's loss-balancing role without saying so.**
   `LpLoss(d=4,p=2).rel` flattens `start_dim=-4`, i.e. `(X,Y,Z,T)` — τ included —
   into **one ratio per (event, channel)** (`data_losses.py:183-193`), with no
   per-τ normalization and no quadrature weighting in `rel`. Every cell enters
   the numerator with equal weight on its *absolute* squared error, so if model
   error is a roughly fixed fraction of the local field, τ-slice `k` contributes
   in proportion to `Σ_{x,y,η} e(τ_k)²`.

   Estimate (not measured): under ideal Bjorken `e ∝ τ^{-4/3}` on a frozen
   transverse profile that goes as `τ^{-8/3}`; over the target range
   τ = 0.68 → 4.38 fm/c (ratio 6.44) the last slice carries
   `6.44^(-8/3) ≈ 0.7%` of the first slice's weight. Real transverse expansion
   spreads the support as the central density falls, so the true figure is
   higher — treat it as "well under a few percent" and measure it if it becomes
   load-bearing.

   Emitting e^{3/4}-scaled units makes `e^{3/4}·τ ≈ const`, so all τ contribute
   roughly equally. That is a large change to *what is being optimized*,
   separate from any representational gain — and it confounds any envelope-vs-
   `none` comparison. **The control is rung 1**: `etau75_3d` reweights the loss
   the same way with a fixed, non-learned envelope, so `etau75_3d` vs `none`
   isolates the reweighting and envelope vs `etau75_3d` isolates the learned
   part. Related: `H1Loss(d=4)` sums squared derivatives over all 5 terms
   (`data_losses.py:480-483`), so `∂τ M` now multiplies the trunk's error in the
   H¹ numerator — expect L² and H¹ to move differently between rungs.

8. **Any wrapper must be `forward(self, x, **kwargs)`.** The Trainer does
   `out = self.model(**sample)` with `sample = {'x','y'}`
   (`neuralop/training/trainer.py:524`). Stock `FNO.forward` absorbs `y`;
   `CausalFNO4D.forward(self, x)` (`causal_fno_4d.py:300`),
   `CausalFNO4DTauEta.forward(self, x, tau, eta)` (`:405`) and
   `_TauEtaWrapper.forward(self, x)` (`_model.py:97`) do not — so the causal
   model types would raise `TypeError` on batch 0 today. The last real run used
   `model_type: fno` (`workflow_torch/out/training.log`); no test covers the
   causal path.

### Status facts that reorder the priorities

- **All 18 committed YAML configs set `normalization: {name: none}`.** The
  etau75 family the plan is defined as reproducing **has never been run**. There
  is no baseline, and G-init has no reference.
- **Only dAu min-bias data exists** (`data/dAu_25ev_mb*.h5`, 65×65×33×39,
  τ ∈ [0.58, 4.38] fm/c), and `config.yaml:29` uses `nevents_in: 10` — 8 train,
  2 val. Any ablation result at that n is noise. §6's "encoder overfitting at
  250 events" risk is understated by more than an order of magnitude.
- **The η half of the envelope has no validation path.** Bjorken is
  η-independent and boost-invariant analytic solutions have `b_k ≡ 0` by
  construction, so neither can exercise `b_k`. Only the dAu events can, and they
  are far too thin. Recommend shipping the first iteration with `b_k` disabled
  (`n_eta_basis: 0`), which also halves the overfitting surface.
- **The drafts landed one day before this review.** Commit `7302307`
  (2026-09-13) added 4307 lines (`conservation projection.py`,
  `fireball mask.py`, `combined causal loglo loss.py`, `trainer adapter.py`,
  `structure_preserving_hydro _fv.py`, `cno3d_local_branch.py`) — all under
  `docs/addition_drafts/`, all originally with spaces in the filenames (four since
  renamed — see false claim 1), none imported by `loc_libs/` or
  `workflow_torch/`, none covered by `tests/`.

---

## Answers to two design questions (to be written into the doc as D14, D15)

**Is the sinusoidal embedding separate and independent?** Yes at the code
level — the embedding is *inside* the trunk (`causal_fno_4d.py:446-460`), the
envelope is a wrapper *outside* it; different objects, no shared state, neither
imports the other. They share exactly one thing: the τ/η coordinate grids built
at `_model.py:70-71`. That must become one source of truth, because the shared
grid currently carries the off-by-one of gap 5 — tolerable for an embedding,
fatal for an envelope. Note also `embedding_grid.json`
(`training_utils.py:202`) persists only the embedding's view of the grid. The
one real coupling is a training-dynamics one, already stated as D5: removing the
amplitude cue makes the embedding more load-bearing, which makes fixing gap 8
(so `causal_fno4d_tau_eta` can train at all) a prerequisite rather than a
nicety.

**Is it model-independent?** Yes by construction, if the wrapper is built as the
kwarg firewall: `forward(self, x, **kwargs): return self.trunk(x) * M` absorbs
the Trainer's `y=` and passes only `x` down, so every trunk works unchanged —
including the three that would otherwise raise `TypeError`. Wrapping inside
`_model.py:build_model` covers train/resume/evaluate at once. Three conditions
keep it from being *zero* extra steps for a future model: (a) the trunk must
keep the `(B,4,X,Y,Z,T)` in/out contract — a model that changes `T` via
`output_shape` or alters channel semantics needs attention; (b) `state_dict`
keys get prefixed, so wrapped and unwrapped checkpoints are not interchangeable
— the same trap `_model.py:1-10` already documents for `_TauEtaWrapper`,
requiring an `envelope.json` beside `embedding_grid.json`; (c) D9's rule that a
trunk already owning the mean dynamics (the FV hybrid) must not also get the
envelope — config-level, not code.

---

## Contingency: if the trunk becomes iterative (Stage 4)

> **Superseded in part.** The rollout mechanics — how iteration is achieved, the
> training regimes and their trade-offs, normalization and embeddings under
> iteration — are now in **`PLAN_iterative_rollout.md`**. What remains here is
> only what is specific to the *learned envelope*. Three claims in the original
> version of this section were wrong and are corrected below.

An iterative rollout **reactivates the dormant half of the plan, and it is the
stronger half.** False claims 2 and 3 reverse: the demodulate leg becomes
meaningful (the input sits at a moving physical time and carries the decay),
§1's input-side mechanism argument works as written, and D2 becomes the headline
justification — over 38 steps a per-step trend bias of `(1+δ)` compounds to
`(1+δ)^38`, so δ = 1% is a 46% drift in the cooling curve. D8 (`a(τ)`) becomes
necessary rather than optional, and "rollout drift" becomes measurable.

**Correction 1 — the cost was overstated.** This section originally called
Stage 4 "larger than the envelope itself". It is not: `CausalFNO4D` is already
structurally causal (`causal_fno_4d.py:210-212`, proved by `verify_causality` at
`:496`), so teacher-forced autoregressive training is **one line of
`collate.py`** — `x = batch[..., :T-1]` instead of the τ₀ repeat. False claims 2
and 3 therefore reverse for the price of a config switch, not a rewrite. See
`PLAN_iterative_rollout.md` §1.

**Correction 2 — gap 5 / Phase 0b is regime-dependent, not "escalates to
blocking".** The current τ grid `τ_min + [0..T-2]dτ` is **already correct** for
an autoregressive reading, where input position `k` sits at `τ_min + k·dτ`;
applying Phase 0b's shift would *break* it. The grid is wrong only under the
present one-shot collate. The fix therefore belongs in the collate, and the grid
should follow the windowing mode rather than be patched in place.
`PLAN_iterative_rollout.md` §6.

**Correction 3 — D2's benefit comes from `etau75_3d`, not from the envelope.**
Under iteration with the existing fixed normalizer, `ẽ = e^{3/4}·τ` is
~τ-independent, so the AR map is near-identity and the trend is reapplied
*exactly* per step on inversion — which is precisely D2. The learned envelope's
marginal claim therefore narrows to **D7** (the per-event exponent, for systems
where 4/3 is wrong). This reinforces the existing priority that rung 1 must run
first. `PLAN_iterative_rollout.md` §5.

**How the τ-profile is learned from single steps.** The coefficients come from
`EnvelopeEncoder(u0)` and are a function of the **event, not the step**; only
the evaluation point of the analytic `M(τ,η)` varies (D6). A step therefore
constrains the log-ratio
`ln M(τ_{n+1}) − ln M(τ_n) = −Σ_j a_j [φ_j(L_{n+1}) − φ_j(L_n)]`, `L = ln(τ/τ₀)`
— **linear in `a_j` with known coefficients**, i.e. one equation in 2–3
unknowns. Different `n` probe different τ; constraints accumulate into the same
shared vector, so 38 steps over-determine it. Same total information as the
trajectory case, delivered across the epoch instead of within one sample: a
**variance/conditioning** issue, not identifiability.

- **This upgrades D1 from "avoid error feedback" to load-bearing.** Re-encoding
  from `u(τ_n)` would make `a_j` a function of `n` with nothing tying successive
  steps together — the envelope degenerates to a per-step FiLM gain with no
  global τ-profile. Encode-once-at-τ₀ is what makes the shape identifiable.
- **Batch-correlated τ sampling is the practical hazard.** Sampling one `k` per
  batch (the cheap fix for per-sample τ) constrains the slope at one τ per
  optimizer step, which makes `a_2` slow/unstable. Stratify `k` across the
  batch, at the cost of generalizing the embedding to per-sample τ.
- **Trunk/envelope confounding gets worse.** Per step, a local multiplicative
  constant can be absorbed by either. What prevents drift is `M` shared across
  all steps with only 2–3 DOF, plus D10. The coefficient budget stops being a
  modesty measure and becomes the identifiability mechanism — state it that way.
- **Decision: use a short pushforward window (`k = 2–8`).** The loss then sees
  the compounded `M(τ_{n+k})/M(τ_n)`, constraining the envelope over a finite τ
  span and recovering most of the trajectory setting's conditioning. Free on the
  encoder side: one gradient path per event regardless of `k`.
- **The η half is unaffected** — `b_k` is constrained within every single slice.
  Only the τ coefficients are distributed across samples.
- **Gap 7 depends on which AR sub-regime is used — this was stated too broadly.**
  Under **full-sequence teacher forcing** (the one-line collate change, the
  likely first step) `LpLoss.rel` is still a single global ratio over
  `(X,Y,Z,T)`, so the τ-weighting imbalance **persists unchanged** and D13 still
  applies; `etau75_3d` is what flattens it. It dissolves only under **pair-based
  one-step** training, where each sample is its own relative ratio, and it partly
  returns under a multi-step pushforward loss. Record that the sub-regimes have
  different dominant justifications.

**What it costs:** far less than this section originally claimed (correction 1).
The collate change is one line; the encoder additionally needs `u0` in the batch,
which is free — the Trainer moves every tensor-valued key to device
(`trainer.py:515`) and passes it to `forward` as a kwarg. What genuinely needs
deciding is the training regime (full sequence vs. random sub-windows vs.
Markovian with history-as-channels) and the rollout driver; both are worked
through in `PLAN_iterative_rollout.md` §4 and §8, including the leakage trap that
makes `model_type: fno` unusable under an AR collate.

**New gates:** semigroup/consistency (N-step rollout vs. one-shot at shared τ)
and exact-ratio (`M(τ_{n+1})/M(τ_n)` at float precision). G-Bjorken sharpens
into a strong cheap test: zero cooling-curve drift over arbitrary rollout length.

**Unchanged:** D3, D5, D6, D9, D10, D11, D12, D14, D15; the `**kwargs` firewall;
`_model.py:build_model` as the seam; G-init and G-invert; rung 1 first.

**Sequencing verdict (revised).** Building the envelope against the one-shot
trunk now and porting it later is cheap, because D14/D15 keep it trunk-agnostic.
And — contrary to the original verdict here — *trying the autoregressive collate
first* is also cheap (correction 1), so the two are no longer competing
investments. The ordering that dominates both is unchanged: **run rung 1
(`etau75_3d`) first**, since under iteration it delivers D2 outright and is the
only control that separates the loss reweighting from the learned part.
Record this as branch N2 in the reconnaissance table, pointing at
`PLAN_iterative_rollout.md` rather than forking the document.

### Sub-case: training data covering only ONE timestep

The plan's applicability hinges on whether **τ_n varies across training
samples**, not on how many slices a sample contains.

- **τ_n varies** (transitions drawn from many times) — as above, the plan holds.
- **One fixed interval** (always τ₀ → τ₁) — **the τ-profile is not
  identifiable.** With `φ_j(0) = 0`, every sample gives the same scalar
  constraint `Δ log M = −(a₁L₁ + a₂L₁²)`: one equation, two unknowns, so only
  the combination `a₁ + a₂L₁` is determined and `M` at any other τ is
  unconstrained. D6's "mild τ extrapolation" is void and rollout would
  extrapolate an unidentified function.
  - **Survives, and is the valuable part:** drop to a **1-term basis**.
    `−a₁L₁ = scalar` is one equation in one unknown, giving
    `M(τ) = (τ/τ₀)^{−a₁}` by assuming the power-law form — i.e. the etau75
    assumption with a *learned per-event exponent*. That is D7's proposition and
    the highest-value claim in the plan for dAu/pAu. Ablation rung 3
    ("envelope, constant a") remains runnable; **rung 4 (D8, `a(τ)`) does not** —
    the centrality-dependent steepening needs multiple τ probes by construction.
  - **Dies with it:** §1's mechanism (no τ axis in the FFT to destationarize),
    the causal temporal stack (degenerate), D5's τ embedding (a constant), and
    every §5 interaction row about "removes the non-periodic τ power law".
  - **Partial rescue:** if different *events* sit at different intervals,
    identifiability returns at the level of the **encoder as a shared function**
    — each event is rank-1, but shared weights prevent independent per-event
    choices along the constrained line. Weak: rests on capacity and smoothness,
    not on the data. Treat as a risk, not a solution.
  - **Honest challenge to record:** with τ truly fixed,
    `M(τ_fix, η) = scalar(event) × η-profile(event)` and the τ basis is dead
    weight. What is actually being built is **learned per-event η-profile
    normalization** — simpler, and motivated differently from the current
    document. Decide that deliberately rather than inheriting the τ machinery.
  - **Recommended route:** the offline pre-check below runs on the data *on
    disk*, which still holds the full trajectory even when training uses one
    step. Fit the τ-profile from data, freeze it, and let the encoder learn only
    the per-event departure — separating "what is the τ shape" (answerable from
    data) from "what is this event's amplitude" (answerable from one interval).
- **Literally one slice per event on disk** — no evolution to learn; a
  project-level premise, outside this plan's scope.

Practical note for any `T = 1` regime: `LpLoss(d=4)` / `H1Loss(d=4)` take a `dt`
on a length-1 axis via `FiniteDiff(dim=4)`. Use `d=3` — which is what the
drafted `CausalLogLoLoss` already does, folding τ into the batch for its H¹ term.

### Cheap pre-check, no model code required

Settle "is a 2–3 term basis expressive enough?" by reusing `Normalizer.fit_lazy`
(`norm_utils.py:129-150`), which already accumulates a per-`(η,τ)` table chunked
over the train split; swap the accumulator to raw `ed` via the `_ref_accumulate`
extension point already sketched at `norm_utils.py:93-100`. Least-squares
project `log ref` onto the `(φ_j, ψ_k)` basis. Yields three things at once: a
residual that answers the expressiveness question; reference coefficients `ā_j`
that beat `a₁ = 1` as an initialization; and a target the learned per-event
coefficients should scatter around — a diagnostic valid in **both** the
trajectory and iterative regimes.

---

## Results — step 0d, ladder rung 1 (run 2026-09-15)

`config_baseline_etau75.yaml` and `config_baseline_none.yaml`, 50 events
(`dAu_25ev_mb.h5` + `dAu_25ev_mb_2.h5`), 40/10 split, full grid
`4 x 64 x 64 x 32 x 38`, `model_type: fno`, `n_modes [32,32,16,16]`,
`hidden_channels 16`, 100 epochs, `windowing: trajectory`.  The two differ in
exactly one key: `normalization.name`.  Scored on the held-out 10 events from
`best_model_state_dict.pt` (eval-selected, ~epoch 30).

### Read the verdict in physical units — and mask the padding

Two things had to be fixed before any number meant anything.

**The losses are not comparable.** Training loss is computed in normalised space
and `LpLoss` is a relative norm — invariant to a global scale, not to the
per-(eta, tau) reweighting `etau75_3d` applies.  The verdict comes from
`evaluate.py` -> `ModelEval`, which inverts the normalizer and scores physical
fields.

**`ModelEval`'s relative metrics are meaningless unmasked.**  With
`active_threshold` off (the `config_eval.yaml` default) they read `nRMSE ~ 700`,
`cRMSE_e0 ~ 1e11`: the freeze-out padding divides by structural zero, the same
failure that forced masking into the eta pre-check, `rollout_gap` and the Tier-2
index.  `model_eval.py` documents it at the top of its own file and ships the fix.
At `active_threshold: 0.3` those become `0.448` and `0.039`.

### The numbers

Absolute metrics are threshold-independent (they are not masked):

| | RMSE | MaxError | bRMSE |
|---|---|---|---|
| `etau75_3d` | 0.05001 | 0.3933 | 0.03404 |
| `none` (control) | **0.04748** | 0.3928 | **0.03149** |

Relative metrics, scanned over the mask threshold:

| thr | active % | nRMSE etau75 / none | cRMSE_e0 etau75 / none | fRMSE_high etau75 / none |
|---|---|---|---|---|
| 0.05 | 2.91 | **0.512** / 0.586 | 0.069 / **0.061** | 0.570 / **0.567** |
| 0.1 | 2.13 | **0.518** / 0.725 | 0.066 / **0.059** | 0.620 / **0.584** |
| 0.3 | 0.96 | **0.448** / 0.871 | **0.039** / 0.046 | **0.515** / 0.620 |
| 0.5 | 0.59 | **0.345** / 0.825 | **0.029** / 0.030 | **0.439** / 0.638 |

### Verdict: qualified, not clean

* **nRMSE favours `etau75_3d` at every threshold**, by 1.1x to 2.4x, and the
  margin grows as the mask tightens onto the hot core.  This is the metric the
  ladder is scored on, so **rung 1 passes on its own terms.**
* **It costs absolute accuracy**: RMSE 5.3% worse and bRMSE 8.1% worse than the
  control.  RMSE is dominated by high-amplitude early-tau cells, which is exactly
  what the normalisation de-emphasises, so this is the expected trade rather than
  a contradiction — but it is a real cost and it is not what a reader assumes from
  "normalisation helped".
* **cRMSE_e0 and fRMSE_high change sign between thresholds 0.1 and 0.3.**  At
  loose masks the control conserves energy better and resolves high-k better; at
  tight masks `etau75_3d` does.  **Neither conclusion is robust**, and any future
  claim about conservation or spectra from this pair must state its threshold.

### D3 — "velocities must not degrade": mixed, and vη is the one to watch

Per-field RMSE (threshold-independent):

| | ε | vx | vy | vη |
|---|---|---|---|---|
| `etau75_3d` | **0.01137** | **0.02768** | 0.02995 | 0.13104 |
| `none` | 0.01310 | 0.02867 | **0.02928** | **0.11887** |

Per-field nRMSE at 0.3: ε **0.0497**/0.0591, vx **0.839**/2.443, vy
**0.821**/0.885, vη **0.0839**/0.0957 (etau75 / none).

So on **relative** error every field improves, vx dramatically (2.4435 -> 0.8387).
On **absolute** error `vy` degrades 2.3% and **`vη` degrades 10.2%**.  D3 is
therefore **not a clean pass**: it holds in nRMSE and fails for vη in RMSE.  vη is
the field the eta-dependent normalisation variants act on most directly, so this
is the number to watch when `etau75_eta_3d` is run — and the reason the
per-field breakdown now ships in `metrics_eval.json` at all (`summary()`
collapses over channels, so D3 was previously unreadable).

### Also recorded

* Both `fno` runs **overfit well before epoch 100**: eval l2 bottoms near epoch 30
  (1.016 / 0.955) then oscillates to 1.45 while train loss falls monotonically
  3.73 -> 0.53.  100 epochs is past the useful point at 40 training events; the
  eval-selected checkpoint is the one to score.  Set `n_epochs` nearer 40 with
  `min_save_epoch` unchanged for the next run.
* Wall time 5977 s and 5967 s, ~56 s/epoch, peak CUDA 13.2 GB, 302 M parameters.

---

## Phase 0 — prerequisite code fixes (do first, independent of the envelope)

Three of the findings above are genuine bugs in the current code, not defects in
the plan document. They are small, isolated, valuable regardless of whether the
envelope is ever built, and each is a prerequisite for it. Nothing in the tree is
invalidated: the one checkpoint present is a `model_type: fno` smoke test with no
embedding.

*(For contrast — not bugs, no Phase-0 action: the demodulate no-op is a document
defect with no code counterpart, and the loss weighting is `LpLoss`'s documented
behaviour. Both are handled by the document edits below.)*

**0a. The causal model types cannot train.** `Trainer` calls `model(**sample)`
with `sample = {'x','y'}` (`trainer.py:524`); `_TauEtaWrapper.forward(self, x)`
(`workflow_torch/_model.py:97`) and `CausalFNO4D.forward(self, x)`
(`causal_fno_4d.py:300`) do not absorb `y`, so both raise `TypeError` on batch 0.
Stock `FNO.forward` absorbs it via `**kwargs`, which is why the smoke test passed
and this has never surfaced. Add `**kwargs`. **Most consequential of the three** —
it unblocks the only two model types that carry τ/η embeddings, i.e. D5.
Add a test: `tests/` currently has no coverage of the causal path at all.

**0b. The τ embedding grid is offset one `dτ` from the targets.**
`workflow_torch/_model.py:70` builds `make_tau_tensor(tau_min, dtau, n_tau=T-1)`
= `τ_min + [0..T-2]·dτ`, while `y = batch[..., 1:T]` (`collate.py:35`) sits at
`τ_min + [1..T-1]·dτ`. Blast radius today is nil — it is a monotone relabeling
the network simply learns around, and `save_embedding_grid` /
`load_embedding_grid` (`training_utils.py:202,228`) keep train and eval
consistent. It becomes harmful the moment anything reads τ *physically*, which
is exactly what an envelope does. Fix now while it costs nothing, and make the
corrected grid the single source of truth the envelope will later share (D14).

**0c. Silent normalizer fallback at eval.** `workflow_torch/evaluate.py:197-203`
sets `normalizer = None` and evaluates on raw data when `normalizer.npz` is
missing — silent wrong answers, and precisely the failure mode D11 claims to
remove. Make it a hard error. Contrast `loc_libs/eval.py:204`, which already uses
`strict=True` and fails loudly; match that behaviour.

**0d. Run the etau75 baseline.** Not a fix — a one-key config edit
(`workflow_torch/config.yaml:40-42` → `name: etau75_3d`) at a real event count.
Rung 1 of the ablation ladder has never been run, so G-init has no reference and
the ladder has no floor. It is also the control that separates the loss
reweighting from the learned part (gap 7). Highest information per unit effort in
the whole plan.

---

## Plan of record — edits to `PLAN_learned_norm.md`

Single file to modify: `PLAN_learned_norm.md`.

### 1. Header — replace the status and dependency block (`:3-6`)

State that the wiring was re-verified against `7302307` (2026-09-14) and that
the plan targets the production `workflow_torch` stack. Real dependencies:
`workflow_torch/_model.py` (the single construction seam),
`loc_libs/NormFn3d.py` + `norm_utils.py` (the etau75 baseline to reproduce),
`neuralop/layers/embeddings.py` (D5). Explicitly list as **not** dependencies,
with reasons: the five `docs/addition_drafts/` files (drafts, not wired into the
production path; `trainer adapter.py` additionally not importable — see false
claim 1) and `gubser_bjorken_harness.py` / `STAGED_PLAN.md` (never existed);
note that "Stage 4" means the one-step reformulation described in
`PLAN_jet_source.md` Step 1. Add a pointer to this deviations document.

### 2. Insert a new `## 0. Reconnaissance` section

Mirror `PLAN_jet_source.md:24-40` — a `| # | Assumption | How to verify | If
false |` table, answers recorded in this file. Seed with the assumptions that
were wrong or unstated this round:

| # | Assumption | Verify | If false |
|---|---|---|---|
| N1 | Layout `(B,C,X,Y,Z,T)`, `C = (ed, vx, vy, vz)`, only ch. 0 has a secular profile | `NormFn3d.py:6-7`; `README.md:1069` | rescope D3 |
| N2 | Trunk is a **trajectory** operator (τ₀ repeated in), not autoregressive | `collate.py:34-35` | if Stage 4 landed, restore D2/Step 5 verbatim |
| N3 | Every input slice is at τ₀, so demodulation is a no-op | `collate.py:34` | restore the full demodulate/remodulate sandwich |
| N4 | Normalization runs in the collate; `name: none` yields raw physical | `collate.py:25-33`; the 18 YAMLs | adjust Step 2's seam |
| N5 | Trainer calls `model(**sample)`, `sample={'x','y'}` | `trainer.py:524` | drop the `**kwargs` firewall |
| N6 | Model τ grid is `τ_min+[0..T-2]·dτ`; targets are at `τ_min+[1..T-1]·dτ` | `_model.py:70`; `collate.py:35` | drop the τ-offset correction |
| N7 | `ref` lives in `normalizer.npz`, not `.npy`; eval silently falls back to `None` | `norm_utils.py:236-250`; `evaluate.py:197-203` | restate D11 |
| N8 | `etau75_3d` uses **absolute** τ, not τ/τ₀ | `NormFn3d.py:79-81` | drop the τ₀ factor from G-init |
| N9 | No standalone `e^{3/4}`/`log` transform; `**0.75` is inlined | `NormFn3d.py:81`, `:107` | D4 becomes a no-op instead of new work |

### 3. Decisions: restate D1, D2, D4, D11, D12; add D4a, D13, D14, D15

- **D1** — demote to a note: not a choice, `collate.py:34` gives nothing else.
  Restate as "encoder input is `x[..., 0]`".
- **D2** — keep the physics, mark **deferred**: the integrating-factor and
  per-step-bias arguments become live the moment the Stage-4 one-step operator
  exists. Do not delete.
- **D4** — note that factoring `e^{3/4}` out of `NormFn3d` into a standalone
  invertible transform is a prerequisite, not an existing asset.
- **New D4a — output variable.** The model emits **e^{3/4}-scaled units** and
  does *not* apply the inverse pointwise transform inside `forward` (gap 6).
  This contradicts D11's "physical-in / physical-out"; resolve in favour of D4a
  and say so explicitly.
- **D11** — restate: the *per-event, learned* part travels in the `state_dict`,
  which removes the `normalizer.npz` silent-fallback path and the implicit
  `(n_η, n_τ)` shape contract. A fixed, parameter-free `e^{3/4}↔e` conversion
  stays external. Drop "all external `inv_*` calls disappear".
- **D12** — with a one-shot trunk, "before demodulation" exists only at τ₀, so
  D12 means "after remodulation". Also record that `FireballMask` with
  `relative=True` (`fireball mask.py:206-208`) takes `amax` over `(X,Y,Z)`, so
  it is exactly invariant to the τ part of `M` but **not** the η part.
- **New D13 — loss variable system.** Make gap 7 an explicit decision, with the
  ~0.7%-vs-equal-weighting figure recorded so the ablation is attributed
  honestly, and rung 1 named as the control.
- **New D14 — embedding independence.** The paragraph above, plus the rule: one
  τ/η source of truth, shared by embedding and envelope, offset-corrected.
- **New D15 — model independence.** The wrapper is the kwarg firewall; the three
  conditions (tensor contract, `state_dict` prefixing + `envelope.json`, D9
  ownership) stated as the contract a future trunk must meet.

### 4. Rewrite Step 2 (model integration) against the real seam

- Put the envelope at `neuraloperator-4d-2.0.0/neuralop/layers/envelope.py`,
  next to its D5 sibling — the project's convention is to vendor model pieces
  into the neuralop tree (`CausalFNO4D` in `neuralop/models/`, `TauBias`/
  `EtaBias` in `neuralop/layers/embeddings.py`), not a repo-root module.
  Two pure pieces: `LogEnvelope` (fixed bases, `evaluate(coeffs, tau, eta)`,
  no state — gives D6 for free) and `EnvelopeEncoder` (strided Conv3d on the τ₀
  `ed` slice → GAP → MLP → `(a_j, b_k)`, zero-init final layer).
- Wrapper in `workflow_torch/_model.py:build_model`, alongside `_TauEtaWrapper`
  (`:90`), gated by a new top-level `envelope:` YAML key read next to
  `normalization:` (`train.py:134`). `forward(self, x, **kwargs)`.
- `u₀` is free: `x[..., :1]` **is** the τ₀ slice, by construction.
- Pin `tau_out = tau_min + arange(1, T) * dtau` (gap 5), from the same source
  the embedding uses.
- Drop `demodulate` (false claim 3), drop the trailing inverse pointwise
  transform (D4a), drop "expose encode/step/decode for the rollout driver".
- Data side: no change. Set `normalization: {name: none}`.

### 5. Rewrite Step 3 (gates) — there is no harness to extend

All gates go in a new `tests/test_envelope.py`, following the existing pytest
convention (`tests/test_data_pipeline.py:1-25`: `sys.path.insert` to `loc_libs`,
skip when data is absent). Do **not** extend
`docs/addition_drafts/FastData/structure_preserving_hydro _fv.py` — it is a hydro
*solver* self-test host with a space in its filename; coupling it to the model
stack buys nothing.

- **G-init** — no data, no training. Two assertions, both needed, because
  `etau75_3d` uses absolute τ (gap 5 / N8): (a) exact reproduction of
  `Normalizer('etau75_3d')` in float64 up to the constant τ₀, indexed at
  `τ_k = τ_min + k·dτ` for `k = 1..T-1`; prefer adding a constant term to the
  ln-τ basis with bias `ln τ₀` so reproduction is exact with no leftover factor.
  (b) The loss-invariant form that actually matters:
  `LpLoss(d=4,p=2)(ũ_env, ũ_etau75) < 1e-6` — relative norms cancel a global
  constant, so if (b) passes and (a) fails you have a units convention to record,
  not a blocker.
- **G-invert** — no data. Round-trip at float64; re-evaluate `M` on a 4× refined
  τ grid against the closed form (D6).
- **G-Bjorken** — synthesize `e(τ) = e₀(τ₀/τ)^{4/3}` analytically in numpy
  (six lines on the (65,65,33,39) grid); no solver call. Restate as a
  **post-training diagnostic**, not a pre-training gate: the plan's "a₁ → 1"
  assertion requires training, so it cannot gate the seam. Assert both `a₁ → 1`
  *and* that `ũ` is τ-constant to tolerance.
- **G-Gubser** — mark **deferred**, pending the separate analytic test-data
  work. Record why it matters (it is the only route to a `b_k → 0` assertion)
  and that `b_k`-disabled is the interim answer.

### 6. Rewrite Step 4 (bookkeeping sweep) — scope it down

With a one-shot trunk there is exactly **one** variable-system boundary: the
model output, at `loc_libs/eval.py:95-115` and the `ModelEval` construction
downstream. Not "every physical-variable touchpoint" — Cooper–Frye and the
conservation checks named at `:159-163` do not exist in this repo. Concretely:
in `loc_libs/eval.py:103-110`, if `normalizer is None and hasattr(model,
'to_physical')`, use `model.to_physical` in place of `normalizer.inverse` —
about five lines, and it is the shared helper behind `workflow_torch/evaluate.py`,
so it makes `ModelEval` metrics comparable across every ladder rung. The 13 other
`normalizer.inverse(...)` sites under `train/`, `eval_model/` and
`eval_model_web/` all take a `Normalizer` object rather than a model and simply
cannot score envelope checkpoints — leave them alone, and say so. Note the
`concatenate([x0, …])[..., 1:]` prefix trick exists *only* to fix the gap-5 τ
offset; the wrapper handles τ correctly, so the adapter must not replicate it.

### 7. Rewrite Step 6 (ablation ladder) to what is runnable

```
fixed etau75_3d  →  etau75_eta_shape_3d  →  envelope, constant a  →  envelope, a(τ)
```

**Rung 1 has never been run** — every committed config is `name: none` — and it
is a one-key YAML edit (`workflow_torch/config.yaml:40-42`), the highest
information-per-effort item in the whole plan. Run it before any code.

Replace "mixed-centrality set / held-out centrality classes / rollout drift"
with what the data supports: dAu min-bias split by event multiplicity as the
centrality proxy, at a real event count (25–50, not the current
`nevents_in: 10`). Headline metrics from the existing `ModelEval`: banded
`frmse`, `crmse` on channel 0, per-field errors as the D3 guard (velocities must
not degrade). For the τ-resolved cooling behaviour, report per-τ-slice relative
error of the volume-averaged `e` and state clearly that this is a **different
quantity** from rollout drift, not a substitute for it. Record that held-out
system-size generalization (D7) and `b_k` validation are **not testable with the
data in hand** and await the separate analytic test-data work — downgrade D7
from claim to hypothesis accordingly.

### 8. Update §1 (mechanism), §5 (interactions) and §7 (expected outcomes)

- §1: restate the mechanism **output-side**. As written it argues that dividing
  out the trend makes the *input* quasi-stationary, but the input is the τ₀
  slice replicated and has no τ trend (false claim 3). The correct argument is
  that the trunk emits a quasi-stationary `ũ` and the secular decay is reapplied
  analytically, so the spectral layers never synthesize a non-periodic power law
  through machinery that assumes periodicity. Keep the Li et al. citation; it
  still supports the restated form.
- §5: mark `CausalLogLo`, LOGLO, Tucker/TFNO, FireballMask, conservation
  projection and the FV hybrid as **drafts under `docs/addition_drafts/`**, not live
  components. Keep the rows — they are the forward-looking design contract.
- §7: strike "ref-table machinery deleted" as a headline (it is a `.npz` beside
  the checkpoint); keep "silent-fallback path removed" and "discretization
  invariance restored", which are true and verifiable.

---

## Verification

1. `grep -n "causal_loglo_4d_v2\|gubser_bjorken_harness\|trainer_adapter\|STAGED_PLAN\|\.npy" PLAN_learned_norm.md`
   → no hits outside the new §0 table and the "not dependencies" block.
2. `grep -ni "gubser" PLAN_learned_norm.md` → only the single deferred-gate note.
3. Every path named resolves:
   `grep -oE '[a-zA-Z_0-9/]+\.(py|md|npz|yaml|json)' PLAN_learned_norm.md | sort -u`,
   checked against the tree.
4. This file answers N1–N9.
5. Cross-doc consistency: `PLAN_jet_source.md:32` (A6) and `:110-111` (J7) branch
   on "etau75 vs. learned envelope" — confirm D13 (loss variable system) and D4a
   (output in e^{3/4} units) do not contradict J7's rule that the source channel
   is demodulated like the channel it feeds.
6. Spot-check the four load-bearing claims:
   - `sed -n '29,40p' loc_libs/data/collate.py` — `x` is the τ₀ repeat, `y` is
     `1:T` (no autoregression; demodulation is a no-op; the τ offset).
   - `sed -n '520,530p' neuraloperator-4d-2.0.0/neuralop/training/trainer.py` —
     `model(**sample)`.
   - `sed -n '466,476p' neuraloperator-4d-2.0.0/neuralop/models/causal_fno_4d.py`
     with `sed -n '68,72p' workflow_torch/_model.py` — the τ grid starts at
     index 0 while targets start at index 1.
   - `sed -n '168,195p' neuraloperator-4d-2.0.0/neuralop/losses/data_losses.py` —
     `LpLoss.rel` flattens `(X,Y,Z,T)` into one ratio.

For Phase 0, additionally:

7. A short training run with `model_type: causal_fno4d_tau_eta` on the dAu file
   should complete an epoch instead of raising `TypeError` on batch 0 (0a). Add
   it to `tests/` so the causal path has coverage for the first time.
8. Assert the corrected τ grid against the targets (0b): the grid the model
   receives must equal `tau_min + arange(1, T) * dtau`, and `embedding_grid.json`
   must round-trip that same grid through `save_embedding_grid` /
   `load_embedding_grid`.
9. Delete `checkpoints/normalizer.npz` and confirm `evaluate.py` now raises
   rather than silently scoring raw data (0c).
10. The rung-1 run (0d) produces `metrics.json` + `training_curves.svg`; record
    the `64_l2` / `64_h1` numbers as the ladder floor, and note them alongside
    the existing `name: none` numbers so the reweighting effect (gap 7) is
    quantified before any envelope exists.

Phase 0 changes behaviour and is the only part that touches code; the document
revision that follows runs nothing. Implementation of the envelope itself
(`envelope.py`, the wrapper, the gates) remains a separate, later task.
