# PLAN_jet_source.md — Jet Energy Depositions as Hydro Source Terms

Status: design finalized (Sep 2026), implementation not started.
Depends on: causal_loglo_4d_v2.py (or its successor), structure_preserving_hydro_fv.py
(rebuilt Sep 2026 with jet-source hooks), conservation_projection.py,
fno_tau_eta_embedding.py, combined_causal_loglo_loss.py, fireball_mask.py,
gubser_bjorken_harness.py, trainer_adapter.py.
Related: STAGED_PLAN.md Stage 4 (residual one-step operator, DINO stability target),
Stage 5 (conservative-variable head, Landau matching), PLAN_learned_norm.md (D1–D12).

> **Note for the implementing agent (Claude Code).** This plan was written against
> the September 2026 snapshot of the codebase. File names, class names, tensor
> conventions and helper APIs may have moved. Section 0 is a mandatory
> reconnaissance step: every assumption listed there must be verified against the
> *current* repository before any code is written, and the plan adjusted in a
> short "deviations" note at the top of the PR. The physics, the interface
> contracts (Section 3) and the gates (Section 8) are invariant; the wiring is not.

---

## 0. Reconnaissance — verify before writing code

Run these checks first and record the answers in `PLAN_jet_source_deviations.md`.

| # | Assumption (Sep 2026) | How to verify | If false |
|---|---|---|---|
| A1 | Model tensor layout is `(B, C, X, Y, Z=η_s, T)`; features `C = (ed, vx, vy, vz)` | grep the model `forward` docstring and the dataset `__getitem__` | Adapt every shape in Section 6; keep the contract in Section 3 |
| A2 | The trunk (`CausalLogLo`) is still a **trajectory operator**: input = τ₀ slice repeated along T, output = later slices | read the dataset class (`np.repeat(x_initial, ...)`) and `test_train.py` | If a one-step operator already exists (Stage 4 done), skip Step 1 and use it as F |
| A3 | τ enters via `sinusoidal_tau_embedding(tau, tau_max)` concatenated at lifting (`in_channels + 2`) and per-block bias | grep `_lift_with_tau`, `_TauBias` | Locate the current coordinate-embedding entry point; Δτ channel goes in the same place |
| A4 | The rebuilt FV module exposes conservative↔primitive conversion and an EoS object (`to_conservative`, `landau_match`/root-find, `eos.cs2`) and jet-source hooks | grep `structure_preserving_hydro_fv.py` for `prim`, `cons`, `eos`, `source` | Implement `to_conservative` / `landau_match` in `hydro_units.py` (Section 6.3) |
| A5 | `conservation_projection.py` projects momentum sectors to zero weighted divergence and accepts an optional right-hand side | read its signature | Add an `rhs` argument (default 0) |
| A6 | NormFn3d is still the trend removal (etau75 family) **or** the learned envelope (PLAN_learned_norm) has landed | check which is active in the training script | Source-channel demodulation rule (J7) must follow whichever is active |
| A7 | `neuralop` version ≥ 2.0 provides `neuralop.layers.differential_conv.FiniteDifferenceConvolution` | `python -c "from neuralop.layers.differential_conv import FiniteDifferenceConvolution"` | Implement the zero-mean, 1/h-scaled Conv3d locally (Section 6.2, ~30 lines) |
| A8 | FSDP wrapping uses `wrap_tfno_with_fsdp` (complex spectral weights in `ignored_modules`, `use_orig_params=True`) | grep the trainer | Wake head has only real parameters; plain FSDP or no sharding |
| A9 | FireballMask / static crop are computed on physical fields | read `fireball_mask.py` | Keep J12 (masks on physical fields) |
| A10 | Data on disk is HDF5/Zarr `(N, C, X, Y, Z, T)` in physical units with a stored τ grid (log-spaced) | inspect one file | Generator writer (Section 7) must match the current writer |

Also record: grid spacings (dx, dy, dη), τ grid, `tau_max`, EoS in use, and whether
π^{μν} channels have been added to `C` (if so, they pass through the injection
unchanged and get no source; see J3).

---

## 1. What it is

Add jet energy–momentum deposition to the surrogate. With a source the hydro
equations read

    ∂_μ T^{μν} = J^ν(τ, x, y, η_s)

and the surrogate must map (state at τ_k, source over [τ_k, τ_{k+1}]) → state at
τ_{k+1}. The plan is **operator splitting with a learned near-field correction**:

    ũ_k     = Inject(u_k, S_k)                        exact, no learning  (Step 3)
    u_{k+1} = F_θ(ũ_k) + W_φ(ũ_k, S_k)                learned             (Steps 1, 2)

where

- `S_k = ∫_{τ_k}^{τ_{k+1}} J^ν dτ` is the **window-integrated** source on the grid, in
  Milne components (4 channels: τ, x, y, η),
- `F_θ` is the existing hydro operator in **residual one-step form** (Stage 4), frozen,
- `W_φ` is a small, **purely local** differential-kernel head that produces the
  increment caused by *this step's* source, exactly zero where there is no source.

**Mechanism.** The identity G(u,S) = G(u,0) + [G(u,S) − G(u,0)] is exact. The
bracket is supported inside the causal cone of supp(S_k) over one step (streak
length ~Δτ plus c_s·Δτ), i.e. a few cells, so it is a differential-type operator
(linearized Euler around the local state). Differential-kernel layers converge to
differential operators under 1/h scaling and stay resolution-invariant
(Liu-Schiaffini et al., arXiv:2402.16845); localized forcing is the textbook case
for adding them to an FNO (arXiv:2512.01421 §6.2). The wake, once in the state,
is propagated by F — whose LOGLO local branch and HF stream exist precisely to
carry high-k content (arXiv:2504.04260). The source is passed as a **function on
the grid**, never as jet parameters, so the model remains a function-to-function
operator (arXiv:2010.08895) and JETSCAPE-style source fields, arbitrary
profiles and multiple jets need no architectural change.

**Why not put S into F directly (yet).** Retraining the full 4D trunk on
with-source trajectories is the data-hungry formulation at the ~250-event
ceiling (space-time FNO loses to smaller autoregressive models when data are
insufficient, arXiv:2010.08895 Table 1). W has few parameters, trains on 16³
crops with counterfactual targets and never evaluates F during training. It also
keeps the validated F bit-for-bit unchanged away from jets. Retraining F with S
as input channels is the **fallback** (Section 9, "Path B").

---

## 2. Fixed design decisions

- **J1 — Source is a 4-vector on the grid.** Channels `(S^τ, S^x, S^y, S^η)` in
  Milne components, window-integrated per rollout step, physical units
  (GeV/fm³ per step, i.e. ∫J dτ). Never a scalar energy field; never jet
  parameters. Multiple jets = sum of fields.
- **J2 — Injection is exact and done in conservative variables.** `Δ(τT^{τν}) =
  τ·S^ν`, then Landau matching back to primitives. Never add energy to `ed` at
  fixed velocity.
- **J3 — Injection applies to (e, u^μ) only.** Viscous channels π^{μν}, if present,
  pass through unchanged (source enters the ideal part; the viscous relaxation
  is F's job).
- **J4 — Window-integrated source, injected at the start of the window.** The
  O(Δτ) Lie-splitting error is W's primary target; it depends on where inside
  the window the deposition occurred, information only S carries.
- **J5 — W is local and structurally zero off-support.** Output multiplied by
  `support_mask = maxpool3d(|S^τ| > 0, 2r+1)`; `S = 0` ⇒ `u_{k+1} = F(u_k)`
  bitwise. Receptive field r ≈ 3 cells, ≥ streak length + c_s·Δτ on the current grid.
- **J6 — W outputs conservative-variable increments in physical units.** The
  combination F + W happens in `τT^{τν}`, followed by momentum projection (rhs = 0,
  because injection already carried the source) and Landau matching. This is what
  makes analytic initialization, projection and matching consistent.
- **J7 — Source channel is demodulated like the channel it feeds.** Whatever
  trend removal is active for `ed` (etau75 or the learned envelope M(τ,η)) is
  applied to `S^τ` before it enters any network, and the matching rule for
  momentum channels. Otherwise the network sees a ratio that drifts with τ.
  W's *output* scale is set separately (J8).
- **J8 — Resolution-consistent output scaling.** `W = Δτ · scale(x) · mask · net(·)`
  with `scale = smooth(|S^τ|) + ε`; the net emits O(1) dimensionless numbers
  (same pattern as `HybridReconstruction`'s gate × local variation).
- **J9 — Physics initialization.** W initialized to the analytic first-order
  splitting correction `−(Δτ/2)·L_lin(S)` with L_lin the linearized-Euler
  operator (∂_τδe = −w∇·δv, ∂_τ(wδv^i) = −c_s²∂_iδe, c_s² from the EoS). Training
  learns viscous, nonlinear and flow-advection departures only.
- **J10 — Training target is the one-step counterfactual, not a trajectory
  difference.** `target_k = u^{src}_{k+1} − G_FV(ũ_k, 0)`: from the injected state,
  advance the solver one step with and one step without the source. This is
  F-independent and does not double count wake propagation. `residual` mode
  (`u^{src}_{k+1} − F(ũ_k)`) is a switch, used only if gate S3 fails.
- **J11 — F frozen in Path A.** Unfreeze only via Path B (Section 9) with S as
  extra input channels; then W stays as the local head.
- **J12 — Masks on physical fields.** FireballMask, crop and support mask are
  computed on physical (remodulated) fields, consistent with PLAN_learned_norm D12.

---

## 3. Interface contracts (codebase-independent)

These must hold regardless of how the current repository names things.

```
# Grid function conventions
u_prim   : (B, 4[+π], X, Y, Z)      physical (ed [GeV/fm³], vx, vy, vz[= v^η τ or as stored])
q_cons   : (B, 4, X, Y, Z)          τ·T^{τν}, ν = τ,x,y,η  (physical)
S_win    : (B, 4, X, Y, Z)          ∫_{τ_k}^{τ_{k+1}} J^ν dτ, Milne components (physical)
tau      : float or (T,)            fm/c
h        : (dx, dy, dη)             grid widths

# Milne source from a Cartesian jet current J^t, J^x, J^y, J^z at (t, z):
J^τ = J^t cosh η_s − J^z sinh η_s
J^η = (J^z cosh η_s − J^t sinh η_s) / τ
J^x, J^y unchanged

# Step contract
inject_source(u_prim, S_win, tau, eos)                 -> u_prim  (exact, J2/J3)
F.step(u_hist_norm, tau_hist, dtau)                    -> u_next_norm  (frozen)
W(u_tilde_norm, S_win_demod, tau, eta_emb, h, dtau)    -> dq_cons (physical, J5/J6/J8)
project_momentum(q_cons, tau, rhs=0)                   -> q_cons
landau_match(q_cons, eos)                              -> u_prim
```

Velocity convention (contravariant u^η vs τu^η vs v^z) must be read from the
current MUSIC/FV writer and stated in the deviations note; the injection and
Landau match must use the same convention as `to_conservative`.

---

## 4. What it replaces and what it does not

Replaced / superseded:
- The "deposition becomes a new initial condition and the source-free operator
  is re-run" idea, as a *complete* method. It survives as the exact `Inject`
  half of the splitting and as the zero-training baseline (gate S3).

Unchanged and still required:
- `CausalLogLo` internals, NormFn3d / envelope, FireballMask + crop, relative
  L²/H¹ losses, the FSDP wrapper, all existing gates (Bjorken, Gubser,
  conservation properties).
- Stage 4 one-step reformulation (this plan depends on it; Step 1 implements the
  minimal version if it is not yet there).

---

## 5. Approach ranking (recorded for the deviations note)

| Path | What | Data need | Retrains F | Exact S=0 | Status |
|---|---|---|---|---|---|
| **A** (this plan) | Frozen one-step F + local wake head W | crops, counterfactual pairs | no | yes (mask) | primary |
| B | One-step F with S as 4 extra input channels, trained on with-source rollouts | with-source trajectories | yes | no | fallback if S3 fails |
| C | Trajectory operator with τ-dependent S channels concatenated along T (causal Conv1d enforces causality) | one sample per jet configuration | yes | no | quick probe only; data-hungry (2010.08895) |
| 0 | Inject + re-run source-free F | none | no | yes | baseline / gate S3 |

---

## 6. Implementation steps

### Step 1 — One-step wrapper for F (only if A2 holds; new file `one_step.py`)

```python
class OneStepCausalLogLo(nn.Module):
    """u_{k+1} = u_k + dtau * trunk(history)[..., -1]  (residual one-step, Stage 4 minimal form)"""
    def __init__(self, trunk, history=2): ...
    def forward(self, u_hist, tau_hist, dtau):
        d = self.trunk(u_hist, tau_hist, dtau=dtau)[..., -1]
        return u_hist[..., -1] + dtau * d
```

- `history ≥ 2` so the causal Conv1d taps see real slices, not only padding.
  > **Falls away — see `PLAN_LogLo_CNO.md` §2.** The successor trunk has **no
  > temporal convolution** (Markovian in τ), so there are no taps to feed and this
  > constraint has no object. Step 1 simplifies to
  > `u_{k+1} = u_k + dτ·f(u_k)` — no history window, no `history` argument.
  > If the second-order `τ_π` lag turns out to matter, history returns as extra
  > input *channels* (`in_channels = 4k`, `k ≈ 3–10`), not as a temporal axis.
- **Only edit inside the trunk:** add Δτ as a scalar sinusoidal channel at lifting
  (`in_channels + 2` → `+ 4`), because scalar parameters must enter as
  multi-frequency signals aligned with the Fourier basis (arXiv:2512.01421). The
  τ grid is log-spaced, so Δτ varies per step and must be explicit.
- Training pairs: sliding windows of true slices → next slice; pushforward /
  short unrolled losses for the train–inference shift (arXiv:2512.01421 §5.2).
- Keep `verify_causality` passing.
  > **Falls away with the temporal conv — see `PLAN_LogLo_CNO.md` §2.** Replaced
  > by the stronger **G-τ** gate: `model(x)[..., k]` must be bit-identical to
  > `model(x[..., k:k+1])` for every `k`. That states the Markovian property
  > directly and makes target leakage structurally impossible, so no causality
  > check is needed.

### Step 2 — Wake head (new file `wake_head.py`, ~200 lines with self-tests)

```python
class WakeHead(nn.Module):
    def __init__(self, hidden=32, n_layers=3, radius=3, n_state=4):
        # lift: state(4) + S(4) + log tau(1) + eta emb(2)  -> hidden
        # n_layers × [FiniteDifferenceConvolution(3x3x3) -> GELU -> ChannelMLP], residual
        # proj: hidden -> 4 conservative increments
    def forward(self, u_tilde, S, tau, eta_emb, h, dtau):
        mask  = support_mask(S, self.radius)              # (B,1,X,Y,Z), {0,1}
        scale = smooth_abs(S[:, :1], self.radius) + eps    # local O(1) unit (J8)
        x = self.lift(cat([u_tilde, S/scale, log_tau_ch, eta_emb]))
        for conv, mlp in zip(self.layers, self.mlps):
            x = x + mlp(gelu(conv(x, grid_width=h)))
        return dtau * scale * mask * self.proj(x)          # J5, J6, J8
```

- `support_mask(S, r) = maxpool3d((|S^τ|>0).float(), 2r+1, stride 1, pad r)`.
- If A7 fails, implement `DiffConv3d`: `Conv3d(k=3, bias=False)` with weights
  re-centred to zero mean per output channel and divided by `h` at call time
  (the 2402.16845 scaling). Add a parameter-free identity/pointwise path.
- `init_linearized_euler(head, eos, dtau)`: set `proj` and first conv so that the
  head equals `−(dtau/2)·L_lin(S)` at init (J9). Implement L_lin as explicit
  central-difference stencils in the local rest frame; document the neglected
  terms (background flow, Bjorken geometric terms) in the docstring.
- No spectral layers, no patches: the head must have no seams and a receptive
  field of `n_layers` cells.

### Step 3 — Injection and unit helpers (extend FV module or new `hydro_units.py`)

```python
def inject_source(u_prim, S_win, tau, eos):
    q = to_conservative(u_prim, tau, eos)       # τ T^{τν}
    q = q + tau * S_win                          # J2
    return landau_match(q, eos)                  # root-find, same as MUSIC
def cartesian_to_milne_source(Jt, Jx, Jy, Jz, tau, eta): ...
def window_integrate(J_fn, tau_k, tau_k1, grid, n_sub=8): ...   # generator side
```

- Landau matching must be batched, differentiable (for Path B) and guarded
  (e ≥ 0, |v| < 1); reuse the FV implementation if A4 holds.
- π^{μν} channels bypass (J3).

### Step 4 — Rollout driver (new file `rollout_source.py`)

```python
def rollout_with_source(F, W, u_hist0, tau, S_list, eos, h, norm):
    hist = u_hist0                                 # physical, (B,4,X,Y,Z,K)
    for k in range(len(tau)-1):
        dtau = tau[k+1]-tau[k]
        u_k  = inject_source(hist[..., -1], S_list[k], tau[k], eos)          # Step 3
        hist = cat([hist[..., 1:], u_k[..., None]], -1)
        u_F  = norm.inv(F(norm(hist), tau[k-K+1:k+1], dtau), tau[k+1])       # frozen F
        q    = to_conservative(u_F, tau[k+1], eos) \
             + W(norm(u_k), norm.demod_source(S_list[k], tau[k]), tau[k], eta_emb, h, dtau)
        q    = project_momentum(q, tau[k+1], rhs=0)                         # J6
        u_kp = landau_match(q, eos)
        hist = cat([hist[..., :-1], u_kp[..., None]], -1)
        yield u_kp
```

- With the learned envelope active: encode M once at τ₀ (D1), iterate in ũ,
  remodulate at emitted slices (D2); the source is demodulated by the same M (J7).
- `S_list[k] = 0` steps must be a no-op for W (assert in tests).

### Step 5 — Wake dataset and target generation (new file `wake_dataset.py`)

- Generator produces, per (background event, jet configuration, step k):
  `ũ_k`, `S_k`, `target_k = u^{src}_{k+1} − G_FV(ũ_k, 0)` (J10), converted to
  conservative increments, plus τ_k, Δτ, crop origin.
- Store **local crops** of side ≈ 16 (≥ 2·r + streak) around supp(S_k), padded,
  following padded-region training in MG-TFNO (arXiv:2310.00120). Full-domain
  samples are not needed for W.
- `target_mode ∈ {"counterfactual", "residual"}` (J10); `residual` requires F and
  is computed offline once F is frozen.
- Data multiplication: each background × many jets (origin, φ, η₀, dE/dx profile,
  onset τ) × all steps. Balance across τ_k and across deposit magnitude bins.

### Step 6 — Loss (reuse `combined_causal_loglo_loss` pieces with T = 1)

- Relative L² normalized **per sample by the injected energy** in the crop
  (not by the background), plus finite-difference H¹ (increment is sharp).
- Spectral term off (16³ crops). FireballMask on (crops near the edge).
- Optional: momentum-sum penalty on W's output (should be ≈ 0 after injection).

### Step 7 — Training

- Path A: train W only; F not evaluated (counterfactual mode). Single GPU is
  sufficient; if sharded, W has real parameters only (no complex-weight handling).
- Warm-up: hold the analytic init for the first epochs (freeze `proj`), then
  release — same pattern as the envelope's "train coefficients last".
- Then run full rollouts (Step 4) for gates S3–S5.

---

## 7. Training-data generator (fast 3D, with sources)

- Engine: rebuilt `structure_preserving_hydro_fv.py` (ideal or first-order
  viscous), 3+1D, same grid and τ grid as the MUSIC data. MUSIC-with-sources
  later, for the honest-data milestone (STAGED_PLAN Stage 5).
- Jet source: straight-line path from (x₀, y₀, η₀) at angle φ, Gaussian
  transverse smearing σ ≈ 0.5 fm, longitudinal smearing in η_s, deposition rate
  dE/dτ(τ) from a simple energy-loss law; 4-current `J^μ ∝ (dE/dτ)·p^μ/E` in
  Cartesian, converted with `cartesian_to_milne_source`. Onset τ_j sampled over
  the evolution (not only τ₀).
- Output per jet: `S_k` for every step, and the counterfactual pairs (J10). Also
  emit the full with-source trajectory for gates S3–S5.
- Writer must match the current HDF5/Zarr layout (A10); add a `source` group.

---

## 8. Gates (all with analytic or solver ground truth; all before the next step)

| Gate | What | Pass criterion |
|---|---|---|
| **S0 Injection** | Delta source on a Bjorken background; compare ∫τT^{τν} before/after | injected energy–momentum matched to machine precision per sector (τ-sector allowing the −τT^{ηη} pdV term over the step) |
| **S1 Zero-source** | `S = 0` through `rollout_with_source` vs source-free rollout | bitwise identical (mask) |
| **S2 Init** | W at init, delta source, uniform static background | equals `−(Δτ/2)·L_lin(S)` to float precision |
| **S2b Locality** | perturb `ũ` outside the dilated support | W output unchanged (spatial analogue of `verify_causality`) |
| **S2c Resolution** | same physical source on 2× finer grid | increment converges (2402.16845 scaling) |
| **S3 Wake propagation, F only** | take ground-truth with-source state at τ_j, set S=0 after, roll frozen F vs solver | error growth comparable to source-free rollout; if it is not, switch to Path B |
| **S4 Mach cone** | trained W+F on static/Bjorken background, fixed c_s | cone angle cos θ = c_s/v_jet; wake amplitude, diffusion-wake depth vs solver within tolerance |
| **S5 Rollout curves** | full with-source rollout, W-differential vs W-local-integral vs W-LOGLO-patch ablation | headline metric; select W variant |

---

## 9. Path B (fallback) — source-conditioned F

Triggered by S3 failure or by large deposits (ΔE per cell comparable to the
cell's energy, near the edge or at high energy-loss rates).

- Add 4 input channels to F (`in_channels + 4`), demodulated per J7; train on
  with-source one-step pairs (teacher-forced + pushforward), jointly with W.
- Keep injection exact (J2) and W as the local head (J11).
- Generalize `conservation_projection` to a nonzero right-hand side
  `∂_μ(τT^{μx}) = τJ^x` if injection is *not* used (source inside the learned
  step) — otherwise rhs stays 0.
- Extend `verify_causality` to perturb the source channel at late τ.

---

## 10. Interactions summary

| Component | Interaction |
|---|---|
| CausalLogLo trunk | Untouched in Path A except the Δτ channel (Step 1); LOGLO local branch + HF stream propagate the wake once it is in the state |
| Learned envelope (D1–D12) | Source demodulated by the same M (J7); combination done on remodulated, physical conservative variables (D12) |
| NormFn3d (if still active) | Same rule: `S^τ` gets the etau75 transform's Jacobian-consistent scaling; document in deviations note |
| FireballMask / crop | Unchanged; support mask is a third, orthogonal mask (J5, J12) |
| Conservation projection | Applied after F + W in conservative variables, rhs = 0 (J6); rhs ≠ 0 only in Path B without injection |
| Stage 4 (DINO residual one-step, Jacobian target) | Prerequisite; W adds a masked local term and does not change the Jacobian off-support |
| Stage 5 conservative head / Landau matching | Shared `to_conservative` / `landau_match`; this plan may land them first |
| FV hybrid (`FNOSlopeHead`) | Same "gate × local scale" pattern (J8); the FV stepper can take the same `S_win` directly via its source hooks |
| FSDP | W: real parameters only; F: unchanged wrapper |
| Bayesian-inference use | Jet sources enter as grid functions; no change to the θ-FiLM conditioning path |

---

## 11. Risks and mitigations

- **F drifts on injected hot spots (OOD).** Detected early by S3; mitigated by
  Path B. Keep deposit magnitudes in the training generator spanning the
  physical range so the failure is measured, not assumed.
- **Splitting error larger than expected at large Δτ (log grid, late τ).** W's
  init is only first order; if S2/S4 residuals scale as Δτ², add the second-order
  Strang correction to the init or reduce the effective Δτ by sub-stepping the
  injection (n_sub) inside one F step.
- **Support mask leaks / seam effects.** r must exceed W's receptive field; assert
  `radius ≥ n_layers` at construction; S2b catches leaks.
- **Unit and convention mismatches (u^η vs v^z, τ factors).** Deviations note
  fixes them once; S0 fails loudly otherwise.
- **Momentum projection fighting W.** With exact injection W's momentum
  increment should be divergence-free; monitor the projection correction norm;
  if it is large, the injection convention is wrong, not the projection.
- **Overfitting W at small data.** Physics init + tiny head + crop training;
  ablation ladder (S5) isolates its marginal gain; freeze at init if unstable.

---

## 12. Expected outcomes

- Sources at arbitrary τ, any number of jets, any deposition profile, handled
  by a frozen, already-validated F plus a ~10⁴–10⁵-parameter local head.
- Exact conservation of injected energy–momentum (S0), exact no-op without
  source (S1), correct linear-response Mach cone at fixed c_s (S4).
- A clean decision point (S3) between Path A and Path B, with W reused in both.
- Data multiplication (backgrounds × jets × steps × crops) that makes the
  jet-response problem tractable inside the 250-event regime.

---

## References (attached to the project)

- arXiv:2010.08895 — FNO; kernel depends on input function; FNO-3D vs FNO-2D data regime
- arXiv:2402.16845 — localized integral and differential kernels (W's layers)
- arXiv:2504.04260 — LOGLO-FNO local branch / HF stream (wake propagation in F)
- arXiv:2512.01421 — scalar embeddings, localized forcing, autoregressive stability
- arXiv:2310.00120 — MG-TFNO padded-region training (crop training for W)
- arXiv:2111.03794 — PINO framing for optional physics losses
- arXiv:2509.21196 — DINO residual one-step / Jacobian target (Stage 4 prerequisite)
