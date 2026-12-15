# PLAN_LogLo_CNO.md — LOGLO trunk with optional CNO local branch

Status: design recorded 2026-09-14, verified against `7302307`. Implementation
not started.
Depends on: `docs/addition_drafts/CausalLogLo4d/{causal_loglo_4d_v2.py,
loglo_fno_4d.py, cno3d_local_branch.py}` (drafts to port),
`neuraloperator-4d-2.0.0/neuralop/` (target package),
`workflow_torch/_model.py` (the single construction seam).
Related: `PLAN_jet_source.md` (the programme this unblocks),
`PLAN_iterative_rollout.md` (windowing, rollout plumbing — this document
supersedes parts of its §10/§11), `PLAN_learned_norm.md` +
`PLAN_learned_norm_deviations.md` (D5 embeddings, D14/D15 trunk-agnostic
envelope, shared Phase 0a).

> **Read this before the other two implementation plans.** The trunk it describes
> is a prerequisite for the jet-deposition programme, and it settles an open
> architectural question that `PLAN_iterative_rollout.md` left open.

---

## 0. Why this work comes first

**`PLAN_jet_source.md` needs this trunk to exist before any of it can be built.**
Not as an accuracy improvement — as a *representational prerequisite*.

A jet wake is a **localized, high-wavenumber, transverse** perturbation.
Production truncates to `n_modes: [32,32,16,16]` (`workflow_torch/config.yaml:61`),
so a global-modes-only FNO structurally cannot carry what a jet deposits. The jet
plan says so directly:

> `PLAN_jet_source.md:370` — *"CausalLogLo trunk | … **LOGLO local branch + HF
> stream propagate the wake** once it is in the state"*

and its gate S5 (`:347`) ablates `W-LOGLO-patch` as one of the wake-head
variants, so the patch machinery is in the gate design too.

It also needs an **iterative operator**: `PLAN_jet_source.md:197-201` sketches
`OneStepCausalLogLo(trunk, history=2)` in residual form
`u_{k+1} = u_k + dτ·trunk(hist)[..., -1]`.

**This document therefore precedes** the learned-envelope work
(`PLAN_learned_norm.md`) and the rollout-plumbing work
(`PLAN_iterative_rollout.md` §8). It **reorders** `PLAN_iterative_rollout.md` §11,
which put trunk swaps last on *diagnostic* grounds (cheapest experiments first).
That ordering was right in the abstract and wrong here: the jet programme gates on
the trunk, so the trunk goes first.

Phase 0 below is still shared with those plans and is still small.

---

## 1. What LOGLO is, and what it buys

Three parallel branches per spatial stage, summed:

| branch | keeps | purpose |
|---|---|---|
| **global spectral** | low modes over the whole grid | bulk/long-wavelength evolution |
| **local patch spectral** | **all** modes inside each `(Px,Py,Pz)` patch | localized high-k structure |
| **HF residual** | what the global lowpass discards | high-k content the global branch truncates |

The second and third are the point. A global FNO at `n_modes=(32,32,16)` on a
64×64×32 grid discards everything above those cutoffs; a jet wake lives there.
The local branch restores it *within* patches at a fraction of the cost of raising
the global mode count, because patch FFTs are cheap.

---

## 2. Why the model is Markovian in τ by default (temporal conv off, not absent)

An earlier draft of this plan kept the causal temporal conv from
`causal_fno_4d.py`, arguing that the 4-channel state `(ed, vx, vy, vz)` is not
closed because `π^μν` is absent, so history was needed to infer it. **That
argument was overstated and is retracted here.**

At zero baryon chemical potential the EoS supplies `p(e)`, `T(e)`, `s(e)`,
`c_s²(e)` **algebraically**, so the ideal stress tensor
`T^{μν} = (e+p)u^μu^ν + p g^{μν}` is reconstructible from a single slice. The
first-order viscous correction is too: the shear tensor
`σ^{μν} = ∇^{⟨μ}u^{ν⟩}` is built from **spatial gradients of the velocity
field**, which are present in the slice, and `η = (η/s)·s(e)` is algebraic. So

```
π^μν_NS  =  2 η(e) σ^μν(∇v)
```

needs no history — and a spatial spectral operator computes those gradients
natively.

What history *would* buy is only the **second-order memory**: `π` relaxes toward
`π_NS` with timescale `τ_π ~ 5η/(sT)`, which at `η/s ≈ 0.1–0.2` and
`T ≈ 0.2–0.4 GeV` is roughly **0.3–1 fm/c**, i.e. a few multiples of the data's
`dτ = 0.1`. A second-order correction, not a closure failure. See R13.

### Consequences of the default (`causal=False`), all favourable

- **Leakage is impossible by construction.** With `x = [u₀…u₃₇]`, `y = [u₁…u₃₈]`,
  output `k` sees only input `k = u_k` and is scored against `u_{k+1}`.
  (A *non-causal* τ mixer would see input `k+1` — the answer. Removal is **safer**
  than non-causal, not merely simpler. `PLAN_iterative_rollout.md` §7c describes
  that trap; this model is immune to it.)
- **Parallel training over all τ without any causality argument.** All `T-1`
  next-step predictions come from one forward pass, because the positions are
  independent — T is simply folded into the batch axis.
- **One-shot still works.** With `x` = τ₀ repeated you get `f(u₀, τ_k)`, a
  legitimate "state at τ_k given the IC" operator, conditioned through the τ
  embedding.
- **Rollout is O(N)** and needs no history buffer.

### But the question stays open, and the flag is how it gets answered

The EoS argument justifies `causal=False` as the **default**. It does *not*
establish that τ mixing is worthless, and two arguments cut the other way:

- **In one-shot, τ mixing plausibly helps.** With the conv, hidden states at
  position `k` differentiate progressively across blocks. Honest caveat: the
  *seed* of that differentiation is a padding artifact (position `k` differs from
  position `0` at block 1 only by how much zero-padding it saw), and the τ
  embedding is a stronger, more direct position signal — so the effect is real
  but likely smaller than it first appears.
- **It may help LOGLO more than a global-modes-only FNO.** LOGLO's local and HF
  branches exist to carry **high-k** content, and high-k modes have the
  **shortest correlation times** — they are the hardest to predict far ahead from
  an initial condition, and the part that benefits most from incremental rather
  than one-shot synthesis. If so, τ mixing and the LOGLO branches are
  *complementary*, not orthogonal. **This is a physical argument, not a
  measurement.**

Hence the 2×2 in §5a rather than an a-priori choice.

### What this settles elsewhere

- `PLAN_iterative_rollout.md` **§10 open decision 1** asks whether the causal part
  is needed. Answer: not by default, and not on the closure grounds it
  anticipated — but the flag keeps it measurable. §11 step 5 and §10 decision 1
  both carry the note added by this document.
- `PLAN_jet_source.md` **Step 1 simplifies**: `OneStepCausalLogLo(trunk,
  history=2)` collapses to `u_{k+1} = u_k + dτ·f(u_k)`. Both the `history ≥ 2`
  constraint (`:205`, justified *explicitly* by "so the causal Conv1d taps see
  real slices") and "Keep `verify_causality` passing" (`:218`) fall away with the
  conv itself.

---

## 3. What the drafts actually deliver — four defects and one port trap, all measured

§3.1–3.4 are defects *in the drafts*. §3.5 is a trap in the **port itself** and in
any `FNO`-vs-LOGLO comparison — it does not exist in the draft, but it will bite
on the first run if unhandled.

### 3.1 `n_modes_local` does not retain all patch modes

LOGLO's defining property is **absent from the LOGLO implementation**. The draft
sets

```python
n_modes_local = (Px // 2, Py // 2, Pz // 2 + 1)      # causal_loglo_4d_v2.py:369
```

commented as "the Nyquist limits — all accessible frequencies within the patch".
But `SpectralConv.n_modes` means *total* modes centred on DC, and the setter
halves the last axis itself (`spectral_convolution.py:405-411`). The draft halves,
then the library halves again:

| passed | stored | mode-slots per patch |
|---|---|---|
| draft `(8,8,5)` | `(8,8,3)` | 192 |
| **correct `(16,16,8)`** | **`(16,16,5)`** | **1280** |

6.7× fewer than "all", leaving the local branch band-limited to roughly the
content the global branch already covers — i.e. largely redundant with it.

**Fix:** `n_modes_local = patch_size`. `(16,16,5)` is exactly the complete rfft
mode set of a 16×16×8 patch.

**Measured cost** at `hidden_channels=16`, patch (16,16,8), Tucker rank 0.05:
2,966 → 20,290 params, against the global branch's 132,721 — roughly **+12% on
the model total**. Spectral contraction work goes ~4.2×, which is the work LOGLO
exists to do. **Activation memory is unchanged**: `out_fft` is sized from the
input's `fft_size`, never from `n_modes` (`spectral_convolution.py:460-462`).

Related: v2's only change over v1 on this line (`+1` on the z term, with a
five-line justification) is a **no-op whenever `Pz ≡ 0 (mod 4)`** — `(8,8,4)` and
`(8,8,5)` both store `(8,8,3)`.

### 3.2 The HF branch is degenerate at production — in the direction jets need

`_spectral_lowpass` (`causal_loglo_4d_v2.py:215`) clamps `mx = min(mx, X//2+1)`.
Measured on the production 64×64×32 grid:

| `n_modes_global` | x/y mask coverage | `\|x_hf\| / \|x\|` |
|---|---|---|
| **(32,32,16) — production** | **all 64 indices** | 0.177 |
| (16,16,8) | 32/64 | 0.939 |
| (8,8,4) | 16/64 | 0.993 |

At production the mask covers *every* x and y index. The surviving 17.7% is
**entirely the single z-Nyquist bin** — there is **no transverse HF content at
all**. Since a jet wake is a transverse structure, the branch `:370` relies on is
blind to precisely what it is meant to carry.

Compounding it: the lowpass treats `n_modes_global` as ±mx one-sided cutoffs
while `global_conv` keeps mx modes *total* (≈±mx/2), so the band
`mx/2 < |k| < mx` is dropped by **both** branches.

**Fix:** replace `_spectral_lowpass` with `_HFPExtractor4D` — see §4.

### 3.3 Phantom FSDP dependency

`causal_loglo_4d_v2.py:62` and `README_CausalLogLo.md:397,402` both instruct the
reader to use `wrap_tfno_with_fsdp()` from `mg_tfno_4d_fsdp.py`. **That file does
not exist anywhere in the repo.** `PLAN_jet_source.md:34` (assumption A8)
inherits the same assumption. Same class of defect as
`PLAN_learned_norm_deviations.md` false claim 1. Write the helper or strike the
claim — do not carry it forward silently.

### 3.4 CNO GroupNorm crash (latent)

`cno3d_local_branch.py:112` does `nn.GroupNorm(min(groups, c_out), c_out)` with
`groups=8`. Measured: `c_out=9` raises `ValueError`; `4` and `16` are fine. So the
**production config (in/out 4, hidden 16) does not hit it**, but `hidden_channels`
of 9, 12 or 20 would, and the draft's own `__main__` crashes on its first line of
model construction. Fix with `math.gcd`; expose `groups` through
`CNOLocalConv3d.__init__` (it currently is not forwarded at all).

---

### 3.5 Going 3D silently halves the η mode count

Not a defect *in the draft* — a trap in the port, and in any FNO-vs-LOGLO
comparison. `rfftn` halves the **last** axis, and that axis is **τ in the joint-4D
FNO but η in a 3D per-slice operator**. Measured at the same nominal `n_modes`:

| | stored modes | **η modes kept** | dense params (C=16) |
|---|---|---|---|
| `FNO`, `n_modes=(32,32,16,16)` | `(32,32,16,9)` | **16** | 37,748,752 |
| 3D, `n_modes=(32,32,16)` | `(32,32,9)` | **9** | 2,359,312 |

So porting to a per-slice spatial operator with the config's existing
`n_modes: [32,32,16,16]` cuts η resolution from 16 modes to 9 without any
warning — the same failure mode as §3.1, the library's halving landing on an axis
you did not intend.

**Fix:** pass `n_modes_spatial=(32,32,31)`, which stores `(32,32,16)` and matches
the 4D η resolution (4,194,320 params). **Gate G10** below. Without it, any
`FNO` → LOGLO comparison is partly measuring η under-resolution rather than
architecture.

Note the 16× parameter difference between the two rows is the **factorization**
change (τ leaving the spectral domain), not the removal of the temporal
convolution — that conv is ~3.7k parameters across 7 layers, negligible either
way. §5 keeps the two effects separate.

---

## 4. Target design

**One class**, `LogLoTauEta(BaseModel, name="LogLoTauEta")`, in
`neuraloperator-4d-2.0.0/neuralop/models/loglo_tau_eta.py` — named as the LOGLO
analogue of the existing `FNOTauEta`, because that is what it is: a **spatial**
operator with τ/η coordinate conditioning. I/O stays `(B, C, X, Y, Z, T)` for
collate/loss compatibility, but **T is purely a batch axis** — folded in at
lifting, never mixed, unfolded at projection.

Follow `FNOTauEta.__init__` (`fno_tau_eta.py:105-108`), **not**
`CausalFNO4DTauEta`'s wrap-and-reach-into-`self.model.blocks` pattern
(`causal_fno_4d.py:456`). Signature:
`forward(self, x, tau=None, eta=None, **kwargs)`.

That one choice does three things at once: removes the `_TauEtaWrapper` `m.*`
state-dict re-keying hazard (`_model.py:90-100`), satisfies the Trainer's
`model(**sample)` contract (`trainer.py:524`) directly, and keeps `in_channels`
physical (4) so `_model.py:46,54,73` needs no change in kind.

### The global branch is unchanged from `CausalFNO4D`, and differs from `FNO`

The first question a reader will ask. Measured:

| | stored `n_modes` | weight shape (C=16) | τ in the spectral domain? |
|---|---|---|---|
| `FNO`, `n_modes=[32,32,16,16]` | `(32,32,16,9)` | `(16,16,32,32,16,9)` | **yes** — τ is the rfft-halved axis |
| `CausalFNO4D` / **this model** | `(32,32,9)` | `(16,16,32,32,9)` | **no** — z is halved; no τ index exists |

The **spatial** long-wavelength truncation is identical in all three; what differs
is whether τ participates in the spectral convolution. Dropping τ from the
spectral domain is exactly what `causal_fno_4d.py:8-18` argues for (periodicity on
a non-periodic axis; one set of spectral weights compromising across early- and
late-τ regimes), and **that benefit survives removing the temporal conv**, because
it comes from the 3D factorization rather than from the causal mask.

### Constructor

- `in_channels, out_channels, hidden_channels, n_modes_spatial:(3,), patch_size:(3,)`
- `local_branch: 'spectral' | 'cno'` — the CNO swap; global and HF unchanged
- `n_modes_local: tuple | None = None` (None → full patch) — ablation escape hatch
  only; the draft value is a bug, not a fallback
- `n_layers` — **spatial depth only**; no temporal receptive field, so the
  RF-vs-rollout-window constraint of `PLAN_iterative_rollout.md:239-240`
  does not apply
- `factorization='tucker', rank=0.05`
- `tau_max=12.4, eta_max=4.0` + grid metadata `tau_min, dtau, eta_min, deta`
  (the `dcc16b2` pattern, so they ride `_init_kwargs` → `_metadata` →
  `from_checkpoint`)
- `use_delta_tau=False` — **constructor** kwarg, not a forward kwarg: it changes
  the lift width and therefore the state dict
- `use_checkpoint=False`, `cno_cfg=None`

`lift = Conv3d(in_channels + 4 + int(use_delta_tau)*2, C, 1)` — 2 τ + 2 η
channels, plus 2 for Δτ when enabled.

**Temporal mixing: `causal: bool = False`** — retained behind a flag, **default
off**, not deleted. The physics of §2 justifies *off by default*; it does not
justify making the question unanswerable. The conv costs **~3.7k parameters
across 7 layers** (`7 × (16·16·2 + 16)`) and one line of padding, so keeping it
turns a design guess into a measurement — see the 2×2 in §5a and
`PLAN_next_steps.md` §4.

When `causal=True` the block regains `t_kernel_size`, `t_dilation`,
`dilation_schedule`, `temporal_receptive_field` and the `verify_causality` gate,
ported from `causal_fno_4d.py:205-215,267-275`. When `False` (the default) the
temporal stage is **absent**, not symmetric-padded — a *non-causal* conv is the
one configuration that leaks under teacher-forced AR (§2), so it is never
offered.

### Reuse, do not copy

The draft's `sinusoidal_tau_embedding:194` and `_TauBias:158` are **numerically
identical** to the package versions. Import instead:

- `neuralop/layers/embeddings.py`: `sinusoidal_tau_embedding:390`,
  `sinusoidal_eta_embedding:407`, `TauBias:427`, `EtaBias:452`
  (the η pair has no draft equivalent — this is the τ+η upgrade)
- `neuralop/layers/skip_connections.py:53`: `SoftGating(C, n_dim=3, bias=False)`
  — **`bias=False` is mandatory**, see R3

### Replace `_spectral_lowpass` with `_HFPExtractor4D`

Port `_HFPExtractor4D` (`loglo_fno_4d.py:197`) — one `AvgPool3d(4)` plus a
trilinear upsample computed **once, pre-lifting** — in place of a full
`rfftn`/`irfftn` pair per block on the hidden state (≈870 MB transient per block
at production shape) for a branch that is degenerate per §3.2. More
paper-faithful, cheaper in both FLOPs and memory, and it removes defect 3.2 by
construction.

Port the recurrent `z_prime` too, framed honestly: it is updated only by a
pointwise `ChannelMLP` (`:403,410`), so it does **not** transport the wake — it
re-injects the current state's HF texture at each depth so successive low-mode
convolutions do not smooth it away.

Port `hfp_noise_alpha=0.025` (`:521-527`) but **fix its reduction axes**: it
reduces mean/std over `dim=(1,2,3,4,5)` (`:524-525`) including T. With T as a
batch axis that mixes independent samples' statistics. Reduce over `(1,2,3,4)`.

### CNO scope boundary

Use the CNO draft's **"mode A"** — a 5-D in/out module inserted into the spatial
branch. Do **not** port `HybridSpectralLocalConv`: it does not satisfy the
`FNOBlocks` `conv_module` contract (no `transform` method, so `fno_block.py:323`
raises; `output_shape` unapplied to the local branch; `n_modes` a plain attribute
so the setter at `:403-407` silently no-ops). Nor `CNO3d`, an unrelated U-Net with
no post-filter on its up path.

---

## 5. Both regimes

τ is never parameterized, so the same weights serve both. Verified on
`CausalFNO4D`: one weight set runs at T = 1, 2, 5, 38, 64.

| regime | input | output used | notes |
|---|---|---|---|
| **full trajectory (one-shot)** | τ₀ repeated, T=38 | all slices | `f(u₀, τ_k)`; see R14 |
| **full trajectory (teacher-forced)** | true slices 0..T-2 | all slices | leak-proof (§2) |
| **iterative rollout** | one slice, T=1 | the slice | O(N); jet-source path |

**This document owns the trunk only.** The data-pipeline side (windowing modes,
collate) is `PLAN_iterative_rollout.md` §8 B′; the residual one-step wrapper is
`PLAN_jet_source.md` Step 1, simplified per §2 above.

### 5a. The 2×2 that settles the τ-mixing question

`causal` and the LOGLO branches are two independent switches, so measure them as
a factorial rather than a linear ladder — a ladder gives main effects only, and
the open question (§2) is specifically whether they **interact**.

| | `causal=False` | `causal=True` |
|---|---|---|
| **branches off** | A — pure 3D spatial | B ≈ `CausalFNO4DTauEta`, the step-0d baseline |
| **branches on** | C — the default config | **D — the cell that answers the question** |

- **C − A** = does LOGLO help?
- **B − A** = does τ mixing help *without* LOGLO?
- **D − C** = does τ mixing help *with* LOGLO?
- **(D − C) − (B − A)** = the **interaction** — i.e. whether τ mixing helps LOGLO
  specifically, which is what §2's high-k correlation-time argument predicts.

Cell B is essentially the existing baseline, and A and C differ only by a config
flag, so the marginal cost of the full 2×2 over the planned comparison is cell D
alone. **Run it in the one-step regime where possible** — see
`PLAN_next_steps.md` §4 for why a one-shot headline penalises the `causal=False`
cells structurally. η-match every cell per G10.

---

## 6. Reconnaissance — verify before writing code

Record answers in `PLAN_LogLo_CNO_deviations.md`, following the convention of
`PLAN_jet_source.md:24-40`.

| # | Assumption (Sep 2026) | How to verify | If false |
|---|---|---|---|
| L1 | `SpectralConv.n_modes` is *total* modes and the setter halves the last axis | `SpectralConv(16,16,(16,16,8)).n_modes == (16,16,5)` | §3.1's fix changes |
| L2 | Draft `n_modes_local` yields `(8,8,3)` for patch (16,16,8) | construct and print | §3.1 moot |
| L3 | HF branch is transverse-blind at `n_modes_global=(32,32,16)` | compute `\|x−lowpass(x)\|/\|x\|` on a 64×64×32 tensor | keep `_spectral_lowpass`, drop the HFP port |
| L4 | `HybridSpectralLocalConv` lacks `transform` | `hasattr(...)` | mode B becomes available |
| L5 | `nn.GroupNorm(8, c)` raises for `c % 8 != 0` | construct for c=9 | §3.4 moot |
| L6 | `mg_tfno_4d_fsdp.py` does not exist | `find . -name` | strike §3.3 |
| L7 | Draft τ embedding is bit-identical to the package's | diff the two | keep the draft copy |
| L8 | Trainer calls `model(**sample)` with `{'x','y'}` | `trainer.py:524` | drop the `**kwargs` firewall |
| L9 | v2 strictly supersedes v1 (4 changes, all improvements) | `diff causal_loglo_4d.py causal_loglo_4d_v2.py` | port from v1 instead |
| L10 | Going 3D halves the η mode count: `(32,32,16)` stores `(32,32,9)` vs the 4D's 16 | construct both, compare `n_modes[2]` | §3.5 and G10 moot |
| L11 | The temporal conv is ~3.7k params at C=16, n_layers=7 | `7*(16*16*2+16)` | re-cost the `causal=True` cells of §5a |

---

## 7. Implementation phases

### Phase 0 — prerequisites (blocking, small)

Shared with `PLAN_learned_norm_deviations.md` Phase 0. "LOGLO first" does not mean
"skip these".

- **0a** Add `**kwargs` to `_TauEtaWrapper.forward` (`_model.py:97`) and to
  `CausalFNO4D.forward` / `CausalFNO4DTauEta.forward`
  (`causal_fno_4d.py:300,405`). Without it those model types raise `TypeError` on
  batch 0 and **have never completed a training step**. Needed for the 0c baseline
  even though the new model will not use those classes.
- **0b** τ-grid mode fix (`_model.py:70`) — see `PLAN_iterative_rollout.md` §6
  for why it is regime-dependent.
- **0c** Record a `causal_fno4d_tau_eta` baseline on the 8/2 split,
  `normalization: none`. **This is the only A/B reference LOGLO will ever have**;
  without it "did LOGLO help?" is permanently unanswerable.

### Phase 1 — port the spatial LOGLO model

One new file plus one line in `neuralop/models/__init__.py`. That is the entire
in-package surface — the `CausalFNO4D` precedent (`a25e34d`) touched exactly two
files, and did not touch `neuralop/__init__.py`, `config/models.py` or
`doc/source/modules/api.rst`.

Port from `causal_loglo_4d_v2.py` (v1 has no unique content). Subclass
`BaseModel, name="LogLoTauEta"`; keep `super().__init__()`; every ctor param
keyword-capable and pickle-able.

**Fix defects 3.1 and 3.2 in this commit** — 3.1 changes parameter shapes, so
fixing it after any checkpoint exists invalidates every checkpoint, and 3.2's fix
is subsumed by the HFP swap, so doing them separately is wasted work.

Add a **divisibility guard** (`X % Px == 0` …) naming the grid and patch: the
draft has no check anywhere and a bad `patch_size` fails with a raw `RuntimeError`
from `.view()` at `:298-303`. It must also hold after `downsample.spatial_factor`
(64×64×32 → 32×32×16).

Keep an in-file `if __name__ == "__main__":` smoke block following
`causal_fno_4d.py:560-616` (the de-facto convention — no pytest file exists for
`CausalFNO4D` or `FNOTauEta`), minus the causality checks.

### Phase 2 — wire-up

`workflow_torch/_model.py`: a new `model_type: loglo_tau_eta` branch, lazy import
inside the branch, `**model_cfg` last, `.to(device)`, grid derived from
`sample_x_shape`, `save_embedding_grid` reused unchanged
(`training_utils.py:202`) — and **no wrapper**, since `forward` takes `**kwargs`.

Then: `config.yaml:59` `model_type` enum plus a `loglo_tau_eta:` kwargs block;
`train.py:24/136`, `resume.py:154`, `evaluate.py:104`; the `ValueError` at
`_model.py:102-104`; docs at `README.md:1143` (follow its "Physical motivation"
section pattern), `README_train.md:122-123`, `workflow_torch/README.md:80`; and
`docs/addition_drafts/README.md:9`, whose **EtaTauEmbedding** column reads ❌ for
`CausalLogLo4d/` precisely because the draft has no τ/η embedding — adding both
flips it to ✅.

Add `neuralop/models/tests/test_loglo_tau_eta.py` — the first test this model
family has ever had.

### Phase 3 — CNO local branch (a spike with a kill criterion, not a deliverable)

Port `LowPass3d`, `AliasFreeLReLU3d`, `CNOBlock3d`, `CNOResBlock3d` and
`CNOLocalConv3d` into `neuralop/layers/cno_block.py`:

- relative imports (house style, `fno_block.py:7-12`); drop the
  `try/except ImportError → None` guard, which inside the package would swallow
  genuine import errors
- Kaiser filter buffers `persistent=False` — they currently land in every
  checkpoint
- precompute the expanded depthwise weights at init; `LowPass3d.forward` currently
  rebuilds them every call for every axis
- fix defect 3.4 and the hardcoded 3×3×3 second conv in `CNOResBlock3d:126`
- remove the dead `import math` at `:26`

Entry gate: G5, G6, G7.

---

## 8. Gates

**Mechanical**

- **G0** one epoch of `causal_fno4d_tau_eta` through `Trainer` — proves 0a.
- **G1** in-file `__main__`: parameter count, shape round-trip, backward reaches
  every parameter tensor.
- **G2** pytest parametrized over `local_branch ∈ {spectral, cno}`,
  `use_delta_tau ∈ {F,T}`, `use_checkpoint ∈ {F,T}`; `save_checkpoint` /
  `from_checkpoint` round-trip mirroring `neuralop/models/tests/test_uqno.py:20-33`
  (the only such test in the tree); **gradient equality across `use_checkpoint`**,
  not merely that it runs.

**G-τ — the Markovian property (applies when `causal=False`, the default)**

`model(x)[..., k]` must be **bit-identical** to `model(x[..., k:k+1])` for every
`k`. Stronger and cheaper than the prefix-truncation identity it replaces
(`PLAN_iterative_rollout.md` §2), and it makes leakage structurally impossible, so
no separate leak gate is needed in this configuration.

**G-τ-causal — when `causal=True`**, G-τ no longer holds by design, and leakage
becomes possible again. Substitute the two gates the causal path needs:
`verify_causality` (adapted to the `(x, tau, eta)` signature — the package version
at `causal_fno_4d.py:496` calls `model(x)` with one argument), and the
**prefix-truncation identity** `model(x)[..., :k+1] ≈ model(x[..., :k+1])`.
Parametrize the test over `causal ∈ {False, True}` and select the gate
accordingly, so neither path can regress unnoticed.

**The three that would have caught the defects**

- **G3** assert `block.local_conv.n_modes == [Px, Py, Pz//2+1]` **and** that the
  retained slice covers the entire patch rfft grid → §3.1.
- **G4** at production `n_modes_global=(32,32,16)`, assert
  `x_hf.abs().mean() > 0.1 * x.abs().mean()` **and** non-zero *transverse* HF
  content → §3.2. (The transverse part is the one that matters for jets and is
  exactly what the draft loses.)
- **G6** `GroupNorm` constructs for `c_out ∈ {1..32}` → §3.4.
- **G10** assert the global branch's stored η mode count **matches the joint-4D
  baseline it is compared against** — `n_modes_spatial=(32,32,31)` stores
  `(32,32,16)`, not the 9 that `(32,32,16)` would give → §3.5. Assert it against
  the baseline model's `n_modes[2]` directly, so the two cannot drift apart.

**Budget**

- **G5** `CNOLocalConv3d` output is exactly zero at init (zero-init proj,
  `cno3d_local_branch.py:155-156`), so `local_branch: cno` at step 0 equals no
  local branch.
- **G7** measured fwd+bwd peak memory and step time at the real shape
  `(1,4,64,64,32,37)` for `{spectral, cno} × {ckpt on, off}`, recorded in
  `README.md`. **Refuse to land `local_branch: cno` with `alias_free=True` unless
  this passes** — see R2.

**Accuracy — no real gate is available, and the document should say so**

- **G8** overfit one event to near-zero train loss. At N=8 this is the only
  decisive capacity check, and it is cheap. Failure here means the architecture is
  wrong independent of generalization.
- **G9** a controlled A/B against the Phase-0c baseline: identical split, seed and
  epochs, `normalization: none`. Report L², H¹ **and** a radially-binned spectral
  error (`loglo_fno_4d.py:547`, used as a *metric*, not a loss) — LOGLO's claim is
  specifically about high-k error, which a scalar L² on a 2-event validation set
  cannot resolve.

**Landing criterion is G0–G8 plus "G9 not worse."** The accuracy question stays
open until the dataset grows — the same caveat `PLAN_iterative_rollout.md` records
for its own ladder.

---

## 9. Risks

- **R2 — CNO alias-free activation is likely memory-infeasible at production.**
  A ×2 upsample in 3D is an **8× volume**; one activation at (37,16,64,64,32) fp32
  is ~310 MB → ~2.5 GB upsampled, and `LowPass3d` makes three more padded copies
  per call, all retained for backward, across three activations per block. Default
  `alias_free=False` (`up=1`) for the 4D case; if alias-free is wanted, mandate
  `use_checkpoint=True` and measure at G7 before promising anything. This is a far
  larger CNO risk than `F.interpolate` + `torch.compile`.
- **R3 — `SoftGating` bias must be `False`.** The package inits bias to **ones**
  (`skip_connections.py:84`), and the gate output is *added*
  (`y_loc = local_mlp(y_loc) + local_gate(x)`), so `bias=True` injects a constant
  +1 per channel per branch per block at initialization. Assert it in the test.
- **R4 — Patch seams.** 64 non-overlapping patches × 6 faces, each a hard
  periodicity discontinuity, and the jet wake crosses them. Not cheaply fixable;
  add to the eval checklist (look for a 16-cell grid pattern in a
  `Δ(pred, target)` field slice). If visible, overlapping windowed patches are a
  separate project.
- **R7 — `_init_kwargs` round-trip.** Normalize `patch_size` with `tuple()` (YAML
  yields a list); do **not** put `**kwargs` on `__init__` (only on `forward`) — a
  `VAR_KEYWORD` there lets typos into `_init_kwargs` silently, and
  `from_checkpoint` will re-pass them; bump `_version` when the lift width or
  `n_modes_local` semantics change.
- **R9 — Δτ ships inert.** The τ grid is uniform today (`dtau = 0.1` constant), so
  a Δτ embedding is a constant the lift absorbs. Test it with a **non-uniform** τ
  vector, or the first log-spaced grid (`PLAN_jet_source.md:209-210`) finds the bug.
- **R10 — FSDP / `torch.compile` are de-prioritized.** Grep finds zero uses
  outside `venv`. Related to §3.3.

### The two things the Markovian choice gives up

Both are known approximations, recorded deliberately rather than overlooked.

- **R13 — the second-order lag is unmodelled by construction.** Markovian means
  `π = π_NS` implicitly; the `τ_π` memory is dropped. It matters most where
  gradients change fastest — early τ and the fireball edge, which is also where
  the jet wake lives. Bulk viscous pressure `Π` inherits the same argument.
  Measurable follow-on: open decision 1.
- **R14 — nothing enforces τ-smoothness of the emitted trajectory.** Standard
  `FNO` couples τ spectrally; `CausalFNO4D` couples it through the causal conv;
  this model couples it **not at all**. In one-shot mode every output slice is
  produced independently as `f(u₀, τ_k)`, so temporal smoothness rests on the τ
  embedding being smooth and the network being smooth in its inputs — not on
  construction. In practice both hold, so the trajectory should come out smooth;
  it is simply no longer guaranteed. Cheap to check: look for τ-jitter in the
  volume-averaged cooling curve alongside G9's per-τ error curve. **Irrelevant for
  rollout** (one slice in, one out) — a one-shot-mode risk only.

---

## 10. Open decisions

1. **History as channels, later.** If R13 bites, add the last `k` slices as input
   channels (`in_channels = 4k`) — no temporal architecture needed, and the
   library already has the pattern (`TheWellDataProcessor` does
   `rearrange(x, "b c t ... -> b (t c) ...")`,
   `neuralop/data/transforms/the_well_data_processors.py:92`). Physics sets the
   scale: `k ≈ τ_π/dτ ≈ 3–10`. Make it an ablation over `k ∈ {1,3,5}` rather than
   a design assumption. **Supersedes `PLAN_iterative_rollout.md` §10 decision 2**,
   which carried `k` as a placeholder.
2. **Whether the 4.2× spectral contraction fits the training budget** — measure at
   G7 before fixing defaults.
3. **Patch size — recommend (16,16,8)** for the 64×64×32 grid. Non-obvious: with
   all patch modes retained, total mode-slots ≈ `X·Y·(Z/2 + Z/Pz)`, which is
   nearly **independent of patch size** (81,920 at Pz=8 vs 69,632 at Pz=32). Patch
   size therefore trades *parameters and locality*, not FLOPs. (32,32,16) makes the
   local weight as large as the global one and stops being local; (8,8,8) is more
   local but multiplies seam count (R4).
4. **Patch-seam artifacts** (R4) — unknown until output fields are inspected.
5. **Whether LOGLO helps at all** — open by construction until the dataset grows.
   The draft's `README_CausalLogLo.md` cost table ("~1.4× FLOPs, ~1.5× params") is
   explicitly an estimate with no measurement source, and it describes v1 with the
   stale `n_modes_local` claim of §3.1.

---

## 11. Interactions

| Document | Interaction |
|---|---|
| `PLAN_jet_source.md` | **This unblocks it.** §0. Its Step 1 simplifies to `u_{k+1} = u_k + dτ·f(u_k)`; `:205` (`history ≥ 2`) and `:218` (`verify_causality`) fall away; A8 (`:34`) inherits §3.3's phantom dependency |
| `PLAN_iterative_rollout.md` | **Reorders its §11** (trunk swaps were last) and **settles its §10 decision 1** (causal not needed) and **decision 2** (`k ≈ τ_π/dτ`). Its §8 B′ still owns the collate; its §7c leakage trap does not apply to this model |
| `PLAN_learned_norm.md` | D5 (embeddings mandatory) is satisfied by the τ+η upgrade. D14/D15 keep the envelope trunk-agnostic, so it wraps this model unchanged. D9 ownership still applies: envelope **or** `etau75_3d`, never both |
| `PLAN_learned_norm_deviations.md` | Shares Phase 0a and 0c. §3.3 here is the same defect class as its false claim 1 |
| `neuralop` 4D fork | Relies on `SpectralConv` being dimension-generic via `len(n_modes)` and on `LpLoss(d=4)` / `H1Loss(d=4)`; needs no `nn.Conv4d`, which does not exist — see `doc4dImp/Fno4dPlan.md` |
