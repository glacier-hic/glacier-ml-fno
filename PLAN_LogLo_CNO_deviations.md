# PLAN_LogLo_CNO_deviations.md — what the implementation found

Status: opened 2026-09-14 during step 2 of `PLAN_next_steps.md`, implementing
`PLAN_LogLo_CNO.md` Phases 1–2 on branch `iterative_loglo`.
`PLAN_LogLo_CNO.md` §5 already nominates this file as the place to record what
the runs actually show; this is that record, and it opens with a correction to
the plan rather than a result.

---

## D1 — §3.5 is wrong: the rfft halving costs no η resolution

**What the plan says** (`PLAN_LogLo_CNO.md` §3.5, "Going 3D silently halves the
η mode count"): `rfftn` halves the last axis, which is τ in a joint-4D FNO but η
in a 3D per-slice operator, so `FNO(n_modes=(32,32,16,16))` "keeps 16 η modes"
while a 3D branch at `(32,32,16)` "keeps 9". It prescribes `n_modes_spatial =
(32,32,31)` to match, and makes it gate G10.

**What is actually true.** The halving removes the **redundant** half of a real
field's spectrum — `F(−k) = conj(F(k))` — rather than truncating anything. The
library does it deliberately and says so:

```python
# neuralop/layers/spectral_convolution.py:405-411
# the real FFT is skew-symmetric, so the last mode has a redundacy if our data is real in space
# As a design choice we do the operation here to avoid users dealing with the +1
if not self.complex_data:
    n_modes[-1] = n_modes[-1] // 2 + 1
```

The purpose of that line is to make `n_modes = n` mean **the same retained band,
`|k| ≤ n//2`, on every axis**, whichever one the rfft lands on. A full-FFT axis
keeps `n` signed coefficients spanning `−n/2 … n/2−1`; the rfft axis keeps
`n//2+1` non-negative ones spanning `0 … n/2`. Same band, different bookkeeping.

**Measured**, by feeding pure η-waves `cos(2πkη/N)` through each convolution and
finding the wavenumber where the response dies (subtracting the bias, which
`SpectralConv` returns for a zero input and which otherwise reads as signal):

| config | stored η coefficients | retained band |
|---|---|---|
| 4D `(32,32,16,16)` — production `fno` | 16 | **\|k_η\| ≤ 8** |
| 3D `(32,32,16)` — first three entries | 9 | **\|k_η\| ≤ 8** |
| 3D `(32,32,31)` — the plan's "matched" form | 16 | **\|k_η\| ≤ 15** |

So the η resolution was **already matched** by passing the 4D config's first
three entries straight through, exactly as the `causal_fno4d*` branches do. The
plan's prescription nearly **doubles** the η band instead — confounding the
`FNO`-vs-LOGLO comparison it was written to protect, in the opposite direction,
and inflating the global-branch spectral weights ~1.8×.

**Where the plan's table went wrong.** It compares *stored coefficient counts*
(16 vs 9) and reads them as "η modes kept". For a real field those describe the
same information: 16 signed coefficients over `−8…7` and 9 non-negative ones
over `0…8` are the same band, the latter being the non-redundant half.

**The 16× parameter difference §3.5 also cites is real, and is not η.** The 4D
weight is `(C, C, 32, 32, 16, 9)` against the 3D `(C, C, 32, 32, 9)`: a factor 9
because the τ axis exists in the spectral domain at all — the factorization
change the plan elsewhere identifies correctly — times 16/9 for storing η's
redundant half. None of it is η resolution.

**What changed in the code.** `workflow_torch/_model.py` passes `n_modes[:3]`.
`eta_matched_n_modes` (which implemented the prescription) is replaced by
`eta_band_limit`, which returns the retained `|k|` so an equivalence can be
checked rather than guessed from a stored count. The constructor warning that
told callers to double the entry is gone — it was wrong advice. The regression
guard is `test_eta_band_is_identical_in_3d_and_4d`, which *measures* the band
rather than asserting a claim, because the first implementation asserted the
plan and was wrong.

**Gate G10 should be struck or restated.** As written ("pass `(32,32,31)` to
match") it mandates the error. The useful form is its intent: *verify* that the
3D and 4D configs resolve the same η band before comparing them — which
`eta_band_limit` and the test above now do.

**§3.1 is unaffected and stands.** That defect is the same library behaviour read
correctly: the draft pre-halved `n_modes_local` to `(Px//2, Py//2, Pz//2+1)` and
the setter halved again, so the *requested band* really was cut. Measured and
reproduced exactly as the plan states — `(8,8,5)` stores `(8,8,3)` = 192 mode
slots / 2,966 params, against `patch_size = (16,16,8)` storing `(16,16,5)` =
1,280 slots / 20,290 params.

---

## D2 — pointwise stages are `nn.Linear`, not `nn.Conv3d(k=1)`

Not in the plan; found while validating the Markovian contract.

cuDNN selects a 1×1 `Conv3d` algorithm per **batch shape**. With T folded into
the batch axis, that broke the trunk's headline guarantee — that every τ slice is
computed independently — at **9.2e-4** relative on GPU, while CPU held 3.8e-7.
Isolated to `Conv3d` alone: the FFT, the pooling and the interpolate are all
exact across batch shapes. Not TF32 (`allow_tf32` was already off, and
`float32_matmul_precision='highest'` changed nothing), and `cudnn.deterministic
= True` made it *worse*.

A channel-wise `nn.Linear` gives 8.7e-8 — and is already what
`causal_fno_4d._ChannelMLP` uses, for the stated reason that it is faster for
pure channel mixing. After the switch: CPU 2.3e-7, GPU 3.6e-7.

This matters beyond tidiness. Growing-prefix rollout changes the batch shape at
every step, so 9.2e-4 was the noise floor on any rollout-vs-teacher-forcing
comparison — the headline measurement of `PLAN_iterative_rollout.md`. A nonzero
gap at step 0, where both methods see the same real `u_0` and must agree
exactly, is the symptom to look for.

---

## D3 — the 2×2 cannot be run at a window of 1

`PLAN_next_steps.md` §4 prefers "the one-step regime" for the 2×2 of §5a, which
crosses {`causal` on/off} × {LOGLO branches on/off}. If "one-step" is read as
`windowing.mode: pair` (W = 1), **the τ-mixing axis of that 2×2 is vacuous.**

The temporal conv uses left-only padding, so at W = 1 every history tap
multiplies a padding zero and the dilated Conv1d reduces *exactly* to a pointwise
channel map `W_last @ x + b` (verified to 1e-6). Cells B and D would then be
cells A and C plus a pointwise map, and the interaction term `(D−C)−(B−A)` would
measure the pointwise map, not τ mixing.

It also breaks deployment: a model trained at W = 1 has never seen a real prefix,
and growing-prefix rollout supplies one at every step — measured relative
difference at the last position, untrained net, 0.36 / 0.48 / 0.71 / 0.76 at τ
indices 1 / 3 / 5 / 7.

**The 2×2's causal cells must be run at W > 1**, and training and deployment must
agree on how much real history the conv sees: `autoregressive` (W = T−1) with
growing-prefix rollout, or `window(W)` with random starts and a sliding window of
the same W. At `n_layers = 7` the receptive field is 128 > T = 38, so only the
first pairing is in distribution.

`validate_windowing` now refuses a causal model type at W = 1 at config load,
with `allow_inert_causal: true` as the deliberate escape. It applies to
`causal_fno4d` and `causal_fno4d_tau_eta` as well, which are always causal and
have no `causal: false` to fall back on.

---

## D4 — §3.3's phantom FSDP dependency is confirmed, and inherited

`mg_tfno_4d_fsdp.py` does not exist anywhere in the tree. The port carries no
FSDP claim: `LogLoTauEta` says nothing about distributed wrapping.
`PLAN_jet_source.md:34` (assumption A8) still inherits it and should be struck
there too.

---

## D5 — the three branches must be averaged, not summed

Found by running the §5a 2x2, and it invalidated the first attempt at cells C
and D.

Eq. 2 of the paper, the draft, and this port up to now all **sum** the global,
local and HFP branches.  The caller then adds that sum to a residual stream
(`z = z + blk(z)`), so the per-block increment scales with the **number of
branches** — and that compounds over `n_layers`.  Per-branch output is fine
(global 1.10, local 1.25, HFP 1.02 for a unit hidden state); it is the
accumulation that is not.

Measured output std at initialisation, `n_layers=7`, production grid:

| | global only | all three |
|---|---|---|
| 16x16x8 toy grid | 28.7 | **657** |
| 64x64x32 production | 27.9 | **657** |

23x.  The consequence in the experiment: cell C opened at **train loss 461.4**
against cell A's 12.95 and cell B's 3.79, recovered to 3.11, and **finished worse
than cell A** (2.22).  Read naively that says "LOGLO hurts".  It does not say
that — at a shared `lr: 8e-3` the three-branch cells were never solving the same
optimisation problem, so `C - A` and the interaction `(D-C)-(B-A)` were both
confounded by initialisation scale rather than by architecture.

**Fix: `branch_sum='mean'`, now the default.**  Averaging the active branches
makes the residual increment independent of how many are switched on.  Measured
after: production output std 657 -> **4.98**, against the global-only 27.9 — the
same regime, where before it was 23x away.  `'sum'` remains available to
reproduce the paper's Eq. 2 exactly.

Two properties that make this safe:

* **It is exactly the identity when only the global branch is active**, so cells A
  and B — and any checkpoint trained before the option existed — are numerically
  unaffected.  Cell A's checkpoint reloads with `branch_sum='mean'` and produces
  identical output.  Their 2.5 h of compute stands; only C and D were re-run.
* It changes no parameter count, so the factorial stays clean
  (`B-A = D-C = 3,696`, `C-A = D-B = 151,662`).

**This is a defect in the port worth fixing independently of the experiment.** An
output standard deviation of 657 at initialisation is not a healthy starting
point for any training run, whatever it is being compared against.

Open question for the upstream design: the paper reports LOGLO at shallower
depth, where the un-normalised sum compounds less.  Whether `mean` is the right
normalisation or whether the branches want individual learnable gates (zero-init,
as in deep residual practice) is untested here; `mean` was chosen because it is
the minimal change that makes the 2x2 interpretable.

---

## Results — step 0c, the trunk reference (run 2026-09-15)

`config_baseline_causal_tau_eta.yaml` against `config_baseline_none.yaml`: same
50 events, same 40/10 split, same full grid, same `n_modes [32,32,16,16]`,
`hidden_channels 16`, 100 epochs, `windowing: trajectory`, **same
`normalization: none`** — so the only thing that differs is the trunk.  This is
the A/B reference §7 Phase 0c calls "the only one LOGLO will ever have", and
cell **B** of the §5a 2x2.  Scored on the held-out 10 events from
`best_model_state_dict.pt`, in physical units, over a mask-threshold scan (see
`PLAN_learned_norm_deviations.md` for why both are necessary).

### The causal trunk wins on every metric, at 1/160th the size

| | `fno` + none | `causal_fno4d_tau_eta` + none |
|---|---|---|
| parameters | 301,993,652 (1152 MB) | **~7 MB** |
| wall time | 5967 s (56 s/epoch) | 11459 s (110 s/epoch) |
| peak CUDA | 13.2 GB | **10.5 GB** |
| RMSE | 0.04748 | **0.04184** |
| MaxError | 0.3928 | **0.2961** |
| bRMSE | 0.03149 | **0.02728** |

Relative metrics across the mask threshold (fno / causal):

| thr | nRMSE | cRMSE_e0 | fRMSE_high |
|---|---|---|---|
| 0.05 | 0.586 / **0.267** | **0.061** / 0.065 | 0.567 / **0.419** |
| 0.1 | 0.725 / **0.284** | 0.059 / **0.058** | 0.584 / **0.389** |
| 0.3 | 0.871 / **0.269** | 0.046 / **0.030** | 0.620 / **0.299** |
| 0.5 | 0.825 / **0.227** | 0.030 / **0.017** | 0.638 / **0.257** |

**nRMSE 2.2x-3.6x better at every threshold**, and **fRMSE_high 1.4x-2.5x
better** — the causal trunk resolves high-k structure the joint-4D FNO does not,
which is the direction the jet programme cares about.  Per-field it wins all four
channels on both RMSE and nRMSE; the starkest single number is **MaxError on ε:
1.26 against 5.65**, 4.5x lower.

The one place it does not lead is `cRMSE_e0` at the two loosest thresholds, where
the FNO is 1-6% better; from 0.3 inward the causal trunk is 1.5-1.8x better.

### What this does and does not license

* **It supports the trunk swap.**  The gain comes from the 3D factorization
  (tau leaving the spectral domain) plus the tau/eta embedding, which
  `LogLoTauEta` shares — so the prior for step 2 is good.
* **It is not a LOGLO result.**  LOGLO adds the local-patch and HF branches on
  top of this factorization; nothing here measures them.  Cell B is now fixed;
  cells A, C and D are not run.
* **The 160x parameter gap is the factorization, not the temporal conv** —
  which is ~3.7k parameters (§5a).  A 4D weight is `(C,C,32,32,16,9)` against
  a 3D `(C,C,32,32,9)`.
* **The causal trunk is 2x slower per epoch** despite being far smaller: seven
  layers of 3D FFTs per tau slice cost more than one joint 4D FFT.  Budget for
  that when sizing step 2 — `LogLoTauEta` adds two more branches on top.

### Caveats on the reference itself

* **Both runs overfit before epoch 100** (eval l2 bottoms near epoch 30).  The
  scored weights are the eval-selected ones; at 40 training events, 100 epochs is
  past the useful point.
* **40 training events is the binding constraint**, not the architecture.  Read
  these as a ranking, not as achievable accuracy.
* The comparison is `trajectory` windowing only — the one-shot task.  §5a's
  preference for running the 2x2 in the one-step regime is untested here, and
  D3 above records why it cannot be run at W = 1.

---

## Results — step 2, the §5a 2×2 (run 2026-09-15)

Four `LogLoTauEta` runs, 40 epochs each, `normalization: none`, 40/10 event
split, `hidden_channels: 16`, `n_modes: [32,32,16,16]`, `lr: 8e-3`,
`trajectory` windowing.  The cells differ in exactly two binary flags:

| | `use_local_branch`/`use_hfp_branch` off | on |
|---|---|---|
| `causal: false` | **A** — 1.5221 | **C** — 1.3106 |
| `causal: true`  | **B** — 0.8768 | **D** — 0.9137 |

(eval `l2`, best over the 40 epochs; train `H1` final: A 2.2224, B 1.4877,
C 1.8773, D 1.5939.)

### Verdict: causal dominates, and the branches are redundant once it is on

| effect | eval l2 | eval H1 |
|---|---|---|
| causal, branches off (B−A) | **−0.6453** | −0.6499 |
| causal, branches on (D−C)  | **−0.3969** | −0.2632 |
| branches, causal off (C−A) | −0.2115 | −0.3145 |
| branches, causal on (D−B)  | **+0.0369** | +0.0722 |
| interaction (D−C)−(B−A)    | **+0.2484** | +0.3867 |

The interaction is large and positive, i.e. strongly **sub-additive**.  The two
mechanisms are substitutes, not complements: both supply fine-scale / high-
frequency capacity along the axis the Markovian trunk is weakest on, and once
the causal temporal conv is present the local + HFP branches add nothing
measurable (D−B = +0.037 l2, i.e. slightly *worse*) while costing **2.8× the
epoch time** (123 s → 341 s) and requiring gradient checkpointing to fit
(44.9 → 13.9 GB, D4/D5 notes).

**Cell B is the pick among the LOGLO variants.**  `use_local_branch` and
`use_hfp_branch` do not earn their cost in this regime.

### In physical units the ranking changes, and the causal FNO wins

All seven runs scored through `ModelEval` on the same held-out 10 events,
`active_threshold: 0.3` GeV/fm³ (`active_frac` 0.0096 for every row):

| run | nRMSE | RMSE | MELR | vRMSE | fRMSE_high |
|---|---|---|---|---|---|
| **CausalFNO4DTauEta** | **0.2692** | 0.0418 | **0.0078** | **51.9** | **0.299** |
| LOGLO B (causal)      | 0.4100 | 0.0430 | 0.0488 | 67.1 | 0.508 |
| LOGLO D (causal+br.)  | 0.4206 | 0.0454 | 0.0348 | 113.3 | 0.472 |
| FNO etau75            | 0.4483 | 0.0500 | 0.1081 | 77.1 | 0.515 |
| FNO none              | 0.8708 | 0.0475 | 0.1496 | 72.0 | 0.620 |
| LOGLO C (branches)    | 0.9530 | 0.0751 | 0.2367 | 129.4 | 1.030 |
| LOGLO A (Markovian)   | 1.5217 | 0.0819 | 0.2853 | 247.6 | 1.522 |

Two rankings **flip** between the training metric and the masked physical one,
which is the whole reason this second scoring exists:

1. **CausalFNO4DTauEta vs LOGLO B** were a near-tie on eval l2 (0.8894 vs
   0.8768, B nominally ahead).  In physical units the causal FNO is ahead by
   **34%** on nRMSE and by **6×** on MELR.  The relative-L2 training metric does
   not resolve these two.
2. **FNO etau75 vs FNO none**: etau75 was *worse* on eval l2 (1.0163 vs 0.9434)
   and is *better* on masked nRMSE (0.448 vs 0.871).  This is the documented
   reason the normalization rungs of `PLAN_learned_norm_deviations.md` may only
   be compared in physical units — the relative loss is computed in each run's
   own normalized space and is not a common currency.

The consistent finding across both metrics is the **bottom** of the table:
LOGLO A, the only genuinely τ-unmixed model here, is last by a wide margin, and
adding the LOGLO branches (C) does not rescue it.  A plain 4D FNO already mixes
τ — its `rfftn` runs over all four axes — so it is not a no-τ-mixing control;
it lands between A and B.  What the 2×2 measures is therefore *how* to mix τ,
and the answer is that any τ mixing recovers most of the ground (0.27–0.87
nRMSE) while none at all costs 1.52.

### Caveats on this 2×2

* **The LOGLO-vs-baseline rows are budget-confounded.**  The cells ran 40
  epochs, the three baselines 100, and the scored checkpoint is `best` over the
  whole run in both cases, so the baselines were selected from a 2.5× larger
  pool.  On an equal-budget read of the training metric (best over epochs ≤ 38)
  FNO none is 0.9697 and CausalFNO4DTauEta 0.8894, so the gap narrows but the
  ordering holds.  `checkpoint_freq` was `null`, so no epoch-40 baseline
  checkpoint exists to score directly — closing this needs a re-run, not a
  re-score.  **The 2×2 itself is not confounded**: all four cells ran 40 epochs.
* **`active_frac` is 0.0096.**  The 0.3 GeV/fm³ mask retains ~1% of grid cells,
  so every relative metric above describes a small hot core, not the whole
  volume.  The mask is identical for all seven rows, so the comparison is fair,
  but the absolute values are not "accuracy on the event".
* **n = 1 per configuration.**  No seed replicates, so the +0.037 D−B
  difference is inside the noise this design can resolve; the −0.645 B−A is not.
* **`trajectory` windowing only**, as with the step-0c reference.  The causal
  advantage is expected to be *largest* here, because `x = repeat(u_0, T−1)`
  means every τ slice of the input is identical and a Markovian trunk must
  reconstruct the whole flow map from a scalar τ embedding alone.  Under `pair`
  or `window` training each position carries a distinct, informative `u_k` and
  that handicap largely disappears — so this result does **not** transfer
  automatically to the one-step regime §5a actually prefers.
* **`causal: true` is not free at deployment.**  It breaks the Markovian
  property: output k depends on the prefix, it is refused at W = 1 (D3), and
  inference must use growing-prefix rollout rather than a fixed-cost one-step
  operator.  That cost is not in any number above.

---

## Still open

- **Phase 3 (CNO local branch)** is unimplemented by design — `local_branch='cno'`
  raises rather than falling back to spectral. Entry gate G5/G6/G7; risk R2
  (the alias-free activation is an 8× volume expansion in 3D) is the reason it is
  a spike rather than a deliverable.
- **The one-step (`pair`/`window`) 2×2 is unrun.** §5a prefers the 2×2 in the
  one-step regime; what is reported above is the `trajectory` version, and the
  caveats say why the two need not agree. D3 records why W = 1 excludes the
  causal cells, so the one-step version is a 2×2 over the branch flags only.
- **No equal-budget LOGLO-vs-baseline number.** See the budget caveat above.
