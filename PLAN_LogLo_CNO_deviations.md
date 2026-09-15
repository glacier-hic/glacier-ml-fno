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

## Still open

- **Phase 3 (CNO local branch)** is unimplemented by design — `local_branch='cno'`
  raises rather than falling back to spectral. Entry gate G5/G6/G7; risk R2
  (the alias-free activation is an 8× volume expansion in 3D) is the reason it is
  a spike rather than a deliverable.
- **No LOGLO training result yet.** The step-0d baselines have not been run, so
  the 2×2 of §5a has no reference. Until they are, "did LOGLO help?" is
  unanswerable — which is the whole reason `PLAN_next_steps.md` puts them first.
