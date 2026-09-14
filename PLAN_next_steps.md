# PLAN_next_steps.md — implementation order across the four plans

Status: sequencing decided 2026-09-14, verified against `7302307`. Nothing
implemented yet.
Coordinates: `PLAN_learned_norm_deviations.md`, `PLAN_iterative_rollout.md`,
`PLAN_LogLo_CNO.md`, `PLAN_jet_source.md`.
Related: `PLAN_learned_norm.md` (the document the deviations record revises).

> **This document owns ordering only.** It duplicates no design content — each
> step points at the plan that specifies it. Where this ordering *contradicts*
> something an individual plan says, §8 records it explicitly.

---

## 0. Why this exists

Four plans are outstanding, and they overlap in two ways that make naive
sequential execution wasteful:

1. **Three of them open with the same Phase 0** — the same two one-line fixes and
   the same baseline runs, numbered differently in each
   (`PLAN_learned_norm_deviations.md:414-443` as 0a–0d;
   `PLAN_iterative_rollout.md:596` as step A; `PLAN_LogLo_CNO.md:344-352` as
   0a–0c). Doing it once, first, removes the duplication.
2. **Two of them disagree about ordering.** `PLAN_iterative_rollout.md` §11 ranks
   the trunk swap last on diagnostic grounds; `PLAN_LogLo_CNO.md` §0 puts it
   first because the jet programme gates on it. Both are partly right — §8 below
   resolves it.

---

## 1. The order at a glance

| # | Step | Owning plan | Scale | Unblocks |
|---|---|---|---|---|
| **0** | Shared prerequisites + baselines | `PLAN_learned_norm_deviations.md` §Phase 0 | hours | everything |
| **1** | Rollout plumbing, Tier 1 only | `PLAN_iterative_rollout.md` §8 B′ | hours | clean A/B for step 2; the one-step regime |
| **2** | LOGLO trunk (+ CNO as a separate spike) | `PLAN_LogLo_CNO.md` Phases 1–2 (3) | large | jet source |
| **3** | Learned envelope | `PLAN_learned_norm.md`, as revised | medium | — |
| **4** | Jet energy deposition | `PLAN_jet_source.md` | largest | — |

**The through-line: steps 0 and 1 together are roughly a day, and they change
what you believe before you spend weeks on step 2.**

---

## 2. Step 0 — shared prerequisites (hours)

Execute against `PLAN_learned_norm_deviations.md` Phase 0, which has the most
complete numbering. The other two plans' Phase 0 sections are the same work.

- **0a — `**kwargs` firewall.** `_TauEtaWrapper.forward` (`_model.py:97`),
  `CausalFNO4D.forward` and `CausalFNO4DTauEta.forward`
  (`causal_fno_4d.py:300,405`). A **hard blocker**: `Trainer` calls
  `model(**sample)` with `{'x','y'}` (`trainer.py:524`), so these raise
  `TypeError` on batch 0 and **have never completed a training step**.
- **0b — τ-grid mode fix** (`_model.py:70`). Regime-dependent; see
  `PLAN_iterative_rollout.md` §6 for which direction applies to which collate.
- **0c — silent normalizer fallback** (`workflow_torch/evaluate.py:197-203`),
  which currently scores raw data when `normalizer.npz` is missing.
- **0d — baseline runs.** `etau75_3d` (rung 1, never run — all 18 committed
  configs are `normalization: none`) and a `causal_fno4d_tau_eta` baseline on the
  8/2 split.

**Also here, because it is free and could reorder everything below it:** the
offline per-event η-profile projection from `PLAN_learned_norm_deviations.md`
(§"Cheap pre-check"). No model code — it reuses `Normalizer.fit_lazy`'s chunked
accumulator via the `_ref_accumulate` extension point (`norm_utils.py:93-100`) and
answers two questions at once: is a 2–3 term `ψ_k(η)` basis expressive enough, and
how much does the η profile vary event-to-event (i.e. what a *learned per-event*
`b_k` would buy over the existing dataset-averaged table).

**Why first.** 0a blocks every causal model type outright. And 0d is the only A/B
reference any later step will ever have — without it, "did X help?" is
permanently unanswerable at this dataset size.

---

## 3. Step 1 — rollout plumbing, Tier 1 only (hours)

`PLAN_iterative_rollout.md` §8 B′ **Tier 1 only**: the collate windowing modes
plus the causal/leakage gate (§7c). One line plus a config flag. Defer Tier 2
(per-sample window starts) and §8 E (exposure-bias mitigation) until a
measurement demands them.

**Two payoffs, both de-risking step 2:**

- It measures the **teacher-forced-vs-rollout gap on the existing trunk**
  (`PLAN_iterative_rollout.md` §9), answering "does autoregression work here at
  all" *before* a new model is built.
- It provides the **one-step regime the Markovian LOGLO trunk actually targets**,
  which step 2 needs for a clean comparison (§4 below).

---

## 4. Step 2 — LOGLO trunk (large)

`PLAN_LogLo_CNO.md` Phases 1–2. The CNO local branch (its Phase 3) stays a
**separate spike behind gates G5/G6/G7**, not part of the landing criterion.

This is where the jet programme's dependency is discharged: `PLAN_jet_source.md:370`
makes the LOGLO local branch and HF stream the mechanism that propagates a wake,
and production's `n_modes: [32,32,16,16]` truncation structurally cannot carry
localized high-k transverse structure.

### The comparison is confounded three ways, plus a silent fourth

Going from the `FNO` baseline to the new trunk changes **three** things at once —
not one:

1. **Factorization** — τ leaves the spectral domain (joint 4D → 3D per-slice)
2. **Markovian** — τ mixing is removed entirely
3. **LOGLO** — local patch + HF branches are added

A win or loss over the baseline therefore identifies none of them.

**The silent fourth: η resolution drops by nearly half.** `rfftn` halves the
*last* axis, which is τ in 4D but **η in 3D**. Measured: `FNO` at
`n_modes=(32,32,16,16)` stores `(32,32,16,9)` and keeps **16** η modes; a 3D
branch at `(32,32,16)` stores `(32,32,9)` and keeps **9**. See
`PLAN_LogLo_CNO.md` §3.5 and gate G10 — pass `(32,32,31)` to match. Without it
the experiment partly measures η under-resolution rather than architecture.

### The design that disentangles it — a 2×2, not a ladder

The factorization change is measured once, then τ mixing and the LOGLO branches
are measured **factorially**, because the open question is whether they
*interact* (`PLAN_LogLo_CNO.md` §2: high-k modes have the shortest correlation
times, so τ mixing may help LOGLO more than it helps a global-modes-only FNO).

**Step 1 — the factorization**, measured once: `FNO` joint-4D → 3D per-slice.
This is the 16× parameter change and the η trap above; it is not part of the 2×2.

**Step 2 — the 2×2**, all on the 3D factorization:

| | `causal=False` | `causal=True` |
|---|---|---|
| **branches off** | **A** — pure 3D spatial | **B** ≈ `CausalFNO4DTauEta`, the step-0d baseline |
| **branches on** | **C** — the default config | **D** — the missing cell |

- **C − A** = does LOGLO help?
- **B − A** = does τ mixing help *without* LOGLO?
- **D − C** = does τ mixing help *with* LOGLO?
- **(D − C) − (B − A)** = the **interaction**, which a linear ladder cannot see.

Cell B is essentially the existing baseline and A/C differ only by a config flag,
so the marginal cost over the originally planned comparison is **cell D alone**.
The temporal conv is ~3.7k parameters across 7 layers and one line of padding, so
it is retained behind `causal: bool = False` — **default off**, preserving the
Markovian design decision while keeping the question answerable.

**η-match every cell** to the `FNO` reference (G10), or the experiment measures
resolution rather than architecture.

### Which regime to run it in

Prefer the **one-step regime** (needs step 1), where every rung is evaluated on
the same task. A one-shot comparison additionally penalises the Markovian rungs
for a structural reason: with the temporal conv, even τ₀-repeated input produces
position-dependent hidden states (position `k` sees `k+1` real copies plus
padding, so representations diverge progressively across blocks — sequential
computation building the trajectory up). Without it, every slice is `f(u₀, τ_k)`
computed independently, so late-τ prediction goes from *"small increment from a
nearby hidden state"* to *"represent the whole evolution in one shot"*.

**Markovian is natural for rollout and a handicap for one-shot.** Judging the new
trunk on a one-shot headline tests it in the regime that penalises it. Record the
regime and the ladder rungs actually run in `PLAN_LogLo_CNO_deviations.md`.

---

## 5. Step 3 — learned envelope (medium)

`PLAN_learned_norm.md`, revised per `PLAN_learned_norm_deviations.md` §"Plan of
record". **η half first** (regime-independent, and the half with no analytic
baseline — the existing options are no correction, a phenomenological
`cosh(η)^α` with one global α, or a table that breaks discretization invariance),
then the τ half.

**Why after the trunk, not before.** D14/D15 keep the envelope trunk-agnostic, so
the *code* survives a trunk swap — but its *evaluation* does not. Building it
before the trunk settles means measuring twice. And step 0d already delivers D2:
under iteration, `etau75_3d` makes the map near-identity and reapplies the trend
exactly per step, so what the envelope still has to earn is D7 (the per-event
exponent) plus the η profile.

---

## 6. Step 4 — jet energy deposition (largest)

`PLAN_jet_source.md`. Depends on the trunk (step 2) and the one-step operator
(step 1).

**Run its §0 reconnaissance first** — several assumptions are now stale:

- **A2** (`:28`) assumes the trunk is a trajectory operator. Step 1 changes that.
- **A8** (`:34`) assumes `wrap_tfno_with_fsdp` from `mg_tfno_4d_fsdp.py`. **That
  file does not exist anywhere in the repo** (`PLAN_LogLo_CNO.md` §3.3).
- **`:205`** (`history ≥ 2`) and **`:218`** (`verify_causality`) are already
  annotated in place as falling away with the temporal conv; Step 1 there
  simplifies to `u_{k+1} = u_k + dτ·f(u_k)`.

---

## 7. Independent threads (no slot needed)

- **Revising `PLAN_learned_norm.md`** per the deviations record is documentation
  and can happen at any point.
- **Rollout Tiers 2–3** (`PLAN_iterative_rollout.md` §8 B′ Tier 2, §8 E) slot
  between steps 2 and 4, driven by what the drift measurement from step 1 shows.
- **`local_branch: cno`** (`PLAN_LogLo_CNO.md` Phase 3) is a spike with a kill
  criterion — its alias-free activation is an 8× volume expansion in 3D and may be
  memory-infeasible at production resolution (its R2). Gate G7 decides.

---

## 8. Corrections this ordering makes

**To `PLAN_LogLo_CNO.md` §0.** It states that the trunk precedes "the
rollout-plumbing work (`PLAN_iterative_rollout.md` §8)". That is right for the
*substantial* parts (Tier 2, exposure-bias mitigation) and **wrong for Tier 1**,
which is one line plus a flag and materially de-risks the trunk investment — both
by testing autoregression on the existing trunk and by supplying the regime in
which the LOGLO A/B is uncontaminated (§4 above).

**To `PLAN_iterative_rollout.md` §11.** Its step 5 ranks trunk swaps last on
diagnostic grounds (cheapest experiments first). Correct in the abstract, but the
jet programme gates on the trunk, so it moves to step 2 here. Its §11 steps 1–2
survive as this document's steps 0–1. The note added at its §11 step 5 already
points here.

**Neither correction affects any design decision** in those documents — only the
order in which their phases are executed.

---

## 9. Dependency graph

```
        step 0  shared Phase 0 + baselines + offline η pre-check
                          │
                          ├──────────────► step 3  learned envelope
                          │                        (η half regime-independent;
                          │                         τ half wants step 1)
                          ▼
        step 1  rollout plumbing, Tier 1
                          │
                          ▼
        step 2  LOGLO trunk ──────────────► step 4  jet source
                 (CNO = separate spike)              (also needs step 1)
```

Step 3 is drawn off step 0 rather than step 2 because the envelope is
trunk-agnostic by D14/D15 — it *can* be built earlier. It is placed at step 3 in
the linear order because its **evaluation** does not survive a trunk swap, not
because its code depends on one.
