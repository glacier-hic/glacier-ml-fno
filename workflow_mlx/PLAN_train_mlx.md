# PLAN_train_mlx.md — a full MLX training workflow

Status as of the `neuralop_mlx` 4D-model port (`e06e6b5`, `3cb9d03`).

`workflow_mlx/_model.py` exists and builds all five model types. Nothing else in
`workflow_mlx/` does. This document records exactly what is already reusable,
what has to be written, and in what order, for MLX training that covers every
windowing mode (`trajectory`, `autoregressive`, `window`, `pair`) and iterative
rollout.

Every claim below was checked against the code rather than inferred; where a
module is called "ready", it means its MLX branch exists and was read.

---

## 1. The headline

**The gap is three scripts and one shared module — not a backend port.**

`glacierfno` (`python/glacierfno/`) was written backend-aware from the start. `build_dataloaders` takes
`backend=`, the collate emits numpy for MLX, `run_inference` already accepts
`backend='mlx'`, the trainer-logging and checkpoint patches branch on
`hasattr(trainer, 'log_fn')`, `save_last_checkpoint` writes safetensors for MLX,
and `memory_utils` has `mlx=` flags wired to `mx.get_peak_memory`. The physics
metrics in `model_eval.py` default to a numpy backend and never needed one.

The one genuinely torch-only shared module is `python/glacierfno/rollout.py` — which is
precisely what "iterative rollout" needs.

---

## 2. Already reusable — verified, no work required

| Component | File | Evidence |
|---|---|---|
| DataLoader construction | `python/glacierfno/data/loader.py:115` | `build_dataloaders(..., backend, ...)`; "one torch DataLoader for BOTH backends (numpy collate for MLX)" (`:220`) |
| Collate, all 4 windowing modes | `python/glacierfno/data/collate.py:295-441` | `_Collate.is_torch` (`:302`), `_to_backend` returns numpy when not torch (`:341-343`) |
| Windowing gates | `python/glacierfno/data/collate.py:112` | `validate_windowing(windowing, model_type, model_cfg)` is pure config validation, no tensors |
| Per-sample τ (Tier 2) | `python/glacierfno/data/collate.py:405` | emits a `tau` key; `neuralop_mlx.Trainer._prepare_batch` forwards it as a kwarg |
| Normalisation | `python/glacierfno/norm_utils.py`, `NormFn3d.py` | zero torch references |
| Downsampling | `python/glacierfno/downsample.py` | zero torch references |
| Trajectory-mode inference | `python/glacierfno/eval.py:32` | `run_inference(model, backend='mlx', ...)` already branches (`:102-120`) |
| Physics metrics | `python/glacierfno/model_eval.py:151` | `backend='numpy'` is the default and the exact reference path |
| Run logging / history | `python/glacierfno/training_utils.py:70` | "Works with both the MLX Trainer ... and the PyTorch neuralop Trainer" |
| Periodic checkpoints | `python/glacierfno/training_utils.py:341` | `is_mlx = hasattr(trainer, 'log_fn')`; saves optimizer state for MLX |
| Resumable last-checkpoint | `python/glacierfno/training_utils.py:112` | MLX branch writes `last_model.safetensors`, `last_optimizer.safetensors`, `last_state.json` |
| Embedding-grid sidecar | `python/glacierfno/training_utils.py:234,270,285` | pure JSON |
| Loss-on-last | `python/glacierfno/training_utils.py:202` | `LastPositionLoss` wraps any `(y_pred, y, **kwargs)` loss |
| Peak-memory reporting | `python/glacierfno/memory_utils.py:35,47` | `mlx=` flags call `mx.reset_peak_memory` / `mx.get_peak_memory` |
| Models | `python/neuralop_mlx/models/` | `FNO`, `FNOTauEta`, `CausalFNO4D`, `CausalFNO4DTauEta`, `LogLoTauEta` |
| Trainer | `python/neuralop_mlx/training/trainer.py:54` | `save_best`, `min_save_epoch`, `eval_interval`, `checkpoint()`, `load_checkpoint()` |
| Losses / optimiser | `python/neuralop_mlx/training/` | `LpLoss`, `H1Loss`, `CombinedTemporalLoss`, `AdamW` |
| Model construction | `workflow_mlx/_model.py` | all five `model_type` values, `tau_grid_origin`, `_warn_causal_window` |

Verified end to end while writing this plan — the Tier-2 MLX path already runs:

```
make_collate(..., backend='mlx', windowing={'mode':'window','window':3,
                                            'per_sample_start':True})
  -> {'x','y','u0','tau'} as float32 ndarray, tau (2,3) per-sample
  -> Trainer._prepare_batch -> extras={'tau'}
  -> LogLoTauEta(x, tau=...) -> (2,4,16,16,8,3)
```

---

## 3. What has to be written

### 3.1 `workflow_mlx/train.py` — the main gap

Mirror `workflow_torch/train.py` (420 lines). Roughly 90 % is backend-neutral
config parsing, loader construction, and logging that can be lifted verbatim.
The backend-specific block is small:

| torch | MLX |
|---|---|
| `import torch` | `import mlx.core as mx` |
| `from neuralop import Trainer, LpLoss, H1Loss` | `from neuralop_mlx import Trainer, LpLoss, H1Loss` |
| `from neuralop.training import AdamW` | `from neuralop_mlx import AdamW` |
| `device = torch.device('cuda:0' ...)` (`:278`) | drop — unified memory |
| `build_dataloaders(backend='torch', ...)` (`:291`) | `backend='mlx'` |
| `torch.optim.lr_scheduler.CosineAnnealingLR` (`:335`) | see §3.4 |
| `reset_peak_memory(cuda=True)` (`:366`) | `reset_peak_memory(mlx=True)` |
| `build_model(..., device=device)` | `build_model(...)` — `device` is accepted and ignored |

`train_generic/train.py:57-70` (removed in the glacier-ml-fno cleanup; in the tag
`fno4d-final`) demonstrated the `if backend == 'torch': ... else:` import switch this
repo used; follow that shape rather than inventing one.

Must preserve, because they are correctness gates rather than conveniences:

- `validate_windowing(windowing, model_type, model_cfg)` **before** any data is
  read — it is a hard error for a leaking combination, and refuses `causal=True`
  at a window of 1.
- `tau_grid_origin(tau_min, dtau, windowing_mode)` — `trajectory` is
  output-labelled, the autoregressive modes input-labelled. `workflow_mlx/_model.py`
  already carries the identical implementation and
  `tests/test_workflow_model_mlx.py` pins the two together.
- `LastPositionLoss` wrapping when `loss_positions: last`.
- `save_embedding_grid` on the model dir, so evaluate/rollout can verify the grid.

### 3.2 `workflow_mlx/resume.py`

Mirror `workflow_torch/resume.py` (495 lines). Beyond `train.py` it adds
`load_last_checkpoint` (already MLX-aware, `training_utils.py:162`) and
`verify_embedding_grid` (`:285`, pure JSON). The MLX restore path reads
`last_model.safetensors` + `last_optimizer.safetensors` + `last_state.json`.

### 3.3 `glacierfno/rollout.py` — make it backend-aware

**The only shared module that is genuinely torch-only**, and the one that
"iterative rollout" depends on. Public API (`rollout.py`):

| function | line | role |
|---|---|---|
| `rollout_from_ic(model, u0, n_steps, normalizer, device, ...)` | 99 | grow a prefix from u₀ alone; the deployment path |
| `growing_prefix_rollout(model, events, normalizer, device, ...)` | 249 | rollout over a real trajectory's u₀ |
| `teacher_forced(model, events, normalizer, device, ...)` | 281 | diagnostic only — needs the true trajectory |
| `rollout_gap(pred_rollout, pred_teacher, truth, ...)` | 325 | the exposure-bias measurement |

The coupling is thin — it is numpy in, numpy out, with torch only around the
model call. Five sites:

```
:98,248,280  @torch.no_grad()                  -> no MLX equivalent needed
:205         torch.from_numpy(...).to(device)  -> mx.array(...)
:209,314     torch.as_tensor(tau)              -> mx.array(tau)
:233         torch.from_numpy(phys).to(device) -> mx.array(phys)
:235         torch.cat([prefix, nxt], dim=-1)  -> mx.concatenate([...], axis=-1)
:310         torch.from_numpy(...)             -> mx.array(...)
```

Add a `backend='torch'` parameter matching `run_inference`'s, and a small
`_to_backend` / `_to_numpy` pair, rather than forking the file. `device` stays in
the signature and is ignored for MLX, as elsewhere.

Preserve exactly, since they are documented traps:

- `rollout_from_ic(..., tau_min=, tau_index0=, perturb=)` — `tau_min` labels the
  model's τ embedding while `tau_index0` indexes the normaliser's per-τ factors.
  Omitting the latter on a mid-trajectory seed is silently 12–18 % off at τ
  indices 5–15.
- The `perturb` seam, which is where a source term will eventually be injected.
- `shifted_normalizer` (`norm_utils`) — already backend-neutral.

### 3.4 MLX Trainer: step the LR schedule

> Done (2026-12, branch fix-from-website): option 2, per epoch, with `neuralop_mlx.training.cosine_annealing` equal to torch's `CosineAnnealingLR`; `workflow_mlx/train.py` uses it. `mlx.optimizers.cosine_decay` counts updates, so option 1 as written (`cosine_decay(lr, steps)` with `steps` = epochs) would have zeroed the rate after that many batches.

`python/neuralop_mlx/training/trainer.py:59` accepts `scheduler` and never calls it —
it is threaded into `_train_one_epoch` (`:86,168`) and dropped. The torch
workflow runs `CosineAnnealingLR(optimizer, T_max=30)` (`train.py:335`), so an
MLX run at the same config would train at a constant LR and quietly converge
differently.

Two options; prefer the first:

1. **Schedule the learning rate, not the optimiser.** MLX's idiom is
   `optimizer = AdamW(learning_rate=mlx.optimizers.cosine_decay(lr, steps))`.
   Have `workflow_mlx/train.py` build that, and document that `scheduler` is not
   used on this backend.
2. Make `Trainer` call `scheduler.step()` per epoch when the object exposes it,
   for API parity with the torch Trainer.

Either way the current silent acceptance should go — accept and ignore is what
produced the `_fno` and projection-width bugs.

### 3.5 `workflow_mlx/evaluate.py`

Mirror `workflow_torch/evaluate.py` (410 lines). `run_inference` already handles
`backend='mlx'`, and `model_eval` metrics already default to numpy, so the work
is:

- **Checkpoint loading.** `evaluate.py:265` calls `load_torch_model(model,
  ckpt_path, device)` (`eval.py:222`). MLX needs a sibling that dispatches on the
  file: `.safetensors` → `mx.load` + `tree_unflatten` + `model.update`;
  `.pt`/`.pth` → the matching loader from `neuralop_mlx.weight_transfer`
  (`load_from_torch`, `load_causal_fno4d_from_torch`, `load_loglo_from_torch`).
  This is what makes a GPU-trained torch checkpoint evaluable on a Mac.
- The rollout block, once §3.3 lands.
- `compute_grid_coords` — already backend-neutral.

### 3.6 Fix the `_model` import collision

`workflow_torch/` and `workflow_mlx/` both contain a module named `_model`, and
the scripts do `from _model import build_model` after a `sys.path.insert`.
**Whichever directory was inserted last wins**, silently. This is not
hypothetical — `tests/test_workflow_model_mlx.py` loaded the *torch* factory until
it was switched to `importlib.util.spec_from_file_location`.

Pick one:
- rename to `_model_mlx.py` / `_model_torch.py`, or
- have every script load its factory by explicit path, as the test now does.

The second is safer, since it cannot be defeated by a stray `sys.path` entry.

### 3.7 Config

Add a `backend: mlx` key, matching the convention of the removed `train_generic/` (tag `fno4d-final`).
`workflow_torch/config.yaml` has no backend key at all — it is implicitly torch.
Everything else in it (`model_type`, `n_modes`, `hidden_channels`, `windowing`,
the `causal_fno4d:` and `loglo_tau_eta:` blocks) is backend-neutral and needs no
change.

One caveat to record in the config comments: the MLX `SpectralConvND` is
**dense-only**, so a config carrying `factorization: tucker` will raise rather
than be ignored. At production config a dense `LogLoTauEta` is ~17.5× the
parameters of a `rank=0.05` torch one (~150 MB weights + ~300 MB AdamW state), so
MLX runs should scale `hidden_channels` / `n_modes_spatial` down. Loading a
*trained* Tucker checkpoint is exact and unaffected.

---

## 4. Ordering

Each phase is independently useful and independently testable.

| Phase | Deliverable | Gate |
|---|---|---|
| 0 | §3.6 import collision; §3.7 `backend:` key | `test_workflow_model_mlx.py` still green; both factories importable in one process |
| 1 | §3.4 LR schedule | loss decreases over ≥3 epochs with a decaying LR; constant-LR run differs |
| 2 | `workflow_mlx/train.py` | one epoch on a small real HDF5 slice in each of the 4 windowing modes; `best_model.safetensors` written; `embedding_grid.json` matches the torch run's |
| 3 | `workflow_mlx/resume.py` | train 2 epochs, resume, confirm loss continues from the recorded value rather than restarting |
| 4 | §3.3 rollout backend | `rollout_from_ic` MLX vs torch on transferred weights, same seed, agree to ~1e-5 relative; `rollout_gap` reproduces |
| 5 | `workflow_mlx/evaluate.py` | full eval of a torch-trained checkpoint on MLX; metrics match the torch run within the tolerances `README_eval_metric.md` sets |

**Phase 4 is the one with a real correctness risk**, because rollout compounds a
per-step difference over many steps. Test it as a trajectory comparison, not a
single-step one: a 1e-6 per-step gap that grows is a different failure from a
1e-6 gap that stays put.

---

## 5. Cross-backend parity to assert

Beyond per-phase gates, these are the equivalences that make an MLX run
comparable with a torch run rather than merely functional:

1. **τ labelling.** `tau_grid_origin` agrees for all four windowing modes — already
   pinned by `tests/test_workflow_model_mlx.py::TestTauGridOrigin::test_agrees_with_the_torch_factory`.
2. **Collate output.** For the same event, seed and windowing config, the torch
   and MLX collates emit numerically identical `x`/`y`/`u0`/`tau` (one is
   `torch.from_numpy` of the other by construction — assert it, cheaply).
3. **Forward.** Already covered at ~5e-7 relative by
   `tests/test_compare_causal_loglo_torch_mlx.py`.
4. **One optimiser step.** Same initial weights and batch, torch AdamW vs MLX
   AdamW — expect agreement to ~1e-5, and investigate anything larger before
   trusting a training comparison.
5. **Rollout trajectory.** Phase 4 above.

Note that a *fresh* MLX model is not comparable with a *fresh* torch model for
the 4D types, because the MLX side is dense where torch is Tucker. Backend
comparisons must start from transferred weights, or be read as
architecture-plus-backend comparisons. `SpectralConvND(init_std="torch")` (the
default for all three 4D models) removes the *initialisation* difference but not
the factorisation one.

---

## 6. Deliberately out of scope

- **A factorized MLX `SpectralConvND`.** `tl.tucker_to_tensor` has no MLX
  equivalent and a factorized contraction is its own project. The dense path is
  exact for loading; only from-scratch parameter counts differ.
- **Distributed / multi-device.** MLX has no FSDP analogue and the torch workflow
  does not use one either.
- **`wandb`.** The MLX `Trainer` warns and ignores it.
- **`python/neuralop_mlx/models/fno.py` legacy checkpoints.** The projection-width fix
  (`3cb9d03`) changes fresh MLX `FNO`/`FNOTauEta` architecture; any MLX-native
  checkpoint trained before it needs
  `projection_channels=round(out_channels * projection_channel_ratio)`.
