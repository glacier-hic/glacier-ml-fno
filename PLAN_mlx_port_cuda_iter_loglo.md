# Port `causal_fno_4d.py` and `loglo_tau_eta.py` to `neuralop_mlx`

## Context

`neuraloperator-4d-2.0.0/neuralop/` (PyTorch/CUDA) carries three models that branch
`iterative_loglo` depends on, and `neuralop_mlx/` — the Apple-silicon backend used for
local training and evaluation — has none of them. Today `neuralop_mlx` stops at `FNO`
and `FNOTauEta`; every τ-safe architecture (`causal_fno4d`, `causal_fno4d_tau_eta`,
`loglo_tau_eta`) is torch-only, so no LOGLO or causal experiment can be run, resumed,
or evaluated on a Mac.

The models to port:

- **`CausalFNO4D`** — replaces the joint 4D spectral convolution with a 3D `SpectralConv`
  over (X, Y, Z) applied at each τ, plus a dilated **left-padded** `Conv1d` along τ.
  Causality is structural (left-only pad), not learned.
- **`CausalFNO4DTauEta`** — the above plus sinusoidal τ/η conditioning: 4 input channels
  and a per-block `TauBias`/`EtaBias` refresh.
- **`LogLoTauEta`** — the LOGLO trunk (arXiv:2504.04260). Three parallel spatial branches
  per block (global truncated-mode `SpectralConv`, local per-patch `SpectralConv` keeping
  every patch mode, and a high-frequency-residual recurrent state), with T as a **pure
  batch axis** by default (`causal=False` ⇒ Markovian).

Intended outcome: all three runnable on MLX for both **inference from trained torch
checkpoints** and **fresh training on Mac**, with parity tests at the tolerances
`PORTING_NOTES.md` §7 already sets (1e-3 through FFT chains, 1e-6 for purely real layers).

### Decisions taken (confirmed with the user)

| Decision | Choice |
|---|---|
| Port goal | Inference **and** training on Mac |
| SpectralConv factorization | **Dense only**; Tucker torch checkpoints densified at load |
| Models | All three |
| Integration | Parity tests, `weight_transfer.py` extension, MLX model factory |

### One consequence to state up front

Dense-only means a *freshly constructed* MLX model is far larger than its torch
counterpart. Measured at the production config (`hidden_channels=16`,
`n_modes_spatial=(32,32,16)`, `patch_size=(16,16,8)`, `n_layers=7`):

| | complex entries, 7 blocks | fp32 storage |
|---|---|---|
| torch Tucker `rank=0.05` | 1,071,077 | ~8.6 MB |
| MLX dense | 18,808,832 | **~150 MB** (plus ~300 MB AdamW state) |

That is **~17.5×**. It is exact and harmless when *loading* a trained torch checkpoint
(the densified tensor is mathematically identical), and it is a real cost only for fresh
MLX training at full production resolution. Mitigations, in order: train MLX runs at
reduced `hidden_channels`/`n_modes_spatial`, or add a factorized weight path later behind
a `factorization=` kwarg. This plan proceeds dense-only as decided and leaves that seam open.

---

## Verified constraints (measured in this session, conda env `fno_env_mlx`)

These were checked empirically rather than assumed, because each one silently corrupts
results if guessed wrong:

1. **`mx.fft` arg names** are `axes=` / `axis=` / `n=` / `s=`, not torch's `dim=`.
2. **MLX convs and pools are channels-last.** `nn.Conv1d` wants `(N, L, C)` with weight
   `(O, K, I)`; `nn.Conv3d` wants `(N, D, H, W, C)` with weight `(O, Kd, Kh, Kw, I)`;
   `nn.AvgPool3d` and `nn.Upsample` likewise. The whole `neuralop_mlx` package is
   **channels-first**, so every conv/pool needs a transpose on both sides.
3. **`mx.pad` widths are in axis order**, the reverse of torch's `F.pad` tuple. Getting
   this backwards makes the temporal conv *anti*-causal with no error. Verified parity:
   torch `Conv1d(dilation=4) ∘ F.pad((K-1)*d, 0)` vs MLX `Conv1d ∘ mx.pad([(0,0),(pad,0),(0,0)])`
   with weight permuted `(O,I,K) → (O,K,I)` → **max abs diff 6.0e-08**.
4. **`nn.Upsample(scale_factor, mode='linear', align_corners=False)` matches torch
   `F.interpolate(mode='trilinear', align_corners=False)`** on a 3-spatial-dim input →
   **max abs diff 6.0e-08**. `PORTING_NOTES.md` §3d ("no `mx.interpolate`") is stale;
   the HFP branch is not blocked.
5. **`mlx.nn.Module.parameters()` excludes attributes whose name starts with `_`.**
   Confirmed with a two-child module: `_hidden` is absent from `parameters()`, `visible`
   and a plain-`list` child are present. **This is a live bug in `neuralop_mlx/models/fno_tau_eta.py:105`**,
   where the trunk is stored as `self._fno` — so `FNOTauEta`'s entire FNO trunk is
   invisible to `parameters()`, `nn.value_and_grad`, `optimizer.update()` and
   `Trainer.checkpoint()`. Only the 4 τ/η projection matrices would ever train. New code
   must never use a leading underscore for a submodule.
6. `mlx.nn.Module` **does** have `.training` and `.train(bool)` — usable directly for the
   training-only HFP noise.
7. Boolean-mask indexing is unsupported in MLX (not needed here); `mx.pad` supports
   `constant`/`edge` only (constant is all we need).
8. **The existing `SpectralConvND` is already fit for purpose, including the Tucker path.**
   Torch `SpectralConv(3, 3, modes, factorization='tucker', rank≈0.2-0.3, implementation='factorized')`
   densified via `weight.to_tensor()` and loaded into the stock MLX `SpectralConvND`:

   | modes | grid | case | max abs diff |
   |---|---|---|---|
   | (8,8,7) | (16,16,8) | odd last mode | 6.0e-07 |
   | (16,16,8) | (16,16,8) | LOGLO local branch, **zero truncation** | 9.5e-07 |
   | (8,8,4) | (16,16,8) | truncated | 4.8e-07 |
   | (32,32,16) | (64,64,32) | production global branch | 1.1e-06 |

   All ~1e-06, three orders inside the 1e-3 bar. **No changes to
   `neuralop_mlx/layers/spectral_convolution.py` are needed for any of the three models** —
   the largest single piece of the port is already done and validated.
9. **`mx.checkpoint`** accepts a two-array argument list and a two-array tuple return, and
   gradients flow through it — so `use_checkpoint` can be implemented, not stubbed.
10. **Interpreters.** `/Users/du8478/FNO4d/.venv/bin/python` has MLX 0.32.1 but **no numpy
    and no torch** — it cannot run the package. The working env is
    `/opt/homebrew/Caskroom/miniconda/base/envs/fno_env_mlx/bin/python` (MLX 0.31.2,
    numpy 2.3.5, torch 2.11.0.dev). Use that one for everything.

---

## Phase 1 — Layer primitives

Each phase below is independently testable; do not start the next until its checks pass.

### 1a. `neuralop_mlx/layers/embeddings.py` (extend)

- Add **`to_tau_channel_layout(t)`**, mirroring `neuralop/layers/embeddings.py:427-442`:
  `(T,C) → (1,C,1,1,1,T)`; `(B,T,C) → (B,C,1,1,1,T)`; `ValueError` otherwise. The batched
  form is what a per-sample window start produces (Tier 2), and both `CausalFNO4DTauEta`
  and `LogLoTauEta` depend on it.
- Rewrite `TauBias.__call__` (currently `embeddings.py:107-115`, rank-2 only) to route
  through `to_tau_channel_layout`, so `(B,T,2)` works.
- Add the torch init both classes have and MLX omits: `proj.weight = mx.random.normal(shape) * 0.02`
  (torch `embeddings.py:459,482` uses `nn.init.normal_(std=0.02)`).
- Leave `EtaBias`'s `(Z,2)`-only contract as is — η never moves with the window.

Existing `FNOTauEta` passes `(T,2)`, so both changes are backward-compatible.

### 1b. `neuralop_mlx/layers/skip_connections.py` (extend)

Add a **`SoftGating(in_features, out_features=None, n_dim=2, bias=False)`** that is layout-exact
with torch `neuralop/layers/skip_connections.py:53-93`: `weight = mx.ones((1, C, *(1,)*n_dim))`,
`bias = mx.ones(...)` only when requested, forward `weight * x (+ bias)`. Do **not** reuse
`SoftGatingSkip`, whose `alpha` is `(C,)` — a distinct shape means a distinct state-dict key
layout, and `LogLoBlock` is regression-tested on `gate.bias is None`
(`neuralop/models/tests/test_loglo_tau_eta.py:337`). Keep `SoftGatingSkip` untouched for `FNO`.

### 1c. `neuralop_mlx/layers/causal_temporal.py` (new)

`CausalTemporalConv1d(channels, kernel_size, dilation)` — the one piece both causal models
share. Holds an `nn.Conv1d(C, C, K, dilation=d, padding=0, bias=True)` and applies, given
`(B, C, X, Y, Z, T)`:

```
y = x.transpose(0, 2, 3, 4, 5, 1).reshape(B*X*Y*Z, T, C)   # channels-last for MLX Conv1d
y = mx.pad(y, [(0, 0), ((K-1)*d, 0), (0, 0)])               # LEFT-ONLY, axis order
y = self.conv(y)                                            # length back to T
y = y.reshape(B, X, Y, Z, T, C).transpose(0, 5, 1, 2, 3, 4)
```

Expose `receptive_field = 1 + (K-1)*d`. This is the exact chain verified at 6e-08 above.

**Checks:** `pytest tests/test_layers_mlx.py` still green; new unit test asserting the
Conv1d chain matches torch with transferred weights at `< 1e-6`.

---

## Phase 2 — `neuralop_mlx/models/causal_fno_4d.py` (new)

Mirror `neuralop/models/causal_fno_4d.py` class for class. Reuse
`neuralop_mlx.layers.spectral_convolution.SpectralConvND` unchanged and
`make_tau_tensor`/`make_eta_tensor` already in `neuralop_mlx/models/fno_tau_eta.py:25-40`
(re-export them from this module too, since `loglo_tau_eta` imports them from here on the
torch side and mirroring that keeps the two trees legible).

- **`ChannelMLP6D(in_ch, out_ch, n_hidden=0)`** ≡ torch `_ChannelMLP` (`:99-116`):
  `n_hidden` × `[Linear(in,in), GELU]` then `Linear(in,out)`, applied as
  `x.transpose(0,2,3,4,5,1)` → stack → `.transpose(0,5,1,2,3,4)`.
- **`CausalTimeFNOBlock`** ≡ torch `:124-217`. `spatial_conv = SpectralConvND(C, C, list(n_modes_spatial))`;
  `spatial_skip` becomes an **`nn.Linear(C, C)` applied pointwise**, not an MLX `Conv3d` —
  a `Conv3d(k=1)` is mathematically the same map, and Linear avoids two 5D transposes per
  block and sidesteps the batch-shape kernel-selection instability that deviation D2
  (`PLAN_LogLo_CNO_deviations.md:86-108`) documents on the torch side. Weight transfer
  then maps `(O,I,1,1,1) → (O,I)` by squeezing, exactly as `_transfer_channel_mlp_weights`
  (`weight_transfer.py:253-271`) already does for Conv1d kernels.
  Temporal stage delegates to `CausalTemporalConv1d`.
- **`CausalFNO4D`** ≡ torch `:225-312`. Blocks in a plain Python list (MLX auto-traverses).
  `dilation_schedule` "double"/"constant" with the same `ValueError`. `temporal_receptive_field = 1 + Σ (K-1)·d`.
  `__call__(self, x, **kwargs)` — keep the `**kwargs` absorption; it is a real bug fix on
  the torch side (trainer calls `model(**sample)`).
- **`CausalFNO4DTauEta`** ≡ torch `:320-480`. **Store the trunk as `self.model`, never
  `self._model`** (constraint 5). Per-block `tau_biases` / `eta_biases` lists; τ/η grids
  resolved from stored `tau_min/dtau/eta_min/deta` with the same explicit `ValueError`s and
  the same `tau.shape[-1] != T` guard.
- **`verify_causality(model, shape, perturbation_step=None, tol=1e-6, verbose=True)`** —
  MLX transcription of torch `:516-572`; the empirical gate for the whole port.

**Checks:** forward shape round-trip; `verify_causality` true; prefix-truncation identity
`model(x)[..., :k+1] ≈ model(x[..., :k+1])` at `< 1e-5`; T-independence across
`t ∈ {1, 2, 5, T, 2T}`; RF equals `2**n_layers` for `L = 4..8`.

---

## Phase 3 — `neuralop_mlx/models/loglo_tau_eta.py` (new)

Mirror `neuralop/models/loglo_tau_eta.py`. All helpers become module-level functions or
non-underscored classes (underscored *functions* are fine; only *attribute* names matter
for `parameters()`).

- `eta_band_limit(n_modes)` ≡ `:111-132` — pure integer arithmetic, port verbatim.
- `fold_t` / `unfold_t` ≡ `:135-144`, using `mx.reshape`/`transpose` (MLX reshape copies as
  needed, so the torch `.view` vs `.reshape` distinction disappears).
- `Pointwise(in, out)` ≡ `_Pointwise` `:147-166` — `nn.Linear` on `(N,C,X,Y,Z)` via
  transpose. Must stay Linear (deviation D2).
- `ChannelMLPRes(channels, expansion=1)` ≡ `_ChannelMLP` `:169-185` — `Pointwise → GELU → Pointwise`, residual.
- **`HFPExtractor3D(pool=4)`** ≡ `:188-217`. Transpose to channels-last, `nn.AvgPool3d(pool, pool)`,
  `nn.Upsample(scale_factor=pool, mode='linear', align_corners=False)`, transpose back,
  return `x - smooth`. Keep the `min(X,Y,Z) < pool` `ValueError`. Because `Upsample` takes a
  *scale factor* and not a target size, **require `X % pool == Y % pool == Z % pool == 0`**
  and raise a named error otherwise; the torch version silently floors the pool and then
  interpolates back to an arbitrary size, which is a shape the production grid never uses.
  Verified numerically identical to torch at 6e-08 (constraint 4).
- `split_patches` / `merge_patches` ≡ `:220-239` — the same 8D transpose chain, dropping the
  `.contiguous()` calls.
- **`LogLoBlock`** ≡ `:247-300`: global branch (`SpectralConvND` + `Pointwise` skip + GELU +
  `ChannelMLPRes` + `SoftGating(C, n_dim=3, bias=False)`), local branch (same on patches),
  `hfp_mlp(z_prime)`, summed; GELU unless last layer; returns `(z_new, y_hfp)`.
- **`LogLoTauEta`** ≡ `:308-630`, same kwargs in the same order, same guards:
  `local_branch='cno'` → `NotImplementedError`; `n_modes_local` defaults to `patch_size`
  (**not** halved — `SpectralConvND` halves the last axis itself, `spectral_convolution.py:92`);
  `_check_grid` divisibility guard naming the axis; `_resolve_grid`; `_coord_channels` with
  `use_delta_tau` adding 2 channels (`torch.diff(tau, prepend=tau[...,:1])` becomes
  `mx.concatenate([tau[...,:1], tau], -1)` differenced by slicing); the **shared** lift
  applied to both the physical and HF streams; outer residual `z = z + z_new`; optional
  `_temporal` via `CausalTemporalConv1d`; per-block τ/η refresh in the unfolded layout.
- **`hfp_noise_alpha`**: gate on `self.training` (constraint 6), reduce mean/std over axes
  `(1,2,3,4)` of the *unfolded* `(B,C,X,Y,Z,T)` — explicitly **not** over T, which is the
  fix the torch comment at `:599-601` records.
- **`use_checkpoint`**: wire to `mx.checkpoint`, wrapping a closure that takes
  `(z, z_prime)` and captures the `apply_activation` bool. Verified in this session that
  `mx.checkpoint` accepts a two-array argument list and a two-array tuple return and that
  gradients flow through it, so this is a real implementation, not a stub.

**Checks:** τ-slice independence `atol=1e-5` for every k (the Markovian gate);
perturbing slice 2 changes only slice 2; `temporal_receptive_field == 1` and
`temporal_convs is None` when `causal=False`; causal param delta exactly
`n_layers*(C*C*K + C)`; `SoftGating.bias is None`; local branch stores `(Px, Py, Pz//2+1)`
modes; HFP removes a constant field (`< 1e-5`) and preserves a high-frequency one (`> 0.1`);
divisibility guard names the axis; `use_delta_tau` changes the lift width.

---

## Phase 4 — Weight transfer

Extend `neuralop_mlx/weight_transfer.py`. Keep `load_from_torch` working for `FNO`; add
model-specific entry points and dispatch on the target type.

Reuse **`_get_complex_weight`** (`:179-250`) unchanged — it already handles the
`weight.core` + `weight.factors.factor_N` Tucker path via `tensorly.tucker_to_tensor`,
which is precisely what the dense-only decision needs. Reuse `_find_weight` (`:171`) and
`_transfer_channel_mlp_weights` (`:253`).

Key map to implement:

| torch state-dict key | MLX attribute | transform |
|---|---|---|
| `blocks.{i}.spatial_conv.weight.{core,factors.factor_N}` | `blocks[i].spatial_conv.weight_r/_i` | Tucker → dense → split real/imag |
| `blocks.{i}.spatial_conv.bias` `(C,1,1,1)` | `blocks[i].spatial_conv.bias` `(1,C,1,1,1)` | reshape |
| `blocks.{i}.spatial_skip.{weight,bias}` `(O,I,1,1,1)` | `blocks[i].spatial_skip.{weight,bias}` `(O,I)` | squeeze trailing singleton dims |
| `blocks.{i}.temporal_conv.weight` `(O,I,K)` | `blocks[i].temporal.conv.weight` `(O,K,I)` | **transpose (0,2,1)** |
| `lift.mlp.{n}.{weight,bias}`, `proj.mlp.{n}.*` | `lift.layers[n]`, `proj.layers[n]` | direct |
| `tau_biases.{i}.proj.weight`, `eta_biases.{i}.proj.weight` | same | direct |
| LOGLO `blocks.{i}.{global,local}_conv.weight.*` | `weight_r`/`weight_i` | Tucker → dense |
| LOGLO `blocks.{i}.{global,local}_gate.weight` `(1,C,1,1,1)` | same shape | direct (this is why Phase 1b keeps the torch layout) |
| LOGLO `blocks.{i}.{global,local}_skip.lin.*`, `*_mlp.net.{0,2}.lin.*`, `hfp_mlp.*` | matching `Pointwise.lin` | direct |

The temporal-conv transpose is the **only** genuine layout permute in the file; everything
else is a squeeze or a reshape, consistent with the channels-first convention.

Harden while here: the current helpers skip silently when a key is missing
(`if w is not None`), so an architecture mismatch transfers partially with no error. The new
paths should collect unmatched keys and raise with the list.

**Checks:** live-model transfer then forward parity `< 1e-3` for all three models at 2–3
configs each; per-weight equality `< 1e-6`; a Tucker-source checkpoint round-trip; gradient
flow after transfer.

---

## Phase 5 — Training integration

1. **Fix `neuralop_mlx/models/fno_tau_eta.py:105`**: rename `self._fno` → `self.fno` (update
   the four references in `__call__` at `:170-182` and anything in `neuralop_mlx_cpp/tools/export_weights.py`
   that reaches for it). Without this, `FNOTauEta` cannot train at all, and the new models
   would inherit the same pattern if copied.
2. **`neuralop_mlx/training/trainer.py`**: `_train_step`'s closure
   (`forward(model, batch_x, batch_y)`) passes a single input, so `tau`/`eta` cannot reach
   the model. Least invasive change: let `_prepare_batch` keep any extra keys and have the
   forward closure call `model(batch_x, **extra)`, mirroring what the torch `Trainer` does
   with `model(**sample)`. Default behaviour for a batch with only `x`/`y` is unchanged.
3. **`workflow_mlx/_model.py`** (new) — mirror `workflow_torch/_model.py`:
   `build_model(model_type, *, n_modes, hidden_channels, sample_x_shape=None, grid_params=None,
   causal_cfg=None, loglo_cfg=None, model_dir=None, save_embedding=False, log=print,
   windowing_mode='trajectory')` over `{'fno', 'fno_tau_eta', 'causal_fno4d',
   'causal_fno4d_tau_eta', 'loglo_tau_eta'}`, dropping the `device=` argument (MLX has
   unified memory). Port `tau_grid_origin` verbatim — the trajectory/autoregressive τ-labelling
   convention (`workflow_torch/_model.py:44-59`) must not diverge between backends — and
   `_warn_causal_window` (`:62-92`). Keep `n_modes_spatial = tuple(n_modes[:3])` with the
   D1 rationale, and log `eta_band_limit` next to the 4D equivalent.
4. **Exports**: add the three models to `neuralop_mlx/models/__init__.py` and
   `neuralop_mlx/__init__.py` (also add the currently-missing `FNOTauEta` to the top-level
   `__all__`).

---

## Phase 6 — Tests and docs

New files under `/Users/du8478/FNO4d/tests/`, mirroring the torch-side specs
(`neuraloperator-4d-2.0.0/neuralop/models/tests/test_causal_fno_4d.py`, 177 lines, and
`test_loglo_tau_eta.py`, 457 lines — these are the behaviour contract, not just examples):

- `tests/test_causal_fno_4d_mlx.py` — MLX-only: shape, no-NaN, gradient flow via
  `nn.value_and_grad`, `verify_causality`, prefix truncation `< 1e-5`, T-independence,
  grid handling and `ValueError`s, RF for L=4..8.
- `tests/test_loglo_tau_eta_mlx.py` — MLX-only: the Markovian gate (`atol=1e-5`), η band,
  patch modes, causal param delta, `SoftGating` bias absent, HFP behaviour, guards.
- `tests/test_compare_causal_loglo_torch_mlx.py` — cross-backend: build matched torch/MLX
  pairs, transfer, compare forward at `< 1e-3` and per-weight at `< 1e-6`. Follow
  `tests/test_weight_transfer.py`'s structure, **not** `tests/test_compare_torch_mlx.py`'s —
  the latter swallows real failures with `pytest.skip` (`:208, :226, :246`) and carries a
  stale hardcoded path `/Users/du8478/FNO2Mlx/...` (`:90, :171`). Fix that stale path in
  `tests/test_weight_transfer.py:32` and `tests/test_compare_torch_mlx.py:90,171` while here.

Docs: add the three models to the `README_mlx.md` supported table, and update
`PORTING_NOTES.md` §1 (stale: it predates `FNOTauEta`, `CombinedTemporalLoss`, and TFNO
inference) plus §3d (stale: `nn.Upsample` exists and matches torch trilinear).

---

## Verification

All commands with the conda interpreter, from `/Users/du8478/FNO4d`:

```bash
PY=/opt/homebrew/Caskroom/miniconda/base/envs/fno_env_mlx/bin/python

# per phase
$PY -m pytest tests/test_layers_mlx.py -v                        # Phase 1
$PY -m pytest tests/test_causal_fno_4d_mlx.py -v                 # Phase 2
$PY -m pytest tests/test_loglo_tau_eta_mlx.py -v                 # Phase 3
$PY -m pytest tests/test_compare_causal_loglo_torch_mlx.py -v    # Phase 4
$PY -m pytest tests/test_weight_transfer.py tests/test_training_mlx.py -v   # Phase 5

# no regression in the existing suite
$PY -m pytest tests/ -v

# the torch-side contract still holds (nothing in neuralop/ should change)
cd neuraloperator-4d-2.0.0 && $PY -m pytest neuralop/models/tests/test_causal_fno_4d.py \
    neuralop/models/tests/test_loglo_tau_eta.py -v
```

End-to-end, after Phase 5: build each model through `workflow_mlx/_model.py`, run one
training step with `neuralop_mlx.Trainer` on random data, confirm the loss changes and that
`Trainer.checkpoint()` writes a safetensors file whose key count matches the model's
parameter count (this is what would have caught the `_fno` bug).

## Risks

1. **The `_`-prefix parameter-visibility trap** (constraint 5) is silent — nothing errors,
   the model simply never trains. The checkpoint-key-count assertion above is the guard.
2. **`mx.pad` axis ordering** for the causal pad. An anti-causal model still trains and still
   produces plausible loss curves; only `verify_causality` catches it.
3. **Dense parameter blow-up** (see Context) — expect ~150 MB of weights plus ~300 MB of
   AdamW state at the production config; scale `hidden_channels`/`n_modes_spatial` down for
   MLX training runs until a factorized path exists.
4. **SpectralConv bias init differs**: torch uses `init_std * randn`
   (`neuralop/layers/spectral_convolution.py:377-379`), MLX uses `mx.zeros`
   (`neuralop_mlx/layers/spectral_convolution.py:104`). Irrelevant for transferred weights,
   a real difference for fresh-init comparisons. Leave as is, but note it in the test
   docstrings so a future fresh-init mismatch is not chased as a bug.