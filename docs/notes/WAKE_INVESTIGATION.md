<!-- The running record of the source -> wake work, carried over from the local FNO4d
     checkout (FNO4d/WAKE_INVESTIGATION.md) on 2026-12-18. File and script names in it are
     FNO4d's: train_torch/train_causal_wake_windowed.py is now workflow_wake/train.py,
     wake_window.py is glacierfno.wake.window, build_windowed_wake_cache.py is
     workflow_wake/build_cache.py, generate_randdir_wake_bank.py is workflow_wake/generate_bank.py,
     eval_model/look_at_windowed_causal_wake_predictions.py is workflow_wake/eval_onset.py,
     eval_wake_velocity.py is eval_velocity.py and plot_wake_model_performance.py is
     plot_performance.py. The guide is docs/README_wake.md. -->

# Jet-wake FNO investigation (GLACIER FastHydro wake bank)

Running record of the effort to train an FNO that predicts the jet-induced
wake from the jet's source term. Newest status first; history and dead ends
below. Supersedes the old `HANDOFF_STATUS.md`.

## Current status (2026-12-17)

**Best model:** the padded recipe below **plus the background evolution as
input** (`bg_input`, `config_bank_causal_wake_windowed_h32_taupad25_norm_bg_ep60.yaml`):
val MSE 0.017 (vs 0.032), corr τ ≥ 1.2 0.973, τ > 2.2 pred/true 0.97, velocity
rel L2 0.21 (vs 0.31); two seeds agree. See "Background evolution as input".

**Previous best (no bg):** full 500-event bank, window + h32 + normalized + **τ padding
0.25**, 60 epochs (`config_bank_causal_wake_windowed_h32_taupad25_norm_ep60.yaml`).
On 92 unseen val events: corr τ ≥ 1.2 0.959, onset pred/true 0.97, τ > 2.2
pred/true 0.95, no late-frame collapse. Confirmed by a second seed and a
modes-only control (the fix is the τ padding). Details in the bank and τ padding
sections below. The pilot-scale summary that follows is kept for history.

### Pilot-scale status (2026-12-14)

**Working recipe:** causal masking + plain MSE + **per-channel RMS
normalization**. The droplet-centered window at h32 is the practical default
(same accuracy as the full grid, ~6x less memory, ≥3x faster -- see the
controls below). Two seeds give near-identical results:

| Metric (8 held-out pilot events) | Full-grid baseline (unnormalized) | **Window + h32 + normalized** (seed 0 / seed 1) |
|---|---|---|
| Pred wake before onset (τ < 1.1 fm/c) | 0.0002 | **0.00001 / 0.00002** |
| Pred/true RMS, onset window τ 1.2–2.2 fm/c | ~0.25 | **0.92 / 0.84** |
| Pred/true RMS, τ > 2.2 fm/c | ~0.25, jagged | **0.94 / 0.93** |
| Spatial correlation pred vs true, τ ≥ 1.2 | n/a | **0.88 / 0.89** |
| Peak pred RMS at τ = 3.6 (true 0.0119) | 0.0044 | **0.0098 / 0.0099** |

- Config: `train_torch/config_pilot_causal_wake_windowed_h32_norm_s0.yaml` (and `_s1`)
- Checkpoints: `train_torch/checkpoints_pilot_causal_wake_windowed_h32_norm_s{0,1}/`
- Plots: `eval_model/out_pilot_causal_wake_windowed_h32_norm_s{0,1}/`

Remaining weaknesses: peak still ~10% low; the trailing negative lobe behind
the jet is under-predicted; late-τ (≈6.5 fm/c) amplitude is weak in some
events; clear overfitting (train MSE ≈ 0.01 vs val ≈ 0.05–0.18 in normalized
units; val is noisy since each of the 8 events gets one random cutoff).

### Normalized controls: normalization was the whole fix

The earlier "window helps" and "padding hurts" conclusions both came from runs
stuck on the near-zero plateau, so they were redone with normalization (all
seed 0, no positional embedding, same 8 val events):

| Run | Pred/true, onset τ 1.2–2.2 | Pred/true, τ > 2.2 | Corr τ ≥ 1.2 | Corr, onset | Frame jitter | Peak GPU mem | Train time |
|---|---|---|---|---|---|---|---|
| Full grid, h16 (`fullgrid_norm`) | 0.87 | 0.95 | 0.870 | 0.82 | 0.00066 | 18.8 GB | 58 min |
| Window, h16 (`windowed_norm`) | 0.85 | 0.97 | 0.862 | 0.82 | 0.00059 | 3.0 GB | 19 min* |
| Window, h32 (`windowed_h32_norm_s0`) | 0.92 | 0.94 | 0.881 | 0.81 | 0.00069 | 7.0 GB | 19 min |
| Window, h32 (`windowed_h32_norm_s1`) | 0.84 | 0.93 | 0.888 | 0.84 | 0.00067 | 7.0 GB | 19 min |
| Window, h32, τ pad 0.25 (`windowed_h32_taupad25_norm`) | 0.94 | 1.04 | 0.892 | 0.82 | 0.00051 | 10.0 GB | 36 min* |

\* shared GPU 1 with each other for part of the run, so times are inflated.

- **Window vs full grid: no accuracy difference.** At h16, full grid and
  window agree to within seed-to-seed spread on every metric. The window's
  value is cost: ~6x less GPU memory and ≥3x faster, which is what makes h32
  (and the 500-event bank) practical on 24 GB cards. h32 on the full grid
  would need ~40 GB.
- **Width: barely matters once normalized.** h16 → h32 on the window moves
  correlation 0.862 → 0.881/0.888, small next to the normalization jump.
- **τ padding 0.25: small, not yet distinguishable from noise.** Smoothest
  curve (jitter 0.00051 vs 0.00067) and best late-τ amplitude (pred/true 1.04,
  slight overshoot), corr 0.892 vs 0.881/0.888. But the two unpadded seeds
  already differ by 0.07 in onset pred/true, padding adds params (136M vs
  94M), and pre-onset leakage is a bit higher (0.00005 vs 0.00001–0.00002,
  still tiny). Would need multiple padded seeds to claim it.
- The earlier late-onset problem is gone in every normalized run; it was the
  plateau, not FFT wraparound.

### Full 500-event bank

Same recipe (window, h32, normalized, seed 0, lr 8e-3) on the whole bank,
read from a prebuilt window cache. Held out: the 8 pilot val events (global
32–39, so pilot-val numbers compare directly) + the last 92 events = 100 val,
400 train. One epoch = 400 steps (~84 s on one 3090), so two lengths run in
parallel:

| Run | Epochs | Total steps (pilot = 4,800) | Result |
|---|---|---|---|
| `config_bank_causal_wake_windowed_h32_norm_ep60.yaml` | 60 | 24,000 | done, 88 min, 7.0 GB peak (below) |
| `config_bank_causal_wake_windowed_h32_norm_ep150.yaml` | 150 | 60,000 | done, 214 min, 7.0 GB peak (below) |

Normalization scales recomputed on the 400 train events are within a few %
of the pilot's; zero-prediction train MSE is 0.3348 (pilot 0.3156).

**ep60 results:**

| Metric | Pilot s0 / s1 (8 pilot val) | **Bank ep60, 8 pilot val** | **Bank ep60, 92 new val** |
|---|---|---|---|
| Pred wake before onset | 0.00001 / 0.00002 | 0.00001 | 0.00001 |
| Pred/true, onset τ 1.2–2.2 | 0.92 / 0.84 | **0.98** | **0.96** |
| Pred/true, τ > 2.2 | 0.94 / 0.93 | 0.93 | 0.90 |
| Corr τ ≥ 1.2 | 0.881 / 0.888 | **0.925** | **0.946** |
| Corr, onset | 0.81 / 0.84 | **0.935** | **0.966** |
| Frame jitter | 0.00069 / 0.00067 | 0.00061 | 0.00024 (avg over 92) |
| Peak pred at τ = 3.6 | 0.0098 / 0.0099 (true 0.0119) | 0.0103 (true 0.0119) | 0.0094 (true 0.0101) |

- **More data helped, mostly in shape.** Correlation rose from 0.88 to
  0.93 on the same 8 events and is 0.95 on the 92 unseen ones; onset
  amplitude is now ~0.97 of true. So the pilot's correlation ceiling was
  data, not architecture.
- **Overfitting gap mostly closed:** final train MSE ≈ 0.026 vs val ≈
  0.037–0.05 (normalized), compared with ≈ 0.01 vs 0.05–0.18 in the pilot.
  Val was still falling at epoch 60 (0.20 → 0.037), so the model is
  undertrained rather than overfit; that is what ep150 tests.
- **Still ~10% low late:** τ > 2.2 pred/true 0.90–0.93 and the peak is
  low, unchanged from the pilot. More data did not fix amplitude; the
  model is slightly conservative in magnitude.
- Full-info ratio 0.336 (untrustworthy metric, recorded only for
  continuity); 99.8% of |wake| falls inside the window on the 100 val events.

**ep150 vs ep60** (92 new val events): onset pred/true 0.961 / 0.961, τ > 2.2
pred/true **0.934** / 0.898, corr τ ≥ 1.2 0.948 / 0.946, corr onset 0.971 /
0.966. On the 8 pilot val events the two are identical to within 0.003.

- **Training longer only helped the late frames.** Shape and onset did not
  move; the τ > 2.2 gain comes almost entirely from τ ≈ 5.5–6.4.
- **Train/val gap reopened:** final train MSE 0.011 vs val 0.040–0.053
  (ep60: 0.026 vs 0.037). Val MSE is noisy (one random cutoff per event)
  and did not improve after ~epoch 60, so ep150 is overfitting in MSE
  terms even though the onset metrics are equal or slightly better.
- **Last-frames collapse.** Averaged over the 100 val events, the
  prediction tracks the truth to τ ≈ 5.5 and then drops sharply:

  | τ (fm/c) | 5.9 | 6.1 | 6.2 | 6.3 | 6.4 | 6.5 |
  |---|---|---|---|---|---|---|
  | ep60 pred/true | 0.92 | 0.88 | 0.81 | 0.72 | 0.57 | 0.44 |
  | ep150 pred/true | 0.96 | 0.96 | 0.93 | 0.89 | 0.78 | 0.59 |
  | Corr (both) | 0.93 | 0.92 | 0.91 | 0.88 | 0.82 | ~0.70 |

  The snapshots show it too (ep60 val event 0 at τ = 6.5: a strong true
  blob at x ≈ 5 fm is nearly absent in the prediction). This is most of
  what the "~10% low late" summary numbers were averaging over. Leading
  hypothesis, untested: τ edge effect, since the FFT treats τ as periodic
  and the last frames wrap onto the wake-free first frames. The pilot τ-pad
  0.25 run had the best late amplitude (1.04), which fits.

### τ padding on the full bank: fixes the last-frames collapse

`config_bank_causal_wake_windowed_h32_taupad25_norm_ep60.yaml` = bank ep60 +
τ zero-padding 0.25 per side + τ modes 16 → 24. 126 min, 10.0 GB peak.

Pred/true / corr per late frame (100 val):

| τ (fm/c) | 5.9 | 6.1 | 6.2 | 6.3 | 6.4 | 6.5 |
|---|---|---|---|---|---|---|
| ep60, unpadded | 0.92 / 0.93 | 0.88 / 0.92 | 0.81 / 0.91 | 0.72 / 0.88 | 0.57 / 0.82 | 0.44 / 0.71 |
| ep150, unpadded | 0.96 / 0.93 | 0.96 / 0.92 | 0.93 / 0.91 | 0.89 / 0.88 | 0.78 / 0.82 | 0.59 / 0.68 |
| **ep60, τ pad 0.25** | **0.97 / 0.95** | **0.98 / 0.94** | **0.98 / 0.93** | **0.99 / 0.93** | **0.99 / 0.93** | **0.99 / 0.92** |

Summary metrics, 92 new val events (ep60 / ep150 / **padded**): onset
pred/true 0.961 / 0.961 / **0.968**; τ > 2.2 pred/true 0.898 / 0.934 /
**0.951**; corr τ ≥ 1.2 0.946 / 0.948 / **0.959**; corr onset 0.966 / 0.971 /
**0.974**; jitter 0.00024 / 0.00023 / **0.00018**. Pre-onset leakage unchanged
(0.00001). Final train / val MSE 0.015 / 0.032 (best val of any bank run).

- **The collapse was a τ edge effect.** With padding the prediction holds at
  0.97–0.99 of the truth through the last frame, and correlation stays ≥ 0.92.
  Better on every summary metric too, so this is the new working recipe.

**Controls (2026-12-15) -- the fix is the padding, and it reproduces:**

| τ (fm/c), pred/true / corr | 5.9 | 6.1 | 6.2 | 6.3 | 6.4 | 6.5 |
|---|---|---|---|---|---|---|
| τ modes 24, **no** padding (`taumodes24`) | 0.97 / 0.93 | 0.97 / 0.92 | 0.95 / 0.90 | 0.90 / 0.88 | 0.77 / 0.82 | 0.57 / 0.66 |
| τ pad 0.25, seed 0 | 0.97 / 0.95 | 0.98 / 0.94 | 0.98 / 0.93 | 0.99 / 0.93 | 0.99 / 0.93 | 0.99 / 0.92 |
| τ pad 0.25, seed 1 (`_s1`) | 0.97 / 0.94 | 0.97 / 0.94 | 0.96 / 0.93 | 0.97 / 0.93 | 1.00 / 0.93 | 1.06 / 0.92 |

92 new val events, summary (taumodes24 / pad s0 / pad s1): corr τ ≥ 1.2
0.947 / 0.959 / 0.956; τ > 2.2 pred/true 0.934 / 0.951 / 0.945; onset
pred/true 0.957 / 0.968 / 0.956; jitter 0.00023 / 0.00018 / 0.00018.

- **Modes alone don't fix it.** Without padding, 24 τ modes still collapse
  over the last ~0.3 fm/c (0.57 at τ = 6.5, corr 0.66), essentially the same
  as training the unpadded model 150 epochs. Correlation is at the unpadded
  level (0.947). The extra modes buy a little late amplitude, nothing more.
- **Padding reproduces across seeds.** Seed 1 holds 0.96–1.06 through the last
  frame with corr ≥ 0.92, and its summary metrics are within ~0.01 of seed 0
  (corr 0.956 vs 0.959). Seed spread on the bank is much smaller than on
  the 40-event pilot (0.07 in onset pred/true there).
- Cost: padded 126 min / 10.0 GB, taumodes24 100 min / 8.0 GB, unpadded
  88 min / 7.0 GB per 60 epochs.

### Velocity-wake evaluation (2026-12-17)

`eval_model/eval_wake_velocity.py --config <cfg> [--config <older cfg> ...]`
scores the three flow channels (Δv = v_jet − v_bg), which the onset check
never looked at. Components are taken in each event's **jet frame** (jet φ from
`shower/initiators` via the cache's `event_file`/`event_index`): Δv∥ along the
jet's transverse direction, Δv⊥ transverse and perpendicular to it, Δv_z
longitudinal, so the numbers mean the same thing on the random-direction bank.
Also: vector correlation of the 3-vector field, relative L2 error, |Δv|²-weighted
flow direction error (cells with |Δv| > 5% of max), peak |Δv|, integrated Δv∥.
Scored inside the droplet window; Δv is exactly zero outside the medium
(ε_bg > 0.3 GeV/fm³ wherever |Δv| > 0) and the window holds ≥ 99.4% of |Δv|
on this bank (95.7–99.8% per channel with 40×40 on the random-direction bank).
Outputs in `eval_model/velocity_<run>/` (V1 components, V2 vector metrics,
V3 per event, V4 flow-arrow snapshot; metrics cached in `velocity_metrics.npz`).
Supports `val_cache_file` runs (not yet exercised).

Results, 100 val events, τ ≥ 2 fm/c (padded ep60 / unpadded ep60):

| Metric | τ pad 0.25 | no padding |
|---|---|---|
| RMS pred/true Δv∥ / Δv⊥ / Δv_z | 0.948 / 0.923 / 0.907 | 0.890 / 0.858 / 0.846 |
| Spatial corr Δv∥ / Δv⊥ / Δv_z (median) | 0.979 / 0.943 / 0.948 | 0.975 / 0.939 / 0.929 |
| Vector correlation (median) | **0.969** | 0.964 |
| Relative L2 error (median) | 0.31 | 0.34 |
| Flow direction error (median) | **7.8°** | 8.3° |
| Peak \|Δv\| pred/true | 0.945 | 0.909 |
| Integrated Δv∥ pred/true | 0.958 | 0.867 |

- The flow field is well predicted: vector correlation ~0.97 and direction
  error ~8° from τ ≈ 2.5 to the last frame; per event, vector correlation is
  0.90–0.98 (median 0.965).
- **Amplitude is the weak point, and worse for the secondary components.**
  Δv∥ is 5% low, Δv⊥ 8%, Δv_z 9%, and Δv_z sags to ~0.8 over τ 5.5–6.5 even
  with τ padding (energy density does not). Padding fixed the collapse in
  every component, but not this slow late decline of Δv_z.
- Per-event integrated Δv∥ ratio is broad (0.55–1.45) because forward and
  backward flow partly cancel in the sum; the aggregate (0.958) is the
  meaningful number.

### Background evolution as input: clear improvement (2026-12-17)

Until now the model saw only the source S; it never saw the medium the jet
moves through, even though each event has its own MC-Glauber background.
`bg_input: true` adds the background evolution `arr_bg` (ε, vx, vy, vz) cropped
to the same droplet window as 4 more input channels (8 in total):
per-channel RMS-normalized like S (scales saved as `bg_scale`) and **zeroed
after the causal cutoff like S**, since a live surrogate stepping through τ only
has the background up to the current time.

- Cache: `build_windowed_wake_cache.py --with-bg` →
  `/data/glacier_wake_bank_windowed/wake_bank_pt20_win40x32x16_tau60_bg.h5`
  (adds dataset `bg`; S/wake/origins checked identical to the existing cache).
- Runs (input-only change from the padded best, same data/split/recipe):
  `config_bank_causal_wake_windowed_h32_taupad25_norm_bg_ep60.yaml` (seed 0)
  and `_s1`; compare against the padded seeds 0/1 (seed spread ≈ 0.01).
- All three eval scripts (onset check, performance plots, velocity eval)
  build the 8-channel input when the config has `bg_input`.
- Caveat: the background shows where the fireball centre is relative to the
  window, and the window is centred on the whole event's droplets, so it
  indirectly encodes the jet's eventual path length (same kind of leak that
  ruled out positional embeddings). It should matter little since the wake at
  τ depends only on deposits up to τ, but check early-τ metrics for a
  suspicious jump.
- Prior expectation was a small effect on this bank (every jet starts at the
  centre of similar central events); the effect turned out to be large.

**Results** (100 val events, same split; padded = current best without bg):

| run | val MSE | onset pred/true | τ>2.2 pred/true | corr ≥ 1.2 | corr onset |
|---|---|---|---|---|---|
| padded s0 | 0.0318 | 0.967 | 0.952 | 0.959 | 0.971 |
| padded s1 | 0.0334 | 0.955 | 0.949 | 0.955 | 0.967 |
| **+ background s0** | **0.0167** | 0.934 | 0.973 | 0.973 | 0.976 |
| **+ background s1** | **0.0175** | 0.947 | 0.967 | 0.972 | 0.975 |

pred/true by τ (seed 0 / seed 1):

| τ | 1.2 | 1.5 | 1.8 | 2.2 | 3 | 4 | 5 | 6 | 6.5 |
|---|---|---|---|---|---|---|---|---|---|
| padded | .88/.92 | 1.00/.98 | .99/.96 | .96/.94 | .94/.94 | .95/.94 | .95/.94 | .98/.98 | .99/1.06 |
| + bg | .88/.89 | .93/.95 | .94/.96 | .95/.96 | .95/.95 | .97/.96 | .98/.97 | 1.00/1.00 | 1.03/1.02 |

Velocity (τ ≥ 2, `velocity_bank_causal_wake_windowed_h32_taupad25_norm_bg_ep60/`):

| run | RMS p/t ∥ / ⊥ / z | corr ∥ / ⊥ / z | vec corr | rel L2 | dir err | ∫Δv∥ p/t |
|---|---|---|---|---|---|---|
| padded | 0.948 / 0.923 / 0.907 | 0.979 / 0.943 / 0.948 | 0.969 | 0.311 | 7.8° | 0.958 |
| + bg | 0.966 / 0.935 / 0.897 | 0.987 / 0.970 / 0.959 | 0.982 | 0.205 | 5.8° | 0.971 |

- Val MSE halves (both seeds), shape correlation rises 0.957 → 0.973,
  mid/late amplitude rises ~0.02–0.03, velocity rel L2 0.31 → 0.21.
- Seed spread (≈ 0.01) is far below the gains, so this is real.
- **No sign of the window-position leak:** the early-τ onset amplitude is
  slightly *lower* with bg (0.93–0.95 vs 0.96–0.97, mostly τ 1.5–1.8), not a
  suspicious jump. That small onset dip is the only regression.
- Δv_z RMS still sags (0.90); bg does not fix it.
- Recommendation: use `bg_input` from now on, including the random-direction
  bank (build its caches with `--with-bg`).

### Event topology: one jet per event, always along +x

Checked 2026-12-15 over all 500 events (`shower/initiators`, `source/droplets`):

- **Every event is the same initiator:** one 20 GeV gluon, p = (20, 0, 0) GeV,
  starting near the grid center (first droplet at x 0–3.4, |y| < 1, |η| < 0.8 fm).
  So there are **no multi-jet events**, and the model has only ever seen
  jets moving in +x. The FNO is not rotation-equivariant, so a jet in another
  direction (or a dijet) is out of distribution until tested.
- **Multi-lobe deposition is common** but mostly along the same path:
  clustering the droplets in xy (single linkage, 1.5 fm, lobes with > 15% of E)
  gives 1 lobe in 191 events, 2 in 228 and 3+ in 81; the median gap between
  the two largest lobes is 3.7 fm. Transverse spread is small (95% of events
  have all droplets within |y| < 2.4 fm).
- **The model handles multi-lobe events about as well** (ep150, 100 val): corr
  τ ≥ 1.2 is 0.953 for 1 lobe, 0.944 for 2 and 0.935 for 3+; late pred/true is
  0.96 / 0.96 / 0.95. Snapshot plots of the most separated val events
  (439, 442, 468, η-summed with droplets overlaid):
  `eval_model/out_bank_causal_wake_windowed_h32_norm_ep150/multilobe_event*_eps.png`.
- Testing genuinely separate wakes (dijets, other directions) needs new
  FastHydro events; summing two single-jet wakes is not valid truth because
  the hydro response is nonlinear.

### Random-direction bank (generated 2026-12-15/16)

To get past the single-topology limit above, a new bank with the jet
direction randomized per event: **φ ~ U[0, 2π), momentum rapidity y ~ U[-2, 2]**,
otherwise identical to the original (20 GeV-pT gluon from the origin, same
medium, Matter+LBT, causal liquefier, 10 events per shard). Note E = 20 cosh y,
so forward/backward jets carry more energy (up to 75 GeV at |y| = 2).

- Generator: `train_torch/generate_randdir_wake_bank.py`. One X-SCAPE process
  per shard, 2 workers per GPU (~50 s/event each, GPUs ~93% busy). Per shard
  it writes an XML with `<PGun><phi>random</phi><points>20 y0 20 y1 ...</points>`
  (event i uses point i; y drawn from the shard seed) and a distinct
  `<Random><seed>`. **The original bank reused seed 20260919 in every shard**;
  harmless there (φ was fixed) but random φ derives from that seed, so it must
  vary. Shards whose hydro diverges are dropped and the next seed is tried.
  Runs in the `js_fno` conda env (pyglacier's core is cpython-311; the env sets
  `PYTHIA8DATA`, without which PGun aborts).
- Smoke test (3 events): initiator y matches the sampled y, droplets and wake
  sit at η_s ≈ y, the deposition trail follows φ, all deposited energy is in
  the grid.
- **Validation in its own file:** 10 shards from seed base 95000000 in
  `/data/glacier_wake_bank_randdir/val_shards/`, merged by
  `train_torch/merge_wake_shards.py` into
  `/data/glacier_wake_bank_randdir/wake_bank_pt20_randdir_val.h5` (100 events;
  same schema as a shard, plus `/merge` provenance: source shard/event, run
  seed, sampled rapidity). The merge copies compressed chunks verbatim and
  checks the first/last event of every shard bit for bit.
- **Training:** 100 shards (1000 events) from seed base 90000000 in
  `/data/glacier_wake_bank_randdir/train/` -- complete (28 diverged attempts
  overall, ~23%; 360 GB for train + val). Driver log:
  `/data/glacier_wake_bank_randdir_driver.log`.
- Code support: `val_cache_file` config key in `train_causal_wake_windowed.py`
  (train on all of `cache_file`, validate on all of `val_cache_file`, read into
  one preallocated array; ~54 GB RAM at 1100 events x 40x40x16, so one such run
  at a time). The eval script reads full-grid truth from the val file the
  model's `window_origins.npz` names. `hdf5_files: all` now also matches
  `wake_bank_pt20_randdir_shard*.h5` and skips `*.partial.h5`.
- Open: window shape. 40x32 (x, y) was sized for +x jets; any φ probably
  needs 40x40. To be checked on the val file before building caches.

### Random-position bank: jets start at a binary collision (generating 2026-12-17)

Every earlier bank (including the random-direction one) starts every jet at
(0, 0, 0): `PGun` drew a binary-collision point from the initial state and then
overwrote it with zeros. This bank keeps the random φ and y ∈ [-2, 2] and also
starts each jet at **one of its own event's MC-Glauber binary collisions**.

- **X-SCAPE:** `PGun` gained `<vertex>origin|sampled</vertex>` (default
  `origin`, so old configs and banks are unchanged; the point is always drawn,
  so the random stream does not depend on the option). The default entry is in
  `config/jetscape_main.xml` (required for any user tag). Rebuilt `JetScape`
  in `build_gpu`. FastHydro's `pipeline.py` no longer warns about PGun's
  vertex when the user XML has `<vertex>sampled</vertex>`. Backups of the old
  files are in the session scratchpad (`*.before_vertex.*`).
- **Which point:** `fasthydro.hard_vertex.mode=ncoll_mc`, the raw histogram
  of the event's binary collisions on the sampler's grid nodes, so a draw picks
  one collision uniformly, snapped to the nearest node (≤ 0.16 fm); t = z = 0.
  (`ncoll`, the FastHydro default, smears each collision by 0.4 fm first.)
- **Generator:** `generate_randdir_wake_bank.py --vertex ncoll_mc` (default;
  `ncoll` and `origin` also available). The start point is stored in
  `shower/initiators` columns x, y, z, t, and the file attr `hard_vertex`.
- **Smoke test** (3 events): starts at (+0.78, −4.53), (+3.59, +2.03),
  (−1.09, +3.59), exactly on grid nodes; droplets run from the start point
  along the jet φ (≤ 0.3 fm sideways); background ε at the start point
  14–52 GeV/fm³, i.e. inside the overlap.
- **Production:** `/data/glacier_wake_bank_randpos/` -- val 10 shards (seed
  base 105000000) merged to `wake_bank_pt20_randpos_val.h5`, then train 100
  shards (seed base 100000000) in `train/`. Same physics otherwise as the
  random-direction bank; ~4.5 h, ~360 GB. Driver log:
  `/data/glacier_wake_bank_randpos_driver.log`.
- Gotcha: do not export the FNO4d venv's `HDF5_PLUGIN_PATH` into the
  generator's environment -- X-SCAPE inherits it and its h5py cannot create the
  output datasets (every shard fails in ~2 s). Set it only for the merge.
- With jets now starting anywhere in the overlap, the medium in the window
  varies far more between events, so `bg_input` should matter even more here.
- **Val file done** (2026-12-17 15:39): 12 shards / **120 events** (the
  workers finish in-flight shards past the target; all 12 were merged and
  verified), 38.5 GB. 4 of 16 attempts diverged.
  Start points: none at the origin; |r| 10/50/90th pct 1.7 / 3.1 / 5.0 fm,
  max 7.7 fm; x, y within ±5.5 fm.
- **Window coverage** of |Δε| (τ < 6.5) on these 120 events:

  | window (x, y, η) | mean | min | 5th pct | events < 0.99 |
  |---|---|---|---|---|
  | 40×32×16 | 0.990 | 0.705 | 0.954 | 20 |
  | 40×40×16 | 0.997 | 0.932 | 0.980 | 8 |
  | 48×48×16 | 0.9994 | 0.984 | 0.998 | 1 |

  Slightly worse than the origin-start random-direction bank (40×40 min 0.977
  there): jets from off-centre vertices spread the wake further. 40×32 is out;
  48×48 is the safe choice if RAM allows, 40×40 loses > 1% on 8/120 events.
- **Chosen: 48×48×16, held as float16 in RAM** (2026-12-17). With the
  background channels a float32 cache of ~1120 events is ~120 GB (125 GB
  machine). `ram_dtype: float16` (new config key, cache_file + val_cache_file
  + normalize runs only): one streaming pass for the train RMS, then each
  chunk of 8 events is read, normalized and cast; batches go back to float32
  for the model. The caches stay float32 on disk.
  - Round trip on the val cache: rel L2 error 2×10⁻⁴ in every channel (adds
    ~4×10⁻⁸ to the MSE); normalized |max| ≤ ~1340, far inside float16.
  - 1-epoch A/B (40 train + 120 val events): float32 vs float16 train loss
    0.3643 / 0.3643, val MSE 0.4908 / 0.4909; peak RAM 16.9 → 9.2 GB.
  - GPU: 48×48 with n_modes [24, 24, 8, 24] peaks at 17.9 GiB on a 3090;
    with other processes on the card it OOM'd from fragmentation, so launch
    with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  - ~60 GB per process: only one such run at a time.
- **Run:** `config_randpos_causal_wake_windowed_w48_h32_taupad25_norm_bg_fp16_ep30.yaml`
  (seed 0, 30 epochs ≈ 30k steps vs 24k for the old-bank recipe; ~19 min per
  epoch, ~10 h). Val cache
  `/data/glacier_wake_bank_randpos_windowed/wake_bank_pt20_randpos_val_win48x48x16_tau60_bg.h5`
  (12.7 GB); the train cache is built when generation finishes, then
  training starts on GPU 0.
- **Generation finished** 2026-12-17 19:31: 103 train shards (1030 events).
  The first train-cache build then crashed (`np.average` weights sum to
  zero), so training did not start overnight. 7/1030 events cannot be
  centered by signed droplet energy: 5 have no droplets at all (jets that
  start in the periphery heading outward: S = 0, wake exactly 0) and 2 have
  a negative net droplet energy (holes outweigh the deposit, but real wakes).
  `droplet_window_origins` now falls back to |E| weights when ΣE ≤ 0 and to
  the jet's start point (η = 0) with no droplet energy; origins of the old
  bank cache (500) and the randpos val cache (120) recompute identically.
  The two negative-sum events keep 100% / 99.9% of their wake in the window.
  The zero-wake events are kept (zero in, zero out is a real case).
  Relaunched 2026-12-18 ~09:40 as `train_torch/run_randpos_cache_and_train.sh`
  (setsid/nohup; log `run_randpos_cache_and_train.log`).

## Recommended next steps

1. Finish the random-direction bank (above), pick the window from the val
   coverage check, build the train/val caches, and train the current best
   recipe (h32, normalized, τ pad 0.25) on it. Evaluate on the separate val
   file; also run the current single-direction model on it as a baseline.
2. Optional: a second seed of τ pad 0.25 to settle whether padding is a real
   gain. Low priority; the effect is small either way.
3. If the trailing negative lobe stays weak after more data, look at it
   directly (it is a small-amplitude feature, so plain MSE under-weights it).

## Setup

**Goal:** predict the jet-induced wake (energy-density / flow perturbation
from a jet depositing energy into the QGP) directly from the jet's source
term.

**Data:** `/data/glacier_wake_bank/` -- 500 events in 50 shards of 10
(`wake_bank_pt20_shard*.h5`; shard numbers run 00–69 with gaps, so glob
rather than assume 00–49). AuAu 0–10%, PGun pT = 20 GeV along +x, jets start
near the origin at mid-rapidity. Per shard:

- `arr` -- jet-leg field, `arr_bg` -- background-only field (same seed/IC).
  True wake = `arr - arr_bg`. Channels: (ε, vx, vy, vz).
- `source/S` -- the jet's deposition source field (channels S_τ, S_x, S_y, S_η).
- `source/droplets` + `source/offsets` -- per-event droplets, columns
  (τ, x, y, η, E, px, py, pz).

Grid after the standard crop (`xyslice/etaslice [null, -1]`, `tauslice [null, 60]`):
64 × 64 × 32 × 60; x, y ∈ [-10, 10] fm, η ∈ [-5, 5], dx = dη = 0.3125,
τ from 0.6 to 6.5 fm/c in 0.1 steps.

Pilot set: shards 00–03 (40 events), train = first 32, val = last 8.

**Environment:** run from `FNO4d/` with `.venv/bin/python`, and first

```bash
export HDF5_PLUGIN_PATH=$(python -c "import hdf5plugin; print(hdf5plugin.PLUGINS_PATH)")
```

(blosc-zstd compressed files). Two RTX 3090s (24 GB each); 125 GB RAM.

**Key files:**

- `train_torch/train_causal_wake_windowed.py` -- current training script.
  Config keys beyond the baseline: `window` (x, y, η cells), `positional_embedding`,
  `domain_padding`, `seed`, `normalize`, `cache_file` (read the prebuilt window
  cache instead of the shards), `holdout_ranges` (explicit `[[start, stop), ...]`
  val events), and `hdf5_files: all` (every shard, sorted). Setting `window` to
  `[64, 64, 32]` gives the full grid.
- `train_torch/build_windowed_wake_cache.py` -- builds the window cache:
  `/data/glacier_wake_bank_windowed/wake_bank_pt20_win40x32x16_tau60.h5`
  (500 events, 19.7 GB uncompressed float32, ~6 min with 12 workers). Holds
  `S`, `wake`, `origins`, `event_file`/`event_index`, plus the shard list and
  grid as attrs. Verified bit-identical to the direct-from-shard crop, and a
  zero-epoch run on its first 40 events reproduces the pilot's origins, split
  and normalization scales. Specific to window 40×32×16 and 60 τ frames;
  rebuild for other choices.
- `train_torch/wake_window.py` -- window placement/crop helpers shared by the
  trainer, the cache builder and the eval script.
- `eval_model/look_at_windowed_causal_wake_predictions.py --config <train config>`
  -- onset check. Pastes windowed predictions into a zero full grid and takes
  RMS over the full 64×64×32 volume so numbers line up with the full-grid
  baseline; undoes normalization; overlays the baseline curve; adds a
  per-τ spatial-correlation panel; saves `onset_curves.npz`.
- `train_torch/train_causal_wake_from_source.py` (+ `_full.py` lazy loader for
  the 500-event bank) -- original full-grid scripts.
- `eval_model/look_at_causal_wake_predictions.py` -- original full-grid eval.

## Design decisions that hold (don't redo)

1. **Causal masking.** Training on the full source → wake mapping in one shot
   leaks the future (identical "final" wake at τ = 0.6 and 6.5 fm/c). Fix: draw a
   random cutoff per training sample, zero `source/S` beyond it, mask the loss
   to the visible window.
2. **Plain MSE.** `H1Loss` / `LpLoss` blow up to ~1e9: the causal mask creates a
   hard zero edge mid-domain (H1 derivative term), and the true wake is ~0 for
   small cutoffs (Lp relative normalization divides by ~0).
3. **The full-info ratio is not a trustworthy metric.** It is dominated by
   near-zero background matching trivially; it *improved* (0.947 → 1.000) while
   the model regressed to a flat output. Use the onset check (pred vs true RMS
   per τ under causal input) plus the spatial correlation.
4. **Droplet-centered window, 40 × 32 × 16 (x, y, η).** Centered on the
   energy-weighted droplet centroid, clamped to the grid. Keeps ≥ 99.6% (mean
   99.9%) of Σ|wake| on every pilot event; a 32-wide x window clips long jets
   (91% worst case). n_modes `[20, 16, 8, 16]` keeps the same physical
   wavenumber cutoff as the full grid's `[32, 32, 16, 16]`.
5. **No positional embedding with the window.** The window position uses
   *all* droplets, including ones past the training cutoff, so where the jet
   sits inside the window encodes its future path. Without positional
   embedding the FNO is translation-equivariant and cannot read that offset.
6. **Per-channel RMS normalization of S and wake.** No mean subtraction, so
   zero stays zero (keeps the causal masking and zero-outside-window
   conventions). Scales are computed on the train split and saved in
   `window_origins.npz`; the eval script undoes them. See the plateau
   finding below for why this matters.

## History and findings

### 1. Full-grid, loss-function attempts (40-event pilot)

| Run | Config | Full-info ratio | Peak pred RMS (τ = 3.6, true 0.012) | Shape |
|---|---|---|---|---|
| Plain MSE, 150 ep | `config_pilot_causal_wake_from_source.yaml` | 0.947 | 0.0044 | Peak near right τ, jagged |
| + warm restarts (300 ep) | `config_pilot_causal_wake_restarts.yaml` | 0.943 | 0.0054 | Noisier |
| + energy loss, flat | `config_pilot_causal_wake_energy.yaml` | 0.973 | 0.0013 | Weak |
| + energy loss, peak-weighted | `config_pilot_causal_wake_energy2.yaml` | 1.000 | ~0.0003 | Flat, no τ structure |

Every loss tweak made amplitude/shape worse while the full-info ratio got
better. More data alone (500-event bank, 25 epochs,
`config_causal_wake_fullbank.yaml`) didn't help either (ratio 0.933, still
under-predicted and flatter).

### 2. Droplet-centered window (unnormalized)

| Run | Pred/true τ > 2.2 | Spatial corr τ ≥ 1.2 | Notes |
|---|---|---|---|
| Window, h16 (`config_pilot_causal_wake_windowed.yaml`) | ~0.2 | ~0.2 | No better than baseline |
| Window, h32 (`..._windowed_h32.yaml`) | 0.72 | 0.69 | Big jump, but onset ~0.7 fm/c late |

Window made training ~7x faster per epoch (3 s vs 21 s at h16), which is what
made h32 affordable.

### 3. τ padding and lower LR (unnormalized) -- turned out to be confounded

Hypothesis: FNO's periodic FFT in τ wraps the late wake onto τ = 0 and the
causal-cutoff edge onto early frames, causing the late onset. Tried
`domain_padding [0, 0, 0, 0.25]` and `0.5` (τ modes scaled 16 → 24 / 32 to keep
fm/c resolution; params 94M → 136M / 178M), then LR 2e-3 (seeded):

| Run (window, h32) | Final train MSE | Pred/true τ > 2.2 | Corr τ ≥ 1.2 |
|---|---|---|---|
| no pad, lr 8e-3 | **2.7e-5** | **0.72** | **0.69** |
| τ pad 0.25, lr 8e-3 | 5.4e-5 | 0.25 | 0.28 |
| τ pad 0.5, lr 8e-3 | 5.5e-5 | 0.21 | 0.19 |
| no pad, lr 2e-3, seed 0 | 5.6e-5 | 0.20 | 0.19 |
| τ pad 0.25, lr 2e-3, seed 0 | 5.6e-5 | 0.21 | 0.18 |

**Finding: a near-zero-output plateau.** Every run, h16 included, stalled at
train MSE ≈ 5.7e-5 by epoch ~30; predicting zero everywhere scores 6.7e-5, so
the plateau is only ~15% better than trivial. Only the first h32 run escaped
(around epoch 105). Lower LR did not help. So these runs compared "escaped"
vs "stuck", not padded vs unpadded -- the padding result is uninformative.

### 4. Normalization -- the fix

Unnormalized scales were tiny and spiky: wake RMS ~0.02 (max ~2.3), S RMS
~0.03 (max ~10); d_ε was ~92% of the loss, so velocity channels were barely
trained. Likely mechanism: losses ~1e-5 give gradients near Adam's ε (1e-8),
where Adam stops being scale-invariant and the easiest descent direction is
shrinking the output.

With per-channel RMS normalization (`normalize: true`, h32, lr 8e-3), both
seeds left the plateau immediately (32% below zero-prediction MSE by epoch 3)
and kept falling to ~3% of it by epoch 150. Results are in "Current status"
above. The normalized controls there show the window and the h32 width were
not what fixed it: normalization alone was.

## Run index

All under `train_torch/` (configs, `checkpoints_*`, `out_*` training logs) and
`eval_model/out_*` (onset plots, snapshots, `onset_curves.npz`):

| Suffix (`config_pilot_causal_wake_*.yaml`) | What |
|---|---|
| `from_source` | Original full-grid causal baseline |
| `restarts`, `energy`, `energy2` | Loss-function attempts |
| `windowed`, `windowed_h32` | Window, unnormalized |
| `windowed_h32_taupad25`, `_taupad50` | τ padding, unnormalized |
| `windowed_h32_lr2e3`, `windowed_h32_taupad25_lr2e3` | Lower LR, seeded |
| `windowed_h32_norm_s0`, `_s1` | **Normalized -- current best** |
| `fullgrid_norm`, `windowed_norm`, `windowed_h32_taupad25_norm` | Normalized controls (window vs full grid at h16; τ padding) |
| `config_bank_causal_wake_windowed_h32_norm_ep60` / `_ep150` (note `bank`, not `pilot`) | Full 500-event bank |
| `config_bank_causal_wake_windowed_h32_taupad25_norm_ep60` (+ `_s1`) | Full bank + τ pad 0.25 -- **current best** (seeds 0, 1) |
| `config_bank_causal_wake_windowed_h32_taumodes24_norm_ep60` | Control: τ modes 24, no padding (still collapses) |
| `generate_randdir_wake_bank.py`, `merge_wake_shards.py` | Random-direction bank generation; merging shards (val file) |
| `eval_model/eval_wake_velocity.py`, `eval_model/plot_wake_model_performance.py` | Velocity-wake evaluation (jet frame); performance summary plots |

## Cleanup, 2026-12-18

Deleted to free disk (regenerable with the generators and seeds above):
`/data/glacier_wake_bank_randdir/` (the whole random-direction bank, never trained on),
the random-position val shard `.h5` files (merged into `wake_bank_pt20_randpos_val.h5`;
their logs and sidecars kept), the no-background original-bank cache
`wake_bank_pt20_win40x32x16_tau60.h5`, the superseded pilot checkpoint directories
(`pilot_causal_wake_energy*`, `_restarts`, `causal_wake_fullbank`, `pilot_wake_from_source`,
`pilot_glacier_wake_bank`, `pilot_causal_wake_windowed*`, `_fullgrid_norm`, `_from_source`),
and the intermediate `checkpoint_epoch*` files of the original-bank runs (each keeps
`last_model_state_dict.pt` and `window_origins.npz`) and of the random-position run's epochs
5/10/15 (epochs 20/25/30 kept). Their `out_*` logs are kept.

## Random-position run evaluated, 2026-12-18

`config_randpos_causal_wake_windowed_w48_h32_taupad25_norm_bg_fp16_ep30` (glacier-ml-fno:
`config_randpos_w48_h32_taupad25_norm_bg_fp16_ep30.yaml`), evaluated with glacier-ml-fno's
`workflow_wake` at epochs 20, 25 and 30 (`checkpoint` config key), 120 held-out events of
`wake_bank_pt20_randpos_val.h5`. Energy density on the full grid, causal input; velocity in
the jet frame, tau >= 2 fm/c, inside the window.

| epoch | onset p/t | tau>2.2 p/t | corr >= 1.2 | p/t at 6.5 | vec corr | vel rel L2 | dir err |
|---|---|---|---|---|---|---|---|
| 30 | 0.994 | 0.980 | 0.885 | 1.04 | 0.916 | 0.442 | 14.1 deg |
| 25 | 0.993 | 0.978 | 0.885 | 1.04 | 0.914 | 0.457 | 14.3 deg |
| 20 | 0.930 | 1.015 | 0.877 | 1.17 | 0.895 | 0.501 | 17.3 deg |

- Epoch 30 (= `last_model_state_dict.pt`, identical weights) is the model. The flat, noisy
  training-time val MSE after epoch 18 (0.077-0.10, one random cutoff per event) hid a real
  improvement to epoch ~25; no overfitting on these metrics. Epoch 20's tau>2.2 ratio near 1
  is a cancellation (onset 7% low, late up to 17% high).
- Amplitude is good at every tau (within ~5%). The weakness is placement late: spatial
  correlation, median per event 0.92 (tau >= 1.2), falls to 0.85 median / 0.75 mean at
  tau = 6.5. It is concentrated in low-deposit events: every event below ~0.8 deposited
  < ~15 GeV; above ~20 GeV nearly all are 0.90-0.97. Worst event (4.9 GeV, one droplet):
  right at onset (0.97), the faint spreading wake fades out of the prediction (0.01 at 6.4).
- Velocity is the weak channel: RMS p/t 0.90 / 0.72 / 0.77 (par / perp / z); window-scored
  channel p/t 0.99 (eps), 0.87 (vx), 0.86 (vy), 0.77 (vz).
- The window (48x48x16) holds 99.94% of |wake| on the val events.
- Not comparable with the original bank's numbers (other, easier events): there, corr ~0.97,
  vec corr 0.982, rel L2 0.205, 5.8 deg.

Fixed on the way: glacier-ml-fno's `eval_onset.py` read all val events of a file at once,
uncropped (~39 GB per array for the 120-event val file; OOM-killed at 111 GB); now one event
at a time into preallocated arrays. Reproduces FNO4d's onset curves of
`bank_..._bg_ep60_s1` exactly.

## Moved out of FNO4d, 2026-12-19

The wake work now lives only here; FNO4d holds none of it (its wake scripts, configs,
logs and evaluation outputs were deleted, superseded by `workflow_wake/`; this file was
FNO4d's `WAKE_INVESTIGATION.md`). Paths above that start with `train_torch/` or
`eval_model/` refer to that deleted FNO4d tree; the script names map as in the header.
Checkpoints, on the machine where they were trained (gitignored):

- `workflow_wake/checkpoints_bank_h32_taupad25_norm_bg_ep60` (FNO4d
  `checkpoints_bank_causal_wake_windowed_h32_taupad25_norm_bg_ep60`) and
  `workflow_wake/checkpoints_randpos_w48_h32_taupad25_norm_bg_fp16_ep30` (FNO4d
  `checkpoints_randpos_causal_wake_windowed_w48_h32_taupad25_norm_bg_fp16_ep30`, with
  epochs 20/25/30): the models of the two configs, with their training logs in the
  matching `out_*` directories.
- `workflow_wake/archive_fno4d/`: the other kept runs under their FNO4d names (seed 1 of
  the background and S-only models, the S-only tau-padded model, the tau-modes and
  150-epoch controls, the first windowed pilot); `last_model_state_dict.pt` and
  `window_origins.npz` each. Their FNO4d configs are gone: the settings are in this
  record; rebuild a config from the nearest `config_*.yaml` here to evaluate one.

Generation runs in GLACIER main (`js_fno` with conda's CUDA 12.9) with the PGun vertex
patches of `workflow_wake/patches/`; a same-seed smoke shard was bit-identical on GLACIER
fad9744 and 8e9ed75.
