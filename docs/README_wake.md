# The jet wake: a causal source → wake FNO

Reference for [`workflow_wake/`](../workflow_wake) and the package
[`glacierfno.wake`](../python/glacierfno/wake). The full record of how the recipe was
found (every run, control and dead end) is
[`notes/WAKE_INVESTIGATION.md`](notes/WAKE_INVESTIGATION.md).

**Status: work in progress, not validated physics.** The numbers below are surrogate-vs-FastHydro
agreement on held-out events of one medium and one jet energy, not physics results.

---

## 1. The task

A FastHydro pair file holds, per event, the hydro evolution with a jet (`arr`) and
without (`arr_bg`, the same initial condition), and the jet's source term
`source/S`, Δ(τT<sup>τν</sup>) per cell and frame (4 channels: τ, x, y, η). The
model predicts the **wake**, `arr − arr_bg` (ε, v<sub>x</sub>, v<sub>y</sub>,
v<sub>z</sub>), from

- the source `S` (4 channels), and
- optionally (`bg_input: true`) the background evolution `arr_bg` (4 more channels),

**causally**: the wake at τ from the inputs up to τ only. Training draws one random
cutoff per sample, zeroes the inputs after it and takes plain MSE on frames
0..cutoff ([`glacierfno.wake.data.causal_batch`](../python/glacierfno/wake/data.py)).
The background is needed to run the model as a surrogate: one hydro run without the
jet (cheap, and shared by every jet in that event), then the FNO for the jet's part.

## 2. The recipe and why

| piece | what | why (see the investigation record) |
|---|---|---|
| droplet-centered window | every event, input and target, cut to a fixed (x, y, η) box on the energy-weighted droplet centroid ([`window.py`](../python/glacierfno/wake/window.py)) | on the full 64×64×32 grid the loss is dominated by cells the jet never touches; every loss reweighting made the amplitude worse |
| no positional embedding | `positional_embedding: null` | the window is placed using the whole event's droplets, so the jet's position in it encodes its future path; without coordinates the FNO is translation-equivariant and cannot read that off |
| per-channel RMS normalization | `normalize: true`, scales from the train events, no mean subtraction | **the fix**: unnormalized, runs plateau near the zero-prediction MSE (Δε alone was ~92% of the loss) |
| τ padding | `domain_padding: [0, 0, 0, 0.25]`, τ modes scaled with it | removes a collapse of the prediction over the last ~0.6 fm/c (a modes-only control does not) |
| background input | `bg_input: true` | halves the val MSE on the original bank (two seeds) |
| width | `hidden_channels: 32`, `lr: 8e-3`, cosine, AdamW | |

Window placement falls back to |E| weights when an event's droplet energies sum to ≤ 0
(holes outweigh the deposit) and to the jet's start point when it has no droplet
energy at all (a jet that leaves without depositing).

## 3. The banks

All are FastHydro AuAu 0–10 % (the tuned viscous medium), a 20 GeV gluon per event,
MATTER + LBT, the causal liquefier (τ<sub>delay</sub> = 1 fm/c), 64×64×32 cells, 60 τ
frames (0.6–6.5 fm/c) used.

| bank | jet | events | config |
|---|---|---|---|
| original | from the origin along +x | 500 (400 train / 100 val) | [`config_bank_h32_taupad25_norm_bg_ep60.yaml`](../workflow_wake/config_bank_h32_taupad25_norm_bg_ep60.yaml) |
| random direction | from the origin, φ ~ U[0, 2π), y ~ U[−2, 2] | 1000 + 100 val | (not trained; superseded and deleted) |
| random position | as above, from one of the event's binary collisions | 1030 + 120 val (own file) | [`config_randpos_w48_h32_taupad25_norm_bg_fp16_ep30.yaml`](../workflow_wake/config_randpos_w48_h32_taupad25_norm_bg_fp16_ep30.yaml) |

[`generate_bank.py`](../workflow_wake/generate_bank.py) makes the random banks with
GLACIER's X-SCAPE and FastHydro; it needs PGun's `<vertex>sampled</vertex>` (not in GLACIER yet: [`workflow_wake/patches/`](../workflow_wake/patches)) for the
random-position bank. The random-position bank needs a 48×48×16 window (40×32 keeps
only 70% of the wake for some events) and, with the background channels, ~120 GB in
float32 for ~1150 events, hence `ram_dtype: float16` (normalized float16 in RAM:
relative error 2×10⁻⁴ per channel; identical one-epoch loss to float32; ~60 GB).

## 4. Results so far (original bank, 100 held-out events)

Energy-density wake on the full grid, causal input; velocity metrics in the jet frame,
τ ≥ 2 fm/c.

| model | val MSE | onset pred/true | τ > 2.2 pred/true | corr τ ≥ 1.2 | velocity rel. L2 | direction error |
|---|---|---|---|---|---|---|
| S only, τ pad (2 seeds) | 0.032 / 0.033 | 0.967 / 0.955 | 0.952 / 0.949 | 0.959 / 0.955 | 0.311 | 7.8° |
| S + background (2 seeds) | **0.017 / 0.017** | 0.934 / 0.947 | **0.973 / 0.967** | **0.973 / 0.972** | **0.205** | **5.8°** |

Known weak spots: Δv<sub>z</sub> is ~10% low at late τ, and the onset (τ 1.5–1.8) is
~5% low with the background input.

## 4b. Random-position bank (120 held-out events, epoch 30)

Jets in any direction from any binary collision; the same metrics, so not comparable
with the table above (other, harder events).

| model | onset pred/true | τ > 2.2 pred/true | corr τ ≥ 1.2 | velocity vector corr | velocity rel. L2 | direction error |
|---|---|---|---|---|---|---|
| S + background, 48×48×16 window | 0.994 | 0.980 | 0.885 (median per event 0.92) | 0.916 | 0.442 | 14.1° |

The amplitude is right at every τ (within ~5%). The correlation falls late (median 0.85,
mean 0.75 at τ = 6.5), almost entirely in events where the jet deposits little energy
(< ~15 GeV): their faint, spreading wake fades out of the prediction. The velocity
perturbation is ~10–25% low per component. Epoch 25 scores the same; epoch 20 is worse.

## 5. Running it

See [`workflow_wake/README.md`](../workflow_wake/README.md).
