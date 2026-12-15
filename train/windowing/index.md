# Windowing

The `windowing:` block decides how the input `x` and the target `y` are cut from an event, and with that, which operator the network learns. The default, `trajectory`, trains the one-shot map from the initial condition to the whole evolution, and it is what the production models use. The other modes train a one-step operator `$u_k \to u_{k+1}$` for an iterative rollout; that path is implemented and guarded, but optional, and parts of it are still planned. The cut is made in the batched collate ([`glacierfno/data/collate.py`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/python/glacierfno/data/collate.py)), after normalization; the model code has no branch on the mode.

## The modes

For an event with `$T$` τ frames `$u_0, \dots, u_{T-1}$` (the batch axis last, `batch[..., k]`):

| `mode`                 | `x`                            | `y`                         | the model learns                                                           |
| ---------------------- | ------------------------------ | --------------------------- | -------------------------------------------------------------------------- |
| `trajectory` (default) | `$u_0$` repeated `$T-1$` times | `$u_1, \dots, u_{T-1}$`     | `$f(u_0, \tau_k)$`: the initial condition to every later time, in one pass |
| `autoregressive`       | `$u_0, \dots, u_{T-2}$`        | `$u_1, \dots, u_{T-1}$`     | `$u_k \to u_{k+1}$`, all `$T-1$` steps teacher-forced in one pass          |
| `window`               | `$u_s, \dots, u_{s+W-1}$`      | `$u_{s+1}, \dots, u_{s+W}$` | `$u_k \to u_{k+1}$` on windows of `$W$`                                    |
| `pair`                 | `$u_s$`                        | `$u_{s+1}$`                 | one step per sample (`window` with `$W = 1$`)                              |

Only one parameterized form is implemented: `autoregressive` is `window` with `$W = T-1$` and start 0, `pair` is `window` with `$W = 1$` and a sampled start. `trajectory` is the odd one out: its input carries no time information at all, so the τ embedding (for the models that have one) is what tells the network which output time is asked for.

The two families do not cross. A trajectory-trained model has only seen a constant input field and cannot be rolled out; a one-step model has never seen the constant input and cannot make the one-shot jump. See [Trajectory or autoregressive](https://glacier-hic.github.io/glacier-ml-fno/models/trajectory/index.md) for the inference side.

## trajectory: the default

```yaml
# no windowing block: mode trajectory
```

On the test production, `$T = 112$`: `x` and `y` both have the shape `(B, 4, 64, 64, 32, 111)`. `x` is frame 0 of the normalized batch, expanded along τ as a stride-0 view (1/T of the batch in memory; it is made dense only for a pinned loader), and `y` is a view of the batch; both are handed from a worker to the main process in shared memory. `window` is fixed to `$T-1$` and `loss_positions` to `all`; other values are rejected.

The τ grid a coordinate-embedding model stores is labelled by the **output**: `$\tau_{\min} + (1, \dots, T-1)\,\Delta\tau$` (`_model.tau_grid_origin`). For the windowed modes it is labelled by the input, `$\tau_{\min} + (0, \dots, W-1)\,\Delta\tau$`, and the collate hands the model each batch's actual times as a `tau` key.

## The leakage gate

In every mode but `trajectory`, the target `$y_k$` sits at τ index `$k+1$` **of the input**. The plain `fno` takes a joint FFT over all four axes, τ included, and a one-step shift in τ is a phase factor per mode, which its spectral weights can represent: it can read the answer. Measured on 8 real events (spatial ÷4, `tau_stride` 2, `$T = 20$`, `LpLoss` d=4, 300 steps), `fno` reaches 1.15 under `autoregressive` against 2.30 under `trajectory`, and gets there about twice as fast. It does not collapse to zero, but the loss curve looks better for the wrong reason.

`validate_windowing` therefore rejects any windowed mode for a τ-mixing model at config load, before any data is read. τ-safe model types are `causal_fno4d` and `causal_fno4d_tau_eta` (they mix τ with left-only padding) and `loglo_tau_eta` (τ is a pure batch axis). `loss_positions: last` is exempt for any model: the supervised target is outside the input.

| `model_type`                           | `trajectory` | `autoregressive`, `window`, `pair`                                                |
| -------------------------------------- | ------------ | --------------------------------------------------------------------------------- |
| `fno`                                  | yes          | only with `loss_positions: last`                                                  |
| `causal_fno4d`, `causal_fno4d_tau_eta` | yes          | yes, but not at `$W = 1$` (`pair`): the causal convolution would see only padding |
| `loglo_tau_eta`                        | yes          | yes; `causal: true` is refused at `$W = 1$`                                       |

## The windowed modes

### The keys

```yaml
windowing:
  mode: window              # trajectory | autoregressive | window | pair
  window: 4                 # W, mode window only (1 <= W <= T-1)
  start: random             # zero | random: one start per batch (Tier 1)
  loss_positions: all       # all | last
  per_sample_start: false   # true: every (event, start) pair once per epoch (Tier 2)
  skip_freezeout: true      # Tier 2: drop windows whose target is freeze-out padding
```

`loss_positions` is a real choice. `all` supervises all `$W$` positions, `$W$` training signals per forward pass, and matches a growing-prefix rollout, where training position `$n$` sees what rollout step `$n$` sees. `last` supervises only `$u_{s+W}$`, the condition a sliding-window rollout meets; the losses are then wrapped in `LastPositionLoss` ([Losses](https://glacier-hic.github.io/glacier-ml-fno/norm/losses/#lastpositionloss)).

### Tier 1 and Tier 2

For `window` and `pair` there are `$T - W$` legal starts per event, and two ways to cover them ([README_Iter_LogLo.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_Iter_LogLo.md) §3):

|                    | Tier 1, `per_sample_start: false` (default) | Tier 2, `per_sample_start: true`                      |
| ------------------ | ------------------------------------------- | ----------------------------------------------------- |
| index space        | events                                      | `(event, start)` pairs, event-major                   |
| starts             | drawn, one per batch (`start: random`)      | enumerated, each once per epoch; `start` is rejected  |
| τ within a batch   | the same for all samples                    | mixed (consecutive τ of one event)                    |
| `tau` key          | `(W,)`                                      | `(B, W)`                                              |
| freeze-out padding | hit by chance                               | skipped (`skip_freezeout`)                            |
| validation         | one random start per batch                  | the same trimmed index space, in order: deterministic |

Measured on 8 events, `pair`, `$T = 20$`, batch 4: Tier 1 gives 2 batches per epoch with one τ each and visits 4 of the 19 starts in 3 epochs; Tier 2 gives 40 batches with 3.8 distinct τ per batch and visits all 19 in one epoch. Tier 2 normalizes whole trajectories first and only then gathers each sample's window, so a window equals the corresponding slice of the full-trajectory normalization. It keeps a cache of the last event read and blocks batches by event (`locality_block` defaults to the number of starts): 94.7% cache hits and a 1.1 s epoch, against 14.4 s with the cache defeated.

**Freeze-out padding.** Events end at different τ and are zero-padded to a common τ axis; on the smoke grid 22% of `(event, start)` pairs had a target that is all padding, which a relative loss divides by. An untrimmed Tier 2 run logged `avg_loss = 1.0e9`; with `skip_freezeout: true` (the default), which offers each event only the starts of its live frames, the same run logged 5.6.

### Recipes

These are from [README_Iter_LogLo.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_Iter_LogLo.md) §7.

```yaml
# Teacher-forced autoregressive: the cheapest one-step operator
model_type: loglo_tau_eta
windowing:
  mode: autoregressive
  loss_positions: all
```

```yaml
# One-step pairs with full tau coverage
model_type: loglo_tau_eta
loglo_tau_eta:
  causal: false             # required at W = 1
windowing:
  mode: pair
  per_sample_start: true    # every (event, tau) pair once per epoch; no start key
```

```yaml
# Short windows, last position supervised: the sliding-window match,
# and the only windowed setup allowed for a tau-mixing model
windowing:
  mode: window
  window: 4
  per_sample_start: true
  loss_positions: last
```

A one-step model is deployed with `glacierfno.rollout.rollout_from_ic`, and its drift is measured with the `rollout:` block of the evaluation config ([Evaluation and metrics](https://glacier-hic.github.io/glacier-ml-fno/train/evaluation/#rollout-against-teacher-forcing)).

## What is not there yet

Training is teacher-forced in every mode: there is no input noise, pushforward, unrolled training or scheduled sampling, so the gap between a rollout and teacher forcing is measured, not reduced. The jet-source rollout that motivates the one-step path ([PLAN_jet_source.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/notes/PLAN_jet_source.md)) is not implemented. These are listed in [README_Iter_LogLo.md](https://github.com/glacier-hic/glacier-ml-fno/blob/main/docs/README_Iter_LogLo.md) §9.
