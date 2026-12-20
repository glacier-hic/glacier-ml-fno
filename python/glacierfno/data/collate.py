"""Batched ``collate_fn`` — normalise + window + to-tensor, once per batch.

Replaces the per-event ``transform`` + first-tau-repeat that the old
``_FluidDatasetH5Base.__getitem__`` ran on every single event
(the removed ``fluid_datasets.py``).  Because ``Normalizer.transform`` is elementwise per
``(eta, tau)``, the batched result is bit-for-bit identical to the per-event
path (within fp tolerance).  See ``DATA_PIPELINE_PLAN.md`` §8.

The collate is a small *callable class* (not a closure) so it pickles cleanly —
required when the DataLoader uses the ``spawn`` / ``forkserver`` start method
(the macOS default), which pickles ``collate_fn`` to each worker.

Windowing (PLAN_iterative_rollout.md §8 B', Tier 1)
---------------------------------------------------
There are only **two genuinely distinct modes**, not four.  ``trajectory`` is the
odd one out — its input carries no time information at all.  Everything
autoregressive is one parameterized window ``(W, start, loss_positions)``:

    mode              x                          y                        history
    ----------------  -------------------------  -----------------------  -------
    trajectory (def)  repeat(batch[...,:1],T-1)  batch[..., 1:T]          none
    autoregressive    batch[..., :T-1]           batch[..., 1:T]          up to k
    window(W)         batch[..., s:s+W]          batch[..., s+1:s+W+1]    up to W-1
    pair              batch[..., k:k+1]          batch[..., k+1:k+2]      none

so ``pair`` is ``window(1)``, ``autoregressive`` is ``window(T-1)`` with
``start='zero'``, and random sub-windows are ``window(W)`` with a sampled start.
Only the parameterized form is implemented; the names are presets.

**Loss positions are a separate, real choice.**  Supervising all ``W`` positions
gives ``W`` training signals per forward pass instead of one — strictly more
signal for the same compute, and it matches growing-prefix rollout, where
training position ``n`` sees exactly what rollout step ``n`` sees.  Supervising
only the last gives fewer signals but each is produced under the condition
inference will meet, which is what sliding-window rollout needs.  Default
``'all'``, because the receptive field at ``n_layers=7`` (128 > T=38) makes
growing-prefix the only in-distribution rollout anyway (§8 D).

**Tier 1 draws one start per batch**, not per sample -- ``per_sample_start:
false``, the default.  That is enough for a first experiment and is why ``tau``
is emitted as a key: the model's stored grid cannot follow a moving start, so the
collate hands it the right one.

**Tier 2** (``per_sample_start: true``) **enumerates** the starts rather than
sampling them: ``WindowIndexDataset`` makes ``(event, start)`` the index space, so
every legal start is visited exactly once per epoch and ``start`` -- a Tier 1 key
naming the one start a batch shares -- is rejected as having no effect.  What is
still shuffled is the *order*: ``BlockBatchSampler`` permutes the event blocks,
while tau runs in ascending order within an event.  The
dataset becomes ``WindowIndexDataset`` and hands the collate ``(event, s)``
tuples; the collate stacks and normalises the whole trajectories exactly as
before, then gathers each sample's window with ``np.take_along_axis``.  ``tau``
is then emitted per sample, shape ``(B, W)`` rather than ``(W,)``, and the tau/eta
embeddings accept both.  This is what makes an epoch cover every ``(event, tau)``
pair instead of one per event, and what lets a batch mix tau values -- the ``a2``
correlation hazard of §5a/§5b.  It is a no-op at the ``autoregressive`` end, where
``n_starts == 1``.
"""

import numpy as np

try:                       # training only: the inference path (FnoPredictor's MLX backend)
    import torch           # imports glacierfno.data without PyTorch
except ImportError:
    torch = None

from ..norm_utils import normalizer_is_active, N_FIELDS

#: Windowing modes whose ``x`` carries the real state at each tau position.
#: ``trajectory`` is excluded — its input is a constant repeat of tau_0.
AR_MODES = ('autoregressive', 'window', 'pair')
MODES = ('trajectory',) + AR_MODES

#: Model types that cannot leak under autoregressive windowing, because they
#: either mix tau causally (past-only) or do not mix tau at all.
#:
#: The trap (§7c) is specific to targets overlapping inputs.  Plain ``FNO`` takes
#: a joint ``rfftn`` over all four axes *including* tau, so output position k has
#: access to input position k+1 — which **is** ``y_k``.  A one-step shift along
#: tau is a per-mode phase factor, i.e. something the spectral weights can
#: represent directly, so the model can be scored on information no forward
#: operator should have.  ``causal_fno4d*`` mix tau with left-only padding;
#: ``loglo_tau_eta`` (default ``causal=False``) does not mix tau at all, T being
#: a pure batch axis.
#:
#: *Measured, so the claim is not overstated.*  On 8 real events (spatial/4,
#: tau_stride 2, T=20, LpLoss d=4) an ``fno`` trained 300 steps reaches **1.15**
#: under ``autoregressive`` against **2.30** under ``trajectory``, and is ~2x
#: faster to get there (3.3 vs 6.5 at step 100).  The plan's stated positive
#: control — "training loss goes to ~0 within one epoch" — does **not**
#: reproduce: mode truncation and the pointwise nonlinearity stop the network
#: forming an exact shift, and the trained model also beats pure copy-forward
#: (LpLoss 11.0) by a wide margin, so it is not purely degenerate.  The hazard is
#: therefore "a large silent shortcut", not "total collapse" — still
#: disqualifying for a model meant to learn dynamics, and still a hard error,
#: because the shortcut is invisible in the loss curve.
TAU_SAFE_MODEL_TYPES = ('causal_fno4d', 'causal_fno4d_tau_eta', 'loglo_tau_eta')

#: Model types whose temporal convolution is always present -- there is no flag
#: to turn it off, unlike ``loglo_tau_eta``'s ``causal``.
ALWAYS_CAUSAL_MODEL_TYPES = ('causal_fno4d', 'causal_fno4d_tau_eta')

_DEFAULT_WINDOWING = {'mode': 'trajectory', 'window': None,
                      'start': 'zero', 'loss_positions': 'all',
                      'per_sample_start': False, 'skip_freezeout': True}


def _effective_window(cfg):
    """W implied by a windowing mapping, or None when it depends on T."""
    mode = cfg['mode']
    if mode == 'pair':
        return 1
    if mode == 'window':
        return None if cfg['window'] is None else int(cfg['window'])
    return None                      # trajectory / autoregressive: W = T-1 > 1


def validate_windowing(windowing, model_type, model_cfg=None):
    """Reject a windowing/model combination that would leak **or be inert**,
    before any data is read.  Returns the windowing mapping unchanged.

    An autoregressive window under a non-tau-safe model type lets the network be
    scored on information it should not have, and the loss curve looks *better*
    rather than broken — so it is a hard error rather than a warning (§7c).
    Loss-on-last is exempt whatever the architecture: the supervised target
    ``u_{s+W}`` is simply not in the input, so there is nothing to copy.
    """
    cfg = dict(_DEFAULT_WINDOWING, **(windowing or {}))
    mcfg = dict(model_cfg or {})
    mode = cfg['mode']
    if mode not in MODES:
        raise ValueError(f'windowing.mode must be one of {MODES}, got {mode!r}')

    # -- an inert temporal conv ------------------------------------------------
    # With left-only padding and a length-1 input, every history tap multiplies a
    # padding zero, so the dilated causal Conv1d reduces EXACTLY to a pointwise
    # channel map W_last @ x + b.  The model is then Markovian carrying
    # n_layers*(C*C*K + C) parameters that mix channels and nothing else, and it
    # is out of distribution under growing-prefix rollout, which supplies real
    # history it never saw (measured 36-76% at the last position).
    #
    # This is a hard error rather than a warning because of where it bites: the
    # 2x2 of PLAN_LogLo_CNO.md §5a crosses {causal on/off} with {LOGLO branches
    # on/off}, and PLAN_next_steps.md §4 prefers "the one-step regime" for it.
    # Run at W = 1 the causal cells become "the other cell plus a pointwise map",
    # the tau-mixing axis collapses, and the interaction term measures nothing --
    # a vacuous result that looks like a real one.
    is_causal = (model_type in ALWAYS_CAUSAL_MODEL_TYPES
                 or bool(mcfg.get('causal', False)))
    if is_causal and _effective_window(cfg) == 1 and not mcfg.get('allow_inert_causal'):
        flag = ("set causal: false"
                if model_type == 'loglo_tau_eta'
                else "use model_type: loglo_tau_eta with causal: false, which has "
                     "no temporal stage at all")
        raise ValueError(
            f"windowing.mode {mode!r} gives a window of 1, and {model_type!r} "
            f"mixes tau causally -- so its temporal convolution sees only left "
            f"padding and degenerates exactly to a pointwise channel map.  The "
            f"tau-mixing it exists for is absent, and a model trained this way is "
            f"out of distribution under growing-prefix rollout.\n"
            f"For one-step training {flag}.  To keep tau mixing, use "
            f"mode: window with window > 1 (and deploy with a sliding window of "
            f"the same width) or mode: autoregressive (and deploy with a growing "
            f"prefix).\n"
            f"If you really want the extra pointwise parameters as an ablation, "
            f"set allow_inert_causal: true in the model's config block.")

    # -- target leakage --------------------------------------------------------
    if mode == 'trajectory' or cfg.get('loss_positions', 'all') == 'last':
        return windowing
    if model_type not in TAU_SAFE_MODEL_TYPES:
        raise ValueError(
            f"windowing.mode {mode!r} with model_type {model_type!r} leaks: the "
            f"target y_k sits at tau index k+1 of the input, and {model_type!r} "
            f"mixes tau non-causally (a joint rfftn over all four axes), so "
            f"output position k can read it.  A one-step tau shift is a per-mode "
            f"phase factor the spectral weights can represent, so the loss "
            f"improves by using information no forward operator has — and the "
            f"curve looks better, not broken, which is why this is fatal rather "
            f"than merely noisy.\n"
            f"Use a tau-safe model_type {TAU_SAFE_MODEL_TYPES}, or set "
            f"windowing.loss_positions: last (the target is then outside the "
            f"input and no architecture can leak), or windowing.mode: trajectory.")
    return windowing


def resolve_windowing(windowing, time_steps):
    """Normalise a YAML ``windowing:`` mapping into an explicit parameter set.

    Presets resolve to the single parameterized form; every default is made
    explicit so the collate never has to re-infer anything, and so the resolved
    dict can be logged and stored verbatim.

    Parameters
    ----------
    windowing : dict | None
        ``{mode, window, start, loss_positions}``; ``None`` means the default
        ``trajectory``, which reproduces the pre-windowing behaviour exactly.
    time_steps : int
        Full tau length T of an event, as read from the dataset.

    Returns
    -------
    dict with keys ``mode``, ``window`` (W), ``start``, ``loss_positions``,
    ``n_starts``.
    """
    cfg = dict(_DEFAULT_WINDOWING, **(windowing or {}))
    unknown = set(cfg) - set(_DEFAULT_WINDOWING)
    if unknown:
        raise ValueError(f'unknown windowing keys: {sorted(unknown)}; '
                         f'valid keys are {sorted(_DEFAULT_WINDOWING)}')

    mode, W = cfg['mode'], cfg['window']
    start, loss_positions = cfg['start'], cfg['loss_positions']
    per_sample = bool(cfg['per_sample_start'])
    T = int(time_steps)
    if mode not in MODES:
        raise ValueError(f'windowing.mode must be one of {MODES}, got {mode!r}')
    if T < 2:
        raise ValueError(f'need at least 2 tau steps to build a window, got T={T}')

    if per_sample and mode == 'trajectory':
        raise ValueError(
            "windowing.per_sample_start has no meaning for mode 'trajectory': "
            'its input is a constant tau_0 repeat, so there is no window to '
            'start anywhere.')
    if mode == 'trajectory':
        if W not in (None, T - 1):
            raise ValueError("windowing.window is not configurable for mode "
                             "'trajectory' (the input is a constant tau_0 repeat "
                             f"of length T-1 = {T - 1}); got window={W}")
        if loss_positions != 'all':
            raise ValueError("windowing.loss_positions must be 'all' for mode "
                             "'trajectory' — every output position is a separate "
                             "prediction f(u_0, tau_k), so there is no 'last'.")
        W, start = T - 1, 'zero'
    elif mode == 'autoregressive':
        if W not in (None, T - 1):
            raise ValueError("mode 'autoregressive' is window(T-1) with start=0; "
                             f"got window={W}.  Use mode: window to pick W.")
        if start not in (None, 'zero'):
            raise ValueError("mode 'autoregressive' fixes start='zero' (the whole "
                             "trajectory is the window).  Use mode: window for a "
                             "sampled start.")
        W, start = T - 1, 'zero'
    elif mode == 'pair':
        if W not in (None, 1):
            raise ValueError(f"mode 'pair' is window(1); got window={W}")
        W = 1
        # start='zero' would make every sample the same tau_0 pair, so `pair`
        # defaults to a sampled start.  An explicit start is always honoured.
        if 'start' not in (windowing or {}):
            start = 'random'
    else:  # window
        if W is None:
            raise ValueError("mode 'window' requires windowing.window: <W>")
        W = int(W)

    if not 1 <= W <= T - 1:
        raise ValueError(f'window W must satisfy 1 <= W <= T-1 = {T - 1}, got {W}')
    if start not in ('zero', 'random'):
        raise ValueError(f"windowing.start must be 'zero' or 'random', got {start!r}")
    # (per_sample_start resolves start to the 'enumerated' sentinel below.)
    if loss_positions not in ('all', 'last'):
        raise ValueError("windowing.loss_positions must be 'all' or 'last', "
                         f'got {loss_positions!r}')

    n_starts = T - W
    if per_sample and n_starts == 1:
        # autoregressive is window(T-1): there is exactly one legal start, so
        # Tier 2 has nothing to vary.  Say so rather than silently doing nothing.
        raise ValueError(
            f"windowing.per_sample_start is a no-op for mode {mode!r}: W = {W} "
            f'leaves only one legal start (n_starts = 1).  Use mode: window with '
            f'W < T-1, or mode: pair.')
    if per_sample:
        # Tier 2 ENUMERATES the starts -- WindowIndexDataset makes (event, start)
        # the index space, so every legal start is visited once per epoch and no
        # start is ever drawn.  `start` is a Tier 1 key: it picks the single start
        # a batch shares.  Requiring or accepting it here would imply sampling
        # where there is enumeration, so it is rejected rather than ignored.
        if 'start' in (windowing or {}):
            raise ValueError(
                f"windowing.start ({start!r}) has no effect with "
                f'per_sample_start: true.  Tier 2 enumerates every legal start -- '
                f'the dataset becomes (event, start) with '
                f'n_events x {n_starts} entries and each is visited once per '
                f'epoch -- so nothing is sampled.  Remove windowing.start, or '
                f'remove per_sample_start to go back to one drawn start per '
                f'batch.')
        start = 'enumerated'
    return {'mode': mode, 'window': W, 'start': start,
            'loss_positions': loss_positions, 'n_starts': n_starts,
            'per_sample_start': per_sample,
            'skip_freezeout': bool(cfg['skip_freezeout'])}


class _Collate:
    """Picklable batched collate: stack -> normalise -> window -> to-tensor."""

    def __init__(self, normalizer, time_steps, backend, *,
                 win=None, grid_params=None, seed=0):
        self.expand_input = True      # trajectory x as a stride-0 view (not with pin_memory)
        self.normalizer = normalizer
        self.T = int(time_steps)
        self.backend = backend
        self.apply_norm = normalizer_is_active(normalizer)
        self.is_torch = backend == 'torch'

        # Resolution happens once, in make_collate, so presets cannot be
        # re-resolved from already-defaulted values (which would lose, e.g.,
        # whether `pair` had an explicit start).
        self.win = win if win is not None else resolve_windowing(None, self.T)
        self.mode = self.win['mode']
        self.W = self.win['window']
        self.start = self.win['start']
        self.loss_positions = self.win['loss_positions']

        # Physical tau grid, so a sampled start can be labelled.  Absent for the
        # trajectory default, which needs no extra keys.
        self.tau_min = None if grid_params is None else float(grid_params['tau_min'])
        self.dtau = None if grid_params is None else float(grid_params['dtau'])
        self.seed = int(seed)
        self._rng = None            # built lazily, per worker process

    # -- picklability: an RNG must not be shared across forked workers --------
    def __getstate__(self):
        state = self.__dict__.copy()
        state['_rng'] = None
        return state

    @property
    def rng(self):
        if self._rng is None:
            info = None if torch is None else torch.utils.data.get_worker_info()
            wid = 0 if info is None else info.id
            self._rng = np.random.default_rng(self.seed + 7919 * wid)
        return self._rng

    def _pick_start(self):
        """One start per batch (Tier 1).  ``n_starts = T - W`` so the target
        ``s+W`` stays inside the trajectory."""
        if self.start == 'zero':
            return 0
        return int(self.rng.integers(0, self.win['n_starts']))

    def _to_backend(self, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        return torch.from_numpy(arr) if self.is_torch else arr

    @staticmethod
    def _gather(batch, starts, width):
        """Per-sample window: sample i takes slices ``starts[i] .. +width-1``.

        ``np.take_along_axis`` broadcasts the size-1 axes, so this is one
        vectorised gather over the already-normalised batch -- the normalise-then-
        slice order that makes a window equal slice k of the full-sequence
        normalisation is preserved exactly.
        """
        idx = starts[:, None] + np.arange(width)               # (B, width)
        return np.take_along_axis(batch, idx[:, None, None, None, None, :], axis=-1)

    def __call__(self, items):
        T = self.T
        # Tier 2 hands over (event, start) tuples; Tier 1 hands over bare events.
        shared = None
        whole = getattr(items, 'whole', None)                  # FluidDataset.__getitems__:
        if torch is not None and isinstance(whole, torch.Tensor):  # one batch array already;
            shared, batch, starts = whole, whole.numpy(), None # in a worker, shared memory
        elif isinstance(whole, np.ndarray):
            batch, starts = whole, None
        elif isinstance(items[0], tuple):
            events, starts = zip(*items)
            starts = np.asarray(starts, dtype=np.intp)
            batch = np.stack(events, axis=0)
        else:
            starts = None
            batch = np.stack(items, axis=0)                    # (B, F, nx, ny, neta, ntau)
        if batch.dtype != np.float32:
            batch, shared = batch.astype(np.float32), None
        if self.apply_norm:
            # one vectorised call, in place: the stacked batch is ours
            batch = self.normalizer.transform(batch, inplace=True)
            if shared is not None and batch.shape != tuple(shared.shape):
                # normalization.event_scale returns a new (5-channel) array: the shared
                # buffer holds the data before the per-event division, so drop it
                shared = None

        if self.mode == 'trajectory':
            # Byte-for-byte the pre-windowing path: no extra keys, so nothing
            # downstream of the default config changes.
            # No host copies, for both backends: x is frame 0 expanded along tau (a
            # stride-0 view, 1/T of the batch) and y a view of the batch, as torch
            # tensors, so a worker hands them over in shared memory, not by pickling.
            # torch: the device copy makes them dense; a pinned loader cannot pin a
            # stride-0 view, so there x is materialised (build_dataloaders sets
            # expand_input from pin_memory). MLX: the trainer takes the tensors as numpy
            # views and broadcasts x in MLX (neuralop_mlx Trainer._as_array).
            b = shared if shared is not None else torch.from_numpy(batch)
            x = torch.from_numpy(np.ascontiguousarray(batch[..., :1]))
            x = x.expand(*batch.shape[:-1], T - 1)
            # normalization.event_scale: the input carries log(s) as a fifth channel,
            # the target only the four fields
            y = b[:, :N_FIELDS, ..., 1:T] if b.shape[1] > N_FIELDS else b[..., 1:T]
            return {'x': x if self.expand_input else x.contiguous(), 'y': y}

        W = self.W
        if starts is None:
            # Tier 1: one start for the whole batch.
            s = self._pick_start()
            x = batch[..., s:s + W]
            y = (batch[..., s + 1:s + W + 1] if self.loss_positions == 'all'
                 else batch[..., s + W:s + W + 1])
            tau = None if self.tau_min is None else \
                self.tau_min + self.dtau * (s + np.arange(W))
        else:
            # Tier 2: each sample its own start, gathered after normalisation.
            if starts.max() >= self.win['n_starts'] or starts.min() < 0:
                raise ValueError(
                    f'window starts {starts.min()}..{starts.max()} fall outside '
                    f"[0, {self.win['n_starts'] - 1}] for W={W}, T={T}")
            x = self._gather(batch, starts, W)
            y = (self._gather(batch, starts + 1, W) if self.loss_positions == 'all'
                 else self._gather(batch, starts + W, 1))
            # (B, W): the tau labels now differ per sample, and the tau/eta
            # embeddings accept a batched grid for exactly this reason.
            tau = None if self.tau_min is None else \
                self.tau_min + self.dtau * (starts[:, None] + np.arange(W))

        out = {'x': self._to_backend(x), 'y': self._to_backend(y),
               'u0': self._to_backend(batch[..., :1])}
        if tau is not None:
            # Input-labelled, matching _model.tau_grid_origin for the AR modes:
            # position k of x holds the real state u_{s+k}.
            out['tau'] = self._to_backend(tau)
        return out


def make_collate(normalizer, time_steps, backend, windowing=None,
                 grid_params=None, seed=0):
    """Build a picklable ``collate_fn``.

    Parameters
    ----------
    normalizer : Normalizer | None
        Applied (vectorised) to the whole stacked batch.  ``None``, or a
        ``name == 'none'`` normalizer with the raw vz target, is a no-op.
    time_steps : int
        Full tau length T of an event.  Under the ``trajectory`` default the
        input is the first tau step repeated ``T-1`` times and the target is tau
        steps ``1..T-1``; under a window it bounds the legal starts.
    backend    : str
        ``"torch"`` -> torch tensors; otherwise float32 numpy arrays (the MLX
        trainer converts to ``mx.array``).
    windowing  : dict | None
        ``{mode, window, start, loss_positions}``; ``None`` is the
        ``trajectory`` default, which reproduces the previous behaviour exactly.
        See the module docstring.
    grid_params : dict | None
        ``tau_min``/``dtau`` of the *effective* (post-downsample) grid.  Required
        for a sampled start, which needs the batch's tau labels emitted with it.
    seed : int
        Base seed for the start sampler; each DataLoader worker offsets it.
    """
    win = resolve_windowing(windowing, time_steps)
    if getattr(normalizer, 'event_scale', None) and win['mode'] != 'trajectory':
        raise ValueError(f"normalization.event_scale works with windowing.mode trajectory "
                         f"only; got {win['mode']!r}")
    if win['start'] != 'zero' and grid_params is None:
        raise ValueError(
            f"windowing.start {win['start']!r} needs grid_params (tau_min/dtau): "
            "the tau grid moves with the start, and a model with a stored tau "
            "embedding would silently read the wrong tau for every batch.")
    return _Collate(normalizer, time_steps, backend, win=win,
                    grid_params=grid_params, seed=seed)
