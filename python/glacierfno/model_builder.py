"""glacierfno.model_builder -- the shared FNO model selector (``build_model``).

Until 0.3 this was ``workflow_torch/_model.py``, which now re-exports it.  train.py,
resume.py, evaluate.py and :class:`glacierfno.inference.FnoPredictor` must build the
model identically — otherwise a checkpoint trained with one construction will not load cleanly into another.
Keeping one builder guarantees that.

Every model_type is returned bare — there is no wrapper.  ``causal_fno4d_tau_eta``
used to be wrapped in a small ``nn.Module`` that pinned tau/eta so callers could
write ``model(x)``; that wrapper is removed, because the forwards now absorb
``**kwargs`` (0a) and ``CausalFNO4DTauEta`` rebuilds the identical grid from its
stored ``tau_min``/``dtau``/``eta_min``/``deta``.  The wrapper bought nothing and
cost two things: it re-keyed the state dict ``m.*``, and it was not a
``BaseModel``, so ``Trainer.checkpoint()`` died on the missing ``save_checkpoint``
— a causal run could train but never save.  This is also what
PLAN_LogLo_CNO.md §4 prescribes for the LOGLO trunk, so the two agree.

The ``glacierfno`` package must be installed (``pip install -e python``) for the
``training_utils`` import used by the embedding-grid save.

Tau-grid convention (PLAN_iterative_rollout.md §8 C, PLAN_learned_norm_deviations.md
0b).  The pinned tau vector must label the slices the model is actually asked
about, which depends on the windowing mode:

  * ``trajectory``    — x is tau_0 repeated, y = batch[..., 1:T].  The only
    informative label is the *target* tau, so the grid is **output-labeled**:
    ``tau_min + [1..T-1]*dtau``.
  * autoregressive modes (``autoregressive`` / ``window`` / ``pair``) — position
    k of x holds the real state u_k, so the grid is **input-labeled**:
    ``tau_min + [0..W-1]*dtau``.

Before this fix the grid was input-labeled unconditionally, leaving ``trajectory``
one ``dtau`` low.  Harmless while nothing reads tau physically (a monotone
relabeling the network learns around), wrong the moment anything does — which is
exactly what a learned envelope will do.
"""

from neuralop.models import FNO

# Windowing modes whose x carries the real state at each position, so the tau
# grid labels the *input* slice rather than the target.
_AR_MODES = ('autoregressive', 'window', 'pair')


def tau_grid_origin(tau_min, dtau, windowing_mode='trajectory'):
    """Physical tau of slice 0 of the tensor the model sees.

    See the module docstring for the convention.  ``start``-offset windows are
    handled by the collate emitting a per-batch ``tau`` key rather than by
    shifting this pinned grid (one grid cannot cover a random start).
    """
    mode = (windowing_mode or 'trajectory')
    if mode == 'trajectory':
        return float(tau_min) + float(dtau)      # output-labeled
    if mode in _AR_MODES:
        return float(tau_min)                    # input-labeled
    raise ValueError(
        f"Unknown windowing mode {mode!r}. "
        f"Must be 'trajectory' or one of {_AR_MODES}.")


def _warn_causal_window(window, receptive_field, windowing_mode, log):
    """Flag a causal temporal conv that will not see the history it is for.

    With left-only padding and a length-1 input, every history tap multiplies a
    padding zero, so the dilated causal Conv1d reduces *exactly* to a pointwise
    channel map ``W_last @ x + b`` — the temporal stage is inert and the model is
    Markovian with extra parameters.  Worse, a model trained that way has never
    seen a real prefix, and growing-prefix rollout hands it one at every step:
    measured 36-76% relative difference at the last position between "no history"
    and "full prefix" on an untrained net.

    Train and deployment have to agree on how much real history the conv sees.
    Two consistent pairings: ``autoregressive`` (W = T-1) with growing-prefix
    rollout, or ``window(W)`` with random starts and a sliding window of the same
    W.  Training at one W and rolling a growing prefix is a mismatch unless
    W = T-1.
    """
    if window <= 1:
        log('[WARN] causal=True with a window of 1: the temporal conv sees only '
            'left padding, so it degenerates exactly to a pointwise channel map '
            'and the model is Markovian with ~n_layers*(C*C*K + C) extra '
            'parameters.  Use causal=False for one-step training, or a window '
            '> 1 if tau mixing is the point.  A model trained here is also out '
            'of distribution under growing-prefix rollout, which supplies real '
            'history it never saw.')
    elif window < receptive_field:
        log(f'[NOTE] causal=True with window {window} < temporal receptive field '
            f'{receptive_field}: the deeper taps always see left padding.  That '
            f'is self-consistent only if deployment uses the SAME window — a '
            f'sliding window of {window}, not a growing prefix.  Train with '
            f'start: random so the padding consistently means "unknown prior '
            f'history", or use mode: autoregressive with growing-prefix rollout.')


def embedding_scales(cfg, *, tau_origin, dtau, n_tau, eta_min, deta, n_eta,
                     recorded=None, log=print, tau_max_default=12.4):
    """Set ``cfg['eta_max']`` (and check ``tau_max``) for the sinusoidal tau/eta embedding.

    The embedding is ``sin/cos(pi * x / x_max)``: it repeats every ``2 * x_max``, so the
    coordinates of a grid are told apart only if the grid spans less than ``2 * x_max``.
    The constructors' ``eta_max`` default (4.0) is narrower than the eta grids in use
    (FNO4d's d+Au files reach ``|eta_s| = 5``, glacier's Au+Au files 4.84): the embedding
    wraps past ``|eta| = 4``, ``eta_s = -4.84`` is embedded as the coordinate +3.16, and the
    outer cells take embeddings of cells near the other side.

    ``eta_max``: a value the config sets is kept (with a warning if the grid reaches past
    it); a missing one is the value recorded at training time (``recorded``, the run's
    embedding_grid.json: resume and evaluation keep what the model was trained with), else
    the eta grid's outer cell edge, rounded up to 0.01.

    ``tau_max``: the config's, else the recorded one, else the constructor default
    (``tau_max_default``). Not taken from the grid: in windowed modes ``n_tau`` is the
    window, not the trajectory. A warning when the tau grid seen here reaches past it.
    Returns ``cfg`` (a new dict).
    """
    import math
    cfg = dict(cfg or {})
    eta_edge = max(abs(eta_min - 0.5 * deta), abs(eta_min + (n_eta - 0.5) * deta))
    if 'eta_max' in cfg:
        src = 'config'
    elif recorded is not None and 'eta_max' in recorded:
        cfg['eta_max'], src = float(recorded['eta_max']), 'recorded at training (embedding_grid.json)'
    else:
        cfg['eta_max'], src = math.ceil(eta_edge * 100) / 100, "the eta grid's outer edge"
    log(f"eta_max: {cfg['eta_max']:g} ({src})")
    if recorded is not None and 'tau_max' in recorded and 'tau_max' not in cfg:
        cfg['tau_max'] = float(recorded['tau_max'])
    for key, value, span in (('eta_max', float(cfg['eta_max']), (n_eta - 1) * deta),
                             ('tau_max', float(cfg.get('tau_max', tau_max_default)),
                              (n_tau - 1) * dtau)):
        if span >= 2 * value:
            log(f'[WARN] {key}={value:g}: the sinusoidal embedding repeats every {2 * value:g}, '
                f'and the grid spans {span:g}, so coordinates {2 * value:g} apart look alike '
                f'to the model; set {key} above {span / 2:g}'
                + (" (or leave it out: the grid's edge is the default)" if key == 'eta_max' else ''))
    return cfg


PADDING_AXES = ('x', 'y', 'eta', 'tau')


def parse_domain_padding(value):
    """The ``domain_padding`` config key as a list ``[x, y, eta, tau]``, or None for none.

    Accepts None or 0 (no padding), one number (every axis), a list or tuple of four,
    or a dict of axis names (missing axes 0), each a fraction >= 0 of that axis's
    length padded on BOTH sides (neuralop's DomainPadding, in hidden-channel space
    after the lifting layer, cropped before the projection).
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f'domain_padding must be a number, a list or a dict; got {value!r}')
    if isinstance(value, (int, float)):
        pad = [float(value)] * 4
    elif isinstance(value, dict):
        unknown = set(value) - set(PADDING_AXES)
        if unknown:
            raise ValueError(f'domain_padding: unknown axes {sorted(unknown)}; '
                             f'use {PADDING_AXES}')
        pad = [float(value.get(a, 0.0)) for a in PADDING_AXES]
    elif isinstance(value, (list, tuple)):
        if len(value) != 4:
            raise ValueError(f'domain_padding: a list needs 4 entries {PADDING_AXES}; '
                             f'got {len(value)}')
        pad = [float(v) for v in value]
    else:
        raise TypeError(f'domain_padding must be a number, a list or a dict; got {value!r}')
    if any(p < 0 or p > 1 for p in pad):
        raise ValueError(f'domain_padding fractions must be in [0, 1]; got {pad}')
    return pad if any(p > 0 for p in pad) else None


def build_model(model_type, *, n_modes, hidden_channels, device,
                sample_x_shape=None, grid_params=None, causal_cfg=None,
                loglo_cfg=None, model_dir=None, save_embedding=False, log=print,
                windowing_mode='trajectory', recorded_grid=None, domain_padding=None,
                output_gate=None, factorization=None, rank=1.0):
    """Build the selected model and move it to ``device``.

    Parameters
    ----------
    model_type   : {'fno', 'causal_fno4d', 'causal_fno4d_tau_eta', 'loglo_tau_eta'}
    n_modes      : list[int]            Fourier modes (spatial = first 3 for causal).
    hidden_channels : int
    device       : torch.device
    sample_x_shape : tuple | None       (B, C, nx, ny, neta, T) — required for
        causal_fno4d_tau_eta and loglo_tau_eta (gives n_eta, n_tau for the
        tau/eta embedding).
    grid_params  : dict | None          tau_min/dtau/eta_min/deta — required for
        the tau/eta-embedding types.  Pass the *effective* (post-downsample) grid.
    causal_cfg   : dict | None          extra kwargs for the CausalFNO4D variants.
    loglo_cfg    : dict | None          extra kwargs for LogLoTauEta (patch_size,
        n_layers, causal, n_modes_spatial, ...).
    model_dir    : str | None           where to write embedding_grid.json.
    recorded_grid : dict | None         a training run's embedding_grid.json (resume,
        evaluation): its tau_max/eta_max fill those the config leaves out.
    save_embedding : bool               write the embedding grid (training only).
    log          : callable             logger (defaults to print).
    domain_padding : number | list | dict | None   fno only: the fraction of each axis
        [x, y, eta, tau] zero-padded on both sides inside the network (after lifting,
        cropped before projection), so the periodic wrap of the Fourier layers falls in
        cells that are not scored; see ``parse_domain_padding``.
    output_gate  : None | 'all' | 'velocity'   fno only: a learned gate on the fireball's
        support (``glacierfno.gated_fno.GatedFNO``): one extra output channel, through a
        sigmoid, multiplies all fields or the velocities only.  None: the plain FNO.
    factorization : None | 'tucker' | 'cp' | 'tt'   fno only: a factorized spectral weight
        (tltorch) of relative ``rank`` (e.g. 0.15), instead of the dense one.  Trains in
        PyTorch only: MLX runs such a model (densified on loading) but cannot train it.
    rank         : float                the factorization's rank (fraction of the dense size).
    windowing_mode : str                'trajectory' (default) | 'autoregressive' |
        'window' | 'pair'.  Selects the tau-grid labeling — see the module
        docstring.  Must match the collate the loaders were built with, or the
        embedding sees tau values one dtau off the data.

    Returns
    -------
    neuralop.models.base_model.BaseModel
        The model itself — no wrapper, so ``save_checkpoint`` / ``from_checkpoint``
        and the plain state-dict keys are available for every model_type.
    """
    causal_cfg = causal_cfg or {}
    loglo_cfg = dict(loglo_cfg or {})
    padding = parse_domain_padding(domain_padding)
    if padding is not None and model_type != 'fno':
        raise ValueError(f'domain_padding is implemented for model_type fno only; '
                         f'got {model_type!r} with domain_padding={padding}')
    output_gate = None if output_gate in (None, False, 'none', 'None') else str(output_gate)
    factorization = (None if factorization in (None, False, 'dense', 'none', 'None')
                     else str(factorization).lower())
    if (output_gate is not None or factorization is not None) and model_type != 'fno':
        raise ValueError(f'output_gate and factorization are implemented for model_type fno '
                         f'only; got {model_type!r} with output_gate={output_gate!r}, '
                         f'factorization={factorization!r}')

    if model_type == 'fno':
        if padding is not None:
            log(f'domain_padding:   {dict(zip(PADDING_AXES, padding))} (fraction per side)')
        kw = dict(in_channels=4, out_channels=4,
                  n_modes=n_modes, hidden_channels=hidden_channels,
                  projection_channel_ratio=2, domain_padding=padding)
        if factorization is not None:
            log(f'factorization:    {factorization}, rank {float(rank):g}')
            kw.update(factorization=factorization, rank=float(rank))
        if output_gate is not None:
            from .gated_fno import GatedFNO
            log(f'output_gate:      {output_gate} (a sigmoid gate on the fireball support)')
            return GatedFNO(gate=output_gate, **kw).to(device)
        return FNO(**kw).to(device)

    if model_type == 'causal_fno4d':
        from neuralop.models import CausalFNO4D
        model = CausalFNO4D(
            in_channels=4, out_channels=4,
            hidden_channels=hidden_channels,
            n_modes_spatial=tuple(n_modes[:3]),
            **causal_cfg,
        ).to(device)
        log(f'CausalFNO4D temporal_receptive_field: {model.temporal_receptive_field}')
        return model

    if model_type == 'causal_fno4d_tau_eta':
        from neuralop.models import CausalFNO4DTauEta
        from neuralop.models.causal_fno_4d import make_tau_tensor, make_eta_tensor
        if sample_x_shape is None or grid_params is None:
            raise ValueError(
                "model_type 'causal_fno4d_tau_eta' requires sample_x_shape and grid_params")
        n_eta = sample_x_shape[-2]     # Z after slicing/downsample
        n_tau = sample_x_shape[-1]     # T after windowing
        # 0b: label the slices the model is actually asked about (see module docstring).
        tau_origin = tau_grid_origin(grid_params['tau_min'], grid_params['dtau'],
                                     windowing_mode)
        # Built here only to cross-check the grid the model will rebuild itself
        # from tau_min/dtau at forward time, and to log its endpoints.
        tau_vec = make_tau_tensor(tau_origin, grid_params['dtau'], n_tau, device=device)
        eta_vec = make_eta_tensor(grid_params['eta_min'], grid_params['deta'], n_eta, device=device)
        causal_cfg = embedding_scales(
            causal_cfg, tau_origin=tau_origin, dtau=float(grid_params['dtau']), n_tau=n_tau,
            eta_min=float(grid_params['eta_min']), deta=float(grid_params['deta']),
            n_eta=n_eta, recorded=recorded_grid, log=log)
        base = CausalFNO4DTauEta(
            in_channels=4, out_channels=4,
            hidden_channels=hidden_channels,
            n_modes_spatial=tuple(n_modes[:3]),
            tau_min=tau_origin, dtau=float(grid_params['dtau']),
            eta_min=float(grid_params['eta_min']), deta=float(grid_params['deta']),
            **causal_cfg,
        ).to(device)
        log(f'CausalFNO4DTauEta temporal_receptive_field: {base.temporal_receptive_field}')
        log(f'tau grid ({windowing_mode}): origin={tau_origin:g} '
            f'dtau={float(grid_params["dtau"]):g} n_tau={n_tau} '
            f'-> [{tau_vec[0]:g} .. {tau_vec[-1]:g}]')
        log(f'eta grid: [{eta_vec[0]:g} .. {eta_vec[-1]:g}] n_eta={n_eta}')
        if save_embedding and model_dir is not None:
            from glacierfno.training_utils import save_embedding_grid
            save_embedding_grid(
                model_dir, 'CausalFNO4DTauEta',
                grid_params['tau_min'], grid_params['dtau'], n_tau, base.tau_max,
                grid_params['eta_min'], grid_params['deta'], n_eta, base.eta_max,
                windowing_mode=windowing_mode, tau_origin=tau_origin,
            )
            log(f'embedding grid  →  {model_dir}/embedding_grid.json')

        return base

    if model_type == 'loglo_tau_eta':
        from neuralop.models import LogLoTauEta
        from neuralop.models.loglo_tau_eta import eta_band_limit
        if sample_x_shape is None or grid_params is None:
            raise ValueError(
                "model_type 'loglo_tau_eta' requires sample_x_shape and grid_params")
        n_eta = sample_x_shape[-2]     # Z after slicing/downsample
        n_tau = sample_x_shape[-1]     # T after windowing
        tau_origin = tau_grid_origin(grid_params['tau_min'], grid_params['dtau'],
                                     windowing_mode)

        # The first three entries, exactly as the causal branches take them.
        #
        # PLAN_LogLo_CNO.md §3.5 prescribes doubling the third entry (32 -> 31)
        # to "match" a 4D FNO's eta resolution, on the grounds that rfftn halves
        # the last axis -- tau in 4D, eta here.  That is wrong, and this code
        # used to implement it.  The halving removes the REDUNDANT half of a real
        # field's spectrum, and SpectralConv's setter applies it so that
        # n_modes = n means |k| <= n//2 on every axis.  Measured by feeding pure
        # eta-waves: 4D (32,32,16,16) and 3D (32,32,16) both retain |k_eta| <= 8,
        # while (32,32,31) retains <= 15 -- nearly double, which would confound
        # the comparison it was meant to protect.  See
        # PLAN_LogLo_CNO_deviations.md.
        if 'n_modes_spatial' in loglo_cfg:
            n_modes_spatial = tuple(loglo_cfg.pop('n_modes_spatial'))
            log(f'loglo n_modes_spatial (explicit): {n_modes_spatial}')
        else:
            n_modes_spatial = tuple(n_modes[:3])
            log(f'loglo n_modes_spatial: {n_modes_spatial} (first 3 of '
                f'n_modes={list(n_modes)})')
        log(f'loglo eta band limit: |k_eta| <= {eta_band_limit(n_modes_spatial)} '
            f'(a 4D fno at n_modes[2]={n_modes[2]} retains '
            f'|k_eta| <= {eta_band_limit(int(n_modes[2]))})')

        loglo_cfg = embedding_scales(
            loglo_cfg, tau_origin=tau_origin, dtau=float(grid_params['dtau']), n_tau=n_tau,
            eta_min=float(grid_params['eta_min']), deta=float(grid_params['deta']),
            n_eta=n_eta, recorded=recorded_grid, log=log)
        model = LogLoTauEta(
            in_channels=4, out_channels=4,
            hidden_channels=hidden_channels,
            n_modes_spatial=n_modes_spatial,
            tau_min=tau_origin, dtau=float(grid_params['dtau']),
            eta_min=float(grid_params['eta_min']), deta=float(grid_params['deta']),
            **loglo_cfg,
        ).to(device)
        log(f'LogLoTauEta patch_size={model.patch_size} '
            f'n_modes_local={model.n_modes_local} causal={model.causal} '
            f'temporal_receptive_field={model.temporal_receptive_field}')
        if model.causal:
            _warn_causal_window(n_tau, model.temporal_receptive_field,
                                windowing_mode, log)
        log(f'tau grid ({windowing_mode}): origin={tau_origin:g} '
            f'dtau={float(grid_params["dtau"]):g} n_tau={n_tau}')
        if save_embedding and model_dir is not None:
            from glacierfno.training_utils import save_embedding_grid
            save_embedding_grid(
                model_dir, 'LogLoTauEta',
                grid_params['tau_min'], grid_params['dtau'], n_tau, model.tau_max,
                grid_params['eta_min'], grid_params['deta'], n_eta, model.eta_max,
                windowing_mode=windowing_mode, tau_origin=tau_origin,
            )
            log(f'embedding grid  →  {model_dir}/embedding_grid.json')
        return model

    raise ValueError(
        f"Unknown model_type: {model_type!r}. "
        "Must be 'fno', 'causal_fno4d', 'causal_fno4d_tau_eta', "
        "or 'loglo_tau_eta'.")
