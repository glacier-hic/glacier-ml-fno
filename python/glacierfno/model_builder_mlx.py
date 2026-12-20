"""The MLX model builder (moved from ``workflow_mlx/_model.py``, which re-exports it) — the mirror of :mod:`glacierfno.model_builder`.

train / resume / evaluate must build the model identically, or a checkpoint
trained with one construction will not load cleanly into another.  Keeping one
builder guarantees that, on both backends.

Every model_type is returned bare — there is no wrapper.  The forwards absorb
``**kwargs`` and the τ/η models rebuild their grid from the stored
``tau_min``/``dtau``/``eta_min``/``deta``, so a wrapper would buy nothing and
would re-key the state dict.

Differences from the torch factory, all forced by the backend:

* No ``device`` argument.  MLX uses unified memory; the parameter is accepted and
  ignored so one config can drive both factories.
* ``factorization`` is not offered.  ``neuralop_mlx.layers.SpectralConvND`` stores
  dense complex weights, so a fresh MLX model is larger than a ``rank=0.05``
  torch one.  A *trained* torch checkpoint still transfers exactly — the loaders
  in ``neuralop_mlx.weight_transfer`` densify the Tucker factors — so this
  affects training from scratch only.

Tau-grid convention (PLAN_iterative_rollout.md §8 C).  The pinned tau vector must
label the slices the model is actually asked about, which depends on the
windowing mode:

  * ``trajectory``    — x is tau_0 repeated, y = batch[..., 1:T].  The only
    informative label is the *target* tau, so the grid is **output-labeled**:
    ``tau_min + [1..T-1]*dtau``.
  * autoregressive modes (``autoregressive`` / ``window`` / ``pair``) — position
    k of x holds the real state u_k, so the grid is **input-labeled**:
    ``tau_min + [0..W-1]*dtau``.

This must not diverge from the torch factory, or the two backends label the same
data differently.  ``tests/test_workflow_model_mlx.py`` pins them together.
"""

from neuralop_mlx.models import (
    CausalFNO4D,
    CausalFNO4DTauEta,
    FNO,
    FNOTauEta,
    LogLoTauEta,
    eta_band_limit,
    make_eta_tensor,
    make_tau_tensor,
)

# Windowing modes whose x carries the real state at each position, so the tau
# grid labels the *input* slice rather than the target.
_AR_MODES = ('autoregressive', 'window', 'pair')

MODEL_TYPES = ('fno', 'fno_tau_eta', 'causal_fno4d', 'causal_fno4d_tau_eta',
               'loglo_tau_eta')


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
    seen a real prefix, and growing-prefix rollout hands it one at every step.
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


def build_model(model_type, *, n_modes, hidden_channels, device=None,
                sample_x_shape=None, grid_params=None, causal_cfg=None,
                loglo_cfg=None, model_dir=None, save_embedding=False, log=print,
                windowing_mode='trajectory', recorded_grid=None, in_channels=4):
    """Build the selected MLX model (``in_channels`` 5 with normalization.event_scale,
    fno only).

    Parameters
    ----------
    model_type : {'fno', 'fno_tau_eta', 'causal_fno4d', 'causal_fno4d_tau_eta',
                  'loglo_tau_eta'}
    n_modes : list[int]
        Fourier modes.  The causal and LOGLO trunks take the first three.
    hidden_channels : int
    device : ignored
        Accepted so a config shared with the torch factory still works.
    sample_x_shape : tuple | None
        (B, C, nx, ny, neta, T) — required for the tau/eta-embedding types
        (gives n_eta, n_tau for the embedding grid).
    grid_params : dict | None
        tau_min/dtau/eta_min/deta — required for the tau/eta-embedding types.
        Pass the *effective* (post-downsample) grid.
    causal_cfg : dict | None
        Extra kwargs for the CausalFNO4D variants.
    loglo_cfg : dict | None
        Extra kwargs for LogLoTauEta (patch_size, n_layers, causal, ...).
    model_dir : str | None
        Where to write embedding_grid.json.
    save_embedding : bool
        Write the embedding grid (training only).
    log : callable
    windowing_mode : str
        Selects the tau-grid labeling — see the module docstring.  Must match the
        collate the loaders were built with, or the embedding sees tau values one
        dtau off the data.
    recorded_grid : dict | None
        The run's ``embedding_grid.json`` (resume, evaluation, inference): its
        ``eta_max``/``tau_max`` fill those the config leaves out, as in the PyTorch
        builder (:func:`glacierfno.embedding.embedding_scales`).

    Returns
    -------
    mlx.nn.Module
    """
    if device is not None:
        log(f'[NOTE] device={device!r} ignored: MLX uses unified memory.')
    causal_cfg = dict(causal_cfg or {})
    loglo_cfg = dict(loglo_cfg or {})

    if int(in_channels) != 4 and model_type != 'fno':
        raise ValueError(f'in_channels {in_channels} (normalization.event_scale) is '
                         f'implemented for model_type fno only; got {model_type!r}')
    if model_type == 'fno':
        return FNO(
            in_channels=int(in_channels), out_channels=4,
            n_modes=n_modes, hidden_channels=hidden_channels,
            projection_channel_ratio=2,
        )

    if model_type == 'causal_fno4d':
        model = CausalFNO4D(
            in_channels=4, out_channels=4,
            hidden_channels=hidden_channels,
            n_modes_spatial=tuple(n_modes[:3]),
            **causal_cfg,
        )
        log(f'CausalFNO4D temporal_receptive_field: {model.temporal_receptive_field}')
        return model

    if model_type in ('fno_tau_eta', 'causal_fno4d_tau_eta', 'loglo_tau_eta'):
        if sample_x_shape is None or grid_params is None:
            raise ValueError(
                f"model_type {model_type!r} requires sample_x_shape and grid_params")
        n_eta = sample_x_shape[-2]     # Z after slicing/downsample
        n_tau = sample_x_shape[-1]     # T after windowing
        tau_origin = tau_grid_origin(grid_params['tau_min'], grid_params['dtau'],
                                     windowing_mode)
        # The embedding's eta_max/tau_max as the PyTorch builder sets them (the recorded
        # values, else the eta grid's edge), for the types it sets them for: with the
        # constructors' default eta_max = 4.0 the embedding wraps on glacier's |eta| <= 4.84
        # grid, and a run converted from PyTorch would predict something else.
        if model_type in ('causal_fno4d_tau_eta', 'loglo_tau_eta'):
            from glacierfno.embedding import embedding_scales
            scale_kw = dict(tau_origin=tau_origin, dtau=float(grid_params['dtau']),
                            n_tau=n_tau, eta_min=float(grid_params['eta_min']),
                            deta=float(grid_params['deta']), n_eta=n_eta,
                            recorded=recorded_grid, log=log)
            if model_type == 'causal_fno4d_tau_eta':
                causal_cfg = embedding_scales(causal_cfg, **scale_kw)
            else:
                loglo_cfg = embedding_scales(loglo_cfg, **scale_kw)
        common = dict(
            in_channels=4, out_channels=4, hidden_channels=hidden_channels,
            tau_min=tau_origin, dtau=float(grid_params['dtau']),
            eta_min=float(grid_params['eta_min']), deta=float(grid_params['deta']),
        )

        if model_type == 'fno_tau_eta':
            model = FNOTauEta(n_modes=n_modes, **common)
            name = 'FNOTauEta'
        elif model_type == 'causal_fno4d_tau_eta':
            model = CausalFNO4DTauEta(n_modes_spatial=tuple(n_modes[:3]),
                                      **common, **causal_cfg)
            name = 'CausalFNO4DTauEta'
            log(f'CausalFNO4DTauEta temporal_receptive_field: '
                f'{model.temporal_receptive_field}')
        else:
            # The first three entries, exactly as the causal branches take them.
            # PLAN_LogLo_CNO.md §3.5 prescribes doubling the third entry to
            # "match" a 4D FNO's eta resolution.  That is wrong: the rfft halving
            # removes the REDUNDANT half of a real field's spectrum, and the
            # SpectralConv setter applies it so that n_modes = n means
            # |k| <= n//2 on every axis.  See PLAN_LogLo_CNO_deviations.md D1.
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
            model = LogLoTauEta(n_modes_spatial=n_modes_spatial, **common, **loglo_cfg)
            name = 'LogLoTauEta'
            log(f'LogLoTauEta patch_size={model.patch_size} '
                f'n_modes_local={model.n_modes_local} causal={model.causal} '
                f'temporal_receptive_field={model.temporal_receptive_field}')
            if model.causal:
                _warn_causal_window(n_tau, model.temporal_receptive_field,
                                    windowing_mode, log)

        tau_vec = make_tau_tensor(tau_origin, grid_params['dtau'], n_tau)
        eta_vec = make_eta_tensor(grid_params['eta_min'], grid_params['deta'], n_eta)
        log(f'tau grid ({windowing_mode}): origin={tau_origin:g} '
            f'dtau={float(grid_params["dtau"]):g} n_tau={n_tau} '
            f'-> [{float(tau_vec[0]):g} .. {float(tau_vec[-1]):g}]')
        log(f'eta grid: [{float(eta_vec[0]):g} .. {float(eta_vec[-1]):g}] n_eta={n_eta}')

        if save_embedding and model_dir is not None:
            from glacierfno.training_utils import save_embedding_grid
            save_embedding_grid(
                model_dir, name,
                grid_params['tau_min'], grid_params['dtau'], n_tau, model.tau_max,
                grid_params['eta_min'], grid_params['deta'], n_eta, model.eta_max,
                windowing_mode=windowing_mode, tau_origin=tau_origin,
            )
            log(f'embedding grid  →  {model_dir}/embedding_grid.json')
        return model

    raise ValueError(
        f"Unknown model_type: {model_type!r}. Must be one of {MODEL_TYPES}.")
