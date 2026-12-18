"""The scales of the sinusoidal tau/eta embedding, for both model builders (PyTorch:
:mod:`glacierfno.model_builder`, MLX: :mod:`glacierfno.model_builder_mlx`). Without PyTorch,
so that FnoPredictor's MLX backend imports it on a Mac with no PyTorch installed."""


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
