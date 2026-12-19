"""The FNO of a wake config, and loading a trained wake run.

One builder for train.py and every evaluation script, so a checkpoint is always
rebuilt with the architecture it was trained with.
"""
from pathlib import Path

import numpy as np


def in_channels(cfg):
    """source/S (4 channels), plus the background evolution (4 more) with bg_input."""
    return 8 if cfg.get('bg_input', False) else 4


def build_wake_model(cfg, device=None):
    """The FNO a wake config describes (keys hidden_channels, n_modes,
    positional_embedding, domain_padding, bg_input), on `device`."""
    from neuralop.models import FNO

    model = FNO(in_channels=in_channels(cfg), out_channels=4, n_modes=cfg['n_modes'],
                hidden_channels=cfg['hidden_channels'], projection_channel_ratio=2,
                positional_embedding=cfg.get('positional_embedding', None),
                domain_padding=cfg.get('domain_padding', None))
    return model if device is None else model.to(device)


def load_wake_run(cfg, device):
    """-> (model in eval mode, window_origins.npz as a dict) of the run in cfg['model_dir'].

    window_origins.npz holds the window placement of every event, the train/val
    split and the normalization scales (S_scale, wake_scale, bg_scale) the run
    was trained with: evaluation reuses them, never refits. The weights are
    cfg['checkpoint'] in model_dir (default last_model_state_dict.pt; e.g.
    checkpoint_epoch20_state_dict.pt to evaluate an earlier epoch).
    """
    import torch

    ck = Path(cfg['model_dir'])
    win = dict(np.load(ck / 'window_origins.npz'))
    model = build_wake_model(cfg, device)
    weights = ck / cfg.get('checkpoint', 'last_model_state_dict.pt')
    model.load_state_dict(torch.load(weights, map_location=device,
                                     weights_only=False))
    model.eval()
    return model, win


def run_name(cfg):
    """A run's name: its odir's name without the leading 'out_'."""
    name = Path(cfg['odir']).name
    return name[4:] if name.startswith('out_') else name


def eval_dir(cfg, kind):
    """Where an evaluation of kind `kind` (onset, velocity, performance) writes:
    `<kind>_<run name>/` in the working directory, created if needed, so it
    never mixes with the run's own odir."""
    d = Path(f'{kind}_{run_name(cfg)}')
    d.mkdir(exist_ok=True)
    return d
