"""
glacierfno.export_mlx -- a PyTorch-trained run's weights for the MLX backend, once per run.

    glacierfno-export-mlx runs/larger_check/MV_s2                  # -> checkpoints/best_model.safetensors
    glacierfno-export-mlx runs/larger_check/MV_s2 --checkpoint last
    python -m glacierfno.export_mlx RUN [--force]

Builds the run's PyTorch model as training did (:func:`glacierfno.inference.load_run_model`),
the same architecture in neuralop_mlx (:mod:`glacierfno.model_builder_mlx`), copies the weights
across (:mod:`neuralop_mlx.weight_transfer`: complex spectral weights split into real and
imaginary parts, Tucker factors densified), and checks one forward pass of both on a seeded
input: more than ``--tol`` (default 1e-5, rel. L2) apart and nothing is written. Then
``best_model.safetensors`` (``last_model.safetensors`` for ``--checkpoint last``) goes next to
the ``.pt``, with ``<name>.json`` beside it: the source checkpoint and its sha256, the parity,
the versions. :class:`glacierfno.inference.FnoPredictor` with ``backend='mlx'`` reads it, with
no PyTorch installed. Needs PyTorch, the neuraloperator fork and mlx (a Mac).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

# model_type -> the weight_transfer loader
_LOADERS = {'fno': 'load_from_torch',
            'causal_fno4d': 'load_causal_fno4d_from_torch',
            'causal_fno4d_tau_eta': 'load_causal_fno4d_from_torch',
            'loglo_tau_eta': 'load_loglo_from_torch'}


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def _sample_shape(settings, model_dir, shape):
    """(C, nx, ny, neta) and n_tau for the parity pass: ``shape`` if given, else the recorded
    embedding grid (tau/eta models) or the Fourier modes (fno), never smaller than the modes."""
    if shape:
        nx, ny, neta, ntau = (int(v) for v in shape)
        return (int(settings.get('in_channels', 4)), nx, ny, neta), ntau   # 5 with event_scale
    from .training_utils import load_embedding_grid
    m = list(settings['n_modes']) + [8] * 4
    nx, ny, neta, ntau = max(m[0], 8), max(m[1], 8), max(m[2], 8), max(m[3], 8) + 1
    g = load_embedding_grid(model_dir) or {}
    neta = int(g.get('n_eta', neta))
    ntau = int(g.get('n_tau', ntau - 1)) + 1
    return (int(settings.get('in_channels', 4)), nx, ny, neta), ntau


def export_mlx(run_dir, *, checkpoint='best', checkpoint_epoch=None, train_config=None,
               shape=None, tol=1e-5, force=False, log=print) -> Path:
    """Write the run's MLX weights next to its PyTorch checkpoint; returns their path."""
    import mlx.core as mx
    import torch
    import neuralop_mlx.weight_transfer as wt
    from .eval import fp32_math
    from .inference import FnoPredictor, MLX_UNSUPPORTED, _MLX_WEIGHT_FILES
    from .model_builder_mlx import build_model as build_mlx_model
    from .training_utils import load_embedding_grid

    p = FnoPredictor.from_run(run_dir, checkpoint=checkpoint, checkpoint_epoch=checkpoint_epoch,
                              train_config=train_config, backend='torch', device='cpu',
                              log=lambda *a, **k: None)
    s = p.settings
    if s['model_type'] not in _LOADERS:
        raise NotImplementedError(f"no MLX twin for model_type {s['model_type']!r}")
    bad = {k: s[k] for k in MLX_UNSUPPORTED if s[k]}
    if bad:
        raise NotImplementedError(f'the MLX FNO does not implement {bad}: this run predicts '
                                  f'with PyTorch only')
    if checkpoint == 'checkpoint_N':
        out = p.ckpt_path.parent / 'best_model.safetensors'
    else:
        out = p.model_dir / _MLX_WEIGHT_FILES[checkpoint]
    if out.exists() and not force:
        raise FileExistsError(f'{out} exists (an earlier export, or an MLX-trained run): '
                              f'--force replaces it')

    ic_shape, n_tau = _sample_shape(s, p.model_dir, shape)
    grid = dict(p.grid)
    p._ensure_model(ic_shape, n_tau, None)
    pt_model = p.model
    mlx_model = build_mlx_model(
        s['model_type'], n_modes=s['n_modes'], hidden_channels=s['hidden_channels'],
        sample_x_shape=(1,) + ic_shape + (n_tau - 1,), grid_params=grid,
        causal_cfg=s['causal_cfg'], loglo_cfg=s['loglo_cfg'], log=lambda *a, **k: None,
        windowing_mode=s['windowing_mode'], recorded_grid=load_embedding_grid(p.model_dir),
        in_channels=s['in_channels'])
    getattr(wt, _LOADERS[s['model_type']])(pt_model, mlx_model)
    mlx_model.eval()

    rng = np.random.default_rng(1234)
    x = rng.standard_normal((1,) + ic_shape + (n_tau - 1,)).astype(np.float32)
    with torch.no_grad(), fp32_math():
        ref = pt_model(torch.from_numpy(x)).numpy()
    got = mlx_model(mx.array(x))
    mx.eval(got)
    got = np.array(got)
    rel = float(np.sqrt(((got - ref) ** 2).sum() / max((ref ** 2).sum(), 1e-30)))
    log(f'parity (MLX vs PyTorch fp32, one forward on {x.shape}): rel. L2 {rel:.2e}')
    if not rel <= tol:
        raise RuntimeError(f'MLX and PyTorch differ by {rel:.2e} (> {tol:g}): nothing written')

    mlx_model.save_weights(str(out))
    from . import __version__
    from .inference import _version_or_pyproject
    meta = {
        'source': str(Path(p.ckpt_path).resolve()), 'source_sha256': _sha256(p.ckpt_path),
        'model_type': s['model_type'], 'checkpoint_type': checkpoint,
        'parity_rel_l2': rel, 'parity_input_shape': list(x.shape), 'tolerance': tol,
        'weights_sha256': _sha256(out),
        'glacierfno_version': _version_or_pyproject(__version__),
        'torch_version': torch.__version__, 'mlx_version': mx.__version__,
    }
    Path(str(out) + '.json').write_text(json.dumps(meta, indent=2) + '\n')
    log(f'-> {out} ({out.stat().st_size / 1e6:.0f} MB) and {out.name}.json')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='glacierfno-export-mlx',
                                 description=__doc__.split('\n\n')[1].strip())
    ap.add_argument('run', help='the training run (with checkpoints/) or its checkpoint dir')
    ap.add_argument('--checkpoint', default='best', choices=['best', 'last'])
    ap.add_argument('--train-config', default=None,
                    help='training config (default: checkpoints/config.yaml or train.yaml)')
    ap.add_argument('--shape', type=int, nargs=4, metavar=('NX', 'NY', 'NETA', 'NTAU'),
                    help='input shape for the parity pass (default: from the modes or the '
                         'recorded embedding grid)')
    ap.add_argument('--tol', type=float, default=1e-5, help='largest rel. L2 allowed')
    ap.add_argument('--force', action='store_true', help='replace existing MLX weights')
    a = ap.parse_args(argv)
    export_mlx(a.run, checkpoint=a.checkpoint, train_config=a.train_config, shape=a.shape,
               tol=a.tol, force=a.force)


if __name__ == '__main__':
    main()
