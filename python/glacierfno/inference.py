"""
glacierfno.inference -- a trained run as a physical-in, physical-out predictor.

    from glacierfno.inference import FnoPredictor

    p = FnoPredictor.from_run("runs/larger_check/MV_s2", checkpoint="best")
    evo = p.predict(ic, grid=grid)      # ic (4, nx, ny, neta) at tau_0, physical units
                                        # evo (1, 4, nx, ny, neta, n_tau), physical units

The input is the initial frame alone (no truth): energy density in GeV/fm^3 and the
Cartesian lab velocities vx, vy, vz, as the production files store them.  Everything the
training did to the data stays inside -- the normalization (``etau75_3d`` and the others),
the ``minus_tanh_eta`` vz target, the domain padding of the network, the trajectory input
(the initial frame repeated along tau) -- and the output is physical again: frame 0 is the
input itself, frames 1.. are the prediction after ``Normalizer.inverse`` (which adds
tanh(eta_s) back to vz and clips vz to [-1, 1]).

The run is loaded as ``workflow_torch/evaluate.py`` loads it (:func:`load_normalizer`,
:func:`load_run_model`, :func:`glacierfno.model_builder.build_model`), and the forward pass
and the physical reconstruction are those of :func:`glacierfno.eval.iter_inference`
(:func:`physical_prediction`), so a prediction equals the evaluation's for the same events
and batch size.  ``limit_speed`` and ``fill_vacuum`` are off unless asked for; what was
applied is in :attr:`FnoPredictor.info`.

Two backends (``backend=``): ``'torch'`` (the trained ``.pt`` weights, CUDA or the CPU) and
``'mlx'`` (Apple silicon: the network in neuralop_mlx on Metal, the weights as
``best_model.safetensors`` -- written next to the ``.pt`` by ``glacierfno-export-mlx`` or by
workflow_mlx's training -- and no PyTorch import at all). ``'auto'`` (default) takes MLX on a
Mac with mlx installed when no ``device`` is named, else PyTorch. The normalization and the
physical reconstruction are numpy and shared, so the two agree to round-off (~4e-7 rel. L2 on
MV_s2). PyTorch runs in full fp32 (:func:`glacierfno.eval.fp32_math`: no TF32), as MLX does.

Only trajectory-trained models predict from the initial frame alone: a window- or
pair-trained model is a one-step operator and needs a rollout.

Zero-shot super-resolution (``refine=``, opt-in): a plain FNO (``model_type: fno``) is
defined on any grid of the same box, so it can predict on an integer refinement of its
training grid.  ``FnoPredictor(..., refine=(kx, ky, keta[, ktau]))`` accepts that grid and no
other: the same box edges, cell-centred in x, y and eta_s (spacing d / k, first centre
edge + d / (2 k)), tau from the same tau_min in steps dtau / ktau.  The normalizer then works
on the fine eta_s and tau grid, and the network's positional embedding is shifted so each
fine cell gets the coordinate its centre has on the training grid (neuraloperator's
embedding starts at 0 on the first cell; unshifted, the fine grid would sit a quarter coarse
cell off for k = 2).  The Fourier layers keep their modes (the same physical wavenumbers);
what lies above them on the fine grid comes from the pointwise layers alone.  The initial
frame has to be on the fine grid already (e.g. the coarse frame refined spectrally).
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

CHANNELS = ('energy_density', 'vx', 'vy', 'vz')
GRID_KEYS = ('tau_min', 'dtau', 'eta_min', 'deta', 'x_min', 'dx', 'y_min', 'dy')

SLICE_KEYS = ('xyslice', 'etaslice', 'tauslice')


def training_slices(train_cfg) -> dict:
    """The training config's crops as ``slice`` objects: ``{'xyslice', 'etaslice',
    'tauslice'}`` (``[start, stop]`` or ``[start, stop, step]`` in the config; absent or
    ``None``: the whole axis), as ``FluidDataset`` applies them."""
    def _slice(v):
        return slice(None) if v is None else slice(*v)
    return {k: _slice(train_cfg.get(k, [None, None])) for k in SLICE_KEYS}


# checkpoint_type -> file in the run's checkpoint directory (as evaluate.py)
_CHECKPOINT_FILES = {'best': 'best_model_state_dict.pt', 'last': 'last_model.pt'}


# ---------------------------------------------------------------------------
# loading a run (shared with workflow_torch/evaluate.py)
# ---------------------------------------------------------------------------

def resolve_model_dir(run_dir) -> Path:
    """The checkpoint directory of a run: ``run_dir/checkpoints`` when it holds the
    normalizer, else ``run_dir`` itself (a checkpoint directory given directly)."""
    run_dir = Path(run_dir)
    for d in (run_dir / 'checkpoints', run_dir):
        if (d / 'normalizer.npz').exists():
            return d
    raise FileNotFoundError(
        f'no normalizer.npz in {run_dir} or {run_dir / "checkpoints"}: not a training run '
        f'(train.py writes normalizer.npz into its model_dir for every run)')


def load_normalizer(model_dir):
    """The run's :class:`~glacierfno.norm_utils.Normalizer`; refuses a missing file.

    Scoring or predicting with raw data on a model trained on normalised data is silently
    wrong, and train.py writes ``normalizer.npz`` for every run (``name: none`` included),
    so a missing file means a wrong ``model_dir``: there is no fallback."""
    from .norm_utils import Normalizer
    norm_path = Path(model_dir) / 'normalizer.npz'
    if not norm_path.exists():
        raise FileNotFoundError(
            f"no normalizer at {norm_path} — refusing to evaluate.\n"
            f"workflow_torch/train.py saves normalizer.npz for every run (including "
            f"normalization.name 'none'), so this means model_dir points somewhere "
            f"other than the run's checkpoint directory, or the file was not copied "
            f"alongside the checkpoint.  Scoring raw data against a model trained on "
            f"normalised data is silently wrong, so there is no fallback.")
    return Normalizer.load(str(norm_path))


def checkpoint_path(model_dir, checkpoint='best', checkpoint_epoch=None) -> Path:
    """The checkpoint file for ``checkpoint`` in ``'best'``, ``'last'``, ``'checkpoint_N'``."""
    model_dir = Path(model_dir)
    if checkpoint in _CHECKPOINT_FILES:
        path = model_dir / _CHECKPOINT_FILES[checkpoint]
    elif checkpoint == 'checkpoint_N':
        if checkpoint_epoch is None:
            raise ValueError("checkpoint 'checkpoint_N' needs checkpoint_epoch")
        path = model_dir / f'checkpoint_{int(checkpoint_epoch)}' / 'best_model_state_dict.pt'
    else:
        raise ValueError(f"checkpoint_type must be 'best', 'last', or 'checkpoint_N', "
                         f"got: {checkpoint!r}")
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path


# checkpoint_type -> the MLX weights (neuralop_mlx's parameter names, safetensors): what
# glacierfno-export-mlx writes next to the .pt, and what workflow_mlx's training saves
_MLX_WEIGHT_FILES = {'best': 'best_model.safetensors', 'last': 'last_model.safetensors'}

BACKENDS = ('auto', 'torch', 'mlx')

#: training settings the MLX FNO does not implement (a run with them predicts with PyTorch)
MLX_UNSUPPORTED = ('domain_padding', 'output_gate')


def mlx_available() -> bool:
    """Whether ``mlx`` is installed (it imports only on Apple silicon)."""
    return importlib.util.find_spec('mlx') is not None


def resolve_backend(backend='auto', device=None) -> str:
    """``'torch'`` or ``'mlx'`` for a ``backend`` of ``'auto'``, ``'torch'`` or ``'mlx'``.

    ``'auto'``: a named ``device`` (``'cpu'``, ``'cuda:0'``, ``'mps'``) is a PyTorch device, so
    PyTorch; without one, MLX on a Mac with mlx installed, else PyTorch."""
    if backend in (None, 'auto'):
        if device not in (None, ''):
            return 'torch'
        return 'mlx' if sys.platform == 'darwin' and mlx_available() else 'torch'
    if backend not in ('torch', 'mlx'):
        raise ValueError(f'backend must be one of {BACKENDS}, got {backend!r}')
    return backend


def mlx_weights_path(model_dir, checkpoint='best', checkpoint_epoch=None) -> Path:
    """The MLX weights for ``checkpoint`` (``'best'``, ``'last'``, ``'checkpoint_N'``)."""
    model_dir = Path(model_dir)
    if checkpoint in _MLX_WEIGHT_FILES:
        path = model_dir / _MLX_WEIGHT_FILES[checkpoint]
    elif checkpoint == 'checkpoint_N':
        if checkpoint_epoch is None:
            raise ValueError("checkpoint 'checkpoint_N' needs checkpoint_epoch")
        path = model_dir / f'checkpoint_{int(checkpoint_epoch)}' / 'best_model.safetensors'
    else:
        raise ValueError(f"checkpoint_type must be 'best', 'last', or 'checkpoint_N', "
                         f"got: {checkpoint!r}")
    if not path.exists():
        run = model_dir.parent if model_dir.name == 'checkpoints' else model_dir
        opt = '' if checkpoint == 'best' else f' --checkpoint {checkpoint}'
        raise FileNotFoundError(
            f'no MLX weights at {path}: convert the run once where PyTorch is installed '
            f'(glacierfno-export-mlx {run}{opt}), fetch them with the run, or predict with '
            f"backend='torch'")
    return path


class MlxDevice:
    """:attr:`FnoPredictor.device` of the MLX backend. ``type`` is ``'mlx'``, so callers that
    test ``device.type == 'cuda'`` (CUDA memory statistics) skip it."""
    type = 'mlx'

    def __init__(self, name='gpu'):
        self.name = name

    def __str__(self):
        return f'mlx:{self.name}'

    __repr__ = __str__


def model_settings(train_cfg: dict) -> dict:
    """The architecture keys of a training config, with evaluate.py's defaults."""
    from .data import validate_windowing
    model_type = train_cfg.get('model_type', 'fno')
    causal_cfg = train_cfg.get('causal_fno4d', {}) or {}
    loglo_cfg = train_cfg.get('loglo_tau_eta', {}) or {}
    windowing = train_cfg.get('windowing')
    validate_windowing(windowing, model_type,
                       loglo_cfg if model_type == 'loglo_tau_eta' else causal_cfg)
    from .norm_utils import N_FIELDS, extra_input_channels
    return dict(model_type=model_type, n_modes=train_cfg['n_modes'],
                in_channels=N_FIELDS + extra_input_channels(train_cfg.get('normalization')),
                hidden_channels=train_cfg['hidden_channels'], causal_cfg=causal_cfg,
                loglo_cfg=loglo_cfg, domain_padding=train_cfg.get('domain_padding'),
                output_gate=train_cfg.get('output_gate'),
                factorization=train_cfg.get('factorization'),
                rank=float(train_cfg.get('rank', 1.0) or 1.0),
                windowing_mode=(windowing or {}).get('mode', 'trajectory'))


def load_run_model(train_cfg: dict, model_dir, *, sample_x_shape, grid_params, device,
                   checkpoint='best', checkpoint_epoch=None, log=print):
    """Build the run's model as training did, check its tau/eta grid, load the weights.

    ``sample_x_shape`` is the model input ``(1, C, nx, ny, neta, T - 1)`` and
    ``grid_params`` the effective (post-downsample, post-slice) grid; both matter only to
    the tau/eta-embedding model types.  Returns ``(model, checkpoint_path)``, the model in
    eval mode on ``device``."""
    from .eval import load_torch_model
    from .model_builder import build_model, tau_grid_origin
    from .training_utils import load_embedding_grid, verify_embedding_grid
    s = model_settings(train_cfg)
    model = build_model(
        s['model_type'], n_modes=s['n_modes'], hidden_channels=s['hidden_channels'],
        device=device, sample_x_shape=sample_x_shape, grid_params=grid_params,
        causal_cfg=s['causal_cfg'], loglo_cfg=s['loglo_cfg'],
        domain_padding=s['domain_padding'], output_gate=s['output_gate'],
        factorization=s['factorization'], rank=s['rank'], save_embedding=False, log=log,
        windowing_mode=s['windowing_mode'], recorded_grid=load_embedding_grid(model_dir),
        in_channels=s['in_channels'])
    if s['model_type'] in ('causal_fno4d_tau_eta', 'loglo_tau_eta'):
        verify_embedding_grid(
            model_dir, windowing_mode=s['windowing_mode'],
            tau_origin=tau_grid_origin(grid_params['tau_min'], grid_params['dtau'],
                                       s['windowing_mode']),
            dtau=grid_params['dtau'], eta_min=grid_params['eta_min'],
            deta=grid_params['deta'])
    ckpt = checkpoint_path(model_dir, checkpoint, checkpoint_epoch)
    load_torch_model(model, ckpt, device)
    return model, ckpt


# ---------------------------------------------------------------------------
# the forward pass and the physical reconstruction (shared with eval.iter_inference)
# ---------------------------------------------------------------------------

def physical_prediction(normalizer, x0, out):
    """Physical frames 1.. from the network output.

    ``x0`` is the normalised initial frame ``(b, C, ..., 1)`` and ``out`` the network
    output ``(b, C, ..., T - 1)``, both numpy.  The initial frame is put back in front so
    the normalizer's per-tau factors line up (it indexes tau positionally), then stripped.
    ``Normalizer.inverse`` keeps the float32 dtype."""
    if normalizer is None:
        return out
    k = getattr(normalizer, 'extra_input_channels', 0)
    if k and out.shape[1] < x0.shape[1]:
        # normalization.event_scale: the output has the 4 fields; the inverse takes each
        # event's scale from x0's log-scale channel, so carry it along the output frames
        extra = np.broadcast_to(x0[:, -k:], x0.shape[:1] + (k,) + out.shape[2:])
        out = np.concatenate([out, extra], axis=1)
    return normalizer.inverse(np.concatenate([x0, out], axis=-1), inplace=True)[..., 1:]


def _version_or_pyproject(version):
    """The installed version, else the checkout's python/pyproject.toml version."""
    if version != 'unknown':
        return version
    try:
        import tomllib
        with open(Path(__file__).resolve().parents[1] / 'pyproject.toml', 'rb') as f:
            return tomllib.load(f)['project']['version'] + ' (checkout)'
    except Exception:
        return version


def _git_commit(here=None):
    """``git describe --tags`` of the checkout glacierfno runs from; in glacier-ml-fno's image
    (no ``.git``) the ``(describe)`` its ``BUILD_INFO.txt`` recorded at the build; else None.

    ``--tags``: the release tags (``glacier-v0.5.0``) are lightweight, which plain ``describe``
    skips (a checkout of 0.5.0 showed ``glacier-v0.4.0-17-g0c10876``); the image's
    BUILD_INFO.txt line is made with ``--tags`` too."""
    here = Path(here) if here is not None else Path(__file__).resolve().parent
    try:
        out = subprocess.run(['git', 'describe', '--tags', '--always', '--dirty'], cwd=here,
                             capture_output=True, text=True, timeout=5).stdout.strip()
        if out:
            return out
    except Exception:
        pass
    return _build_info_commit(here.parents[1] / 'BUILD_INFO.txt')


def _build_info_commit(path):
    """From a glacier-ml-fno image's BUILD_INFO.txt line ``glacier-ml-fno <sha> (<describe>)``:
    the describe (``glacier-v0.5.0``), else the short sha; None without that file or line."""
    try:
        for line in Path(path).read_text().splitlines():
            m = re.match(r'glacier-ml-fno\s+([0-9a-f]{7,40})(?:\s+\((.*)\))?\s*$', line)
            if m:
                return m.group(2) or m.group(1)[:12]
    except OSError:
        pass
    return None


# ---------------------------------------------------------------------------
# the predictor
# ---------------------------------------------------------------------------

def parse_refine(refine):
    """``refine=`` as ``(kx, ky, keta, ktau)`` integers >= 1 (three values: ktau = 1), or
    None for no refinement (also for all ones)."""
    if refine is None:
        return None
    k = tuple(int(v) for v in refine)
    if len(k) == 3:
        k = k + (1,)
    if len(k) != 4 or min(k) < 1 or any(int(v) != v for v in refine):
        raise ValueError(f'refine wants integers (kx, ky, keta[, ktau]) >= 1, got {refine!r}')
    return None if k == (1, 1, 1, 1) else k


def refined_grid(grid: dict, refine) -> dict:
    """The grid parameters of ``refine`` (:func:`parse_refine`) applied to ``grid``: x, y,
    eta_s cell-centred with the same box edges (spacing d / k, first centre edge
    + d / (2 k)); tau from the same tau_min in steps dtau / ktau.  Keys ``grid`` lacks
    stay absent."""
    k = parse_refine(refine)
    g = {key: float(v) for key, v in grid.items()}
    if k is None:
        return g
    for (lo, d), kk in zip((('x_min', 'dx'), ('y_min', 'dy'), ('eta_min', 'deta')), k[:3]):
        if lo in g and d in g:
            edge = g[lo] - 0.5 * g[d]
            g[d] = g[d] / kk
            g[lo] = edge + 0.5 * g[d]
        elif d in g:
            g[d] = g[d] / kk
    if 'dtau' in g:
        g['dtau'] = g['dtau'] / k[3]
    return g


def refined_embedding_boundaries(shape, n_out_tau, refine):
    """neuraloperator ``GridEmbeddingND`` boundaries that give the fine grid ``shape``
    (nx, ny, neta) and its ``n_out_tau`` output frames the coordinates their points have on
    the training grid.  The embedding puts the coarse grid's n points at i / n
    (``linspace(start, stop, n + 1)[:-1]``, [0, 1] in training); a fine cell-centred
    axis (k n points) needs start = -(k - 1) / (2 k n), a fine tau axis (frame j at
    tau_min + (j + 1) dtau / k) start = -(k - 1) / (k n); stop = start + 1."""
    k = parse_refine(refine) or (1, 1, 1, 1)
    out = []
    for n_f, kk in zip(tuple(shape) + (int(n_out_tau),), k):
        if n_f % kk:
            raise ValueError(f'a refined axis of {n_f} points is not a multiple of {kk}')
        n_c = n_f // kk
        start = -(kk - 1) / (2.0 * kk * n_c)
        out.append([start, start + 1.0])
    kt = k[3]
    n_c = int(n_out_tau) // kt
    out[3] = [-(kt - 1) / (kt * n_c), 1.0 - (kt - 1) / (kt * n_c)]
    return out


class FnoPredictor:
    """A trained run: the physical initial frame in, the physical evolution out.

    Build it with :meth:`from_run`.  The model itself is built at the first prediction,
    when the grid and the shape of the input are known (the tau/eta-embedding types need
    them), exactly as ``evaluate.py`` builds it.

    Parameters
    ----------
    train_cfg  : dict           the run's training config (``model_dir/config.yaml``).
    model_dir  : path           the run's checkpoint directory.
    checkpoint : str            ``'best'`` (default), ``'last'`` or ``'checkpoint_N'``.
    checkpoint_epoch : int      for ``'checkpoint_N'``.
    device     : str | None     PyTorch: default ``cuda:0`` when available, else the CPU.
                                MLX: ``None``/``'gpu'`` (Metal) or ``'cpu'``.
    backend    : str            ``'auto'`` (default), ``'torch'`` or ``'mlx'``
                                (:func:`resolve_backend`).
    n_tau      : int | None     frames of the evolution, initial frame included (the
                                training's ``T``); default the config's ``ntau``, else
                                given with each prediction (``predict_source`` takes the
                                source's).
    v_max      : float | None   scale predicted |v| > v_max down to it (``limit_speed``).
    vacuum_e_min : float | None where the predicted e < e_min: vx = vy = 0, vz = tanh(eta_s)
                                (``fill_vacuum``).
    log        : callable       a logger (default: silent).
    refine     : tuple | None   opt-in zero-shot super-resolution: predict on the training
                                grid refined by integers ``(kx, ky, keta[, ktau])``
                                (:func:`refined_grid`); torch backend, ``model_type: fno``.
                                The input grid must then be that grid; ``n_tau`` counts the
                                fine frames.  Default None: the training grid only.
    """

    def __init__(self, train_cfg, model_dir, *, checkpoint='best', checkpoint_epoch=None,
                 device=None, backend='auto', n_tau=None, v_max=None, vacuum_e_min=None,
                 log=None, refine=None):
        self.train_cfg = dict(train_cfg)
        self.model_dir = Path(model_dir)
        self.checkpoint = checkpoint
        self.checkpoint_epoch = checkpoint_epoch
        self.backend = resolve_backend(backend, device)
        if self.backend == 'torch':
            import torch
            self.device = torch.device(device if device not in (None, '') else
                                       ('cuda:0' if torch.cuda.is_available() else 'cpu'))
        else:
            if device not in (None, '', 'gpu', 'cpu', 'mlx'):
                raise ValueError(f"the MLX backend runs on 'gpu' (Metal) or 'cpu', not "
                                 f"{device!r}")
            self.device = MlxDevice('cpu' if device == 'cpu' else 'gpu')
        self.settings = model_settings(self.train_cfg)
        if self.settings['windowing_mode'] != 'trajectory':
            raise ValueError(
                f"FnoPredictor predicts from the initial frame alone, which needs a "
                f"trajectory-trained model; this run was trained with windowing mode "
                f"{self.settings['windowing_mode']!r} (a one-step operator: roll it out "
                f"with glacierfno.rollout instead)")
        if self.train_cfg.get('downsample'):
            raise NotImplementedError('a run trained on downsampled data: give the '
                                      'predictor the coarsened grid (not implemented yet)')
        if self.backend == 'mlx':
            from .model_builder_mlx import MODEL_TYPES as MLX_MODEL_TYPES
            bad = {k: self.settings[k] for k in MLX_UNSUPPORTED if self.settings[k]}
            if self.settings['model_type'] not in MLX_MODEL_TYPES or bad:
                raise NotImplementedError(
                    f"the MLX backend has no {self.settings['model_type']!r} model with "
                    f"{bad}: predict with backend='torch'")
        self.n_tau = n_tau if n_tau is not None else self.train_cfg.get('ntau')
        self.v_max = None if v_max is None else float(v_max)
        self.vacuum_e_min = None if vacuum_e_min is None else float(vacuum_e_min)
        self.log = log or (lambda *a, **k: None)
        self.normalizer = load_normalizer(self.model_dir)
        self.refine = parse_refine(refine)
        self.io_normalizer = self.normalizer
        if self.refine is not None:
            self._setup_refinement()
        self.ckpt_path = (checkpoint_path if self.backend == 'torch' else mlx_weights_path)(
            self.model_dir, checkpoint, checkpoint_epoch)
        self.model = None
        self._built_for = None

    @classmethod
    def from_run(cls, run_dir, *, train_config=None, **kwargs):
        """A predictor for a training run: ``run_dir`` is the run directory (with
        ``checkpoints/``) or its checkpoint directory.  The architecture is read from the
        config saved with the checkpoints (``config.yaml``) unless ``train_config`` names
        another; only its model keys are used, so its data paths need not exist."""
        import yaml
        model_dir = resolve_model_dir(run_dir)
        if train_config:
            cfg_path = Path(train_config)
        else:
            # the copy saved with the checkpoints (larger_check's run_all.sh), else the
            # run directory's train.yaml (experiments' layout: run_dir/checkpoints)
            cands = [model_dir / 'config.yaml', model_dir.parent / 'train.yaml']
            cfg_path = next((c for c in cands if c.exists()), cands[0])
        if not cfg_path.exists():
            raise FileNotFoundError(f'no training config at {cfg_path} (or '
                                    f'{model_dir.parent / "train.yaml"}): pass train_config=')
        with open(cfg_path) as f:
            train_cfg = yaml.safe_load(f)
        p = cls(train_cfg, model_dir, **kwargs)
        p.train_config = cfg_path
        return p

    # -- the grid --------------------------------------------------------------
    @property
    def grid(self) -> dict:
        """What the run records of its training grid: the normalizer's tau and eta axes."""
        nz = self.normalizer
        g = {'tau_min': nz.tau_min, 'dtau': nz.dtau}
        if getattr(nz, 'eta_min', None) is not None:
            g['eta_min'] = nz.eta_min
        if getattr(nz, 'deta', None) is not None:
            g['deta'] = nz.deta
        return {k: float(v) for k, v in g.items() if v is not None}

    @property
    def input_grid(self) -> dict:
        """The tau and eta axes the predictor takes: the training grid, refined by
        ``refine`` when given (:func:`refined_grid`)."""
        return refined_grid(self.grid, self.refine)

    def check_grid(self, grid: dict, rtol=1e-6):
        """Refuse an input grid whose tau or eta axis differs from the training's (from its
        refinement, with ``refine``)."""
        if grid is None:
            return
        want = self.input_grid
        bad = {k: (grid[k], v) for k, v in want.items()
               if k in grid and not np.isclose(float(grid[k]), v, rtol=rtol, atol=1e-9)}
        if bad:
            what = ('the training grid' if self.refine is None else
                    f'the training grid refined by {self.refine}')
            raise ValueError(f'the input grid is not {what} (input, expected): '
                             + ', '.join(f'{k} {a:g} vs {b:g}' for k, (a, b) in bad.items()))

    def _setup_refinement(self):
        """Checks for ``refine`` and the normalizer on the fine grid."""
        import copy
        k = self.refine
        if self.backend != 'torch':
            raise NotImplementedError('refine= is implemented for the torch backend only')
        if self.settings['model_type'] != 'fno':
            raise ValueError(f"refine= needs a plain FNO (model_type 'fno'); the "
                             f"{self.settings['model_type']!r} model records its grid")
        nz = self.normalizer
        if (k[2] > 1 or k[3] > 1) and getattr(nz, 'ref', None) is not None:
            raise NotImplementedError(
                f"normalization {nz.name!r} has a reference profile on the training's eta/tau "
                f"grid: refine= only in x and y")
        if self.n_tau is not None and k[3] > 1:
            self.n_tau = k[3] * (int(self.n_tau) - 1) + 1
        io = copy.copy(nz)
        g = refined_grid(self.grid, k)
        io.dtau = g['dtau']
        if getattr(nz, 'deta', None) is not None and getattr(nz, 'eta_min', None) is not None:
            io.eta_min, io.deta = g['eta_min'], g['deta']
        self.io_normalizer = io

    def _refine_embedding(self, ic_shape, n_tau):
        """Shift the network's positional embedding to the fine grid (see
        :func:`refined_embedding_boundaries`)."""
        from neuralop.layers.embeddings import GridEmbeddingND
        embs = [m for m in self.model.modules() if isinstance(m, GridEmbeddingND)]
        if len(embs) != 1:
            raise ValueError(f'refine= expects one GridEmbeddingND in the model, found '
                             f'{len(embs)}')
        emb = embs[0]
        emb.grid_boundaries = refined_embedding_boundaries(ic_shape[-3:], int(n_tau) - 1,
                                                           self.refine)
        emb._grid, emb._res = None, None

    # -- the model ---------------------------------------------------------------
    def _ensure_model(self, ic_shape, n_tau, grid):
        key = (tuple(ic_shape[-4:]), int(n_tau))
        if self.model is not None:
            if key != self._built_for and self.settings['model_type'] != 'fno':
                raise ValueError(f'the model was built for {self._built_for}, '
                                 f'not {key}: make a new predictor')
            if key != self._built_for and self.refine is not None:
                self._refine_embedding(ic_shape, n_tau)
                self._built_for = key
            return
        grid_params = dict(self.input_grid)
        if grid:
            grid_params.update({k: float(v) for k, v in grid.items() if k in GRID_KEYS})
        sample_x_shape = (1,) + tuple(ic_shape[-4:]) + (int(n_tau) - 1,)
        if self.backend == 'mlx':
            self.model = self._build_mlx(sample_x_shape, grid_params)
        else:
            self.model, _ = load_run_model(
                self.train_cfg, self.model_dir, sample_x_shape=sample_x_shape,
                grid_params=grid_params, device=self.device, checkpoint=self.checkpoint,
                checkpoint_epoch=self.checkpoint_epoch, log=self.log)
        self._built_for = key
        if self.refine is not None:
            self._refine_embedding(ic_shape, n_tau)

    def _build_mlx(self, sample_x_shape, grid_params):
        """The run's model in neuralop_mlx, as workflow_mlx builds it, with its MLX weights."""
        import mlx.core as mx
        from .model_builder_mlx import build_model as build_mlx_model, tau_grid_origin
        from .training_utils import load_embedding_grid
        s = self.settings
        if s['model_type'] in ('causal_fno4d_tau_eta', 'loglo_tau_eta'):
            from .training_utils import verify_embedding_grid
            verify_embedding_grid(
                self.model_dir, windowing_mode=s['windowing_mode'],
                tau_origin=tau_grid_origin(grid_params['tau_min'], grid_params['dtau'],
                                           s['windowing_mode']),
                dtau=grid_params['dtau'], eta_min=grid_params['eta_min'],
                deta=grid_params['deta'])
        model = build_mlx_model(
            s['model_type'], n_modes=s['n_modes'], hidden_channels=s['hidden_channels'],
            sample_x_shape=sample_x_shape, grid_params=grid_params,
            causal_cfg=s['causal_cfg'], loglo_cfg=s['loglo_cfg'], log=self.log,
            windowing_mode=s['windowing_mode'], recorded_grid=load_embedding_grid(self.model_dir),
            in_channels=s['in_channels'])
        model.load_weights(str(self.ckpt_path))
        model.eval()
        mx.eval(model.parameters())
        return model

    # -- prediction --------------------------------------------------------------
    def predict(self, ic, *, grid=None, n_tau=None, batch_size=8):
        """The physical evolution from the physical initial frame(s).

        ``ic`` is ``(C, nx, ny, neta)`` or ``(B, C, nx, ny, neta)`` (energy density,
        vx, vy, vz at tau_0); returns float32 ``(B, C, nx, ny, neta, n_tau)`` with frame 0
        the input.  ``grid`` (tau_min, dtau, eta_min, deta, ...) is checked against the
        training grid when given."""
        ic = np.asarray(ic, dtype=np.float32)
        if ic.ndim == 4:
            ic = ic[None]
        if ic.ndim != 5 or ic.shape[1] != len(CHANNELS):
            raise ValueError(f'ic must be (C, nx, ny, neta) or (B, C, nx, ny, neta) with '
                             f'C = {len(CHANNELS)}; got {ic.shape}')
        n_tau = int(n_tau if n_tau is not None else (self.n_tau or 0))
        if n_tau < 2:
            raise ValueError('n_tau (frames, initial frame included) is not known: pass '
                             'n_tau=, or build the predictor with n_tau=')
        self.check_grid(grid)
        self._ensure_model(ic.shape, n_tau, grid)
        out = np.empty(ic.shape + (n_tau,), dtype=np.float32)
        for s in range(0, len(ic), int(batch_size)):
            out[s:s + batch_size] = self._predict_batch(ic[s:s + batch_size], n_tau, grid)
        return out

    def _predict_batch(self, ic_b, n_tau, grid):
        # Normalise as the training collate does: the stacked events (here frame 0, the
        # rest zero: the normalizers act per tau frame), then frame 0 repeated along tau.
        full = np.zeros(ic_b.shape + (n_tau,), dtype=np.float32)
        full[..., 0] = ic_b
        full = self.io_normalizer.transform(full, inplace=True)
        x0 = np.ascontiguousarray(full[..., :1])
        del full
        if self.backend == 'mlx':
            import mlx.core as mx
            with mx.stream(mx.cpu if self.device.name == 'cpu' else mx.gpu):
                x = mx.broadcast_to(mx.array(x0), x0.shape[:-1] + (n_tau - 1,))
                o = self.model(x)
                mx.eval(o)
            out = np.array(o)
        else:
            import torch
            from .eval import fp32_math
            x = torch.from_numpy(x0).expand(*x0.shape[:-1], n_tau - 1)
            with torch.no_grad(), fp32_math():
                out = self.model(x.to(self.device)).cpu().numpy()
        pred = physical_prediction(self.io_normalizer, x0, out)
        self._postprocess(pred, grid)
        return np.concatenate([ic_b[..., None], pred], axis=-1)

    def _postprocess(self, pred, grid):
        from .eval import fill_vacuum, limit_speed
        if self.vacuum_e_min is not None:
            g = dict(self.input_grid, **(grid or {}))
            eta = g['eta_min'] + g['deta'] * np.arange(pred.shape[-2])
            fill_vacuum(pred, eta, self.vacuum_e_min)
        if self.v_max is not None:
            limit_speed(pred, self.v_max)

    def training_view(self, grid, shape):
        """How the training saw a source: ``grid`` its (uncropped) grid parameters and
        ``shape`` its event shape ``(..., nx, ny, neta, ntau)``.  Returns ``(slices,
        grid, n_tau)``: the training's crops (:func:`training_slices`), the grid after them
        (origins moved to the first cell kept) and the frames to predict, initial frame
        included (the cropped tau length).  The initial frame is the source's frame
        ``slices['tauslice']``'s first index, cropped in x, y and eta_s.

        What :meth:`predict_source` and :func:`write_prediction` use, and what a live source
        (glacier-contrib's PyFnoHydro3d) uses to predict from a frame it reads itself."""
        from .downsample import effective_grid_params
        sl = training_slices(self.train_cfg)
        eff = effective_grid_params(dict(grid), shape, **sl)
        n_tau = len(range(*sl['tauslice'].indices(int(shape[-1]))))
        return sl, eff, n_tau

    def predict_source(self, source, *, grid, indices=None, batch_size=8):
        """Predict events of an ``ArraySource`` (e.g. ``glacierfno.data.build_source``)
        from their own initial frames, with the training's xy/eta/tau slices.

        Yields ``(rows, evolution)`` per batch: the source rows and the physical
        ``(b, C, nx, ny, neta, T)`` evolution on the cropped grid, ``T`` the source's tau
        length after the training's ``tauslice``.  ``grid`` is the source's (uncropped)."""
        from .data import FluidDataset

        # the grid of the cropped events, as training saw it (origins move with the slices)
        sl, grid, _ = self.training_view(grid, source.shape)
        ds = FluidDataset(source, indices=indices, **sl)
        rows = np.arange(len(source)) if indices is None else np.asarray(indices)
        n_tau = int(ds.shape_out[-1])
        for s in range(0, len(ds), int(batch_size)):
            idx = range(s, min(s + int(batch_size), len(ds)))
            ic = np.stack([np.asarray(ds[i])[..., 0] for i in idx])
            yield rows[s:s + len(idx)], self.predict(ic, grid=grid, n_tau=n_tau,
                                                     batch_size=batch_size)

    # -- provenance ----------------------------------------------------------------
    @property
    def info(self) -> dict:
        """Where the prediction comes from and what was done to it."""
        from . import __version__
        torch_version = mlx_version = None
        if self.backend == 'torch':
            import torch
            torch_version = torch.__version__
        else:
            import mlx.core as mx
            mlx_version = mx.__version__
        nz = self.normalizer
        return {
            'model_dir': str(self.model_dir),
            'checkpoint': str(self.ckpt_path),
            'checkpoint_type': self.checkpoint,
            'train_config': str(getattr(self, 'train_config', '')),
            'model_type': self.settings['model_type'],
            'normalization': str(nz.name),
            'vz_target': str(getattr(nz, 'vz_target', 'raw')),
            'event_scale': getattr(nz, 'event_scale', None),
            'event_scale_channel': (getattr(nz, 'event_scale_channel', None)
                                    if getattr(nz, 'event_scale', None) else None),
            'event_scale_ref': (None if getattr(nz, 'event_scale_log_ref', None) is None
                                else float(np.exp(nz.event_scale_log_ref))),
            'in_channels': self.settings['in_channels'],
            'vz_clipped_to_unit': getattr(nz, 'vz_target', 'raw') != 'raw',
            'velocity_limit': self.v_max,
            'vacuum_fill': self.vacuum_e_min,
            'refine': None if self.refine is None else list(self.refine),
            'glacierfno_version': _version_or_pyproject(__version__),
            'glacierfno_git': _git_commit(),
            'backend': self.backend,
            'torch_version': torch_version,
            'mlx_version': mlx_version,
            'device': str(self.device),
        }


# ---------------------------------------------------------------------------
# prediction files (workflow_torch/predict.py)
# ---------------------------------------------------------------------------

# root attributes the writer sets itself, never copied from the source file
_WRITER_OWNED = ('nevents', 'choose_ntau', 'format', 'format_version', 'feature_names',
                 'units', 'velocity_convention', 'freezeout_convention',
                 'freezeout_convention_id', 'has_source', 'nevents_written', 'complete')


def prediction_attrs(src_attrs, grid, shape):
    """The root attributes of a prediction file: the source file's, the grid of the
    prediction (``grid``, after the training's slices; ``shape`` the evolution's
    ``(..., nx, ny, neta, ntau)``), the writer's own attributes left to it."""
    from pyglacier.fno_h5_writer import SCALAR_KEYS
    nx, ny, neta, ntau = (int(n) for n in tuple(shape)[-4:])
    attrs = {k: src_attrs[k] for k in SCALAR_KEYS if k in src_attrs}
    attrs.update({k: float(grid[k]) for k in GRID_KEYS if k in grid})
    attrs.update(nFeatures=4, nx=nx, ny=ny, neta=neta, choose_ntau=ntau)
    attrs.setdefault('tau_min_MUSIC', attrs['tau_min'])
    extra = {k: v for k, v in src_attrs.items() if k not in attrs and k not in _WRITER_OWNED}
    return attrs, extra


def write_prediction(predictor, source_path, out_path, *, events=None, batch_size=2,
                     h5_key='arr', compression=None, log=print):
    """Predict the events of a production file and write them as a production file.

    The output has the source file's layout (``pyglacier.fno_h5_writer.FnoH5Writer``:
    ``arr`` (events, 4, nx, ny, neta, ntau) float32, ``ntau_freezeout``, ``tau_freezeout``,
    the grid attributes), so whatever reads the MUSIC file reads this one.  Every frame
    holds the prediction (``ntau_freezeout`` = all frames, ``tau_freezeout`` the last
    frame's tau); frame 0 is the source's initial frame.  Root attributes: the source
    file's (its production provenance), ``hydro`` and ``evolution_source`` saying it is a
    prediction, ``source_file``, ``source_rows``, ``fno_info`` (:attr:`FnoPredictor.info`,
    JSON) and ``fno_train_config_yaml``.  ``diag/``: per event the source row, the source's
    ``ntau_freezeout`` and ``tau_freezeout``, the predicted e maximum of the last frame and
    the largest predicted |v| where e > 0.3 GeV/fm^3.

    ``events`` picks source rows (default all); ``compression`` a pyglacier
    ``h5_compression`` spec (default the writer's, Blosc-zstd, lossless).  An existing
    ``out_path`` is refused.  Returns ``out_path``."""
    import json
    import h5py
    import hdf5plugin  # noqa: F401  (Blosc filters for the source)
    import yaml
    from pyglacier.fno_h5_writer import FnoH5Writer
    from .data import build_source

    src, grid = build_source([str(source_path)], lazy=True, h5_key=h5_key)
    rows = np.arange(len(src)) if events is None else np.asarray(events, dtype=int)
    with h5py.File(source_path, 'r') as f:
        src_attrs = dict(f.attrs)
        fo_n = f['ntau_freezeout'][:] if 'ntau_freezeout' in f else None
        fo_t = f['tau_freezeout'][:] if 'tau_freezeout' in f else None

    _, eff, _ = predictor.training_view(grid, src.shape)

    writer, i = None, 0
    try:
        for r_b, evo in predictor.predict_source(src, grid=grid, indices=rows,
                                                 batch_size=batch_size):
            if writer is None:
                attrs, extra = prediction_attrs(src_attrs, eff, evo.shape)
                extra.update(
                    hydro=f'FNO surrogate (glacier-ml-fno FnoPredictor): '
                          f'{predictor.model_dir.parent.name} {predictor.checkpoint}',
                    source_hydro=str(src_attrs.get('hydro', '')),
                    evolution_source='fno_prediction',
                    source_file=str(Path(source_path).resolve()),
                    source_rows=rows,
                    fno_info=json.dumps(predictor.info),
                    fno_train_config_yaml=yaml.safe_dump(predictor.train_cfg,
                                                         sort_keys=False))
                kw = {} if compression is None else {'compression': compression}
                writer = FnoH5Writer(out_path, attrs, nevents=len(rows), extra_attrs=extra,
                                     growable_tau=False, **kw)
                ntau = evo.shape[-1]
                tau_last = attrs['tau_min'] + (ntau - 1) * attrs['dtau']
            for r, ev in zip(r_b, evo):
                writer.append_event(i, ev, ntau, tau_last)
                matter = ev[0] > 0.3
                speed = np.sqrt((ev[1:] ** 2).sum(axis=0))
                writer.write_diag(
                    i, source_row=int(r),
                    source_ntau_freezeout=np.nan if fo_n is None else float(fo_n[r]),
                    source_tau_freezeout=np.nan if fo_t is None else float(fo_t[r]),
                    e_max_last_frame=float(ev[0, ..., -1].max()),
                    v_max_matter=float(speed[matter].max()) if matter.any() else 0.0)
                i += 1
            log(f'  {i}/{len(rows)} events -> {out_path}')
    finally:
        if writer is not None:
            writer.close(complete=i == len(rows))
    return out_path

