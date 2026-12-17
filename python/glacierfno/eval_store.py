"""Store an evaluation's predictions on disk and read them back for viewing.

``evaluate.py`` writes two things for the plots and the viewers (``notebooks/``):

- ``<odir>/predictions.h5`` with ``save_predictions``: the predicted and the true fields of
  the first scored events (10 by default), in physical units, with their grid;
- ``<odir>/error_summary.{npz,json}``, always: small reductions of |pred - true| over
  *all* scored events, so a large test set can be searched for its worst events and
  cells without storing their fields.

Plots and viewers then need no model, no GPU and no data files: they read these files, the
``metrics_eval.json`` and the ``diag/`` beside them.

``predictions.h5`` (``FORMAT_VERSION`` 1)::

    pred, true     (N, C, nx, ny, neta, T) float32, LZF-compressed, one chunk per event,
                   channel and 4 tau steps, so a plane reads only the chunks it crosses
    x, y, eta, tau the cell centres (fm, fm, -, fm/c); tau are the predicted steps
    event_index    (N,) the row of each event in the evaluated source (lo..hi of the split)
    attrs          format_version, channel_names (JSON), meta (JSON: model_dir, checkpoint,
                   train_config, ...), train_config_yaml

``error_summary.npz``: ``x, y, eta, tau``, ``event_index`` (all scored events), and per
channel ``max_eta_tau``, ``mean_eta_tau`` ``(C, neta, T)`` and ``max_xy``, ``mean_xy``
``(C, nx, ny)`` (|pred - true| reduced over the other axes and the events),
``event_max``, ``event_rms`` and ``true_max`` ``(N, C)``. ``error_summary.json``: the
channel names, the number of events, and the ``k`` worst cells per channel.

``EvalPredictions`` reads these lazily (``h5py`` datasets, sliced on demand), or wraps
arrays already in memory (``from_arrays``), so the plots in ``glacierfno.eval_plots`` work
on both. An evaluation without ``predictions.h5`` opens from its summary alone: error maps,
worst cells, event table and diagnostics then work, slices and contours do not.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
PREDICTIONS_FILE = 'predictions.h5'
ERRORS_NPZ = 'error_summary.npz'
ERRORS_JSON = 'error_summary.json'
DEFAULT_SAVE_EVENTS = 10                         # save_predictions: true
VELOCITY_CHANNELS = ('vx', 'vy', 'vz')
AXES = ('x', 'y', 'eta', 'tau')                 # array axes 2..5
DEFAULT_CHANNELS = ('ε', 'vx', 'vy', 'vz')
UNITS = {'ε': 'GeV/fm³', 'e': 'GeV/fm³', 'vx': 'c', 'vy': 'c', 'vz': 'c'}
AXIS_LABELS = {'x': 'x (fm)', 'y': 'y (fm)', 'eta': 'η_s', 'tau': 'τ (fm/c)'}
_COORD_KEYS = ('x_coords', 'y_coords', 'eta_coords', 'tau_out_coords')


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------
def save_predictions_count(value, n_scored):
    """How many events ``save_predictions: value`` stores out of ``n_scored``.

    ``false``/``null`` -> 0; ``true`` -> the first ``DEFAULT_SAVE_EVENTS`` (10);
    ``'all'`` -> all; a number N -> the first N. Anything else raises ``ValueError``.
    """
    if value is None or value is False:
        return 0
    if value is True:
        return min(DEFAULT_SAVE_EVENTS, n_scored)
    if isinstance(value, str) and value.strip().lower() == 'all':
        return n_scored
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0:
        return min(int(value), n_scored)
    raise ValueError(f"save_predictions must be false, true (the first "
                     f"{DEFAULT_SAVE_EVENTS} events), 'all' or a number of events; "
                     f"got {value!r}")


def predictions_size_gib(event_shape, n_events):
    """Uncompressed size of ``predictions.h5`` (prediction and truth, float32), GiB."""
    return 2 * 4 * float(np.prod(event_shape)) * n_events / 2 ** 30


class PredictionsWriter:
    """``predictions.h5`` written batch by batch (see :func:`save_predictions`).

    ``event_shape`` is ``(C, nx, ny, neta, T)``; ``n_events`` how many events the file
    holds, filled in order by ``write(pred_b, true_b)`` (extra events are ignored, so a
    caller can feed every batch).  ``close()`` (or the ``with`` block) checks that all
    were written.  Same layout and attributes as ``save_predictions``.
    """

    def __init__(self, path, event_shape, n_events, coords, *, event_index=None,
                 channel_names=None, meta=None, train_config_yaml=None):
        import h5py

        event_shape = tuple(int(v) for v in event_shape)
        if len(event_shape) != 5:
            raise ValueError(f'event_shape must be (C, nx, ny, neta, T); got {event_shape}')
        self.n = int(n_events)
        if self.n < 1:
            raise ValueError('no events to save')
        self.event_shape = event_shape
        event_index = (np.arange(self.n) if event_index is None
                       else np.asarray(event_index)[:self.n])
        if len(event_index) != self.n:
            raise ValueError(f'{len(event_index)} event indices for {self.n} events')
        channel_names = list(channel_names or DEFAULT_CHANNELS[:event_shape[0]])
        if len(channel_names) != event_shape[0]:
            raise ValueError(f'{len(channel_names)} channel names for {event_shape[0]} channels')
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        chunks = (1, 1) + event_shape[1:4] + (min(4, event_shape[4]),)
        self._f = f = h5py.File(self.path, 'w')
        self._ds = {name: f.create_dataset(name, shape=(self.n,) + event_shape,
                                           dtype='float32', chunks=chunks, compression='lzf')
                    for name in ('pred', 'true')}
        for ax, key in zip(AXES, _COORD_KEYS):
            f.create_dataset(ax, data=np.asarray(coords[key], dtype=np.float64))
        f.create_dataset('event_index', data=event_index.astype(np.int64))
        f.attrs['format_version'] = FORMAT_VERSION
        f.attrs['channel_names'] = json.dumps(channel_names)
        f.attrs['meta'] = json.dumps(meta or {}, default=str)
        if train_config_yaml is not None:
            f.attrs['train_config_yaml'] = train_config_yaml
        self.pos = 0

    @property
    def full(self):
        return self.pos >= self.n

    def write(self, pred, true):
        """Append the next events (b, C, nx, ny, neta, T); beyond ``n_events`` ignored."""
        if tuple(pred.shape) != tuple(true.shape) or tuple(pred.shape[1:]) != self.event_shape:
            raise ValueError(f'pred {tuple(pred.shape)} and true {tuple(true.shape)}: expected '
                             f'(b,) + {self.event_shape}')
        for i in range(pred.shape[0]):             # one event at a time: no full copy
            if self.full:
                break
            self._ds['pred'][self.pos] = np.asarray(pred[i], dtype=np.float32)
            self._ds['true'][self.pos] = np.asarray(true[i], dtype=np.float32)
            self.pos += 1

    def close(self):
        if self._f is None:
            return self.path
        self._f.close()
        self._f = None
        if self.pos < self.n:
            raise ValueError(f'{self.path}: {self.pos} of {self.n} events written')
        return self.path

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        if exc_type is None:
            self.close()
        elif self._f is not None:
            self._f.close()
            self._f = None


def save_predictions(path, pred, true, coords, *, event_index=None, channel_names=None,
                     meta=None, train_config_yaml=None, n_events=None):
    """Write predicted and true fields to ``path`` (an ``.h5`` file).

    Parameters
    ----------
    pred, true : array (N, C, nx, ny, neta, T)
        Physical units, as ``run_inference`` returns them (initial condition dropped).
    coords : dict
        ``x_coords``, ``y_coords``, ``eta_coords``, ``tau_out_coords``, as
        ``glacierfno.eval.compute_grid_coords`` returns them.
    event_index : array (N,), optional
        Row of each event in the evaluated source; default 0..N-1.
    n_events : int, optional
        Keep only the first ``n_events`` events.
    meta : dict, optional
        Anything JSON-serialisable describing the run (model_dir, checkpoint, ...).
    """
    if tuple(pred.shape) != tuple(true.shape) or len(pred.shape) != 6:
        raise ValueError(f'pred and true must both be (N, C, nx, ny, neta, T); got '
                         f'{tuple(pred.shape)} and {tuple(true.shape)}')
    n = pred.shape[0] if n_events is None else min(int(n_events), pred.shape[0])
    if n < 1:
        raise ValueError('no events to save')
    with PredictionsWriter(path, pred.shape[1:], n, coords, event_index=event_index,
                           channel_names=channel_names, meta=meta,
                           train_config_yaml=train_config_yaml) as w:
        for i in range(n):
            w.write(pred[i:i + 1], true[i:i + 1])
    return w.path


def _cell_row(e, event_index, flat, shape, coords, err, p, t):
    ijk = np.unravel_index(int(flat), shape)
    row = {'event': int(e), 'event_index': int(event_index), 'error': float(err),
           'pred': float(p), 'true': float(t)}
    for ax, i, n in zip(AXES, ijk, shape):
        row[f'i{ax}'] = int(i)
        row[ax] = float(coords[ax][i])
        row[f'edge_{ax}'] = int(min(i, n - 1 - i))
    return row


class ErrorSummaryAccumulator:
    """The error summary of :func:`compute_error_summary`, fed batch by batch.

    ``add(pred_b, true_b)`` takes the next events ``(b, C, nx, ny, neta, T)``;
    ``result()`` returns ``(arrays, info)``.  ``event_index`` gives the source row of
    every event that will be added (default 0, 1, ...).  Memory: the maps and the k
    worst cells per event and channel, not the fields.
    """

    def __init__(self, coords, *, channel_names=None, event_index=None, k=20, v_cut=None):
        self.co = {ax: np.asarray(coords[key]) for ax, key in zip(AXES, _COORD_KEYS)}
        self.channel_names = channel_names
        # velocity errors of cells with true e below v_cut count as 0 (not scored)
        self.v_cut = None if not v_cut else float(v_cut)
        self.event_index = None if event_index is None else np.asarray(event_index)
        self.k = int(k)
        self.n = 0
        self._init = False

    def _setup(self, nc, shape):
        self.nc, self.shape = nc, shape
        self.max_et = np.zeros((nc,) + shape[2:])
        self.sum_et = np.zeros((nc,) + shape[2:])
        self.max_xy = np.zeros((nc,) + shape[:2])
        self.sum_xy = np.zeros((nc,) + shape[:2])
        self.ev_max, self.ev_rms, self.tr_max = [], [], []
        self.cand = [[] for _ in range(nc)]
        self._init = True

    def add(self, pred, true):
        nc = int(pred.shape[1])
        shape = tuple(int(v) for v in pred.shape[2:])
        if not self._init:
            self._setup(nc, shape)
        elif (nc, shape) != (self.nc, self.shape):
            raise ValueError(f'event shape {(nc,) + shape}, earlier {(self.nc,) + self.shape}')
        k = self.k
        names = list(self.channel_names or DEFAULT_CHANNELS[:nc])
        for j in range(pred.shape[0]):
            e = self.n
            p_all = np.asarray(pred[j], dtype=np.float32)
            t_all = np.asarray(true[j], dtype=np.float32)
            em, er, tm = np.zeros(nc), np.zeros(nc), np.zeros(nc)
            cut_mask = (t_all[names.index('ε') if 'ε' in names else 0] < self.v_cut
                        if self.v_cut is not None else None)
            for c in range(nc):
                p, t = p_all[c], t_all[c]
                d = np.abs(p - t)
                if cut_mask is not None and names[c] in VELOCITY_CHANNELS:
                    d = np.where(cut_mask, np.float32(0), d)
                self.max_et[c] = np.maximum(self.max_et[c], d.max(axis=(0, 1)))
                self.sum_et[c] += d.mean(axis=(0, 1))
                self.max_xy[c] = np.maximum(self.max_xy[c], d.max(axis=(2, 3)))
                self.sum_xy[c] += d.mean(axis=(2, 3))
                em[c] = d.max()
                er[c] = np.sqrt(np.mean(d.astype(np.float64) ** 2))
                tm[c] = np.abs(t).max()
                flat = d.ravel()
                kk = min(k, flat.size)
                for i in np.argpartition(flat, -kk)[-kk:]:
                    self.cand[c].append((float(flat[i]), e, int(i), float(p.ravel()[i]),
                                         float(t.ravel()[i])))
                # only the k largest per channel can survive: keep the list short
                if len(self.cand[c]) > 4 * k:
                    self.cand[c].sort(key=lambda r: -r[0])
                    del self.cand[c][k:]
            self.ev_max.append(em); self.ev_rms.append(er); self.tr_max.append(tm)
            self.n += 1

    def result(self):
        """``(arrays, info)`` over all events added, what ``save_error_summary`` writes."""
        if not self._init:
            raise ValueError('no events added')
        n, nc, k, co = self.n, self.nc, self.k, self.co
        channel_names = list(self.channel_names or DEFAULT_CHANNELS[:nc])
        event_index = np.arange(n) if self.event_index is None else self.event_index[:n]
        if len(event_index) != n:
            raise ValueError(f'{len(event_index)} event indices for {n} events')
        worst = {}
        for c, name in enumerate(channel_names):
            cand = sorted(self.cand[c], key=lambda r: -r[0])
            worst[name] = [_cell_row(e, event_index[e], i, self.shape, co, err, pv, tv)
                           for err, e, i, pv, tv in cand[:k]]
        arrays = {'x': co['x'], 'y': co['y'], 'eta': co['eta'], 'tau': co['tau'],
                  'event_index': event_index.astype(np.int64),
                  'max_eta_tau': self.max_et, 'mean_eta_tau': self.sum_et / max(n, 1),
                  'max_xy': self.max_xy, 'mean_xy': self.sum_xy / max(n, 1),
                  'event_max': np.array(self.ev_max).reshape(n, nc),
                  'event_rms': np.array(self.ev_rms).reshape(n, nc),
                  'true_max': np.array(self.tr_max).reshape(n, nc)}
        info = {'format_version': FORMAT_VERSION, 'channel_names': channel_names,
                'n_events': n, 'k': int(k), 'v_cut': self.v_cut, 'worst': worst}
        return arrays, info


def compute_error_summary(pred, true, coords, *, channel_names=None, event_index=None, k=20,
                          v_cut=None):
    """Reductions of |pred - true| over all events: maps, per-event numbers, worst cells.

    ``pred`` and ``true`` are ``(N, C, nx, ny, neta, T)``, numpy arrays or anything that
    returns one event by ``pred[e]`` (an ``h5py`` dataset); one event is read at a time.
    ``coords`` as ``compute_grid_coords`` returns them. Returns ``(arrays, info)``, what
    ``save_error_summary`` writes.  ``ErrorSummaryAccumulator`` does the same batch by
    batch.
    """
    acc = ErrorSummaryAccumulator(coords, channel_names=channel_names,
                                  event_index=event_index, k=k, v_cut=v_cut)
    for e in range(int(pred.shape[0])):
        acc.add(np.asarray(pred[e])[None], np.asarray(true[e])[None])
    if acc.n == 0:
        raise ValueError('no events')
    return acc.result()


def save_error_summary(odir, arrays, info):
    """Write ``error_summary.npz`` and ``error_summary.json`` into ``odir``."""
    odir = Path(odir)
    odir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(odir / ERRORS_NPZ, **arrays)
    (odir / ERRORS_JSON).write_text(json.dumps(info, indent=1))
    return odir / ERRORS_NPZ


def load_error_summary(odir):
    """The summary in ``odir`` as one dict (arrays and info), or None."""
    odir = Path(odir)
    if not (odir / ERRORS_NPZ).exists() or not (odir / ERRORS_JSON).exists():
        return None
    with np.load(odir / ERRORS_NPZ) as d:
        out = {k: d[k] for k in d.files}
    out.update(json.loads((odir / ERRORS_JSON).read_text()))
    return out


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
class EvalPredictions:
    """Predicted and true fields of one evaluation, from a file or from arrays.

    ``pred`` and ``true`` are ``(N, C, nx, ny, neta, T)``: ``h5py`` datasets when opened
    from a file (read on slicing), numpy arrays otherwise, or ``None`` for an evaluation
    opened from its error summary alone (``has_fields`` False). Use ``plane`` and ``field``
    to read parts; ``errors``, ``diag`` and ``metrics`` hold the evaluation's other
    outputs if found.
    """

    def __init__(self, pred, true, x, y, eta, tau, *, channel_names=None, event_index=None,
                 meta=None, label=None, diag=None, metrics=None, errors=None,
                 train_config_yaml=None, v_cut=None, _file=None):
        if (pred is None) != (true is None):
            raise ValueError('give both pred and true, or neither')
        if pred is not None and tuple(pred.shape) != tuple(true.shape):
            raise ValueError(f'pred {pred.shape} and true {true.shape} differ')
        self.pred, self.true = pred, true
        self.coords = {'x': np.asarray(x), 'y': np.asarray(y),
                       'eta': np.asarray(eta), 'tau': np.asarray(tau)}
        if pred is not None:
            for i, ax in enumerate(AXES):
                if len(self.coords[ax]) != pred.shape[2 + i]:
                    raise ValueError(f'{ax}: {len(self.coords[ax])} coordinates for '
                                     f'{pred.shape[2 + i]} cells')
        nc = pred.shape[1] if pred is not None else len(DEFAULT_CHANNELS)
        self.channel_names = list(channel_names or DEFAULT_CHANNELS[:nc])
        n = pred.shape[0] if pred is not None else 0
        self.event_index = np.arange(n) if event_index is None else np.asarray(event_index)
        self.meta = meta or {}
        self.label = label or self.meta.get('label') or 'run'
        self.diag = diag
        self.metrics = metrics
        self.errors = errors
        self.train_config_yaml = train_config_yaml
        # velocity cut (GeV/fm^3): velocities of cells with true e below it are shown
        # blank, left out of the profiles and not counted in the error maps; None = all
        self.v_cut = None if v_cut is None else float(v_cut)
        self._file = _file

    # -- construction --------------------------------------------------------
    @classmethod
    def from_arrays(cls, pred, true, coords, **kw):
        """Wrap in-memory arrays; ``coords`` as ``compute_grid_coords`` returns them."""
        return cls(pred, true, *(coords[k] for k in _COORD_KEYS), **kw)

    @classmethod
    def open(cls, path, label=None, v_cut='auto'):
        """See :meth:`_open`.  ``v_cut``: the velocity cut (GeV/fm^3), ``None`` for none, or
        ``'auto'`` (default): the ``vacuum_velocity_mask`` e_min of the training config if
        the run was trained with one (its velocities below it are unconstrained), else
        none."""
        ep = cls._open(path, label)
        ep.v_cut = ep.training_v_cut() if v_cut == 'auto' else (
            None if v_cut is None else float(v_cut))
        return ep

    def training_v_cut(self):
        """The ``vacuum_velocity_mask`` e_min of the run's training config, or None."""
        cfg = None
        if self.train_config_yaml:
            import yaml
            try:
                cfg = yaml.safe_load(self.train_config_yaml)
            except yaml.YAMLError:
                cfg = None
        if not isinstance(cfg, dict) or cfg.get('vacuum_velocity_mask') in (None, False):
            return None
        from .vacuum_mask import parse_vacuum_mask
        return parse_vacuum_mask(cfg.get('vacuum_velocity_mask'))

    def is_velocity(self, channel):
        return self.channel_names[self.channel(channel)] in VELOCITY_CHANNELS

    def _cut_for(self, channel, v_cut):
        """The cut that applies to ``channel``: ``v_cut`` if given (0 = none), else the
        set's own; None for the energy density."""
        if not self.is_velocity(channel):
            return None
        cut = self.v_cut if v_cut is None else float(v_cut)
        return cut if cut else None

    @classmethod
    def _open(cls, path, label=None):
        """Open an evaluation directory (``odir`` of ``evaluate.py``) or its ``predictions.h5``.

        Loads ``predictions.h5`` if there, the error summary, ``metrics_eval.json`` and
        ``diag/field_diagnostics.*`` when present. Without ``predictions.h5`` the
        evaluation opens from its error summary alone. ``label`` defaults to the run's
        directory name.
        """
        path = Path(path)
        if path.is_dir():
            odir, h5 = path, path / PREDICTIONS_FILE
        else:
            odir, h5 = path.parent, path
        if label is None:
            # runs/<group>/<run>/eval/... -> <run>
            label = odir.parent.name if odir.name.startswith('eval') else odir.name
        extra = dict(label=label, metrics=None, diag=None, errors=load_error_summary(odir))
        if (odir / 'metrics_eval.json').exists():
            extra['metrics'] = json.loads((odir / 'metrics_eval.json').read_text())
        npz = odir / 'diag' / 'field_diagnostics.npz'
        if npz.exists():
            with np.load(npz) as d:
                extra['diag'] = {k: d[k] for k in d.files}
            js = odir / 'diag' / 'field_diagnostics.json'
            if js.exists():
                extra['diag']['summary'] = json.loads(js.read_text())
        if not h5.exists():
            err = extra['errors']
            if err is None:
                raise FileNotFoundError(
                    f'neither {h5.name} nor {ERRORS_NPZ} in {odir}: evaluate the run with '
                    f'the current evaluate.py (save_predictions for the fields)')
            return cls(None, None, err['x'], err['y'], err['eta'], err['tau'],
                       channel_names=err['channel_names'], event_index=np.zeros(0, int),
                       **extra)
        import h5py
        f = h5py.File(h5, 'r')
        version = int(f.attrs.get('format_version', 0))
        if version > FORMAT_VERSION:
            f.close()
            raise ValueError(f'{h5}: format version {version} is newer than this '
                             f'reader ({FORMAT_VERSION})')
        return cls(f['pred'], f['true'], f['x'][:], f['y'][:], f['eta'][:], f['tau'][:],
                   channel_names=json.loads(f.attrs['channel_names']),
                   event_index=f['event_index'][:], meta=json.loads(f.attrs.get('meta', '{}')),
                   train_config_yaml=f.attrs.get('train_config_yaml'), _file=f, **extra)

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        scored = self.errors['n_events'] if self.errors else '?'
        cut = '' if self.v_cut is None else f', velocities where true e >= {self.v_cut:g}'
        return (f'EvalPredictions({self.label!r}, stored events={self.n_events}, '
                f'scored events={scored}{cut})')

    # -- access ----------------------------------------------------------------
    @property
    def has_fields(self):
        """True if prediction and truth fields are stored (``save_predictions``)."""
        return self.pred is not None

    @property
    def n_events(self):
        """Events with stored fields (0 without ``predictions.h5``)."""
        return int(self.pred.shape[0]) if self.pred is not None else 0

    @property
    def n_scored(self):
        """Events the evaluation scored: from the error summary, else the stored ones."""
        return int(self.errors['n_events']) if self.errors else self.n_events

    @property
    def shape(self):
        return tuple(self.pred.shape) if self.pred is not None else None

    def channel(self, ch):
        """Channel index from an index or a name (``'e'`` is accepted for ``'ε'``)."""
        if isinstance(ch, (int, np.integer)):
            if not 0 <= ch < len(self.channel_names):
                raise IndexError(f'channel {ch} out of range')
            return int(ch)
        names = [('e' if n == 'ε' else n) for n in self.channel_names]
        key = 'e' if ch == 'ε' else ch
        if key not in names:
            raise KeyError(f'channel {ch!r} not in {self.channel_names}')
        return names.index(key)

    def nearest(self, axis, value):
        """Index of the cell centre on ``axis`` nearest to ``value``."""
        return int(np.argmin(np.abs(self.coords[axis] - float(value))))

    def _need_fields(self):
        if self.pred is None:
            raise ValueError(f'{self.label}: no stored fields (only the error summary); '
                             f'evaluate with save_predictions: true')

    def plane(self, which, event, channel, plane=('x', 'y'), at=None, v_cut=None):
        """A 2D slice ``(n_a, n_b)`` of ``'pred'``, ``'true'`` or ``'diff'`` (pred - true).

        ``plane`` names the two free axes, in display order (horizontal, vertical);
        ``at`` gives the other two in physical units (nearest cell); missing ones
        default to 0 for x, y and eta and to the first predicted step for tau.  For a
        velocity, cells with true e below the cut (``v_cut``, default the set's own;
        0 = none) are NaN.
        """
        self._need_fields()
        a, b = plane
        if a == b or a not in AXES or b not in AXES:
            raise ValueError(f'plane must name two different axes of {AXES}; got {plane}')
        idx = self._index(event, channel, at, free=(a, b))
        if which == 'diff':
            out = self.pred[idx].astype(np.float64) - self.true[idx]
        elif which in ('pred', 'true'):
            out = np.asarray(getattr(self, which)[idx], dtype=np.float64)
        else:
            raise ValueError(f"which must be 'pred', 'true' or 'diff'; got {which!r}")
        cut = self._cut_for(channel, v_cut)
        if cut is not None:
            e_idx = (idx[0], self.channel('ε')) + idx[2:]
            out = np.where(np.asarray(self.true[e_idx]) >= cut, out, np.nan)
        # numpy keeps the free axes in array order; put a first
        return out if AXES.index(a) < AXES.index(b) else out.T

    def fixed_values(self, plane, at=None):
        """The physical values the two fixed axes of ``plane`` are actually taken at."""
        return {ax: float(self.coords[ax][self._fixed_index(ax, at)])
                for ax in AXES if ax not in plane}

    def default_cut(self, axis):
        """Where ``axis`` is cut when ``at`` leaves it out: the cell nearest 0 for x, y and
        eta, the first predicted step for tau."""
        return float(self.coords[axis][self._fixed_index(axis, None)])

    def field(self, which, event, channel, v_cut=None):
        """The whole ``(nx, ny, neta, T)`` field of one event and channel; for a velocity,
        NaN where the true e is below the cut (``v_cut``, default the set's own; 0 = none)."""
        self._need_fields()
        c = self.channel(channel)
        if which == 'diff':
            out = self.pred[event, c].astype(np.float64) - self.true[event, c]
        else:
            out = np.asarray(getattr(self, which)[event, c], dtype=np.float64)
        cut = self._cut_for(c, v_cut)
        if cut is not None:
            out = np.where(np.asarray(self.true[event, self.channel('ε')]) >= cut, out, np.nan)
        return out

    def below_cut(self, event, channel, v_cut=None):
        """Boolean ``(nx, ny, neta, T)``: the cells whose velocity is cut (None if no cut)."""
        cut = self._cut_for(channel, v_cut)
        if cut is None:
            return None
        return np.asarray(self.true[event, self.channel('ε')]) < cut

    def _fixed_index(self, ax, at):
        at = at or {}
        if ax in at and at[ax] is not None:
            return self.nearest(ax, at[ax])
        return 0 if ax == 'tau' else self.nearest(ax, 0.0)

    def _index(self, event, channel, at, free):
        if not 0 <= event < self.n_events:
            raise IndexError(f'event {event} out of range (0..{self.n_events - 1})')
        idx = [int(event), self.channel(channel)]
        for ax in AXES:
            idx.append(slice(None) if ax in free else self._fixed_index(ax, at))
        return tuple(idx)


# ---------------------------------------------------------------------------
# where the errors are
# ---------------------------------------------------------------------------
_SUMMARY_MAPS = {frozenset(('eta', 'tau')): 'eta_tau', frozenset(('x', 'y')): 'xy'}


def _summary_cut_ok(ep, channel, v_cut):
    """The error summary was made with the cut that applies to ``channel`` now."""
    want = ep._cut_for(channel, v_cut)
    have = ep.errors.get('v_cut') if ep.errors is not None else None
    if want is None:
        return not have or not ep.is_velocity(channel)
    return have is not None and abs(float(have) - want) < 1e-12


def _use_summary(ep, keep, events, source, channel=0, v_cut=None):
    if source not in ('auto', 'summary', 'fields'):
        raise ValueError(f"source must be 'auto', 'summary' or 'fields'; got {source!r}")
    ok = (ep.errors is not None and events is None
          and (keep is None or frozenset(keep) in _SUMMARY_MAPS)
          and _summary_cut_ok(ep, channel, v_cut))
    if source == 'summary' and not ok:
        raise ValueError(f'{ep.label}: no error summary for this request (keep={keep}, '
                         f'events={events})')
    if source == 'fields' or not ok:
        ep._need_fields()
        return False
    return True


def abs_error_map(ep, channel, keep=('eta', 'tau'), stat='max', events=None, source='auto',
                  return_n=False, v_cut=None):
    """|pred - true| reduced over the events and the axes not in ``keep``.

    ``stat`` is ``'max'`` or ``'mean'``. Returns an array over ``keep`` (array axis
    order). ``source='auto'`` takes the error summary (all scored events) for keep =
    (eta, tau) or (x, y) when present and ``events`` is None, else the stored fields (one
    event read at a time). With ``return_n``, also the number of events it covers.
    With a velocity cut (``v_cut``, default the set's own), velocity errors of cells with
    true e below it count as 0; the summary is used only if it was made with that cut.
    """
    if stat not in ('max', 'mean'):
        raise ValueError(f"stat must be 'max' or 'mean'; got {stat!r}")
    if _use_summary(ep, keep, events, source, channel, v_cut):
        m = ep.errors[f'{stat}_{_SUMMARY_MAPS[frozenset(keep)]}'][ep.channel(channel)]
        return (m, ep.n_scored) if return_n else m
    red = tuple(i for i, ax in enumerate(AXES) if ax not in keep)
    events = range(ep.n_events) if events is None else events
    acc, n = None, 0
    for e in events:
        err = np.abs(ep.field('diff', e, channel, v_cut=0))
        cut = ep.below_cut(e, channel, v_cut)
        if cut is not None:
            err[cut] = 0.0
        r = err.max(axis=red) if stat == 'max' else err.mean(axis=red)
        acc = r if acc is None else (np.maximum(acc, r) if stat == 'max' else acc + r)
        n += 1
    if acc is None:
        raise ValueError('no events')
    out = acc if stat == 'max' else acc / n
    return (out, n) if return_n else out


def worst_cells(ep, channel=0, k=10, events=None, source='auto', v_cut=None):
    """The ``k`` cells with the largest |pred - true|, over the events given (default all).

    Returns a list of dicts, largest first: event (position among the scored events),
    event_index (its source row), the cell indices (ix, iy, ieta, itau), their coordinates,
    pred, true and the error, and the distance in cells to the nearest edge of each axis
    (``edge_x`` ... ``edge_tau``; 0 = on the edge). From the error summary (all scored
    events) when present and ``k`` is within what it kept, else from the stored fields.
    """
    c = ep.channel(channel)
    if source not in ('auto', 'summary', 'fields'):
        raise ValueError(f"source must be 'auto', 'summary' or 'fields'; got {source!r}")
    summary_ok = (ep.errors is not None and events is None and k <= ep.errors['k']
                  and _summary_cut_ok(ep, c, v_cut))
    if source == 'summary' and not summary_ok:
        raise ValueError(f'{ep.label}: the error summary cannot answer this '
                         f'(k={k}, events={events})')
    if summary_ok and source != 'fields':
        return [dict(r) for r in ep.errors['worst'][ep.channel_names[c]][:k]]
    ep._need_fields()
    events = range(ep.n_events) if events is None else events
    cand = []
    shape = tuple(ep.pred.shape[2:])
    for e in events:
        p = np.asarray(ep.pred[e, c], dtype=np.float64).ravel()
        t = np.asarray(ep.true[e, c], dtype=np.float64).ravel()
        err = np.abs(p - t)
        cut = ep.below_cut(e, c, v_cut)
        if cut is not None:
            err[cut.ravel()] = 0.0
        kk = min(k, err.size)
        for i in np.argpartition(err, -kk)[-kk:]:
            cand.append((err[i], e, i, p[i], t[i]))
    cand.sort(key=lambda r: -r[0])
    return [_cell_row(e, ep.event_index[e], i, shape, ep.coords, err, p, t)
            for err, e, i, p, t in cand[:k]]


def event_table(ep, channel=0, v_cut=None):
    """One row per scored event, largest error first: max and rms |pred - true| of the
    channel, the largest |true| value, and whether its fields are stored (viewable).
    With a velocity cut that the error summary was not made with, only the stored events
    (from their fields)."""
    c = ep.channel(channel)
    if ep.errors is not None and _summary_cut_ok(ep, c, v_cut):
        ev_idx = ep.errors['event_index']
        mx, rms, tmx = (ep.errors[k][:, c] for k in ('event_max', 'event_rms', 'true_max'))
    else:
        ep._need_fields()
        ev_idx = ep.event_index
        mx, rms, tmx = (np.zeros(ep.n_events) for _ in range(3))
        for e in range(ep.n_events):
            d = np.abs(ep.field('diff', e, c, v_cut=0))
            cut = ep.below_cut(e, c, v_cut)
            if cut is not None:
                d[cut] = 0.0
            mx[e], rms[e] = d.max(), np.sqrt(np.mean(d ** 2))
            tmx[e] = np.abs(ep.field('true', e, c)).max()
    rows = [{'event': e, 'event_index': int(ev_idx[e]), 'max_error': float(mx[e]),
             'rms_error': float(rms[e]), 'true_max': float(tmx[e]),
             'stored': e < ep.n_events} for e in range(len(ev_idx))]
    return sorted(rows, key=lambda r: -r['max_error'])


def same_events(sets):
    """True if all sets hold the same events on the same grid (so one truth serves all)."""
    a = sets[0]
    for b in sets[1:]:
        if a.shape != b.shape or not np.array_equal(a.event_index, b.event_index):
            return False
        if a.errors is not None and b.errors is not None and not np.array_equal(
                a.errors['event_index'], b.errors['event_index']):
            return False
        if any(a.coords[ax].shape != b.coords[ax].shape
               or not np.allclose(a.coords[ax], b.coords[ax]) for ax in AXES):
            return False
    return True
