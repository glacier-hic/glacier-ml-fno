"""Store an evaluation's predictions on disk and read them back for viewing.

``evaluate.py`` with ``save_predictions`` writes ``<odir>/predictions.h5``: the predicted and
the true fields of the scored events, in physical units, with their grid. Plots and the
viewer notebook (``notebooks/eval_viewer.py``) then need no model, no GPU and no data
files: they read this file, the ``metrics_eval.json`` and the ``diag/`` beside it.

File layout (``FORMAT_VERSION`` 1)::

    pred, true     (N, C, nx, ny, neta, T) float32, LZF-compressed, one chunk per event,
                   channel and 4 tau steps, so a plane reads only the chunks it crosses
    x, y, eta, tau the cell centres (fm, fm, -, fm/c); tau are the predicted steps
    event_index    (N,) the row of each event in the evaluated source (lo..hi of the split)
    attrs          format_version, channel_names (JSON), meta (JSON: model_dir, checkpoint,
                   train_config, ...), train_config_yaml

``EvalPredictions`` reads such a file lazily (``h5py`` datasets, sliced on demand), or wraps
arrays already in memory (``from_arrays``), so the plots in ``glacierfno.eval_plots`` work
on both.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
PREDICTIONS_FILE = 'predictions.h5'
AXES = ('x', 'y', 'eta', 'tau')                 # array axes 2..5
DEFAULT_CHANNELS = ('ε', 'vx', 'vy', 'vz')
UNITS = {'ε': 'GeV/fm³', 'e': 'GeV/fm³', 'vx': 'c', 'vy': 'c', 'vz': 'c'}
AXIS_LABELS = {'x': 'x (fm)', 'y': 'y (fm)', 'eta': 'η_s', 'tau': 'τ (fm/c)'}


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
    import h5py

    pred = np.asarray(pred)
    true = np.asarray(true)
    if pred.shape != true.shape or pred.ndim != 6:
        raise ValueError(f'pred and true must both be (N, C, nx, ny, neta, T); got '
                         f'{pred.shape} and {true.shape}')
    n = pred.shape[0] if n_events is None else min(int(n_events), pred.shape[0])
    if n < 1:
        raise ValueError('no events to save')
    if event_index is None:
        event_index = np.arange(pred.shape[0])
    event_index = np.asarray(event_index)[:n]
    channel_names = list(channel_names or DEFAULT_CHANNELS[:pred.shape[1]])
    if len(channel_names) != pred.shape[1]:
        raise ValueError(f'{len(channel_names)} channel names for {pred.shape[1]} channels')

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks = (1, 1) + pred.shape[2:5] + (min(4, pred.shape[5]),)
    with h5py.File(path, 'w') as f:
        for name, arr in (('pred', pred), ('true', true)):
            ds = f.create_dataset(name, shape=(n,) + pred.shape[1:], dtype='float32',
                                  chunks=chunks, compression='lzf')
            for i in range(n):                      # one event at a time: no full copy
                ds[i] = np.asarray(arr[i], dtype=np.float32)
        for ax, key in zip(AXES, ('x_coords', 'y_coords', 'eta_coords', 'tau_out_coords')):
            f.create_dataset(ax, data=np.asarray(coords[key], dtype=np.float64))
        f.create_dataset('event_index', data=event_index.astype(np.int64))
        f.attrs['format_version'] = FORMAT_VERSION
        f.attrs['channel_names'] = json.dumps(channel_names)
        f.attrs['meta'] = json.dumps(meta or {}, default=str)
        if train_config_yaml is not None:
            f.attrs['train_config_yaml'] = train_config_yaml
    return path


class EvalPredictions:
    """Predicted and true fields of one evaluation, from a file or from arrays.

    ``pred`` and ``true`` are ``(N, C, nx, ny, neta, T)``: ``h5py`` datasets when opened
    from a file (read on slicing), numpy arrays otherwise. Use ``plane`` and ``field`` to
    read parts; ``diag`` and ``metrics`` hold the evaluation's other outputs if found.
    """

    def __init__(self, pred, true, x, y, eta, tau, *, channel_names=None, event_index=None,
                 meta=None, label=None, diag=None, metrics=None, train_config_yaml=None,
                 _file=None):
        if tuple(pred.shape) != tuple(true.shape):
            raise ValueError(f'pred {pred.shape} and true {true.shape} differ')
        self.pred, self.true = pred, true
        self.coords = {'x': np.asarray(x), 'y': np.asarray(y),
                       'eta': np.asarray(eta), 'tau': np.asarray(tau)}
        for i, ax in enumerate(AXES):
            if len(self.coords[ax]) != pred.shape[2 + i]:
                raise ValueError(f'{ax}: {len(self.coords[ax])} coordinates for '
                                 f'{pred.shape[2 + i]} cells')
        self.channel_names = list(channel_names or DEFAULT_CHANNELS[:pred.shape[1]])
        self.event_index = (np.arange(pred.shape[0]) if event_index is None
                            else np.asarray(event_index))
        self.meta = meta or {}
        self.label = label or self.meta.get('label') or 'run'
        self.diag = diag
        self.metrics = metrics
        self.train_config_yaml = train_config_yaml
        self._file = _file

    # -- construction --------------------------------------------------------
    @classmethod
    def from_arrays(cls, pred, true, coords, **kw):
        """Wrap in-memory arrays; ``coords`` as ``compute_grid_coords`` returns them."""
        return cls(pred, true, coords['x_coords'], coords['y_coords'],
                   coords['eta_coords'], coords['tau_out_coords'], **kw)

    @classmethod
    def open(cls, path, label=None):
        """Open ``predictions.h5``, or an evaluation directory that holds one.

        ``metrics_eval.json`` and ``diag/field_diagnostics.npz`` next to the file are
        loaded too when present. ``label`` defaults to the run's directory name.
        """
        import h5py

        path = Path(path)
        if path.is_dir():
            path = path / PREDICTIONS_FILE
        if not path.exists():
            raise FileNotFoundError(
                f'{path} not found: evaluate the run with save_predictions: true')
        f = h5py.File(path, 'r')
        version = int(f.attrs.get('format_version', 0))
        if version > FORMAT_VERSION:
            f.close()
            raise ValueError(f'{path}: format version {version} is newer than this '
                             f'reader ({FORMAT_VERSION})')
        meta = json.loads(f.attrs.get('meta', '{}'))
        odir = path.parent
        if label is None:
            # runs/<group>/<run>/eval/predictions.h5 -> <run>
            label = odir.parent.name if odir.name.startswith('eval') else odir.name
        metrics = None
        if (odir / 'metrics_eval.json').exists():
            metrics = json.loads((odir / 'metrics_eval.json').read_text())
        diag = None
        npz = odir / 'diag' / 'field_diagnostics.npz'
        if npz.exists():
            with np.load(npz) as d:
                diag = {k: d[k] for k in d.files}
            js = odir / 'diag' / 'field_diagnostics.json'
            if js.exists():
                diag['summary'] = json.loads(js.read_text())
        return cls(f['pred'], f['true'], f['x'][:], f['y'][:], f['eta'][:], f['tau'][:],
                   channel_names=json.loads(f.attrs['channel_names']),
                   event_index=f['event_index'][:], meta=meta, label=label,
                   diag=diag, metrics=metrics,
                   train_config_yaml=f.attrs.get('train_config_yaml'), _file=f)

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return (f'EvalPredictions({self.label!r}, events={self.n_events}, '
                f'shape={tuple(self.pred.shape[1:])})')

    # -- access ----------------------------------------------------------------
    @property
    def n_events(self):
        return int(self.pred.shape[0])

    @property
    def shape(self):
        return tuple(self.pred.shape)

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

    def plane(self, which, event, channel, plane=('x', 'y'), at=None):
        """A 2D slice ``(n_a, n_b)`` of ``'pred'``, ``'true'`` or ``'diff'`` (pred - true).

        ``plane`` names the two free axes, in display order (horizontal, vertical);
        ``at`` gives the other two in physical units (nearest cell); missing ones
        default to 0 for x, y and eta and to the first predicted step for tau.
        """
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
        # numpy keeps the free axes in array order; put a first
        return out if AXES.index(a) < AXES.index(b) else out.T

    def fixed_values(self, plane, at=None):
        """The physical values the two fixed axes of ``plane`` are actually taken at."""
        out = {}
        for ax in AXES:
            if ax in plane:
                continue
            out[ax] = float(self.coords[ax][self._fixed_index(ax, at)])
        return out

    def default_cut(self, axis):
        """Where ``axis`` is cut when ``at`` leaves it out: the cell nearest 0 for x, y and
        eta, the first predicted step for tau."""
        return float(self.coords[axis][self._fixed_index(axis, None)])

    def field(self, which, event, channel):
        """The whole ``(nx, ny, neta, T)`` field of one event and channel."""
        c = self.channel(channel)
        if which == 'diff':
            return self.pred[event, c].astype(np.float64) - self.true[event, c]
        return np.asarray(getattr(self, which)[event, c], dtype=np.float64)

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


def abs_error_map(ep, channel, keep=('eta', 'tau'), stat='max', events=None):
    """|pred - true| reduced over the events and the axes not in ``keep``.

    ``stat`` is ``'max'`` or ``'mean'``. Returns an array over ``keep`` (array axis
    order). Reads one event at a time.
    """
    if stat not in ('max', 'mean'):
        raise ValueError(f"stat must be 'max' or 'mean'; got {stat!r}")
    red = tuple(i for i, ax in enumerate(AXES) if ax not in keep)
    events = range(ep.n_events) if events is None else events
    acc, n = None, 0
    for e in events:
        err = np.abs(ep.field('diff', e, channel))
        r = err.max(axis=red) if stat == 'max' else err.mean(axis=red)
        acc = r if acc is None else (np.maximum(acc, r) if stat == 'max' else acc + r)
        n += 1
    if acc is None:
        raise ValueError('no events')
    return acc if stat == 'max' else acc / n


def worst_cells(ep, channel=0, k=10, events=None):
    """The ``k`` cells with the largest |pred - true|, over the events given (default all).

    Returns a list of dicts, largest first: event, the cell indices (ix, iy, ieta, itau),
    their coordinates, pred, true and the error, and the distance in cells to the
    nearest edge of each axis (``edge_x`` ... ``edge_tau``; 0 = on the edge).
    """
    c = ep.channel(channel)
    events = range(ep.n_events) if events is None else events
    cand = []
    for e in events:
        p = np.asarray(ep.pred[e, c], dtype=np.float64)
        t = np.asarray(ep.true[e, c], dtype=np.float64)
        err = np.abs(p - t).ravel()
        kk = min(k, err.size)
        top = np.argpartition(err, -kk)[-kk:]
        for flat in top:
            cand.append((err[flat], e, flat, p.ravel()[flat], t.ravel()[flat]))
    cand.sort(key=lambda r: -r[0])
    shape = tuple(ep.pred.shape[2:])
    out = []
    for err, e, flat, p, t in cand[:k]:
        ijk = np.unravel_index(flat, shape)
        row = {'event': int(e), 'event_index': int(ep.event_index[e]), 'error': float(err),
               'pred': float(p), 'true': float(t)}
        for ax, i, n in zip(AXES, ijk, shape):
            row[f'i{ax}'] = int(i)
            row[ax] = float(ep.coords[ax][i])
            row[f'edge_{ax}'] = int(min(i, n - 1 - i))
        out.append(row)
    return out


def same_events(sets):
    """True if all sets hold the same events on the same grid (so one truth serves all)."""
    a = sets[0]
    for b in sets[1:]:
        if a.shape != b.shape or not np.array_equal(a.event_index, b.event_index):
            return False
        if any(not np.allclose(a.coords[ax], b.coords[ax]) for ax in AXES):
            return False
    return True
