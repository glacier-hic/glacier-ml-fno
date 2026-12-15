"""
glacierfno/data/evolution_array.py -- EvolutionArray: the lazy reader of glacier's hydro
evolution files for training.

One view over the evolutions of one or more HDF5 files (pair files, hydro-only files,
the FNO4d data files, local or ``osdf://`` / ``gs://``), with the rows of the retired
legacy reader (``MultiH5Array``, kept as the test oracle in tests/_reference_reader.py) --
files in the given order; for ``key="both"`` the legs of each event together (bg, jet,
bg, jet, ...); events left out by ``unique_bg`` -- so splits and the event fingerprints
are unchanged. What a file looks like comes from ``pyglacier.evolution_layout``,
which glacier keeps next to its writers. What is new is how it reads:

    ea = EvolutionArray(paths, key="arr_bg")
    ea[i]                                    # a whole row, (F, nx, ny, neta, ntau)
    ea.read(i, tau=slice(0, 60), xy=slice(8, 56), channels=0)   # one HDF5 selection
    ea.read_batch(rows, out=buf, tau=...)    # straight into a caller's (B, ...) array
    ea.live_lengths()                        # frames that hold fluid, per row, no data read

Files may differ in their tau length (each glacier job writes its own): the array is as
long as the longest file (or ``ntau=``), and frames past a file's end read as 0 -- what the
writers put after freeze-out anyway -- so a campaign needs no repadding first.

A selection becomes one HDF5 hyperslab, so only the chunks it touches are decompressed
(glacier's files: one tau frame per chunk; a file whose chunks span the whole tau axis is
reported once, with the rechunk command). Open files are kept per process in a small LRU,
reopened after fork and dropped by pickling; the chunk cache holds a few frames.
"""

from __future__ import annotations

import os
import warnings
from collections import OrderedDict

import numpy as np

from pyglacier import evolution_layout as layout

from ..remote import open_h5

__all__ = ["EvolutionArray"]

_DIM_KEYS = ("nFeatures", "nx", "ny", "neta")


def _sel(s):
    """An axis selection: None -> everything, an int -> that index (axis kept as length 1),
    a slice or a list as given."""
    if s is None:
        return slice(None)
    if isinstance(s, (int, np.integer)):
        return slice(int(s), int(s) + 1)
    return s


def _row_runs(ev, kid):
    """Split rows (event, key index) into [(kid, lo, hi), ...]: runs of one key over
    consecutive events, in row order."""
    if len(ev) == 0:
        return []
    brk = np.flatnonzero((np.diff(ev) != 1) | (np.diff(kid) != 0)) + 1
    starts = np.concatenate([[0], brk])
    stops = np.concatenate([brk, [len(ev)]])
    return [(int(kid[a]), int(ev[a]), int(ev[b - 1]) + 1) for a, b in zip(starts, stops)]


class EvolutionArray:
    """Lazy view over the evolutions of HDF5 files (see the module docstring).

    Parameters
    ----------
    paths        : list of paths or URIs, read as one dataset in this order
    global_start, global_stop : the window of rows exposed, [start, stop)
    key          : ``"arr"`` (default), ``"arr_bg"``, ``"both"`` or a list of evolutions
    unique_bg    : keep only events that own their background: bool, None (on for
                   arr_bg) or {key: bool}
    ntau         : the tau length of the array (default: the longest file's); frames past
                   a file's end read as 0, frames past ``ntau`` are not read
    max_open     : files kept open per process (least recently used are closed)
    cache_frames : chunk-cache size in frames per open file
    """

    def __init__(self, paths, global_start=0, global_stop=None, *, key="arr",
                 unique_bg=False, ntau=None, max_open=8, cache_frames=4):
        self._paths = [str(p) for p in ([paths] if isinstance(paths, (str, os.PathLike))
                                        else paths)]
        if not self._paths:
            raise ValueError("EvolutionArray needs at least one file")
        self.keys = layout.resolve_keys(key)
        self.unique_bg_by_key = layout.resolve_unique_bg(self.keys, unique_bg)
        self.key = self.keys[0] if len(self.keys) == 1 else layout.key_label(self.keys)
        self.unique_bg = (self.unique_bg_by_key[0] if len(self.keys) == 1
                          else dict(zip(self.keys, self.unique_bg_by_key)))
        self.max_open = int(max_open)
        self.cache_frames = int(cache_frames)
        self._handles = {}

        with open_h5(self._paths[0]) as f:
            layout.check_evolution(f, self._paths[0], self.keys[0])
            ds0 = f[self.keys[0]]
            self._dtype = ds0.dtype
            self._item_shape = tuple(ds0.shape[1:])        # (F, nx, ny, neta, ntau)
            self._chunk_bytes = int(np.prod(ds0.chunks or ds0.shape[1:])) * ds0.dtype.itemsize
            ref = {k: f.attrs[k] for k in _DIM_KEYS if k in f.attrs}
            self._attrs = dict(f.attrs)

        lengths, self._rows, self._n_dropped = [], [], [0] * len(self.keys)
        self._live, wide, self._file_ntau, self._skip_ok = [], [], [], []
        for p in self._paths:
            with open_h5(p) as f:
                for k, v in ref.items():
                    if k in f.attrs and f.attrs[k] != v:
                        raise ValueError(f"Dimension mismatch for '{k}': {self._paths[0]} has "
                                         f"{v}, {p} has {f.attrs[k]}")
                ns, live, nts = [], [], []
                for k in self.keys:
                    layout.check_evolution(f, p, k)
                    shp = tuple(f[k].shape[1:])
                    if shp[:-1] != self._item_shape[:-1]:      # tau may differ: padded
                        raise ValueError(f"Shape mismatch for '{k}': {self._paths[0]} has "
                                         f"{self._item_shape}, {p} has {shp}")
                    ns.append(f[k].shape[0])
                    nts.append(shp[-1])
                    ch = f[k].chunks
                    if ch is None or ch[-1] > 1:
                        wide.append(p)
                    lv = layout.live_frames(f, k)
                    live.append(np.full(f[k].shape[0], shp[-1], np.int64) if lv is None else lv)
                if len(set(ns)) > 1:
                    raise ValueError(f"{p}: the evolutions {list(self.keys)} have different "
                                     f"event counts {ns}")
                n = ns[0]
                if len(set(nts)) > 1:
                    raise ValueError(f"{p}: the evolutions {list(self.keys)} have different "
                                     f"tau lengths {nts}")
                self._file_ntau.append(nts[0])
                # live_only skips reads only where the file states its freeze-out
                # convention: a file without it may count one frame fewer than it holds
                self._skip_ok.append("freezeout_convention_id" in f.attrs)
                sels = [layout.unique_bg_indices(f, n) if u else None
                        for u in self.unique_bg_by_key]
                for j, s in enumerate(sels):
                    self._n_dropped[j] += 0 if s is None else n - len(s)
                take = np.zeros((n, len(self.keys)), dtype=bool)
                for j, s in enumerate(sels):
                    take[:, j] = True if s is None else np.isin(np.arange(n), s)
                ev, kid = np.nonzero(take)                 # event-major: an event's legs together
                ev, kid = ev.astype(np.int64), kid.astype(np.int8)
                self._rows.append((ev, kid))
                self._live.append(np.stack(live, axis=1)[ev, kid])
                lengths.append(len(ev))
        if wide:
            warnings.warn(
                f"{len(set(wide))} file(s) store more than one tau frame per chunk (e.g. "
                f"{wide[0]}): a window, crop or channel read decompresses whole events. "
                "Rewrite them once with `python -m pyglacier.rechunk_h5 FILES -o DIR`.",
                RuntimeWarning, stacklevel=2)
        self._ntau = int(ntau) if ntau is not None else max(self._file_ntau)
        self._item_shape = self._item_shape[:-1] + (self._ntau,)
        live_all = np.concatenate(self._live) if self._live else np.empty(0, np.int64)
        if ntau is not None and live_all.size and live_all.max() > self._ntau:
            warnings.warn(f"ntau={self._ntau} cuts events that hold fluid for up to "
                          f"{int(live_all.max())} frames", RuntimeWarning, stacklevel=2)
        self._cumlen = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        self._raw_total = int(self._cumlen[-1])
        self._offset = int(global_start)
        stop = int(global_stop) if global_stop is not None else self._raw_total
        self._length = max(0, min(stop, self._raw_total) - self._offset)

    # ---------------------------------------------------------------- the array protocol
    @property
    def shape(self):
        return (self._length,) + self._item_shape

    @property
    def dtype(self):
        return self._dtype

    def __len__(self):
        return self._length

    @property
    def file_ntau(self):
        """The tau length of each file (the array pads the shorter ones with zeros)."""
        return list(self._file_ntau)

    def __repr__(self):
        key = "" if self.keys == ("arr",) else f", key='{self.key}'"
        return (f"EvolutionArray(files={len(self._paths)}, shape={self.shape}, "
                f"dtype={self.dtype}{key})")

    def __array__(self, dtype=None, copy=None):  # noqa: ARG002
        out = self.load()
        return out if dtype is None else out.astype(dtype, copy=False)

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return self.read(int(idx))
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self._length)
            if step != 1:
                return self.load()[idx]
            return self._read_range(self._offset + start, self._offset + stop)
        return self.load()[idx]

    def load(self):
        """Every exposed row as one array."""
        return self._read_range(self._offset, self._offset + self._length)

    # ---------------------------------------------------------------- reads
    def _check(self, i):
        i = int(i)
        if i < 0:
            i += self._length
        if not 0 <= i < self._length:
            raise IndexError(f"row {i} out of range for {self._length} rows")
        return i

    def _where(self, i):
        """Exposed row i -> (file index, file-local event, key index)."""
        g = self._offset + i
        fi = min(int(np.searchsorted(self._cumlen[1:], g, side="right")), len(self._paths) - 1)
        k = g - int(self._cumlen[fi])
        ev, kid = self._rows[fi]
        return fi, int(ev[k]), int(kid[k])

    def selection(self, tau=None, xy=None, eta=None, channels=None, x=None, y=None):
        """The per-row index tuple (channels, x, y, eta, tau) for these selections. ``xy``
        applies to both x and y unless ``x`` / ``y`` are given."""
        xs = _sel(x if x is not None else xy)
        ys = _sel(y if y is not None else xy)
        return (_sel(channels), xs, ys, _sel(eta), _sel(tau))

    def read(self, i, tau=None, xy=None, eta=None, channels=None, *, x=None, y=None, out=None,
             live_only=False):
        """Row ``i`` restricted to the selections, read as one HDF5 hyperslab; into ``out``
        (an array of the selection's shape) if given. Selections: None (all), an int (that
        index, axis kept), a slice (steps allowed), or a list for channels.
        ``live_only``: frames after the row's live frames (:meth:`live_lengths`) are not
        read but set to 0 -- what the writers store there. Only in files that state their
        freeze-out convention (``freezeout_convention_id``); others are read in full."""
        i = self._check(i)
        fi, ev, kid = self._where(i)
        ds = self._open(fi)[self.keys[kid]]
        c, xs, ys, es, ts = self.selection(tau, xy, eta, channels, x, y)
        if not isinstance(ts, slice):
            raise TypeError("tau: None, an int or a slice")
        start, stop, step = ts.indices(self._ntau)
        if step < 1:
            raise ValueError("tau: a positive step")
        n_all = len(range(start, stop, step))
        end = self._file_ntau[fi]
        if live_only and self._skip_ok[fi]:
            end = min(end, int(self._live_global()[self._offset + i]))
        n_in = len(range(start, min(stop, end), step))         # frames read from the file
        sel = (ev, c, xs, ys, es, slice(start, start + max(n_in - 1, 0) * step + 1, step))
        if out is None and n_in == n_all and n_in:
            return ds[sel]
        if out is None:
            probe = ds[sel[:5] + (slice(0, 0),)]
            out = np.empty(probe.shape[:-1] + (n_all,), dtype=self._dtype)
        if n_in < n_all:
            out[..., n_in:] = 0
        if n_in:
            dst = out[..., :n_in]
            if isinstance(c, (list, tuple, np.ndarray)) or not dst.flags.c_contiguous:
                dst[...] = ds[sel]                             # read_direct needs plain slabs
            else:
                ds.read_direct(dst, source_sel=sel)
        return out

    def read_batch(self, rows, out=None, **sel):
        """Rows ``rows`` with the same selections, stacked into ``out`` (allocated if None):
        each row is read straight into its slot."""
        rows = list(rows)
        if out is None:
            first = self.read(rows[0], **sel)
            out = np.empty((len(rows),) + first.shape, dtype=first.dtype)
            out[0] = first
            rest = range(1, len(rows))
        else:
            rest = range(len(rows))
        for b in rest:
            self.read(rows[b], out=out[b], **sel)
        return out

    def _read_range(self, g0, g1):
        """Exposed global rows [g0, g1) as one array (runs of one key read in one go)."""
        if g0 >= g1:
            return np.empty((0,) + self._item_shape, dtype=self._dtype)
        pieces = []
        for fi in range(len(self._paths)):
            fs, fe = int(self._cumlen[fi]), int(self._cumlen[fi + 1])
            lo, hi = max(g0, fs) - fs, min(g1, fe) - fs
            if lo >= hi:
                continue
            f = self._open(fi)
            ev, kid = self._rows[fi]
            nt = self._file_ntau[fi]
            for j, a, b in _row_runs(ev[lo:hi], kid[lo:hi]):
                piece = f[self.keys[j]][a:b, ..., :min(nt, self._ntau)]
                if piece.shape[-1] < self._ntau:
                    full = np.zeros(piece.shape[:-1] + (self._ntau,), dtype=self._dtype)
                    full[..., :piece.shape[-1]] = piece
                    piece = full
                pieces.append(piece)
        return np.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0].copy()

    # ---------------------------------------------------------------- what the rows are
    def _live_global(self):
        if getattr(self, "_live_cat", None) is None:
            self._live_cat = (np.minimum(np.concatenate(self._live), self._ntau)
                              if self._live else np.empty(0, np.int64))
        return self._live_cat

    def live_lengths(self):
        """(rows,) int64: the frames of each exposed row that hold fluid, from the file's
        freeze-out vectors and convention (the full tau length where a file has none)."""
        out = np.concatenate(self._live) if self._live else np.empty(0, np.int64)
        out = np.minimum(out, self._ntau)
        return out[self._offset:self._offset + self._length].astype(np.int64)

    @property
    def grid(self):
        """The grid attributes of the first file (``pyglacier.evolution_layout.grid``)."""
        return layout.grid(self._attrs)

    @property
    def attrs(self):
        """The root attributes of the first file."""
        return dict(self._attrs)

    def row(self, i):
        """(path, file-local event, key) of exposed row ``i``."""
        fi, ev, kid = self._where(self._check(i))
        return self._paths[fi], ev, self.keys[kid]

    def source_rows(self):
        """[(path, file-local event, key)] of every exposed row."""
        return [self.row(i) for i in range(self._length)]

    def source_events(self):
        """[(path, file-local event)] of every exposed row."""
        return [(p, e) for p, e, _ in self.source_rows()]

    @property
    def n_dropped_bg(self):
        """Events left out by unique_bg: an int, or {key: int} for several keys."""
        return self._n_dropped[0] if len(self.keys) == 1 else dict(zip(self.keys, self._n_dropped))

    def _per_file_rows(self):
        out = []
        g0, g1 = self._offset, self._offset + self._length
        for fi in range(len(self._paths)):
            fs, fe = int(self._cumlen[fi]), int(self._cumlen[fi + 1])
            lo, hi = max(g0, fs) - fs, min(g1, fe) - fs
            if lo < hi:
                ev, kid = self._rows[fi]
                out.append((fi, ev[lo:hi], kid[lo:hi]))
        return out

    def freezeout(self):
        """(ntau_freezeout, tau_freezeout) of every exposed row, from its own key's vectors."""
        ntau, tau = [], []
        for fi, ev, kid in self._per_file_rows():
            f = self._open(fi)
            nt = np.empty(len(ev), dtype=np.int64)
            tt = np.empty(len(ev), dtype=np.float64)
            for j, k in enumerate(self.keys):
                m = kid == j
                if m.any():
                    n_name, t_name = layout.freezeout_names(k)
                    nt[m] = f[n_name][:][ev[m]]
                    tt[m] = f[t_name][:][ev[m]]
            n0, t0 = layout.freezeout_names(self.keys[0])
            ntau.append(nt.astype(f[n0].dtype))
            tau.append(tt.astype(f[t0].dtype))
        if not ntau:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        return np.concatenate(ntau), np.concatenate(tau)

    def row_groups(self):
        """(rows,) int64: rows with the same value share a background: (file, diag/bg_id)
        where the file records sharing, else (file, event)."""
        out, labels = [], {}
        for fi, ev, _kid in self._per_file_rows():
            f = self._open(fi)
            bg = layout.background_ids(f, f[self.keys[0]].shape[0])
            owner = ev.astype(np.float64) if bg is None else bg[ev]
            owner = np.where(np.isnan(owner), ev, owner).astype(np.int64)
            out.append(np.array([labels.setdefault((fi, int(o)), len(labels)) for o in owner],
                                dtype=np.int64))
        return np.concatenate(out) if out else np.empty(0, dtype=np.int64)

    # ---------------------------------------------------------------- file handles
    def _open(self, fi):
        """The open file ``fi`` for this process: a small LRU keyed by pid, so a forked
        DataLoader worker opens its own handles and never reuses the parent's."""
        cache = self._handles.setdefault(os.getpid(), OrderedDict())
        if fi in cache:
            cache.move_to_end(fi)
            return cache[fi]
        while len(cache) >= self.max_open:
            _, old = cache.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass
        nbytes = max(self.cache_frames * self._chunk_bytes, 1 << 20)
        cache[fi] = open_h5(self._paths[fi], rdcc_nbytes=nbytes, rdcc_nslots=1009)
        return cache[fi]

    def reset_handles(self):
        """Forget the handles of every process (a worker inherits the parent's; they are
        dropped, not closed, so the parent's stay usable)."""
        self._handles = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
