'''
Utilities for converting ROOT bulk-writer files to HDF5 and reading them back.

Why HDF5?
---------
ROOT stores branch data in baskets.  When all events are written in one job
without explicit basket flushing (i.e. without SetAutoFlush(1) in the C++
writer), every event lands in the same basket.  uproot must decompress and
decode the entire basket even when only a slice is requested, causing peak
memory ≈ 2× the full array size on every chunked read.

HDF5 with per-event (or small-batch) chunks has true random-access I/O:
  dataset[10:20]  →  decompresses exactly that range, nothing more.

Workflow
--------
  # Once (accepts the one-time 2× ROOT peak):
  from read_3d_hdf5 import convert_root_to_hdf5
  convert_root_to_hdf5('dAu_250ev_mb.root', 'dAu_250ev_mb.h5')

  # Every subsequent run (true partial I/O, no 2× peak):
  from read_3d_hdf5 import read_3d_data_hdf5
  dat = read_3d_data_hdf5('dAu_250ev_mb.h5', nevents=100)

The returned dict has the same keys and arr shape as read_3d_data() in
read_3d_root.py:  arr shape = (nevents, nFeatures, nx, ny, neta, ntau)
'''

import os
import gc
import tracemalloc

import uproot as up
import awkward as ak
import numpy as np

try:    # registers Blosc & co., so files written with hdf5plugin filters open everywhere
    import hdf5plugin  # noqa: F401
except ImportError:
    pass


def h5_compression():
    """The fast_data.h5_compression module, however loc_libs was imported."""
    try:
        from fast_data import h5_compression as m          # loc_libs on sys.path
    except ImportError:
        from loc_libs.fast_data import h5_compression as m  # the installed package
    return m


# ---------------------------------------------------------------------------
# Scalar grid-parameter keys stored in the ROOT file
# ---------------------------------------------------------------------------
_SCALAR_KEYS = [
    'nFeatures', 'nx', 'ny', 'neta',
    'x_min', 'y_min', 'eta_min',
    'dx', 'dy', 'deta',
    'tau_min', 'tau_min_MUSIC', 'dtau',
]

# Per-axis (spacing, origin, count) key triples and their MUSIC-native mirrors.
# Note the capitalised X/Y in the mirror names -- that is what the C++ writes.
_MUSIC_AXIS_MIRRORS = (
    (('dx',   'x_min',   'nx'),   ('dX_MUSIC',   'X_min_MUSIC',   'nX_MUSIC')),
    (('dy',   'y_min',   'ny'),   ('dY_MUSIC',   'Y_min_MUSIC',   'nY_MUSIC')),
    (('deta', 'eta_min', 'neta'), ('deta_MUSIC', 'eta_min_MUSIC', 'neta_MUSIC')),
)

_MUSIC_MIRROR_KEYS = [k for _triple, mirror in _MUSIC_AXIS_MIRRORS for k in mirror]


def apply_music_grid_fallback(raw, verbose=True):
    '''Return the `_SCALAR_KEYS` subset of `raw`, repaired if it came from a
    native-mode FastRootBulkWriter file.

    X-SCAPE's FastRootBulkWriter has two grid modes.  In "grid" mode it fills any
    user grid parameter the XML left at 0 with MUSIC's own value before writing the
    TParameters (FastRootBulkWriter.cc, fill_grid).  In "native" mode -- which is
    the default, and which config/jetscape_main.xml ships with every spatial entry
    set to 0 -- it does not: the data IS on MUSIC's grid, but x_min/dx, y_min/dy and
    eta_min/deta keep the unused XML values and the real grid is written only under
    the `*_MUSIC` mirrors.  Copying the raw keys then gives dx == deta == 0, which
    does not raise anywhere downstream -- it silently flattens `cosh_etau75_3d`
    (cosh(0) == 1, so it degrades to plain `etau75_3d`) and the downsample
    coordinate bookkeeping (0 * factor == 0).

    So, per axis: when the spacing is 0 and the mirror is usable, take the spacing
    *and* the origin from the mirror.  The spacing is what we test because a zero
    spacing is never legitimate, whereas an origin of 0 can be.

    `tau_min` and `dtau` are deliberately NOT repaired.  fill_native does set those
    two from MUSIC (as eff_tau_min / eff_dtau), and `dtau` is `g.dtau * tau_stride`
    -- the step of the data as actually written -- whereas `dtau_MUSIC` is the
    unthinned MUSIC step, which is wrong whenever tau_stride > 1.  For tau the plain
    key is the correct one and the mirror is the trap.
    '''
    out = {k: raw[k] for k in _SCALAR_KEYS if k in raw}
    repaired = []

    for (d_key, min_key, n_key), (d_mir, min_mir, n_mir) in _MUSIC_AXIS_MIRRORS:
        if d_key not in out or float(out[d_key]) != 0.0:
            continue                     # grid mode, or nothing claimed for this axis
        if d_mir not in raw or float(raw[d_mir]) == 0.0:
            print(f"  [warn] {d_key} is 0 and there is no usable {d_mir}; "
                  f"{min_key}/{d_key} will be unusable downstream")
            continue
        if n_key in out and n_mir in raw and int(out[n_key]) != int(raw[n_mir]):
            # Not a native-mode dump after all -- the data is on some other grid and
            # MUSIC's spacing would be the wrong answer.  Leave it visibly broken.
            print(f"  [warn] {d_key} is 0 but {n_key}={int(out[n_key])} != "
                  f"{n_mir}={int(raw[n_mir])}; not on MUSIC's grid, leaving it alone")
            continue
        out[d_key] = raw[d_mir]
        fixed = [f"{d_key}={out[d_key]}"]
        if min_mir in raw:
            out[min_key] = raw[min_mir]
            fixed.append(f"{min_key}={out[min_key]}")
        repaired.append(", ".join(fixed))

    if repaired and verbose:
        print("  [grid] native-mode file: took the spatial grid from the *_MUSIC "
              "parameters (" + "; ".join(repaired) + ")")

    return out


def read_grid_params(file, verbose=True):
    '''Read the scalar grid TParameters from an open uproot file.

    Native-mode safe -- see apply_music_grid_fallback().  `file` is anything that
    supports `k in file` and `file[k].member('fVal')`.
    '''
    raw = {k: file[k].member('fVal')
           for k in list(_SCALAR_KEYS) + _MUSIC_MIRROR_KEYS if k in file}
    return apply_music_grid_fallback(raw, verbose=verbose)


# see also: https://github.com/dev-geof/root2hdf5

def convert_root_to_hdf5(root_file_path, hdf5_file_path,
                          nevents=-1, choose_ntau=None,
                          chunk_events=1,
                          storage_options=None,
                          verbose=False,
                          compression='blosc-zstd',
                          keep_bits=None):
    '''Convert a variable-length-tau ROOT file to HDF5 with chunked storage.

    Parameters
    ----------
    root_file_path  : str  – source .root file (local or remote s3/gs/http)
    hdf5_file_path  : str  – output .h5 file path (created or overwritten)
    nevents         : int  – number of events to convert (-1 = all)
    choose_ntau     : int  – pad/clip tau axis to this length (None = auto max)
    chunk_events    : int  – HDF5 chunk size along the event axis.
                             1 = finest granularity (one basket per event),
                             matches the effect of SetAutoFlush(1) in the C++
                             writer.  Increase for better compression at the
                             cost of coarser read granularity.
    storage_options : dict – passed to uproot.open (for remote files)
    compression     : str  – fast_data.h5_compression spec for arr ('blosc-zstd',
                             'blosc-lz4', 'lzf', 'gzip', None, ...); see README_h5_optim.md
    keep_bits       : int  – round arr to this many float32 mantissa bits (lossy;
                             None = bit-exact)
    '''
    h5c = h5_compression()
    arr_kw, arr_label = h5c.h5_filter_kwargs(compression, keep_bits)
    try:
        import h5py
    except ImportError:
        raise ImportError("h5py is required: pip install h5py")

    open_kwargs = storage_options or {}
    file = up.open(root_file_path, **open_kwargs)

    # --- read scalar grid parameters ---
    dat = read_grid_params(file)
    nx        = int(dat['nx'])
    ny        = int(dat['ny'])
    neta      = int(dat['neta'])
    nFeatures = int(dat['nFeatures'])

    ntau_freezeout = ak.to_numpy(file['t']['ntau_freezeout'].array(library='ak'))
    tau_freezeout  = ak.to_numpy(file['t']['tau_freezeout'].array(library='ak'))

    if not choose_ntau:
        choose_ntau = int(np.max(ntau_freezeout))
    target_len = int(nx * ny * neta * nFeatures * choose_ntau)

    branch   = file['t']['user_res']
    nentries = branch.num_entries
    if nevents <= 0 or nevents > nentries:
        nevents = nentries

    print(f"Converting {nevents} events  →  {hdf5_file_path}")
    print(f"  arr shape per event: ({choose_ntau}, {nx}, {ny}, {neta}, {nFeatures})")
    print(f"  HDF5 chunk size: {chunk_events} event(s)  "
          f"(~{chunk_events * nx * ny * neta * nFeatures * choose_ntau * 4 / 1024**2:.1f} MB/chunk)")

    # Output shape after moveaxis: (nevents, nFeatures, nx, ny, neta, choose_ntau)
    # — identical to what read_3d_data() in read_3d_root.py returns.
    final_shape = (nevents, nFeatures, nx, ny, neta, choose_ntau)
    chunk_shape = (min(chunk_events, nevents), nFeatures, nx, ny, neta, choose_ntau)

    with h5py.File(hdf5_file_path, 'w') as hf:
        # scalar grid parameters as HDF5 attributes
        for k, v in dat.items():
            hf.attrs[k] = v
        hf.attrs['choose_ntau'] = choose_ntau
        hf.attrs['nevents']     = nevents

        hf.create_dataset('ntau_freezeout', data=ntau_freezeout[:nevents])
        hf.create_dataset('tau_freezeout',  data=tau_freezeout[:nevents])

        ds = hf.create_dataset(
            'arr',
            shape=final_shape,
            dtype=np.float32,
            chunks=chunk_shape,
            **arr_kw,
        )
        h5c.tag_dataset(ds, arr_label, keep_bits)

        # uproot accumulates per-event element counts in a variable that starts
        # as Python int but becomes numpy int32 after the first += with a numpy
        # scalar.  Reading all events at once overflows int32 when the total
        # element count exceeds 2^31 (~2.15B).  Fix: read in batches whose
        # total element count (= batch_size × max_elements_per_event) stays
        # safely below 2^31.  Since all events are usually in one ROOT basket,
        # each batch read still decompresses the full basket, but this is
        # unavoidable for the one-time conversion and correctness takes priority.
        int32_max    = 2**31 - 1
        read_batch   = max(1, int(int32_max // target_len))  # max events per read
        write_chunk  = max(chunk_events, 10)                 # min write granularity
        read_batch   = max(read_batch, write_chunk)          # align to write_chunk

        print(f"  int32 safe read batch: {read_batch} events  "
              f"(~{read_batch * target_len * 4 / 1024**3:.2f} GiB/batch)")

        for rd_start in range(0, nevents, read_batch):
            rd_stop = min(rd_start + read_batch, nevents)
            print(f"Reading ROOT events {rd_start}–{rd_stop} ...")

            if verbose:
                current, peak = tracemalloc.get_traced_memory()
                print(f"[Memory] before read  current={current/1024**3:.2f} GiB  peak={peak/1024**3:.2f} GiB")

            arr_ak_batch = branch.array(entry_start=rd_start, entry_stop=rd_stop, library='ak')

            if verbose:
                current, peak = tracemalloc.get_traced_memory()
                print(f"[Memory] after  read  current={current/1024**3:.2f} GiB  peak={peak/1024**3:.2f} GiB")

            for wr_start in range(rd_start, rd_stop, write_chunk):
                wr_stop  = min(wr_start + write_chunk, rd_stop)
                local_start = wr_start - rd_start
                local_stop  = wr_stop  - rd_start
                print(f"  writing events {wr_start}–{wr_stop} ...")

                arr_ak = arr_ak_batch[local_start:local_stop]
                arr_ak_padded = ak.pad_none(arr_ak, target_len, axis=-1, clip=True)
                del arr_ak
                arr_ak_filled = ak.fill_none(arr_ak_padded, np.float32(0.))
                del arr_ak_padded
                padded = ak.to_numpy(arr_ak_filled).astype(np.float32, copy=False)
                del arr_ak_filled

                n = wr_stop - wr_start
                chunk = padded.reshape(n, choose_ntau, nx, ny, neta, nFeatures)
                del padded
                chunk = np.moveaxis(chunk, 1, -1)   # tau → last axis
                chunk = np.moveaxis(chunk, -2, 1)   # nFeatures → axis 1
                ds[wr_start:wr_stop] = h5c.round_mantissa(chunk, keep_bits)
                del chunk

            del arr_ak_batch
            gc.collect()

    print(f"Done. Written to {hdf5_file_path}")


# ---------------------------------------------------------------------------
# Choosing the evolution dataset (pair files)
# ---------------------------------------------------------------------------
# A background/jet pair file (FastHydro PairedH5Writer, js-contrib PyJetscape
# PairH5Writer) holds two evolutions in one file:
#
#   arr     -- the jet leg: background IC + the jet's energy deposition
#   arr_bg  -- the background leg: same IC, no jet (pure bulk hydro)
#
# each with its own freeze-out vectors, ntau_freezeout{suffix} and
# tau_freezeout{suffix}.  `key` selects which evolution is read.
#
# With X-SCAPE's setReuseHydro, N jet events share one background, so arr_bg
# holds each background N times.  PyJetscape records diag/bg_id = the (file-
# local) index of the first event that used that background; `unique_bg`
# keeps only those events, so a background is trained on once and cannot
# appear on both sides of a train/val split.

DEFAULT_KEY = 'arr'


def freezeout_names(key):
    '''-> (ntau_freezeout name, tau_freezeout name) belonging to evolution `key`.

    'arr' -> ('ntau_freezeout', 'tau_freezeout'); 'arr_bg' -> (..._bg, ..._bg);
    any other key K -> ('ntau_freezeout_K', 'tau_freezeout_K').
    '''
    if key == 'arr':
        suffix = ''
    elif key.startswith('arr_'):
        suffix = key[3:]
    else:
        suffix = '_' + key
    return f'ntau_freezeout{suffix}', f'tau_freezeout{suffix}'


def unique_bg_indices(hf, n):
    '''File-local indices of the events that own their background, or None.

    None means "keep all": the file has no diag/bg_id (every fast_data /
    FastHydro file and every PyJetscape file without hydro reuse).  An event
    whose bg_id is NaN (diag never written for it) is kept.
    '''
    if 'diag' not in hf or 'bg_id' not in hf['diag']:
        return None
    bg = np.asarray(hf['diag']['bg_id'][:n], dtype=np.float64)
    if bg.shape[0] < n:          # diag shorter than arr: missing -> NaN -> keep
        bg = np.concatenate([bg, np.full(n - bg.shape[0], np.nan)])
    idx = np.arange(n)
    keep = np.isnan(bg) | (bg == idx)
    return idx[keep]


def _contiguous_runs(idx):
    '''Split a sorted int array into [(lo, hi), ...] half-open contiguous runs.'''
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) != 1) + 1
    starts = np.concatenate([[0], breaks])
    stops  = np.concatenate([breaks, [len(idx)]])
    return [(int(idx[a]), int(idx[b - 1]) + 1) for a, b in zip(starts, stops)]


_REPAD_HINT = ("  The files have different tau extents; grow them to one with "
               "`python loc_libs/repad_h5.py FILES...` (repad_h5.repad_to), which "
               "resizes arr, arr_bg and source/* together without moving data.")


def _mismatch(k, p0, v0, p, v):
    msg = f"Dimension mismatch for '{k}': {p0} has {v0}, {p} has {v}"
    return ValueError(msg + ('.' + _REPAD_HINT if k == 'choose_ntau' else ''))


class MultiH5Array:
    '''Lazy concatenated view over one evolution dataset across multiple HDF5 files.

    No data is read from disk until the object is indexed.  Supports the
    numpy array protocol (shape, dtype, __len__, __getitem__, __array__) so
    it can be used as a drop-in wherever a numpy array is expected, while
    keeping memory usage bounded to exactly the slice that is requested.

    Usage
    -----
        mha = MultiH5Array([f1, f2, f3])
        batch = mha[0:32]       # reads only 32 events; returns ndarray
        full  = mha.load()      # materialises everything
        arr   = np.asarray(mha) # same as load()

        bg = MultiH5Array(pair_files, key='arr_bg', unique_bg=True)

    Parameters
    ----------
    file_paths   : list[str] – ordered list of .h5 files
    global_start : int       – first global event index exposed (default 0)
    global_stop  : int|None  – one-past-last global event index (None = all)
    key          : str       – evolution dataset to read: 'arr' (default) or,
                               in a pair file, 'arr_bg' (the background leg).
    unique_bg    : bool      – keep only the events that own their background
                               (diag/bg_id == event index); files without
                               diag/bg_id are kept whole.  Global indices,
                               global_start and global_stop then count the
                               kept events only.
    '''

    # grid-parameter attrs that must agree across files
    _DIM_KEYS = ('nFeatures', 'nx', 'ny', 'neta', 'choose_ntau')

    def __init__(self, file_paths, global_start=0, global_stop=None, *,
                 key=DEFAULT_KEY, unique_bg=False):
        try:
            import h5py as _h5py
        except ImportError:
            raise ImportError("h5py is required: pip install h5py")
        self._h5py = _h5py
        self._paths = list(file_paths)
        self.key = str(key)
        self.unique_bg = bool(unique_bg)

        # read shape / dtype from first file; validate rest
        with _h5py.File(self._paths[0], 'r') as f:
            if self.key not in f:
                raise KeyError(f"{self._paths[0]} has no dataset '{self.key}'")
            self._dtype      = f[self.key].dtype
            self._item_shape = f[self.key].shape[1:]  # (nFeatures, nx, ny, neta, ntau)
            ref_dims = {k: f.attrs[k] for k in self._DIM_KEYS if k in f.attrs}

        lengths = []
        # per file: sorted file-local event indices exposed, or None = all of them
        self._select = []
        for p in self._paths:
            with _h5py.File(p, 'r') as f:
                # dimension check
                for k, ref in ref_dims.items():
                    if k in f.attrs and f.attrs[k] != ref:
                        raise _mismatch(k, self._paths[0], ref, p, f.attrs[k])
                if self.key not in f:
                    raise KeyError(f"{p} has no dataset '{self.key}'")
                shp = f[self.key].shape[1:]
                if shp != self._item_shape:
                    tau_only = shp[:-1] == self._item_shape[:-1]
                    raise ValueError(
                        f"Shape mismatch for '{self.key}': {self._paths[0]} has "
                        f"{self._item_shape}, {p} has {shp}"
                        + ('.' + _REPAD_HINT if tau_only else ''))
                n = f[self.key].shape[0]
                sel = unique_bg_indices(f, n) if self.unique_bg else None
                self._select.append(sel)
                lengths.append(n if sel is None else len(sel))

        self._cumlen   = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        self._raw_total = int(self._cumlen[-1])
        self._offset   = int(global_start)
        stop           = int(global_stop) if global_stop is not None else self._raw_total
        self._length   = max(0, stop - self._offset)

    # ------------------------------------------------------------------ numpy protocol

    @property
    def shape(self):
        return (self._length,) + self._item_shape

    @property
    def dtype(self):
        return self._dtype

    def __len__(self):
        return self._length

    def __repr__(self):
        key = '' if self.key == DEFAULT_KEY else f", key='{self.key}'"
        ubg = ', unique_bg' if self.unique_bg else ''
        return (f"MultiH5Array(files={len(self._paths)}, "
                f"shape={self.shape}, dtype={self.dtype}{key}{ubg})")

    def __array__(self, dtype=None, copy=None):  # noqa: ARG002
        out = self._read_global(self._offset, self._offset + self._length)
        return out if dtype is None else out.astype(dtype, copy=False)

    # ------------------------------------------------------------------ public helpers

    def load(self):
        '''Materialise the entire view into one contiguous ndarray.'''
        return self._read_global(self._offset, self._offset + self._length)

    def source_events(self):
        '''-> list of (file_path, file-local event index), one per exposed event.

        The provenance of every row of this view, e.g. to look up the droplets,
        showers or diag entries of an event in a pair file.
        '''
        out = []
        for g in range(self._offset, self._offset + self._length):
            fi = self._file_for_global(g)
            out.append((self._paths[fi], self._local(fi, g - int(self._cumlen[fi]))))
        return out

    # ------------------------------------------------------------------ indexing

    def _open(self, fi):
        """Return a cached h5py File handle for file index fi.

        The cache is keyed by os.getpid() so that a forked DataLoader worker
        never reuses a handle opened in the parent process.  Sharing an h5py
        File across fork() corrupts reads; with a pid-keyed cache each worker
        transparently reopens its own handles on first access.
        """
        if not hasattr(self, '_handles'):
            self._handles = {}
        cache = self._handles.setdefault(os.getpid(), {})
        if fi not in cache:
            cache[fi] = self._h5py.File(self._paths[fi], 'r')
        return cache[fi]

    def reset_handles(self):
        """Drop cached file handles for the current process.

        Used as a belt-and-suspenders measure from a DataLoader
        worker_init_fn.  Handles inherited from the parent are simply dropped
        (not closed) — closing would tear down the parent's still-open fds.
        """
        self._handles = {}

    # ------------------------------------------------------------------ pickling
    # The h5py module reference and any open File handles are not picklable, so
    # they are excluded from the pickled state.  This lets the instance survive a
    # DataLoader 'spawn' start method (the macOS default); the re-imported module
    # and an empty handle cache are restored in the child, which then reopens its
    # own handles lazily — same outcome as the pid-keyed cache under 'fork'.
    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('_h5py', None)
        state.pop('_handles', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        import h5py as _h5py
        self._h5py = _h5py
        self._handles = {}

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            if idx < 0:
                idx += self._length
            if not (0 <= idx < self._length):
                raise IndexError(f"index {idx} out of bounds for axis 0 with size {self._length}")
            g  = self._offset + int(idx)
            fi = self._file_for_global(g)
            li = self._local(fi, g - int(self._cumlen[fi]))
            return self._open(fi)[self.key][li]

        elif isinstance(idx, slice):
            start, stop, step = idx.indices(self._length)
            if step != 1:
                # non-unit stride: materialise then fancy-index
                return self.load()[idx]
            return self._read_global(self._offset + start, self._offset + stop)

        else:
            # boolean mask, integer array, tuple of indices, …
            return self.load()[idx]

    # ------------------------------------------------------------------ internals

    def _file_for_global(self, gi):
        '''Return file index for global event index gi.'''
        fi = int(np.searchsorted(self._cumlen[1:], gi, side='right'))
        return min(fi, len(self._paths) - 1)

    def _local(self, fi, k):
        '''The k-th exposed event of file fi -> its file-local event index.'''
        sel = self._select[fi]
        return int(k) if sel is None else int(sel[k])

    def _read_file(self, fi, lo, hi):
        '''Exposed events [lo, hi) of file fi, as a list of ndarray pieces.'''
        ds  = self._open(fi)[self.key]
        sel = self._select[fi]
        if sel is None:
            return [ds[lo:hi]]
        # dropped events split the range; read each contiguous run in one go
        return [ds[a:b] for a, b in _contiguous_runs(sel[lo:hi])]

    def _read_global(self, g_start, g_stop):
        '''Read global event range [g_start, g_stop) from the file set.'''
        if g_start >= g_stop:
            return np.empty((0,) + self._item_shape, dtype=self._dtype)
        pieces = []
        for fi in range(len(self._paths)):
            fstart = int(self._cumlen[fi])
            fstop  = int(self._cumlen[fi + 1])
            lo = max(g_start, fstart) - fstart
            hi = min(g_stop,  fstop)  - fstart
            if lo >= hi:
                continue
            pieces.extend(self._read_file(fi, lo, hi))
        if not pieces:
            return np.empty((0,) + self._item_shape, dtype=self._dtype)
        return np.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0].copy()


# ---------------------------------------------------------------------------

def read_3d_data_hdf5(hdf5_file_path, nevents=-1, start_event=0,
                      verbose=False, lazy=True, *, key=DEFAULT_KEY, unique_bg=None):
    '''Load data from one or more pre-converted HDF5 files.

    When a list of files is supplied every file is treated as a contiguous
    segment of one logical dataset — analogous to uproot.concatenate().
    All files must have identical grid dimensions (nFeatures, nx, ny, neta,
    choose_ntau); a ValueError is raised if they differ.

    Parameters
    ----------
    hdf5_file_path : str or list[str]
        Path(s) to .h5 file(s) produced by convert_root_to_hdf5().
    nevents        : int  – events to load (-1 = all across all files).
    start_event    : int  – first global event index.
    lazy           : bool – True  → dat['arr'] is a MultiH5Array; data is read
                                    from disk only when the object is sliced.
                                    Ideal for training loops (one batch at a time).
                            False → dat['arr'] is a numpy ndarray loaded immediately.
    verbose        : bool – print memory diagnostics.
    key            : str  – evolution dataset to read.  'arr' (default) is the
                            only one in a plain file; in a background/jet pair
                            file 'arr' is the jet leg (background + deposition)
                            and 'arr_bg' the background leg (pure hydro).  The
                            matching ntau_freezeout{_bg} / tau_freezeout{_bg}
                            are returned.  Whatever the key, the data is
                            returned under dat['arr'].
    unique_bg      : bool|None – drop events whose background was reused from
                            an earlier event (diag/bg_id != event index), so
                            each background appears once.  None (default) =
                            on for key='arr_bg', off otherwise.  Files without
                            diag/bg_id are kept whole.  start_event / nevents
                            count the kept events.

    Returns
    -------
    dict with the same keys as read_3d_data() in read_3d_root.py:
        'arr'             – MultiH5Array (lazy=True) or ndarray (lazy=False)
                            shape (n_events, nFeatures, nx, ny, neta, ntau)
        'ntau_freezeout'  – 1D ndarray (always loaded eagerly; small)
        'tau_freezeout'   – 1D ndarray (always loaded eagerly; small)
        'h5_key'          – the evolution dataset that was read
        'unique_bg'       – whether reused backgrounds were dropped
        'n_dropped_bg'    – how many events that removed (0 if off)
        plus scalar grid parameters as individual keys (from first file attrs)
    '''
    try:
        import h5py
    except ImportError:
        raise ImportError("h5py is required: pip install h5py")

    key = str(key)
    if unique_bg is None:
        unique_bg = (key == 'arr_bg')
    unique_bg = bool(unique_bg)
    ntau_name, tau_name = freezeout_names(key)

    # ---- normalise input to a list ----------------------------------------
    if isinstance(hdf5_file_path, (str, os.PathLike)):
        file_paths = [str(hdf5_file_path)]
    else:
        file_paths = [str(p) for p in hdf5_file_path]

    for p in file_paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"File not found: {p}")

    multi = len(file_paths) > 1

    # ---- read attrs from each file; validate dimensions -------------------
    _DIM_KEYS = ('nFeatures', 'nx', 'ny', 'neta', 'choose_ntau')
    all_attrs  = []
    per_file_nevents = []
    per_file_select  = []     # sorted file-local indices kept, or None = all
    n_dropped = 0
    for p in file_paths:
        with h5py.File(p, 'r') as hf:
            if key not in hf:
                have = [k for k in hf if isinstance(hf[k], h5py.Dataset) and hf[k].ndim == 6]
                raise KeyError(f"{p} has no dataset '{key}' (evolutions here: {have})")
            if ntau_name not in hf or tau_name not in hf:
                raise KeyError(f"{p} has '{key}' but not its freeze-out vectors "
                               f"'{ntau_name}' / '{tau_name}'")
            all_attrs.append(dict(hf.attrs))
            n = int(hf.attrs['nevents'])
            if hf[key].shape[0] != n:
                raise ValueError(f"{p}: attrs['nevents'] = {n} but '{key}' has "
                                 f"{hf[key].shape[0]} events")
            sel = unique_bg_indices(hf, n) if unique_bg else None
            per_file_select.append(sel)
            per_file_nevents.append(n if sel is None else len(sel))
            n_dropped += 0 if sel is None else n - len(sel)

    if multi:
        ref = all_attrs[0]
        for attrs, p in zip(all_attrs[1:], file_paths[1:]):
            for k in _DIM_KEYS:
                if k in ref and k in attrs and attrs[k] != ref[k]:
                    raise _mismatch(k, file_paths[0], ref[k], p, attrs[k])
        print(f"Multi-file mode: {len(file_paths)} files, "
              f"total events = {sum(per_file_nevents)}")
    if key != DEFAULT_KEY or unique_bg:
        print(f"Evolution '{key}' (freeze-out: {ntau_name}, {tau_name}); "
              f"unique_bg={unique_bg}, {n_dropped} reused-background events dropped")

    # merged attrs: scalar grid params from first file
    dat = dict(all_attrs[0])
    dat['h5_key'] = key
    dat['unique_bg'] = unique_bg
    dat['n_dropped_bg'] = n_dropped

    # ---- compute global event range ---------------------------------------
    total_events = sum(per_file_nevents)
    end_event    = total_events if nevents <= 0 else min(start_event + nevents, total_events)
    n_loaded     = end_event - start_event

    # ---- ntau_freezeout / tau_freezeout: always load eagerly (1D, small) --
    ntau_pieces = []
    tau_pieces  = []
    # iterate files, tracking cumulative offset to clip to [start_event, end_event)
    cum = 0
    for p, nev, sel in zip(file_paths, per_file_nevents, per_file_select):
        fstart, fstop = cum, cum + nev
        lo = max(start_event, fstart) - fstart
        hi = min(end_event,   fstop)  - fstart
        if lo < hi:
            with h5py.File(p, 'r') as hf:
                if sel is None:
                    ntau_pieces.append(hf[ntau_name][lo:hi])
                    tau_pieces.append(hf[tau_name][lo:hi])
                else:
                    ntau_pieces.append(hf[ntau_name][:][sel[lo:hi]])
                    tau_pieces.append(hf[tau_name][:][sel[lo:hi]])
        cum = fstop

    if not ntau_pieces:
        ntau_pieces = [np.empty(0, dtype=np.int32)]
        tau_pieces  = [np.empty(0, dtype=np.float32)]
    dat['ntau_freezeout'] = (np.concatenate(ntau_pieces) if len(ntau_pieces) > 1
                             else ntau_pieces[0])
    dat['tau_freezeout']  = (np.concatenate(tau_pieces)  if len(tau_pieces) > 1
                             else tau_pieces[0])

    # ---- arr: lazy or eager -----------------------------------------------
    if lazy:
        dat['arr'] = MultiH5Array(file_paths,
                                  global_start=start_event,
                                  global_stop=end_event,
                                  key=key, unique_bg=unique_bg)
        label = f"({file_paths[0]}{'…' if multi else ''})"
        print(f"Lazy MultiH5Array: {n_loaded} events {label}; "
              f"arr shape: {dat['arr'].shape}")
        dat['nans'] = None  # NaN scan would force full load; skip in lazy mode
    else:
        if verbose:
            tracemalloc.reset_peak()
            current, peak = tracemalloc.get_traced_memory()
            print(f"[Memory] before HDF5 read  current={current/1024**3:.2f} GiB  "
                  f"peak={peak/1024**3:.2f} GiB")

        mha = MultiH5Array(file_paths, global_start=start_event, global_stop=end_event,
                           key=key, unique_bg=unique_bg)
        dat['arr'] = mha.load()
        del mha

        if verbose:
            current, peak = tracemalloc.get_traced_memory()
            print(f"[Memory] after  HDF5 read  current={current/1024**3:.2f} GiB  "
                  f"peak={peak/1024**3:.2f} GiB")

        label = (f"{file_paths[0]}{'…' if multi else ''}")
        print(f"Loaded {n_loaded} events from {label}; arr shape: {dat['arr'].shape}")

        num_nan = int(np.sum(np.isnan(dat['arr'])))
        if num_nan:
            print(f"Warning: {num_nan} NaN entries in loaded array")
        dat['nans'] = np.argwhere(np.isnan(dat['arr'])) if num_nan else None

    return dat


# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys

    root_file = sys.argv[1] if len(sys.argv) > 1 else 'input.root'
    h5_file   = sys.argv[2] if len(sys.argv) > 2 else root_file.replace('.root', '.h5')

    tracemalloc.start()
    convert_root_to_hdf5(root_file, h5_file, nevents=-1, chunk_events=1, verbose=True)
    dat = read_3d_data_hdf5(h5_file, nevents=10, verbose=True)
    print('arr shape:', dat['arr'].shape)
    tracemalloc.stop()
